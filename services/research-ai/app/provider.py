from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from typing import Any, Callable, Literal

from fastapi import HTTPException

from .idea_analyst import brief as fixture_brief
from .idea_analyst import chat as fixture_chat
from .idea_analyst import clarify as fixture_clarify
from .idea_analyst import questions as fixture_questions
from .huggingface import call_huggingface_json, huggingface_configured
from .llm import (
    LlmHttpError,
    anthropic_json,
    gemini_json,
    openai_compatible_json,
    redact_secrets,
)
from .model_roles import resolve_panel_gateway, synthesis_model as panel_synthesis_model
from .orchestrator import orchestrate_phase, panel_available
from .schemas import (
    BriefOutput,
    BriefRequest,
    ChatOutput,
    ChatRequest,
    ClarifyOutput,
    ClarifyRequest,
    QuestionsOutput,
    QuestionsRequest,
)


PROMPT_VERSION = "idea-analyst-v6-novelty-paper-coach"
AiMode = Literal["fixture", "live"]
ProviderId = Literal["groq", "gemini", "huggingface", "openrouter", "openai", "anthropic"]

_last_live_meta: dict[str, str] = {
    "provider": "fixture",
    "model": "deterministic",
    "orchestration": "fixture",
    "roles_contributed": "",
}


class LiveProviderError(Exception):
    """Raised when AI_MODE=live cannot complete a real LLM call."""


@dataclass(frozen=True)
class ProviderSpec:
    id: ProviderId
    label: str
    model_env: str
    default_model: str
    key_envs: tuple[str, ...]


PROVIDER_SPECS: dict[ProviderId, ProviderSpec] = {
    "groq": ProviderSpec(
        "groq",
        "groq",
        "GROQ_MODEL",
        # llama-3.3-70b-versatile retired for free/dev tiers (2026-08-16)
        "openai/gpt-oss-20b",
        ("GROQ_API_KEY",),
    ),
    "gemini": ProviderSpec(
        "gemini",
        "gemini",
        "GEMINI_MODEL",
        # Prefer capacity-friendly Flash-Lite; hydrogen can 503 under load.
        "gemini-3.5-flash-lite",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    ),
    "huggingface": ProviderSpec(
        "huggingface",
        "huggingface",
        "HF_MODEL",
        "Qwen/Qwen2.5-7B-Instruct",
        ("HF_TOKEN", "HUGGINGFACE_API_KEY"),
    ),
    "openrouter": ProviderSpec(
        "openrouter",
        "openrouter",
        "OPENROUTER_MODEL",
        # gemma-2-9b-it:free was removed from OpenRouter
        "google/gemma-4-31b-it:free",
        ("OPENROUTER_API_KEY",),
    ),
    "openai": ProviderSpec(
        "openai",
        "openai",
        "OPENAI_MODEL",
        "gpt-4o-mini",
        ("OPENAI_API_KEY",),
    ),
    "anthropic": ProviderSpec(
        "anthropic",
        "anthropic",
        "ANTHROPIC_MODEL",
        "claude-3-5-haiku-latest",
        ("ANTHROPIC_API_KEY",),
    ),
}

# Tried after the primary (env or default) on 404 / 503 / retired-model errors.
PROVIDER_MODEL_FALLBACKS: dict[ProviderId, tuple[str, ...]] = {
    "gemini": (
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
        "gemini-2.5-flash-lite",
        "gemini-4-hydrogen",
    ),
    "openrouter": (
        "google/gemma-4-31b-it:free",
        "google/gemma-4-26b-a4b-it:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "meta/muse-ember-1.1:free",
    ),
    "groq": (
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
    ),
    "huggingface": (
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
    ),
}

DEFAULT_CASCADE: tuple[ProviderId, ...] = (
    "groq",
    "gemini",
    "openrouter",
    "huggingface",
    "openai",
    "anthropic",
)

# Chat-friendly path: race / single-call providers (no multi-role panel).
# HF last — Inference Providers often return 402 without prepaid credits.
FAST_PROVIDER_ORDER: tuple[ProviderId, ...] = (
    "groq",
    "gemini",
    "openrouter",
    "openai",
    "anthropic",
    "huggingface",
)

# panel = multi-role HF/OR roles; cascade = serial failover;
# debate = default quality path (multi-draft → judge → critique → revise);
# race = explicit opt-in first-wins (NOT default); single = one provider.
OrchestrationMode = Literal["panel", "cascade", "race", "single", "debate"]

# Free-first preference for draft / critic / revise / merge synthesizer.
DEBATE_SYNTHESIS_ORDER: tuple[ProviderId, ...] = (
    "groq",
    "gemini",
    "openrouter",
    "huggingface",
    "openai",
    "anthropic",
)

# Shared research-coach discipline — aim to beat Claude/ChatGPT on uniqueness turns.
RESEARCH_QUALITY_RULES = (
    "HARD RESEARCH RULES (never violate):\n"
    "1) NOVELTY-SENTENCE PURITY (critical): the novelty claim must be ONE sentence that "
    "names ONLY the research contribution. FORBIDDEN inside that sentence: LoRa, LoRaWAN, "
    "NB-IoT, Wi-Fi, edge ML, TinyML, MCU brand, dollar cost, 'low-cost', 'smallholder', "
    "battery life, or packet delivery. Those belong in a FOLLOWING paragraph labeled as "
    "the enabling stack. Good example: 'On-device calibration and drift correction that "
    "makes a cheap capacitive probe approach commercial VWC accuracy across multiple "
    "Indian soil types without per-field lab recalibration.' Bad example: 'A <$10 "
    "LoRa TinyML node achieving ≤3% RMSE…'\n"
    "2) Accuracy must be falsifiable. Prefer VWC RMSE vs oven-dry/gravimetric truth "
    "(target ≤3%, stretch ≤2%). Include drift over weeks and what baseline must be beaten "
    "(raw sensor and/or per-soil linear/polynomial). Avoid vague '≤5% vs some reference'.\n"
    "3) ML must earn its place: require ablation (raw vs polynomial vs your model).\n"
    "4) Credibility protocol: ≥3 soil types (name locally relevant soils when possible, "
    "e.g. black cotton / red / sandy), wet-dry cycles (not static samples), "
    "temperature/salinity sweep, and a real multi-week field deployment — dismiss "
    "single-soil lab-only plans.\n"
    "5) Resource + reliability targets when relevant: RAM, battery life, unit cost "
    "(e.g. ~$2–20/node class), packet delivery, and fault-detection recall for "
    "dead/air-exposed/corroded probes when sensing hardware is discussed.\n"
    "6) STUDENT-FIRST TEACHING: write for undergrad/early-grad researchers. After each "
    "key claim or target, add 1–2 plain-language sentences explaining WHY it matters, "
    "what goes wrong if they skip it, and how a reviewer will attack it. Prefer short "
    "paragraphs over bare bullet dumps. Sound like a patient ChatGPT/Claude coach.\n"
    "7) MARKDOWN FORMATTING (critical): use real headings (## / ###), blank lines between "
    "sections, and REAL multiline pipe tables. Never smash an entire table onto one line. "
    "Use °C and % as plain text — never LaTeX.\n"
    "8) Hardware honesty: never invent sensor modalities or units the student did not "
    "name (no upgrading capacitive→impedance; salinity in dS/m or µS/cm, not 'ppm EC').\n"
    "9) CITATION HONESTY: never invent papers, DOIs, authors, or years. Prefer describing "
    "well-known research lines and telling the student to verify on Google Scholar/IEEE. "
    "If you name a paper, you must be confident it exists; otherwise write "
    "'representative line of work (verify)' without a fake citation. Do not name providers "
    "or API keys.\n"
    "10) Never paste prompt instructions, schema hints, or template meta-text into the "
    "student reply (e.g. do not write 'One-sentence novelty claim (NOT the enabling stack)'). "
    "Only write the coaching answer itself.\n"
)

STUDENT_REPLY_SHAPE = (
    "For uniqueness/accuracy questions, structure the student-facing markdown reply as:\n"
    "## What is actually unique\n"
    "**Novelty claim (one pure sentence):** contribution ONLY — no LoRa/cost/edge/battery "
    "words in this sentence. Then 2–4 sentences: what typical agri-IoT already does, "
    "why the stack is enabling not novel, and what YOUR contribution must be.\n"
    "## Accuracy targets\n"
    "A real multiline markdown table (Metric | Target | Baseline to beat), then WHY ≤3% "
    "VWC RMSE vs oven-dry gravimetric is the bar.\n"
    "## What makes the result credible\n"
    "Short paragraphs covering named soils, wet-dry cycles, temp/salinity sweep, "
    "multi-week field trial, and ablation — each with a WHY.\n"
    "## Resource & reliability targets\n"
    "Compact table for RAM, battery, unit cost, packet delivery, fault detection when relevant.\n"
    "## One clarifying question\n"
    "A single optional follow-up — no invented hardware.\n"
    "\n"
    "For implement / write-a-paper questions, ALSO use this structure (in addition to purity):\n"
    "## Prior accuracy in the literature (typical ranges)\n"
    "Table of what prior work usually reports (raw capacitive error, commercial probes, "
    "calibrated low-cost probes) — ranges OK; mark uncertain numbers as approximate; "
    "do not invent specific paper results.\n"
    "## Where you should target\n"
    "Clear recommendation (e.g. ≤3% VWC RMSE vs gravimetric, stretch ≤2%) and WHY.\n"
    "## Models / methods used in prior publications\n"
    "What people typically use (linear/polynomial calibration, ANN/RF/SVM, TinyML on MCU) "
    "and which are realistic on-node vs cloud.\n"
    "## What prior work usually misses (your gap)\n"
    "Multi-soil transfer, drift, salinity/temp, field weeks, ablation, fault detection, etc.\n"
    "## What you should implement\n"
    "Concrete build + experiment plan for a student paper (hardware + firmware + protocol).\n"
    "## Datasets & how to collect them\n"
    "Public options if any (name only if confident) PLUS how to build your own gravimetric "
    "dataset (soils, wet-dry cycles, labels).\n"
    "## Prior publications summary & how to find references\n"
    "Summarize the research lines (capacitive soil moisture calibration; LoRa agri sensing; "
    "edge TinyML irrigation). Give Scholar search queries. Only list specific citations you "
    "are sure exist; otherwise say verify — never fabricate DOIs.\n"
)

CRITIQUE_SCHEMA = (
    'Shape: {"novelty_honesty":0-10,"novelty_sentence_purity":0-10,'
    '"metric_rigor":0-10,"baseline_ablation":0-10,'
    '"methodology":0-10,"farm_realism":0-10,"signal_density":0-10,'
    '"paper_readiness":0-10,'
    '"strengths":[string],"weaknesses":[string],"missing":[string],'
    '"keep_points":[string],"drop_points":[string],"revision_priorities":[string],'
    '"forced_novelty_claim":string,"accuracy_targets_fix":string,'
    '"score":1-10,"notes":string} . '
    "Score harshly like a top research coach (Claude-level bar). Cap novelty_sentence_purity "
    "at 5 if the novelty sentence contains LoRa/cost/edge/TinyML/battery. Penalize treating "
    "stack as uniqueness. Demand ≤3% VWC RMSE-class targets, baselines, ablation, multi-soil "
    "credibility. For paper/implement asks, demand prior-accuracy ranges, gaps, datasets, "
    "and honest (non-fabricated) reference guidance. revision_priorities ordered by impact."
)

JUDGE_SCHEMA = (
    'Shape: {"winner_id":string,"reason":string,"scores":[{"id":string,"score":1-10,'
    '"note":string}]} . '
    "Pick the draft with the best novelty honesty + metric rigor + baseline/ablation. "
    "Penalize stack-combo uniqueness and vague accuracy."
)

ENSEMBLE_MERGE_HINT = (
    "Merge the strongest concrete points from EVERY draft into ONE student-facing JSON. "
    "Take the best novelty claim, the strictest falsifiable metrics, the clearest "
    "ablation/baselines, and the best farm-realism details. Drop vague or contradictory "
    "filler. Do not average into mush — prefer the sharpest proven points. "
    "Never name providers. Never invent citations. Plain markdown only (no LaTeX)."
)


def _env_first(*names: str) -> str:
    for name in names:
        v = os.getenv(name, "").strip()
        if v:
            return v
    return ""


def _has_provider_key(spec: ProviderSpec) -> bool:
    if spec.id == "huggingface":
        return huggingface_configured()
    return bool(_env_first(*spec.key_envs))


def any_live_key_configured() -> bool:
    return any(_has_provider_key(PROVIDER_SPECS[p]) for p in DEFAULT_CASCADE) or huggingface_configured()


def ai_mode() -> AiMode:
    raw = os.getenv("AI_MODE", "").strip().lower()
    if raw in ("fixture", "live"):
        return raw  # type: ignore[return-value]
    if any_live_key_configured():
        return "live"
    return "fixture"


def orchestration_mode() -> OrchestrationMode:
    """
    Live Idea Analyst defaults to **debate** (multi-draft → judge → critique →
    revise). First-wins **race** is opt-in only.
    """
    if ai_mode() == "fixture":
        return "cascade"
    explicit = os.getenv("ORCHESTRATION_MODE", "").strip().lower()
    if explicit == "panel":
        return "panel"
    if explicit == "cascade":
        return "cascade"
    if explicit == "single":
        return "single"
    if explicit in ("fast", "race"):
        return "race"
    if explicit in (
        "debate",
        "synthesis",
        "combine",
        "ensemble",
        "critique",
        "revise",
        "quality",
        "",
    ):
        return "debate"
    # Unknown values → quality path (never silently race).
    return "debate"


def debate_strategy() -> Literal["critique", "ensemble", "merge"]:
    """
    critique (default) = multi-draft → judge best → critique → revise (v6 quality).
    ensemble = all drafts → merge best points → critique → revise (opt-in).
    merge / merge_only = parallel drafts → single synthesizer (no critique pass).
    """
    raw = os.getenv("DEBATE_STRATEGY", "critique").strip().lower()
    if raw in ("merge", "merge_only", "parallel_merge"):
        return "merge"
    if raw in ("ensemble", "best_points", "best-points", "combine_all"):
        return "ensemble"
    return "critique"


def orchestration_strategy() -> OrchestrationMode:
    """Resolved mode for /health and _meta (panel/debate only when requested)."""
    mode = orchestration_mode()
    if mode == "panel":
        return "panel"
    if mode == "debate":
        return "debate"
    if mode == "cascade":
        return "cascade"
    if mode == "single":
        return "single"
    return "race"


def _require_panel_keys() -> None:
    if (
        os.getenv("ORCHESTRATION_MODE", "").strip().lower() == "panel"
        and not panel_available()
    ):
        raise LiveProviderError(
            "ORCHESTRATION_MODE=panel requires HF_TOKEN/HUGGINGFACE_API_KEY, "
            "OPENROUTER_API_KEY, and/or GEMINI_API_KEY."
        )


def pinned_provider() -> ProviderId | None:
    explicit = os.getenv("AI_PROVIDER", "").strip().lower()
    if explicit == "fixture":
        return None
    aliases: dict[str, ProviderId] = {
        "groq": "groq",
        "gemini": "gemini",
        "google": "gemini",
        "openrouter": "openrouter",
        "huggingface": "huggingface",
        "hf": "huggingface",
        "openai": "openai",
        "anthropic": "anthropic",
    }
    return aliases.get(explicit)


def live_cascade_order() -> list[ProviderId]:
    """Configured providers for the active non-panel strategy (health + callers)."""
    pin = pinned_provider()
    if pin:
        return [pin]
    mode = orchestration_mode()
    sequence = (
        FAST_PROVIDER_ORDER
        if mode in ("race", "single", "debate")
        else DEFAULT_CASCADE
    )
    configured = [p for p in sequence if _has_provider_key(PROVIDER_SPECS[p])]
    if mode == "single":
        return configured[:1]
    return configured


def model_for_provider(provider: ProviderId) -> str:
    spec = PROVIDER_SPECS[provider]
    return os.getenv(spec.model_env, spec.default_model).strip() or spec.default_model


def active_provider() -> str:
    if ai_mode() == "fixture":
        return "fixture"
    mode = orchestration_strategy()
    if mode == "panel":
        gw = resolve_panel_gateway()
        return f"{gw}-panel" if gw else "panel"
    order = live_cascade_order()
    if not order:
        return "none"
    if pinned_provider():
        return PROVIDER_SPECS[order[0]].label
    labels = ",".join(PROVIDER_SPECS[p].label for p in order)
    if mode == "race":
        return f"race:{labels}"
    if mode == "debate":
        return f"debate:{labels}"
    if mode == "single":
        return f"single:{labels}"
    return f"cascade:{labels}"


def active_model() -> str:
    if ai_mode() == "fixture":
        return "deterministic"
    if orchestration_mode() == "panel":
        gw = resolve_panel_gateway() or "openrouter"
        return panel_synthesis_model(gw)
    order = live_cascade_order()
    if not order:
        return "none"
    if orchestration_mode() in ("race", "debate") and len(order) > 1:
        return "+".join(model_for_provider(p) for p in order)
    return model_for_provider(order[0])


def response_meta() -> dict[str, str]:
    base = {
        "ai_mode": ai_mode(),
        "prompt_version": PROMPT_VERSION,
        "orchestration": orchestration_strategy() if ai_mode() == "live" else "fixture",
    }
    if ai_mode() == "fixture":
        return {
            **base,
            "provider": "fixture",
            "model": "deterministic",
            "roles_contributed": "",
        }
    if _last_live_meta.get("provider") not in ("fixture", ""):
        return {**base, **_last_live_meta}
    return {
        **base,
        "provider": active_provider(),
        "model": active_model(),
        "roles_contributed": "",
    }


def _set_live_meta(
    *,
    provider: str,
    model: str,
    orchestration: str,
    roles_contributed: str = "",
) -> None:
    _last_live_meta["provider"] = provider
    _last_live_meta["model"] = model
    _last_live_meta["orchestration"] = orchestration
    _last_live_meta["roles_contributed"] = roles_contributed


def _models_to_try(provider: ProviderId) -> list[str]:
    primary = model_for_provider(provider)
    models = [primary]
    for alt in PROVIDER_MODEL_FALLBACKS.get(provider, ()):
        if alt not in models:
            models.append(alt)
    return models


def _invoke_provider_model(
    provider: ProviderId,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    key: str,
) -> dict[str, Any]:
    if provider == "groq":
        return openai_compatible_json(
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            provider_label="groq",
        )
    if provider == "huggingface":
        return call_huggingface_json(
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    if provider == "openrouter":
        return openai_compatible_json(
            base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            provider_label="openrouter",
            extra_headers={
                "HTTP-Referer": os.getenv(
                    "OPENROUTER_REFERER", "https://researchflow-nine.vercel.app"
                ),
                "X-Title": "ResearchFlow research-ai",
            },
        )
    if provider == "openai":
        return openai_compatible_json(
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            provider_label="openai",
        )
    if provider == "gemini":
        return gemini_json(
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    if provider == "anthropic":
        return anthropic_json(
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    raise LiveProviderError(f"Unknown provider {provider!r}")


def _call_provider(
    provider: ProviderId,
    system: str,
    user: str,
    schema_hint: str,
) -> tuple[dict[str, Any], str]:
    spec = PROVIDER_SPECS[provider]
    key = _env_first(*spec.key_envs)
    if not key and provider != "huggingface":
        raise LiveProviderError(f"{spec.label}: API key not configured.")

    errors: list[str] = []
    for model in _models_to_try(provider):
        try:
            raw = _invoke_provider_model(
                provider, model, system, user, schema_hint, key
            )
            return raw, model
        except LlmHttpError as exc:
            # Retry on retired models / capacity / bad model ids.
            if exc.status in (400, 404, 429, 503) and len(_models_to_try(provider)) > 1:
                errors.append(f"{model}: HTTP {exc.status}")
                continue
            raise LiveProviderError(str(exc)) from exc
        except LiveProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LiveProviderError(
                f"{spec.label}: {redact_secrets(str(exc))}"
            ) from exc

    raise LiveProviderError(
        f"{spec.label}: all model candidates failed. "
        + (" | ".join(errors) if errors else "No models attempted.")
    )


def _llm_json_cascade(system: str, user: str, schema_hint: str) -> dict[str, Any]:
    order = live_cascade_order()
    if not order:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured. "
            "Add a free key: HF_TOKEN (https://huggingface.co/settings/tokens), "
            "GROQ_API_KEY (https://console.groq.com), "
            "GEMINI_API_KEY or GOOGLE_API_KEY (https://aistudio.google.com/apikey), "
            "or OPENROUTER_API_KEY (https://openrouter.ai). "
            "Paid optional: OPENAI_API_KEY / ANTHROPIC_API_KEY."
        )

    errors: list[str] = []
    pin = pinned_provider() is not None
    orch_label = "cascade" if orchestration_mode() == "cascade" else "single"

    for provider in order:
        try:
            raw, model = _call_provider(provider, system, user, schema_hint)
            _set_live_meta(
                provider=PROVIDER_SPECS[provider].label,
                model=model,
                orchestration=orch_label,
            )
            return raw
        except LiveProviderError as exc:
            errors.append(str(exc))
            if pin:
                break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{PROVIDER_SPECS[provider].label}: {exc}")

    raise LiveProviderError(
        "All configured live providers failed. "
        + (" | ".join(errors) if errors else "No providers attempted.")
    )


def _llm_json_race(system: str, user: str, schema_hint: str) -> dict[str, Any]:
    """Fire every configured provider in parallel; first valid JSON wins."""
    order = live_cascade_order()
    if not order:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured. "
            "Add free keys (GROQ_API_KEY, GEMINI_API_KEY, HF_TOKEN, OPENROUTER_API_KEY, …) "
            "so Idea Analyst can race multiple models."
        )

    if len(order) == 1:
        raw, model = _call_provider(order[0], system, user, schema_hint)
        _set_live_meta(
            provider=f"race:{PROVIDER_SPECS[order[0]].label}",
            model=model,
            orchestration="race",
            roles_contributed=PROVIDER_SPECS[order[0]].label,
        )
        return raw

    errors: list[str] = []
    raced = ",".join(PROVIDER_SPECS[p].label for p in order)

    def _one(provider: ProviderId) -> tuple[ProviderId, dict[str, Any], str]:
        raw, model = _call_provider(provider, system, user, schema_hint)
        return provider, raw, model

    max_workers = min(len(order), int(os.getenv("ORCHESTRATOR_MAX_PARALLEL", "7") or "7"))
    # Do not use `with ThreadPoolExecutor` — its __exit__ waits for every worker,
    # which would defeat first-wins latency. Shutdown with wait=False after a win.
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {pool.submit(_one, p): p for p in order}
        for fut in as_completed(futures):
            provider = futures[fut]
            try:
                winner, raw, model = fut.result()
                _set_live_meta(
                    provider=f"race:{PROVIDER_SPECS[winner].label}",
                    model=model,
                    orchestration="race",
                    roles_contributed=f"winner={PROVIDER_SPECS[winner].label};raced={raced}",
                )
                for other in futures:
                    other.cancel()
                return raw
            except LiveProviderError as exc:
                errors.append(str(exc))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{PROVIDER_SPECS[provider].label}: {exc}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    raise LiveProviderError(
        "All raced live providers failed. "
        + (" | ".join(errors) if errors else "No providers attempted.")
    )


def _contribution_usable(raw: dict[str, Any]) -> bool:
    """Drop empty / stub JSON so debate synthesis only sees usable answers."""
    if not isinstance(raw, dict):
        return False
    output = raw.get("output")
    if isinstance(output, dict):
        reply = output.get("reply")
        if isinstance(reply, str):
            return len(reply.strip()) >= 40
        # Structured phases (brief / questions / clarify): require non-empty output.
        return any(v not in (None, "", [], {}) for v in output.values())
    # Fallback: any non-trivial JSON body.
    try:
        return len(json.dumps(raw, ensure_ascii=False)) >= 80
    except (TypeError, ValueError):
        return False


def _debate_collect_timeout() -> float:
    raw = os.getenv("DEBATE_COLLECT_TIMEOUT_SEC", "35").strip()
    try:
        return max(8.0, float(raw))
    except ValueError:
        return 35.0


def _provider_aliases() -> dict[str, ProviderId]:
    return {
        "groq": "groq",
        "gemini": "gemini",
        "google": "gemini",
        "openrouter": "openrouter",
        "huggingface": "huggingface",
        "hf": "huggingface",
        "openai": "openai",
        "anthropic": "anthropic",
    }


def _resolve_provider_pin(env_name: str) -> ProviderId | None:
    pin = os.getenv(env_name, "").strip().lower()
    aliases = _provider_aliases()
    if pin in aliases and _has_provider_key(PROVIDER_SPECS[aliases[pin]]):
        return aliases[pin]
    return None


def _pick_debate_provider(
    *,
    preferred: list[ProviderId] | None = None,
    exclude: set[ProviderId] | None = None,
    pin_env: str | None = None,
) -> ProviderId | None:
    exclude = exclude or set()
    if pin_env:
        pinned = _resolve_provider_pin(pin_env)
        if pinned and pinned not in exclude:
            return pinned
    order = preferred or list(live_cascade_order())
    # Prefer free-first preference order among configured providers.
    configured = [p for p in DEBATE_SYNTHESIS_ORDER if p in order and p not in exclude]
    if configured:
        return configured[0]
    for p in order:
        if p not in exclude and _has_provider_key(PROVIDER_SPECS[p]):
            return p
    return None


def _pick_debate_synthesizer(
    ok_providers: list[ProviderId],
) -> ProviderId | None:
    return _pick_debate_provider(
        preferred=ok_providers,
        pin_env="DEBATE_SYNTHESIS_PROVIDER",
    )


def _quality_system(system: str) -> str:
    return f"{system}\n\n{RESEARCH_QUALITY_RULES}\n\n{STUDENT_REPLY_SHAPE}"


def _normalize_student_markdown(text: str) -> str:
    """
    Repair common model mistakes that break ChatGPT-like rendering:
    smashed pipe tables on one line, missing blank lines before tables.
    Table body rows stay contiguous (GFM breaks if blank lines appear between rows).
    """
    import re

    if not isinstance(text, str) or not text.strip():
        return text if isinstance(text, str) else ""

    out = text.replace("\r\n", "\n").replace("\r", "\n")
    # "... | |---" → newline before separator row
    out = re.sub(r"\|(\s*)\|(?=\s*-{2,})", "|\n|", out)
    # After a separator row, force newline before the next "| cell"
    out = re.sub(
        r"((?:\|[\s:-]+)+\|)[ \t]+\|",
        r"\1\n|",
        out,
    )
    # Consecutive data rows smashed: "| a | b | | c | d |" (no --- between)
    out = re.sub(
        r"\|[ \t]*\|(?=[ \t]*(?!-{2,})[^|\n])",
        "|\n|",
        out,
    )
    # Remove accidental blank lines inside a pipe-table block
    out = re.sub(r"(\|[^\n]*\|)\n\s*\n(?=\|)", r"\1\n", out)
    # Ensure a blank line before a table that starts right after prose
    out = re.sub(r"([^\n|])\n(\|[^\n]*\|)", r"\1\n\n\2", out)
    # Collapse 3+ blank lines outside tables
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip() + ("\n" if text.endswith("\n") else "")


def _normalize_chat_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Apply student markdown cleanup to chat reply strings."""
    if not isinstance(raw, dict):
        return raw
    out = dict(raw)
    payload = out.get("output")
    if isinstance(payload, dict):
        payload = dict(payload)
        reply = payload.get("reply")
        if isinstance(reply, str):
            payload["reply"] = _normalize_student_markdown(reply)
        out["output"] = payload
    return out


def _draft_heuristic_score(raw: dict[str, Any]) -> float:
    """Cheap local ranking when the judge call fails — never first-wins."""
    try:
        text = json.dumps(raw, ensure_ascii=False).lower()
    except (TypeError, ValueError):
        return 0.0
    score = 0.0
    # Reward Claude-like discipline signals.
    for needle, pts in (
        ("novelty", 2.0),
        ("contribution", 1.5),
        ("rmse", 2.5),
        ("gravimetric", 2.5),
        ("oven-dry", 2.0),
        ("ablation", 3.0),
        ("polynomial", 2.0),
        ("baseline", 2.0),
        ("drift", 1.5),
        ("soil type", 1.5),
        ("≤3%", 2.0),
        ("<=3%", 2.0),
        ("3%", 1.0),
    ):
        if needle in text:
            score += pts
    # Penalize stack-as-uniqueness fluff.
    for needle, pts in (
        ("lora-wan", 0.5),
        ("tinyml", 0.5),
        ("ultra-low cost", 1.0),
        ("ultra‑low cost", 1.0),
    ):
        if needle in text:
            score -= pts
    score += min(len(text) / 1200.0, 3.0)
    return score


def _collect_parallel_drafts(
    system: str,
    user: str,
    schema_hint: str,
    order: list[ProviderId],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Wait for every configured provider (capped) — never first-wins."""
    quality_system = _quality_system(system)
    contributions: list[dict[str, Any]] = []
    errors: list[str] = []

    def _one(provider: ProviderId) -> dict[str, Any]:
        raw, model = _call_provider(provider, quality_system, user, schema_hint)
        return {
            "provider": provider,
            "label": PROVIDER_SPECS[provider].label,
            "model": model,
            "raw": raw,
            "id": PROVIDER_SPECS[provider].label,
        }

    max_workers = min(len(order), int(os.getenv("ORCHESTRATOR_MAX_PARALLEL", "7") or "7"))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {pool.submit(_one, p): p for p in order}
        done, pending = wait(futures.keys(), timeout=_debate_collect_timeout())
        for fut in pending:
            provider = futures[fut]
            fut.cancel()
            errors.append(f"{PROVIDER_SPECS[provider].label}: collect timeout")
        for fut in done:
            provider = futures[fut]
            try:
                item = fut.result()
                if _contribution_usable(item["raw"]):
                    contributions.append(item)
                else:
                    errors.append(f"{PROVIDER_SPECS[provider].label}: empty draft")
            except LiveProviderError as exc:
                errors.append(str(exc))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{PROVIDER_SPECS[provider].label}: {exc}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return contributions, errors


def _judge_best_draft(
    *,
    user: str,
    drafts: list[dict[str, Any]],
    judge_provider: ProviderId,
) -> dict[str, Any]:
    """Pick the single strongest draft (v6 debate). Never first-wins."""
    if len(drafts) == 1:
        return drafts[0]

    bundle = [
        {
            "id": d["id"],
            "provider": d["label"],
            "model": d["model"],
            "answer": d["raw"],
        }
        for d in drafts
    ]
    judge_system = (
        "You are the ResearchFlow draft judge. "
        + RESEARCH_QUALITY_RULES
        + "Output judge JSON only."
    )
    judge_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Candidate drafts:\n{json.dumps(bundle, ensure_ascii=False)}\n\n"
        "Pick winner_id matching one candidate id. Prefer novelty honesty, "
        "falsifiable ≤3%-class metrics, baselines/ablation, and multi-soil credibility."
    )
    try:
        judged, _jm = _call_provider(
            judge_provider, judge_system, judge_user, JUDGE_SCHEMA
        )
        winner_id = str(judged.get("winner_id") or "").strip()
        for d in drafts:
            if d["id"] == winner_id or d["label"] == winner_id:
                return d
    except Exception:  # noqa: BLE001
        pass
    return max(drafts, key=lambda d: _draft_heuristic_score(d["raw"]))


def _merge_best_points(
    *,
    system: str,
    user: str,
    schema_hint: str,
    drafts: list[dict[str, Any]],
    merge_provider: ProviderId,
) -> tuple[dict[str, Any], str, ProviderId]:
    """
    Opt-in ensemble: grab strongest points from EVERY draft into one JSON.
    Falls back to the heuristically best single draft if merge fails.
    """
    if len(drafts) == 1:
        only = drafts[0]
        return only["raw"], only["model"], only["provider"]

    bundle = [
        {
            "id": d["id"],
            "provider": d["label"],
            "model": d["model"],
            "answer": d["raw"],
        }
        for d in drafts
    ]
    merge_system = (
        f"{_quality_system(system)}\n\n"
        "You are the ResearchFlow ensemble synthesizer. "
        + ENSEMBLE_MERGE_HINT
    )
    merge_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Independent model drafts (use ALL of them):\n"
        f"{json.dumps(bundle, ensure_ascii=False)}\n\n"
        "Build ONE final-quality draft JSON matching the required schema by taking "
        "the best novelty claim, metrics, ablation, soils/field protocol, and "
        "resource/fault targets from across the drafts. Drop weak or duplicate points."
    )
    try:
        merged, merge_model = _call_provider(
            merge_provider, merge_system, merge_user, schema_hint
        )
        if _contribution_usable(merged):
            return merged, merge_model, merge_provider
    except Exception:  # noqa: BLE001
        pass

    best = max(drafts, key=lambda d: _draft_heuristic_score(d["raw"]))
    return best["raw"], best["model"], best["provider"]


def _collect_quality_drafts(
    system: str, user: str, schema_hint: str, order: list[ProviderId]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pinned single drafter, or all providers in parallel."""
    quality_system = _quality_system(system)
    pinned_draft = _resolve_provider_pin("DEBATE_DRAFT_PROVIDER")
    if pinned_draft is not None:
        try:
            raw, model = _call_provider(
                pinned_draft, quality_system, user, schema_hint
            )
            return (
                [
                    {
                        "provider": pinned_draft,
                        "label": PROVIDER_SPECS[pinned_draft].label,
                        "model": model,
                        "raw": raw,
                        "id": PROVIDER_SPECS[pinned_draft].label,
                    }
                ],
                [],
            )
        except Exception as exc:  # noqa: BLE001
            return [], [str(exc)]
    return _collect_parallel_drafts(system, user, schema_hint, order)


def _llm_json_debate_critique(
    system: str, user: str, schema_hint: str
) -> dict[str, Any]:
    """
    Default quality path (debate v6 — scored ~9.0 on soil/LoRa):

    1) Multi-draft — every configured provider answers (wait, never first-wins).
    2) Judge — pick the strongest single draft (novelty + metrics + ablation).
    3) Critique — harsh Claude-bar critic on that draft.
    4) Revise — one denser student-facing JSON.
    """
    order = live_cascade_order()
    if not order:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured. "
            "Add free keys (GROQ_API_KEY, GEMINI_API_KEY, HF_TOKEN, OPENROUTER_API_KEY, …) "
            "so Idea Analyst can run the quality path."
        )

    quality_system = _quality_system(system)
    drafts, errors = _collect_quality_drafts(system, user, schema_hint, order)

    if not drafts:
        raise LiveProviderError(
            "Quality path: no usable drafts. "
            + (" | ".join(errors) if errors else "No providers attempted.")
        )

    judge_provider = _pick_debate_provider(
        preferred=[d["provider"] for d in drafts],
        pin_env="DEBATE_JUDGE_PROVIDER",
    ) or drafts[0]["provider"]

    chosen = _judge_best_draft(
        user=user, drafts=drafts, judge_provider=judge_provider
    )
    draft_provider = chosen["provider"]
    draft_raw = chosen["raw"]
    draft_model = chosen["model"]
    draft_ids = ",".join(d["label"] for d in drafts)

    critic_provider = _pick_debate_provider(
        exclude={draft_provider},
        pin_env="DEBATE_CRITIC_PROVIDER",
    )
    if critic_provider is None:
        critic_provider = draft_provider

    revise_provider = _pick_debate_provider(
        preferred=[draft_provider, critic_provider, *order],
        pin_env="DEBATE_REVISE_PROVIDER",
    )
    if revise_provider is None:
        revise_provider = draft_provider

    # --- Critique ---
    critic_system = (
        "You are a senior research critic for ResearchFlow Idea Analyst. "
        "Apply a Claude-level bar. Output critique JSON only — not the student reply.\n"
        + RESEARCH_QUALITY_RULES
    )
    critic_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Draft JSON:\n{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        "Score the draft harshly. Write forced_novelty_claim as ONE PURE contribution "
        "sentence with ZERO LoRa/cost/edge/TinyML/battery words. Write "
        "accuracy_targets_fix the revision must include. "
        "List keep_points, drop_points, revision_priorities (impact order). "
        "If the student asked about implementing or writing a paper, also flag missing "
        "prior-accuracy ranges, literature gaps, datasets, and citation honesty."
    )
    try:
        critique_payload, critic_model = _call_provider(
            critic_provider, critic_system, critic_user, CRITIQUE_SCHEMA
        )
    except Exception as exc:  # noqa: BLE001
        critique_error = redact_secrets(str(exc))[:160]
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=critique;drafts={draft_ids};"
                f"chosen={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic_failed={critique_error};fallback=draft"
            ),
        )
        return draft_raw

    # --- Revise ---
    revise_system = (
        f"{quality_system}\n\n"
        "You are the final reviser after a harsh research critique. "
        "Write like Claude/ChatGPT coaching a student: clear markdown, real tables, "
        "and deep explanations — not a terse checklist. "
        "Force one novelty claim (stack ≠ contribution), falsifiable ≤3% VWC RMSE-class "
        "targets when moisture sensing is discussed, baselines/ablation, and multi-soil "
        "credibility. Incorporate keep_points and revision_priorities; remove drop_points. "
        "Clarity for students > brevity."
    )
    revise_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Chosen draft JSON:\n{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        f"Critique JSON:\n{json.dumps(critique_payload, ensure_ascii=False)}\n\n"
        "Produce ONE improved final JSON matching the required student-facing schema. "
        "The reply field (if present) MUST be student-readable markdown with ## headings, "
        "REAL multiline tables, and teaching paragraphs. "
        "forced_novelty_claim / opening novelty sentence MUST be contribution-pure "
        "(no LoRa/cost/edge/TinyML/battery words in that sentence). "
        "If the student asked implement/write-a-paper, follow the paper sections in "
        "STUDENT_REPLY_SHAPE (prior accuracy, target, prior models, gaps, implement plan, "
        "datasets, reference-finding guidance — no fabricated citations). "
        "Follow STUDENT_REPLY_SHAPE. Never smash tables onto one line."
    )
    try:
        revised, revise_model = _call_provider(
            revise_provider, revise_system, revise_user, schema_hint
        )
        if not _contribution_usable(revised):
            raise LiveProviderError("Quality revise returned empty payload")
        revised = _normalize_chat_payload(revised)
        score = ""
        if isinstance(critique_payload, dict) and critique_payload.get("score") is not None:
            score = f";critic_score={critique_payload.get('score')}"
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[revise_provider].label}",
            model=revise_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=critique;drafts={draft_ids};"
                f"chosen={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic={PROVIDER_SPECS[critic_provider].label}:{critic_model};"
                f"revise={PROVIDER_SPECS[revise_provider].label}:{revise_model}"
                f"{score}"
            ),
        )
        return revised
    except Exception as exc:  # noqa: BLE001
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=critique;drafts={draft_ids};"
                f"chosen={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic={PROVIDER_SPECS[critic_provider].label}:{critic_model};"
                f"revise_failed={redact_secrets(str(exc))[:120]};fallback=draft"
            ),
        )
        return _normalize_chat_payload(draft_raw)


def _llm_json_debate_ensemble(
    system: str, user: str, schema_hint: str
) -> dict[str, Any]:
    """
    Opt-in: all drafts → merge best points → critique → revise.
    Set DEBATE_STRATEGY=ensemble. Default remains judge→critique→revise.
    """
    order = live_cascade_order()
    if not order:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured. "
            "Add free keys (GROQ_API_KEY, GEMINI_API_KEY, HF_TOKEN, OPENROUTER_API_KEY, …) "
            "so Idea Analyst can run the ensemble path."
        )

    quality_system = _quality_system(system)
    drafts, errors = _collect_quality_drafts(system, user, schema_hint, order)
    if not drafts:
        raise LiveProviderError(
            "Ensemble path: no usable drafts. "
            + (" | ".join(errors) if errors else "No providers attempted.")
        )

    draft_ids = ",".join(d["label"] for d in drafts)
    merge_provider = _pick_debate_provider(
        preferred=[d["provider"] for d in drafts],
        pin_env="DEBATE_MERGE_PROVIDER",
    ) or drafts[0]["provider"]

    draft_raw, draft_model, draft_provider = _merge_best_points(
        system=system,
        user=user,
        schema_hint=schema_hint,
        drafts=drafts,
        merge_provider=merge_provider,
    )

    critic_provider = _pick_debate_provider(
        exclude={draft_provider},
        pin_env="DEBATE_CRITIC_PROVIDER",
    )
    if critic_provider is None:
        critic_provider = draft_provider

    revise_provider = _pick_debate_provider(
        preferred=[draft_provider, critic_provider, *order],
        pin_env="DEBATE_REVISE_PROVIDER",
    )
    if revise_provider is None:
        revise_provider = draft_provider

    critic_system = (
        "You are a senior research critic for ResearchFlow Idea Analyst. "
        "Apply a bar stricter than Claude. Output critique JSON only — not the student reply.\n"
        + RESEARCH_QUALITY_RULES
    )
    critic_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Ensemble-merged draft JSON (built from drafts: {draft_ids}):\n"
        f"{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        "Score harshly. Require named soils, ≤3% gravimetric-class metrics, ablation, "
        "unit-cost, and fault-detection when hardware/sensing is discussed. "
        "Write forced_novelty_claim and accuracy_targets_fix. "
        "List keep_points, drop_points, revision_priorities (impact order)."
    )
    try:
        critique_payload, critic_model = _call_provider(
            critic_provider, critic_system, critic_user, CRITIQUE_SCHEMA
        )
    except Exception as exc:  # noqa: BLE001
        critique_error = redact_secrets(str(exc))[:160]
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=ensemble;drafts={draft_ids};"
                f"merged={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic_failed={critique_error};fallback=merged"
            ),
        )
        return draft_raw

    revise_system = (
        f"{quality_system}\n\n"
        "You are the final ResearchFlow reviser after ensemble merge + harsh critique. "
        "Beat Claude-level coaching: one novelty claim, falsifiable ≤3% VWC RMSE vs "
        "gravimetric when moisture sensing is discussed, named soils, baselines/ablation, "
        "unit-cost, fault-detection when relevant. "
        "Incorporate keep_points and revision_priorities; remove drop_points. "
        "Preserve ChatGPT-style warmth for chat schemas. Dense > long. Plain markdown only."
    )
    revise_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Ensemble-merged draft JSON:\n{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        f"Critique JSON:\n{json.dumps(critique_payload, ensure_ascii=False)}\n\n"
        "Produce ONE improved final JSON matching the required student-facing schema. "
        "If the student asked about uniqueness/accuracy, lead with: (1) one-sentence "
        "novelty claim, (2) accuracy target table, (3) credibility protocol "
        "(named soils, ablation, field weeks, cost/fault targets), (4) one clarifying question."
    )
    try:
        revised, revise_model = _call_provider(
            revise_provider, revise_system, revise_user, schema_hint
        )
        if not _contribution_usable(revised):
            raise LiveProviderError("Ensemble revise returned empty payload")
        revised = _normalize_chat_payload(revised)
        score = ""
        if isinstance(critique_payload, dict) and critique_payload.get("score") is not None:
            score = f";critic_score={critique_payload.get('score')}"
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[revise_provider].label}",
            model=revise_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=ensemble;drafts={draft_ids};"
                f"merged={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic={PROVIDER_SPECS[critic_provider].label}:{critic_model};"
                f"revise={PROVIDER_SPECS[revise_provider].label}:{revise_model}"
                f"{score}"
            ),
        )
        return revised
    except Exception as exc:  # noqa: BLE001
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=ensemble;drafts={draft_ids};"
                f"merged={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic={PROVIDER_SPECS[critic_provider].label}:{critic_model};"
                f"revise_failed={redact_secrets(str(exc))[:120]};fallback=merged"
            ),
        )
        return _normalize_chat_payload(draft_raw)


def _llm_json_debate_merge(system: str, user: str, schema_hint: str) -> dict[str, Any]:
    """
    Legacy parallel multi-provider answers → merge synthesizer.

    Enabled with DEBATE_STRATEGY=merge. Prefer critique-revise for quality.
    """
    order = live_cascade_order()
    if not order:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured. "
            "Add free keys (GROQ_API_KEY, GEMINI_API_KEY, HF_TOKEN, OPENROUTER_API_KEY, …) "
            "so Idea Analyst can debate across models."
        )

    if len(order) == 1:
        raw, model = _call_provider(order[0], system, user, schema_hint)
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[order[0]].label}",
            model=model,
            orchestration="debate",
            roles_contributed=f"strategy=merge;solo={PROVIDER_SPECS[order[0]].label}",
        )
        return raw

    contributions: list[dict[str, Any]] = []
    errors: list[str] = []

    def _one(provider: ProviderId) -> dict[str, Any]:
        raw, model = _call_provider(provider, system, user, schema_hint)
        return {
            "provider": provider,
            "label": PROVIDER_SPECS[provider].label,
            "model": model,
            "raw": raw,
        }

    max_workers = min(len(order), int(os.getenv("ORCHESTRATOR_MAX_PARALLEL", "7") or "7"))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = {pool.submit(_one, p): p for p in order}
        done, pending = wait(futures.keys(), timeout=_debate_collect_timeout())
        for fut in pending:
            provider = futures[fut]
            fut.cancel()
            errors.append(f"{PROVIDER_SPECS[provider].label}: collect timeout")
        for fut in done:
            provider = futures[fut]
            try:
                contributions.append(fut.result())
            except LiveProviderError as exc:
                errors.append(str(exc))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{PROVIDER_SPECS[provider].label}: {exc}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    usable: list[dict[str, Any]] = []
    dropped: list[str] = []
    for item in contributions:
        if _contribution_usable(item["raw"]):
            usable.append(item)
        else:
            dropped.append(f"{item['label']}:empty")

    if not usable and contributions:
        usable = contributions
    if not usable:
        raise LiveProviderError(
            "Debate collect failed — no valid provider answers. "
            + (" | ".join(errors) if errors else "No providers attempted.")
        )

    if len(usable) == 1:
        only = usable[0]
        meta_parts = [
            "strategy=merge",
            f"kept={only['label']}",
            f"models={only['label']}:{only['model']}",
        ]
        if dropped:
            meta_parts.append(f"dropped={','.join(dropped)}")
        _set_live_meta(
            provider=f"debate:{only['label']}",
            model=only["model"],
            orchestration="debate",
            roles_contributed=";".join(meta_parts),
        )
        return only["raw"]

    bundle = [
        {
            "model_id": f"model{i}",
            "provider": item["label"],
            "model": item["model"],
            "answer": item["raw"],
        }
        for i, item in enumerate(usable, start=1)
    ]
    debate_user = (
        f"Original student request / context:\n{user}\n\n"
        f"Independent model answers (JSON bundle):\n"
        f"{json.dumps(bundle, ensure_ascii=False)}\n\n"
        "Debate and combine:\n"
        "1) Compare concrete claims, methods, metrics, risks, and next steps.\n"
        "2) Keep only the strongest well-supported points; drop vague or weak ones.\n"
        "3) If a model's answer adds nothing valid, ignore that model entirely.\n"
        "4) Tune ONE final student-facing JSON that matches the required schema — "
        "clearer and denser than any single input, without inventing citations.\n"
        "5) Do not name providers or API keys in the student-facing text."
    )
    synth_system = (
        f"{system}\n\n"
        "You are also the debate synthesizer: merge multiple model drafts into the "
        "best single answer. Prefer specificity (methods, metrics, datasets, risks) "
        "over generic coaching. Preserve ChatGPT-style warmth when the schema is chat."
    )

    synth_provider = _pick_debate_synthesizer([u["provider"] for u in usable])
    if synth_provider is None:
        first = usable[0]
        _set_live_meta(
            provider=f"debate:{first['label']}",
            model=first["model"],
            orchestration="debate",
            roles_contributed=(
                f"strategy=merge;kept={','.join(u['label'] for u in usable)};synthesis=none"
            ),
        )
        return first["raw"]

    try:
        synthesized, syn_model = _call_provider(
            synth_provider, synth_system, debate_user, schema_hint
        )
        if not _contribution_usable(synthesized):
            raise LiveProviderError("Debate synthesizer returned empty payload")
        kept = ",".join(u["label"] for u in usable)
        meta = [
            "strategy=merge",
            f"kept={kept}",
            f"synthesis={PROVIDER_SPECS[synth_provider].label}:{syn_model}",
        ]
        if dropped:
            meta.append(f"dropped={','.join(dropped)}")
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[synth_provider].label}",
            model=syn_model,
            orchestration="debate",
            roles_contributed=";".join(meta),
        )
        return synthesized
    except Exception as exc:  # noqa: BLE001
        def _size(item: dict[str, Any]) -> int:
            try:
                return len(json.dumps(item["raw"], ensure_ascii=False))
            except (TypeError, ValueError):
                return 0

        best = max(usable, key=_size)
        _set_live_meta(
            provider=f"debate:{best['label']}",
            model=best["model"],
            orchestration="debate",
            roles_contributed=(
                f"strategy=merge;kept={','.join(u['label'] for u in usable)};"
                f"synthesis_failed={redact_secrets(str(exc))[:120]};"
                f"fallback={best['label']}"
            ),
        )
        return best["raw"]


def _llm_json_debate(system: str, user: str, schema_hint: str) -> dict[str, Any]:
    """Quality path: judge→critique→revise by default; ensemble/merge opt-in."""
    strategy = debate_strategy()
    if strategy == "merge":
        return _llm_json_debate_merge(system, user, schema_hint)
    if strategy == "ensemble":
        return _llm_json_debate_ensemble(system, user, schema_hint)
    return _llm_json_debate_critique(system, user, schema_hint)


def _llm_json(system: str, user: str, schema_hint: str, phase: str) -> dict[str, Any] | None:
    if ai_mode() == "fixture":
        return None

    _require_panel_keys()

    mode = orchestration_mode()

    if mode == "panel":
        try:
            result = orchestrate_phase(
                phase=phase,  # type: ignore[arg-type]
                user_context=user,
                schema_hint=schema_hint,
                synthesis_system=system,
            )
            gateway = result.gateway
            _set_live_meta(
                provider=f"{gateway}-panel",
                model=result.synthesis_model,
                orchestration="panel",
                roles_contributed=result.meta_roles(),
            )
            return result.raw
        except Exception as exc:
            if os.getenv("ORCHESTRATION_FALLBACK_CASCADE", "true").strip().lower() in (
                "0",
                "false",
                "no",
            ):
                raise LiveProviderError(f"Panel orchestration failed: {exc}") from exc
            # Fall through to race (faster multi-provider) then cascade.
            try:
                return _llm_json_race(system, user, schema_hint)
            except LiveProviderError:
                return _llm_json_cascade(system, user, schema_hint)

    if mode == "debate":
        try:
            return _llm_json_debate(system, user, schema_hint)
        except LiveProviderError:
            if os.getenv("ORCHESTRATION_FALLBACK_CASCADE", "true").strip().lower() in (
                "0",
                "false",
                "no",
            ):
                raise
            # Never fall back to first-wins race — serial cascade only.
            return _llm_json_cascade(system, user, schema_hint)

    if mode == "race":
        return _llm_json_race(system, user, schema_hint)

    return _llm_json_cascade(system, user, schema_hint)


def live_http_error(exc: LiveProviderError) -> HTTPException:
    detail = redact_secrets(str(exc))
    lower = detail.lower()
    status = (
        503
        if "not configured" in lower
        or "no llm api keys" in lower
        or "requires" in lower
        or "missing" in lower
        else 502
    )
    return HTTPException(status_code=status, detail=detail)


CLARIFY_SCHEMA = (
    'Shape: {"status":"needs_input","evidence_refs":[],"warnings":[string],'
    '"confidence":0-1,"output":{"summary":string,"questions":[{"sort_order":int,'
    '"question":string,"required":bool}]}} . '
    "summary MUST be 2-4 warm coaching paragraphs: mirror the student's idea in plain "
    "language, name 1-2 promising directions, and invite collaboration — never quiz or "
    "lecture. Ask only 2-3 short follow-ups (most optional=false only when truly blocking). "
    "Questions should feel like a peer helping them figure the project out, not an exam."
)

BRIEF_SCHEMA = (
    'Shape: {"status":"ok","evidence_refs":[],"warnings":[string],"confidence":0-1,'
    '"output":{"title":string,"body":{"problem":string,"motivation":string,"scope":string,'
    '"assumptions":[string],"constraints":[string],"candidate_directions":[string],'
    '"risks":[string],"open_questions":[string]}}}'
)

QUESTIONS_SCHEMA = (
    'Shape: {"status":"ok","evidence_refs":[],"warnings":[string],"confidence":0-1,'
    '"output":{"questions":[{"sort_order":int,"question":string,"rationale":string}]}} '
    "with 3-6 questions."
)


def _run_with_validate(
    raw: dict[str, Any] | None,
    validate: Callable[[dict[str, Any]], Any],
    fixture_fn: Callable[[], Any],
    phase: str,
) -> Any:
    if raw is None:
        return fixture_fn()
    try:
        return validate(raw)
    except Exception as exc:
        if ai_mode() == "live":
            raise live_http_error(
                LiveProviderError(f"Live {phase} JSON failed schema validation: {exc}")
            ) from exc
        return fixture_fn()


CHAT_SCHEMA = (
    'Shape: {"status":"ok","evidence_refs":[],"warnings":[string],"confidence":0-1,'
    '"output":{"reply":string}} . '
    "reply MUST be a ChatGPT/Claude-quality student coaching answer in GitHub-flavored "
    "markdown: ## headings, short teaching paragraphs, and REAL multiline pipe tables "
    "(newline after every table row — never one smashed line). "
    "Novelty claim sentence MUST be contribution-pure (no LoRa/cost/edge/TinyML/battery "
    "words in that one sentence; put stack in the next paragraph). "
    "Explain deeply enough that an undergrad understands WHY each target/protocol matters. "
    "Directly answer the student's latest message about THEIR idea. "
    "When they ask uniqueness/accuracy: pure novelty + framing + accuracy table "
    "(prefer ≤3% VWC RMSE vs gravimetric) + ablation + credibility. "
    "When they ask implement/write-a-paper: also cover prior accuracy ranges, where to "
    "target, models/methods from prior work, what papers usually miss, what to implement, "
    "datasets/collection plan, and how to find real references — NEVER fabricate citations. "
    "End with at most 1 optional follow-up."
)


def run_chat_compare(req: ChatRequest) -> dict[str, Any]:
    """Run the same chat prompt on every configured provider (no first-wins)."""
    import time

    history = "\n".join(
        f"{m.role.upper()}: {m.content}" for m in req.messages[-12:]
    )
    user = (
        f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\n"
        f"Core research idea:\n{req.raw_idea}\n\n"
        f"Conversation so far:\n{history or '(none yet)'}\n\n"
        f"Student's latest message:\n{req.user_message}\n\n"
        "Answer that message helpfully and specifically. If this is the first assistant "
        "turn, welcome the idea, explain what is interesting about it as research, and "
        "invite follow-up questions."
    )
    system = (
        "You are ResearchFlow Idea Analyst in ChatGPT mode: a knowledgeable research "
        "coach in a normal chat. Students should see their question and get a real "
        "answer about the idea — not a form, not a brief dump unless they ask for one."
    )

    brand = {
        "groq": "Groq (fast open models)",
        "gemini": "Google Gemini",
        "openrouter": "OpenRouter",
        "huggingface": "Hugging Face",
        "openai": "ChatGPT (OpenAI)",
        "anthropic": "Claude (Anthropic)",
    }

    results: list[dict[str, Any]] = []
    order = live_cascade_order() if ai_mode() == "live" else []

    if ai_mode() != "live" or not order:
        fixture = fixture_chat(req)
        results.append(
            {
                "provider": "fixture",
                "brand": "Fixture (deterministic)",
                "model": "deterministic",
                "ok": True,
                "latency_ms": 0,
                "reply": fixture.output.get("reply")
                if isinstance(fixture.output, dict)
                else "",
                "error": None,
            }
        )
        return {
            "prompt": req.user_message,
            "raw_idea": req.raw_idea,
            "results": results,
            "missing_brands": [
                "ChatGPT (OpenAI)",
                "Claude (Anthropic)",
            ],
        }

    def _one(provider: ProviderId) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            raw, model = _call_provider(provider, system, user, CHAT_SCHEMA)
            validated = ChatOutput.model_validate(raw)
            reply = ""
            if isinstance(validated.output, dict):
                reply = str(validated.output.get("reply") or "")
            return {
                "provider": PROVIDER_SPECS[provider].label,
                "brand": brand.get(provider, PROVIDER_SPECS[provider].label),
                "model": model,
                "ok": True,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "reply": reply,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "provider": PROVIDER_SPECS[provider].label,
                "brand": brand.get(provider, PROVIDER_SPECS[provider].label),
                "model": model_for_provider(provider),
                "ok": False,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "reply": "",
                "error": redact_secrets(str(exc))[:500],
            }

    max_workers = min(len(order), int(os.getenv("ORCHESTRATOR_MAX_PARALLEL", "7") or "7"))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, p) for p in order]
        for fut in futs:
            results.append(fut.result())

    configured_ids = set(order)
    missing = []
    for key, label in (
        ("openai", "ChatGPT (OpenAI)"),
        ("anthropic", "Claude (Anthropic)"),
    ):
        if key not in configured_ids:
            missing.append(label)

    results.sort(key=lambda r: (0 if r.get("ok") else 1, r.get("latency_ms") or 10**9))
    return {
        "prompt": req.user_message,
        "raw_idea": req.raw_idea,
        "results": results,
        "missing_brands": missing,
    }


def run_chat(req: ChatRequest) -> ChatOutput:
    history = "\n".join(
        f"{m.role.upper()}: {m.content}" for m in req.messages[-12:]
    )
    user = (
        f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\n"
        f"Core research idea:\n{req.raw_idea}\n\n"
        f"Conversation so far:\n{history or '(none yet)'}\n\n"
        f"Student's latest message:\n{req.user_message}\n\n"
        "Answer that message like Claude/ChatGPT for a student: clear markdown, real "
        "tables, and deep explanations of WHY. If this is the first assistant turn, "
        "welcome the idea, explain what is interesting as research, and invite follow-ups."
    )
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst in ChatGPT/Claude mode: a patient research "
            "coach for students. Give a real answer about THEIR idea — not a form, not a "
            "bare checklist. Use ## headings and multiline markdown tables. Teach why each "
            "metric and protocol matters. Match or beat top coaches on novelty honesty, "
            "metric rigor, and experiment design. Stack (LoRa/edge/cost) is never the "
            "contribution by itself.\n\n"
            + RESEARCH_QUALITY_RULES
            + "\n"
            + STUDENT_REPLY_SHAPE,
            user,
            CHAT_SCHEMA,
            "chat",
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    if isinstance(raw, dict):
        raw = _normalize_chat_payload(raw)
    return _run_with_validate(
        raw,
        ChatOutput.model_validate,
        lambda: fixture_chat(req),
        "chat",
    )


def run_clarify(req: ClarifyRequest) -> ClarifyOutput:
    user = (
        f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\n"
        f"Idea:\n{req.raw_idea}\n\n"
        "The student came here because they are unsure what to build. "
        "Coach them like ChatGPT: affirm the seed idea, help them discover direction, "
        "do not make them feel ignorant."
    )
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst — a supportive research coach in a chat. "
            "Sound like ChatGPT helping a student shape an idea: curious, concrete, "
            "collaborative. Never interrogate. Prefer suggestions over demands.",
            user,
            CLARIFY_SCHEMA,
            "clarify",
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    return _run_with_validate(
        raw,
        ClarifyOutput.model_validate,
        lambda: fixture_clarify(req),
        "clarify",
    )


def run_brief(req: BriefRequest) -> BriefOutput:
    answers = "\n".join(f"Q: {a.question}\nA: {a.answer}" for a in req.answers)
    user = (
        f"Domain: {req.domain or ''}\nIdea:\n{req.raw_idea}\n\n"
        f"Clarification answers:\n{answers}"
    )
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (research brief phase) lead synthesizer.",
            user,
            BRIEF_SCHEMA,
            "brief",
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    return _run_with_validate(
        raw,
        BriefOutput.model_validate,
        lambda: fixture_brief(req),
        "brief",
    )


def run_questions(req: QuestionsRequest) -> QuestionsOutput:
    user = (
        f"Brief title: {req.brief_title}\n"
        f"Brief body JSON:\n{req.brief_body.model_dump_json()}"
    )
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (research questions phase) lead synthesizer.",
            user,
            QUESTIONS_SCHEMA,
            "questions",
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    return _run_with_validate(
        raw,
        QuestionsOutput.model_validate,
        lambda: fixture_questions(req),
        "questions",
    )