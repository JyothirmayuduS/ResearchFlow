from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Literal

from fastapi import HTTPException

from .academic_hooks import (
    format_literature_for_prompt,
    literature_discovery_available,
    prefetch_literature_context,
)
from .errors import (
    allows_model_fallback,
    allows_same_model_retry,
    classify_http_status,
    is_permanent_provider_failure,
)
from .observability import (
    failure_category,
    note_fallback,
    note_recovered_failure,
    provider_attempt_timeout,
    remaining_budget_sec,
    request_cancelled,
    set_failure_category,
    submit_with_context,
)
from .idea_analyst import brief as fixture_brief
from .idea_analyst import chat as fixture_chat
from .idea_analyst import clarify as fixture_clarify
from .idea_analyst import questions as fixture_questions
from .huggingface import call_huggingface_json, huggingface_configured
from .custom_model import custom_only, custom_configured, custom_model_id, custom_base_url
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


PROMPT_VERSION = "idea-analyst-v16.0-universal-intelligence"
AiMode = Literal["fixture", "live"]
ProviderId = Literal["researchflow", "groq", "gemini", "huggingface", "openrouter", "openai", "anthropic"]

_EMPTY_LIVE_META: dict[str, str] = {
    "provider": "fixture",
    "model": "deterministic",
    "orchestration": "fixture",
    "roles_contributed": "",
}
_LIVE_META: ContextVar[dict[str, str]] = ContextVar(
    "research_ai_live_meta",
    default=_EMPTY_LIVE_META,
)


def reset_live_meta() -> None:
    """Isolate provider metadata to the current request.

    Store a mutable dict so FastAPI threadpool updates remain visible after the
    sync endpoint returns.
    """
    _LIVE_META.set(dict(_EMPTY_LIVE_META))


def _current_live_meta() -> dict[str, str]:
    current = _LIVE_META.get()
    if current is _EMPTY_LIVE_META or current is None:
        current = dict(_EMPTY_LIVE_META)
        _LIVE_META.set(current)
    return current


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
    "researchflow": ProviderSpec("researchflow", "researchflow", "RESEARCHFLOW_MODEL_ID", "", ("RESEARCHFLOW_MODEL_API_KEY",)),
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

# Groq free/dev keys 404 these retired or enterprise-only IDs.
# llama-3.1-8b-instant is now "Llama 3.1 8B Enterprise" on GroqCloud.
GROQ_UNAVAILABLE_MODELS = frozenset(
    {
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "llama3-8b-8192",
        "llama3-70b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
        "llama-3.2-1b-preview",
        "llama-3.2-3b-preview",
        "llama-3.2-11b-vision-preview",
        "llama-3.2-90b-vision-preview",
    }
)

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
        "openai/gpt-oss-120b",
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
    "0) IDEA FIRST: coach THIS student's idea, sensor, task, and metric. Do NOT reuse "
    "a soil-moisture, air-quality, or any other project's checklist, units, datasets, "
    "or novelty example unless THIS idea is about that topic. A wrist PPG idea is not "
    "a soil probe. A leaf-disease idea is not a calibration node.\n"
    "1) NOVELTY-SENTENCE PURITY (critical): the novelty claim must be ONE sentence that "
    "names ONLY the research contribution. FORBIDDEN inside that sentence: LoRa, LoRaWAN, "
    "NB-IoT, Wi-Fi, edge ML, TinyML, MCU brand, dollar cost, 'low-cost', 'smallholder', "
    "battery life, or packet delivery. Those belong in a FOLLOWING paragraph labeled as "
    "the enabling stack. Bad example: 'A <$10 LoRa TinyML node achieving ≤3% RMSE…'\n"
    "2) Accuracy must be falsifiable against THIS idea's reference (the instrument, "
    "label, or ground truth the student named). State the metric in the idea's own units "
    "(bpm, MAE, RMSE, F1, accuracy — whatever fits). Name the baseline that must be beaten. "
    "Avoid vague 'better accuracy'.\n"
    "3) ML must earn its place: require an ablation against the simple baseline for THIS "
    "task (for example raw signal vs filtered vs your model).\n"
    "4) Credibility protocol must match the idea: held-out subjects, sites, or time blocks "
    "as appropriate; the conditions that actually break the method; a real deployment or "
    "collection the student can finish. Do not demand soil types, VWC, or gravimetric "
    "truth unless the idea is soil moisture.\n"
    "5) Resource + reliability targets only when the student discusses hardware: RAM, "
    "battery, unit cost, and the failure modes of THEIR sensor.\n"
    "6) STUDENT-FIRST TEACHING: write for undergrad/early-grad researchers. After each "
    "key claim or target, add 1–2 plain-language sentences explaining WHY it matters, "
    "what goes wrong if they skip it, and how a reviewer will attack it. Prefer short "
    "paragraphs over bare bullet dumps. Sound like a patient ChatGPT/Claude coach.\n"
    "7) MARKDOWN FORMATTING (critical): use real headings (## / ###), blank lines between "
    "sections, and REAL multiline pipe tables with a header row + |---| separator + one "
    "row per line. Never smash an entire table onto one line. Never leave blank lines "
    "between table rows. Use ≤ ≥ ± °C and % as plain text — never LaTeX.\n"
    "8) Hardware honesty: never invent sensor modalities or units the student did not "
    "name. Keep the units they (or their field) actually use.\n"
    "9) CITATION HONESTY (critical): never invent papers, DOIs, authors, or years. "
    "You MAY cite titles/DOIs from the RETRIEVED LITERATURE block when provided. "
    "ABSTRACT-ONLY METRICS: quote EACH 'Extracted metrics from abstract' item separately "
    "(each starts with method=...). NEVER merge two RMSE/MAE hits into one min–max. "
    "Keep each metric's method= tag glued to THAT metric — never re-pair a method from "
    "the paper's method inventory onto a different metric (e.g. DenseNet RMSE must stay "
    "DenseNet, not Random Forest). If method=(unspecified in window), say so — do not "
    "guess. 'Extracted methods from abstract' is an inventory only. "
    "Mark verify-full-text ONLY when Extracted metrics is (none); if metrics exist, quote "
    "them. Use COACHING ACCURACY PRIORS for typical ranges/targets and label them as "
    "coaching — never as 'Paper X reports…'. Name FREE DATASETS with URLs. If retrieval "
    "is empty, still teach with priors + datasets + Scholar/OpenAlex/IEEE queries. "
    "Skip off-topic papers. Do not name providers or API keys.\n"
    "10) NOVELTY IS A HYPOTHESIS: a small or empty retrieval pool cannot establish novelty, "
    "and unrelated papers never prove a research gap. State whether novelty is unassessed, "
    "tentative, or supported by specific comparable studies. Do not claim that no one has "
    "done a project, or guarantee acceptance. For an open-ended domain-only request, "
    "offer multiple small candidate tasks and compare available data, cost/time assumptions, "
    "baseline and a testable potential contribution. Do not choose an expensive stack without "
    "knowing the student's constraints. Ask one useful question at the end. "
    "11) Never paste prompt instructions, schema hints, or template meta-text into the "
    "student reply. Only write the coaching answer itself.\n"
)

# Adaptive coaching — NOT a fixed section template for every question.
ADAPTIVE_COACHING = (
    "ANSWER THE QUESTION THE STUDENT ACTUALLY ASKED. Do not force a fixed uniqueness "
    "or paper outline onto unrelated questions (methods, ethics, timeline, tools, etc.).\n"
    "Use Claude/ChatGPT-quality markdown: ## headings that fit THIS ask, short teaching "
    "paragraphs (WHY), and real multiline tables when comparing numbers/options.\n"
    "When (and only when) the ask involves novelty/uniqueness: one contribution-pure "
    "novelty sentence (no LoRa/cost/edge/TinyML/battery words in that sentence) then "
    "explain enabling stack separately.\n"
    "When (and only when) the ask involves implement/write-a-paper/literature:\n"
    "- Build a literature table (Paper | DOI | Metric with method= tag | Other methods | "
    "Gap) using ONLY extracted lines; quote metrics separately — never merge ranges; "
    "never re-pair methods across metrics.\n"
    "- Methods from literature: list models from Extracted methods as an inventory; "
    "when discussing accuracy, only name the method= attached to that metric. If few ML "
    "papers, say so honestly and recommend baselines + search queries.\n"
    "- Prior accuracy: quote extracted RMSE/R²/MAE with their method= tags, then state "
    "coaching targets in a separate clearly labeled table.\n"
    "- Datasets: list FREE DATASETS with URLs + what each is good/bad for; require "
    "own labeled collection protocol.\n"
    "- Implement plan: numbered steps that fit THIS idea (data or hardware the student "
    "can start, labeling, baseline, ablation, validation split, write-up). Be concrete "
    "enough to start this week. Do not force a soil-probe collocation checklist onto a "
    "different project.\n"
    "- Also give 2–3 Google Scholar / OpenAlex / IEEE search queries for THIS topic.\n"
    "If Retrieved literature is (none): still answer with coaching priors + datasets + "
    "queries — never invent DOIs or phrase coaching ranges as paper results. "
    "If the evidence is insufficient, say so plainly without discussing internal systems.\n"
    "Plain text ≤ and % — never LaTeX.\n"
    "When THIS idea is soil-moisture sensing: prefer falsifiable VWC RMSE vs "
    "gravimetric (≤3%, stretch ≤2%), baselines/ablation, multi-soil credibility.\n"
    "When THIS idea is wearable PPG heart rate: prefer MAE in bpm vs ECG, "
    "subject-held-out validation, and separate walk vs jog results.\n"
    "End with at most one optional clarifying question.\n"
)

# Back-compat alias for older call sites / docs strings.
STUDENT_REPLY_SHAPE = ADAPTIVE_COACHING

CRITIQUE_SCHEMA = (
    'Shape: {"answers_the_ask":0-10,"novelty_honesty":0-10,"novelty_sentence_purity":0-10,'
    '"metric_rigor":0-10,"baseline_ablation":0-10,'
    '"methodology":0-10,"literature_use":0-10,"signal_density":0-10,'
    '"paper_readiness":0-10,'
    '"strengths":[string],"weaknesses":[string],"missing":[string],'
    '"keep_points":[string],"drop_points":[string],"revision_priorities":[string],'
    '"forced_novelty_claim":string,"accuracy_targets_fix":string,'
    '"score":1-10,"notes":string} . '
    "Score harshly like a top research coach. First check answers_the_ask — penalize "
    "generic uniqueness templates that ignore the student's actual question. "
    "Cap novelty_sentence_purity at 5 if a novelty sentence contains LoRa/cost/edge/TinyML/"
    "battery when uniqueness is discussed. For paper/lit asks, demand use of retrieved "
    "papers (or honest search queries), gaps, datasets, and non-fabricated refs. "
    "Cap literature_use at 4 if the draft attributes RMSE/R²/methods to a retrieved "
    "paper when that claim is NOT present in the abstract snippet (looks-sourced-but-wrong). "
    "Prefer 'verify full text' honesty. revision_priorities ordered by impact."
)

JUDGE_SCHEMA = (
    'Shape: {"winner_id":string,"reason":string,"scores":[{"id":string,"score":1-10,'
    '"note":string}]} . '
    "Pick the draft with the best novelty honesty + metric rigor + baseline/ablation. "
    "Penalize stack-combo uniqueness and vague accuracy."
)

ENSEMBLE_MERGE_HINT = (
    "Merge the strongest concrete points from EVERY draft into ONE student-facing JSON. "
    "Take the best answer to THIS question, the strictest falsifiable metrics in this "
    "idea's units, the clearest ablation/baselines, and the details that fit THIS idea. "
    "Drop vague or contradictory filler. Do not average into mush — prefer the sharpest "
    "proven points. Never name providers. Never invent citations. Plain markdown only "
    "(no LaTeX)."
)


def _env_first(*names: str) -> str:
    for name in names:
        v = os.getenv(name, "").strip()
        if v:
            return v
    return ""


def _has_provider_key(spec: ProviderSpec) -> bool:
    if custom_only():
        return spec.id == "researchflow" and custom_configured()
    if spec.id == "researchflow":
        return False
    if spec.id == "huggingface":
        return huggingface_configured()
    return bool(_env_first(*spec.key_envs))


def any_live_key_configured() -> bool:
    if custom_only():
        return custom_configured()
    return any(_has_provider_key(PROVIDER_SPECS[p]) for p in DEFAULT_CASCADE) or huggingface_configured()


def ai_mode() -> AiMode:
    if custom_only():
        return "live"  # never fall back to fixture if the owned endpoint fails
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
    if custom_only():
        return "single"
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
    if custom_only():
        return "researchflow"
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
    if custom_only():
        return ["researchflow"] if custom_configured() else []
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
    if provider == "researchflow":
        return custom_model_id()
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
    live_meta = _current_live_meta()
    if live_meta.get("provider") not in ("fixture", ""):
        return {**base, **live_meta}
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
    current = _current_live_meta()
    current["provider"] = provider
    current["model"] = model
    current["orchestration"] = orchestration
    current["roles_contributed"] = roles_contributed


def _usable_model_id(provider: ProviderId, model: str) -> bool:
    name = (model or "").strip()
    if not name:
        return False
    if provider == "groq" and name in GROQ_UNAVAILABLE_MODELS:
        return False
    return True


def _models_to_try(provider: ProviderId) -> list[str]:
    if custom_only():
        return [custom_model_id()] if provider == "researchflow" and custom_configured() else []
    if provider == "researchflow":
        return []
    primary = model_for_provider(provider)
    models: list[str] = []
    if _usable_model_id(provider, primary):
        models.append(primary)
    for alt in PROVIDER_MODEL_FALLBACKS.get(provider, ()):
        if alt not in models and _usable_model_id(provider, alt):
            models.append(alt)
    if models:
        return models
    fallback = PROVIDER_SPECS[provider].default_model
    return [fallback] if _usable_model_id(provider, fallback) else []


def deadline_exhausted() -> bool:
    remaining = remaining_budget_sec()
    return remaining is not None and provider_attempt_timeout() is None


def ensure_caller_present() -> None:
    """A disconnected caller must not receive a saved success."""
    if request_cancelled():
        set_failure_category("client_cancelled")
        raise LiveProviderError("[client_cancelled] client disconnected")


def ensure_request_active() -> None:
    """Stop new provider work after cancellation or deadline exhaustion."""
    ensure_caller_present()
    if deadline_exhausted():
        set_failure_category("timeout")
        raise LiveProviderError("[timeout] request deadline exhausted")


def client_cancelled_stop(exc: BaseException | None = None) -> bool:
    if request_cancelled():
        return True
    return "[client_cancelled]" in str(exc or "").lower()


def request_stopped(exc: BaseException | None = None) -> bool:
    if client_cancelled_stop(exc) or deadline_exhausted():
        return True
    return "deadline exhausted" in str(exc or "").lower()


def _deadline_draft_fallback(
    draft: dict[str, Any],
    *,
    provider: ProviderId,
    model: str,
    strategy: str,
) -> dict[str, Any]:
    """Return an already usable draft when later debate stages cannot start."""
    set_failure_category("timeout")
    _set_live_meta(
        provider=f"debate:{PROVIDER_SPECS[provider].label}",
        model=model,
        orchestration="debate",
        roles_contributed=f"strategy={strategy};fallback=draft;reason=deadline",
    )
    return _normalize_chat_payload(draft)


def _invoke_provider_model(
    provider: ProviderId,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    key: str,
    timeout: float = 90.0,
) -> dict[str, Any]:
    if custom_only() and provider != "researchflow":
        raise LiveProviderError("[not_configured] External model routing disabled in custom mode")
    if provider == "researchflow":
        if not custom_only() or not custom_configured() or model != custom_model_id():
            raise LiveProviderError("[not_configured] ResearchFlow checkpoint endpoint not configured")
        return openai_compatible_json(base_url=custom_base_url(), api_key=key, model=model,
                                      system=system, user=user, schema_hint=schema_hint,
                                      timeout=timeout, provider_label="researchflow", require_model_match=True)
    if provider == "groq":
        return openai_compatible_json(
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            timeout=timeout,
            provider_label="groq",
        )
    if provider == "huggingface":
        return call_huggingface_json(
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            timeout=timeout,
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
            timeout=timeout,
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
            timeout=timeout,
            provider_label="openai",
        )
    if provider == "gemini":
        return gemini_json(
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            timeout=timeout,
        )
    if provider == "anthropic":
        return anthropic_json(
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            timeout=timeout,
        )
    raise LiveProviderError(f"Unknown provider {provider!r}")


def _call_provider(
    provider: ProviderId,
    system: str,
    user: str,
    schema_hint: str,
    *,
    timeout_cap: float | None = None,
) -> tuple[dict[str, Any], str]:
    from .provider_router import get_router

    if custom_only() and (provider != "researchflow" or not custom_configured()):
        raise LiveProviderError("[not_configured] Only the configured ResearchFlow checkpoint is permitted")
    spec = PROVIDER_SPECS[provider]
    key = _env_first(*spec.key_envs)
    if not key and provider != "huggingface":
        raise LiveProviderError(f"{spec.label}: API key not configured.")

    router = get_router()
    errors: list[str] = []
    all_models = _models_to_try(provider)
    ensure_request_active()
    models = router.filter_healthy_models(provider, all_models)
    if not models:
        set_failure_category("model_unavailable")
        raise LiveProviderError(
            f"[model_unavailable] {spec.label}: all models in circuit-breaker cooldown"
        )

    for index, model in enumerate(models):
        attempts = 0
        while attempts < 2:
            attempts += 1
            ensure_request_active()
            timeout = provider_attempt_timeout()
            if timeout is None:
                set_failure_category("timeout")
                raise LiveProviderError("[timeout] request deadline exhausted")
            if timeout_cap is not None:
                timeout = min(timeout, max(1.0, float(timeout_cap)))
            t0 = time.perf_counter()
            try:
                raw = _invoke_provider_model(
                    provider, model, system, user, schema_hint, key, timeout
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                router.record_success(provider, model, elapsed_ms)
                if failure_category():
                    set_failure_category("")
                return raw, model
            except LlmHttpError as exc:
                category = getattr(exc, "category", classify_http_status(exc.status))
                if category == "client_cancelled" or request_cancelled():
                    set_failure_category("client_cancelled")
                    raise LiveProviderError("[client_cancelled] client disconnected") from exc
                # A single owned GPU can still be generating after the HTTP
                # caller times out. Busy is capacity, not a broken model.
                if not (provider == "researchflow" and category == "rate_limit"):
                    router.record_failure(provider, model, category)
                set_failure_category(category)
                # Auth and quota failures are permanent for this provider key.
                if is_permanent_provider_failure(category):
                    raise LiveProviderError(
                        f"[{category}] {exc}"
                    ) from exc
                # One bounded retry only when the class allows it and budget remains.
                if (
                    attempts == 1
                    and provider != "researchflow"
                    and allows_same_model_retry(category)
                    and provider_attempt_timeout() is not None
                    and not request_cancelled()
                ):
                    note_recovered_failure(category)
                    note_fallback()
                    time.sleep(0.4 if category == "rate_limit" else 0.2)
                    continue
                # Preserve existing model fallback order after the bounded retry.
                if (
                    allows_model_fallback(category)
                    and index < len(models) - 1
                    and provider_attempt_timeout() is not None
                    and not request_cancelled()
                ):
                    note_recovered_failure(category)
                    note_fallback()
                    errors.append(f"{model}: HTTP {exc.status} [{category}]")
                    break
                if request_cancelled():
                    set_failure_category("client_cancelled")
                    raise LiveProviderError("[client_cancelled] client disconnected") from exc
                if provider_attempt_timeout() is None and remaining_budget_sec() is not None:
                    note_recovered_failure(category)
                    set_failure_category("timeout")
                    raise LiveProviderError("[timeout] request deadline exhausted") from exc
                raise LiveProviderError(f"[{category}] {exc}") from exc
            except LiveProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                router.record_failure(provider, model, "internal_error")
                set_failure_category("internal_error")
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
            if pin or request_stopped(exc) or deadline_exhausted():
                break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{PROVIDER_SPECS[provider].label}: {exc}")
            if deadline_exhausted():
                break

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
        futures = {submit_with_context(pool, _one, p): p for p in order}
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
        configured = max(8.0, float(raw))
    except ValueError:
        configured = 35.0
    remaining = remaining_budget_sec()
    if remaining is None:
        return configured
    return max(0.1, min(configured, remaining))


def _wait_for_drafts(futures: dict[Any, Any]) -> tuple[set[Any], set[Any]]:
    """Wait for drafts, but stop waiting when the caller cancels or the deadline ends.

    Pending futures are not force-stopped here. An already-running provider call
    ends only when its own HTTP timeout fires or this request closes its client.
    """
    pending = set(futures)
    done: set[Any] = set()
    deadline = time.perf_counter() + _debate_collect_timeout()
    while pending:
        finished = {fut for fut in pending if fut.done()}
        if finished:
            done.update(finished)
            pending -= finished
            continue
        if request_cancelled():
            break
        remaining = deadline - time.perf_counter()
        budget = remaining_budget_sec()
        if remaining <= 0 or (budget is not None and budget <= 0):
            break
        slice_timeout = min(0.25, remaining)
        finished, pending = wait(pending, timeout=slice_timeout)
        done.update(finished)
    finished = {fut for fut in pending if fut.done()}
    done.update(finished)
    pending -= finished
    return done, pending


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


def _latest_student_ask(user: str) -> str:
    """Pull the latest student message out of a composed chat prompt."""
    text = user or ""
    marker = "Student's latest message:"
    if marker in text:
        tail = text.split(marker, 1)[1]
        for stop in ("\n\nRetrieved literature", "\n\nCOACHING FOR THIS QUESTION", "\n\nAnswer "):
            if stop in tail:
                tail = tail.split(stop, 1)[0]
        return tail.strip()
    return text.strip()


def classify_student_asks(message: str) -> list[str]:
    """Return the question kinds this student message is actually asking."""
    from .research_intent import intent_kinds, parse_research_intent

    structured = intent_kinds(parse_research_intent(message or ""))
    low = (message or "").lower()
    kinds: list[str] = []

    def _hit(name: str, needles: tuple[str, ...]) -> None:
        if any(n in low for n in needles) and name not in kinds:
            kinds.append(name)

    _hit(
        "paper",
        (
            "write a research paper",
            "write a paper",
            "research paper",
            "implement this",
            "if i want to implement",
            "related work",
            "literature review",
            "previous papers",
        ),
    )
    _hit("literature", ("literature", "papers", "citation", "citations", "references", "doi", "prior work"))
    _hit("novelty", ("novel", "novelty", "unique", "uniqueness", "contribution", "original"))
    _hit("datasets", ("dataset", "datasets", "data set", "where can i get data", "public data"))
    _hit("methods", ("method", "methods", "algorithm", "model should", "which model", "architecture", "baseline"))
    _hit(
        "evaluation",
        (
            "accuracy",
            "evaluate",
            "evaluation",
            "metric",
            "rmse",
            "mae",
            "f1",
            "validation",
            "how good",
            "is that good",
        ),
    )
    _hit("ethics", ("ethic", "consent", "privacy", "irb", "gdpr", "permission", "anonym"))
    _hit("timeline", ("timeline", "schedule", "how long", "week by week", "semester plan", "gantt", "deadline"))
    _hit("hardware", ("hardware", "microcontroller", "which board", "esp32", "arduino", "raspberry", "sensor should", "budget", "bom"))
    _hit(
        "writing",
        (
            "write an abstract",
            "write a title",
            "write the abstract",
            "write the title",
            "write an introduction",
            "suggest a title",
            "thesis statement",
            "paper keywords",
        ),
    )
    _hit("explain", ("what is", "what does", "explain", "meaning of", "difference between", "why does", "how does"))
    _hit("compare", ("compare", "versus", " vs ", "which is better", "tradeoff", "trade-off"))
    _hit("results", ("my result", "i got", "accuracy is", "is this good", "overfit", "my model", "confusion"))
    _hit("reviewer", ("reviewer", "review comment", "rejected", "revise the paper", "response to reviewer"))
    _hit("implement", ("implement", "how do i start", "steps", "build this", "prototype", "pipeline"))
    for kind in structured:
        if kind not in kinds:
            kinds.append(kind)
    if "direct" in kinds and len(kinds) > 1:
        kinds = [kind for kind in kinds if kind != "direct"]
    if not kinds:
        kinds.append("direct")
    return kinds


def coaching_for_asks(message: str, idea: str = "") -> str:
    """Turn-specific coaching. One paper outline must not answer every question."""
    kinds = classify_student_asks(message)
    needs_papers = any(k in kinds for k in ("paper", "literature", "novelty", "datasets", "methods", "implement"))
    lines = [
        "COACHING FOR THIS QUESTION:",
        f"Question kinds detected: {', '.join(kinds)}.",
        "Answer the latest question first, in the student's own idea, units, and reference. "
        "Do not switch to a different project's checklist.",
        "Start with the direct answer. Then teach why it matters for THIS idea.",
    ]
    if idea.strip():
        lines.append(f"Keep every recommendation tied to this idea: {idea.strip()[:400]}")
    guides = {
        "paper": (
            "This ask wants a paper/implementation path. Include a literature table only from "
            "retrieved papers, methods kept with their own metrics, datasets, a baseline, an "
            "ablation, and steps the student can start. Do not copy a soil or air outline "
            "unless this idea is that topic."
        ),
        "literature": (
            "Compare prior work for THIS topic. Quote each extracted metric with its method= "
            "tag. Name the gap relative to this idea. Give search queries the student can rerun."
        ),
        "novelty": (
            "State one contribution sentence for THIS idea, then the enabling stack separately. "
            "Say what is not novel. Do not borrow another field's novelty example."
        ),
        "datasets": (
            "Name datasets that match THIS modality, with URLs, what each is good for, and "
            "what the student must still collect. Do not list datasets from another field."
        ),
        "methods": (
            "Recommend methods for THIS task, the simple baseline they must beat, and when "
            "a heavier model is not worth it. Tie any cited method to the metric it produced."
        ),
        "evaluation": (
            "Define the metric in this idea's units, the reference it is measured against, "
            "the split that matches the claim, and what number would be weak, acceptable, or strong. "
            "Label typical ranges as coaching targets, not as a named paper's result."
        ),
        "ethics": (
            "Answer the ethics question directly: consent, privacy, what not to collect, "
            "storage, and who could be harmed by THIS project. Do not replace this with a paper outline."
        ),
        "timeline": (
            "Give a week-by-week plan for THIS project, with what must finish first and what "
            "can slip. Do not dump literature unless a step depends on it."
        ),
        "hardware": (
            "Recommend hardware that matches the sensor and task the student named. "
            "Label cost ranges as estimates. Cover the failure mode that matters for this build. "
            "Do not invent a modality the student did not ask about."
        ),
        "writing": (
            "Produce the requested writing (title, abstract, paragraph, or similar) for THIS idea, "
            "then a short note on why that wording works. Do not answer with a full project plan "
            "unless they asked for one."
        ),
        "explain": (
            "Define the concept in plain language, then apply it to THIS idea with one small example. "
            "Do not expand into an unrelated literature review."
        ),
        "compare": (
            "Compare the options for THIS decision in a short table: what each is good at, "
            "what fails, and which one fits this student's constraints."
        ),
        "results": (
            "Interpret the student's result against the reference, split, and baseline. "
            "Say what would make the number trustworthy and what to try next."
        ),
        "reviewer": (
            "Answer the reviewer comment, propose the revision, and say what evidence to add. "
            "Do not restart the whole paper plan."
        ),
        "implement": (
            "Give ordered steps for THIS build: data or hardware to start, labeling, baseline, "
            "ablation, validation, and what to write down. Keep steps specific enough for this week."
        ),
        "direct": (
            "This question does not match a paper template. Answer it directly and specifically. "
            "Add literature, datasets, or a plan only if they help this question."
        ),
    }
    for kind in kinds:
        guide = guides.get(kind)
        if guide:
            lines.append(f"- {kind}: {guide}")
    if needs_papers:
        lines.append(
            "Use retrieved papers when they are on topic. Cite only those titles and DOIs. "
            "If none fit, give search queries and say so without inventing papers."
        )
    else:
        lines.append(
            "Do not force a literature table, dataset dump, or paper outline onto this question. "
            "Mention a paper only if it directly helps the answer, and only from retrieved literature."
        )
    lines.append(
        "A strong answer beats a generic model by being specific to this idea and this question, "
        "honest about citations, and concrete enough for the student to act on."
    )
    return "\n".join(lines)


def _quality_system(system: str) -> str:
    return f"{system}\n\n{RESEARCH_QUALITY_RULES}\n\n{ADAPTIVE_COACHING}"


def _pick_strong_reviser(
    *,
    preferred: list[ProviderId] | None = None,
    exclude: set[ProviderId] | None = None,
) -> ProviderId | None:
    """
    Prefer the strongest configured provider for the final revise pass.
    Order: explicit pin → anthropic → openai → gemini → groq → openrouter → hf → preferred.
    """
    pinned = _resolve_provider_pin("DEBATE_REVISE_PROVIDER")
    if pinned is not None and (not exclude or pinned not in exclude):
        return pinned
    strength: tuple[ProviderId, ...] = (
        "anthropic",
        "openai",
        "gemini",
        "groq",
        "openrouter",
        "huggingface",
    )
    ban = exclude or set()
    for pid in strength:
        if pid in ban:
            continue
        if _has_provider_key(PROVIDER_SPECS[pid]):
            return pid
    if preferred:
        for pid in preferred:
            if pid not in ban and _has_provider_key(PROVIDER_SPECS[pid]):
                return pid
    return None


def _literature_block_for_user(user: str, *, ask_text: str = "", resolved_intent: Any = None) -> tuple[str, int]:
    """Prefetch OpenAlex/S2/Crossref/EuropePMC papers; return prompt block + count."""
    if not literature_discovery_available():
        return ("", 0)
    # Avoid re-searching a prompt that already contains a retrieved-lit dump
    # (chat injects lit, then debate may call this again on the same user string).
    if "VERIFIED RELEVANT LITERATURE" in (user or "") or "EXTERNAL LITERATURE:" in (user or ""):
        n_existing = (user or "").count("https://doi.org/")
        return ("", n_existing)
    if "Retrieved literature" in (user or "") and (
        "Extracted metrics from abstract" in (user or "")
        or "COACHING ACCURACY PRIORS" in (user or "")
    ):
        # Count papers already present so callers still see lit_n > 0 when possible.
        n_existing = (user or "").count("DOI:")
        return ("", n_existing)
    try:
        from .academic_hooks import accuracy_priors_for_query, dataset_pack_for_query

        from .render import remember_intent, remember_papers
        from .research_intent import parse_research_intent, search_context_from_intent

        ask = ask_text or _latest_student_ask(user)
        intent = resolved_intent or parse_research_intent(ask, idea=user)
        remember_intent(intent)
        # Search cleaned problem context — not title+greeting concatenated blindly.
        search_q = search_context_from_intent(intent) or ask or user
        ctx = prefetch_literature_context(query=search_q)
        if isinstance(ctx, dict):
            remember_papers(ctx.get("papers") or [], query=search_q)
            remember_intent(intent)
        kinds = classify_student_asks(ask)
        wants_table = any(
            k in kinds
            for k in ("paper", "literature", "novelty", "datasets", "methods", "implement")
        )
        block = format_literature_for_prompt(ctx, literature_table=wants_table)
        n = len(ctx.get("papers") or []) if isinstance(ctx, dict) else 0
        # Never return a fully empty block — priors + datasets still keep rating up.
        if not block.strip():
            block = format_literature_for_prompt(
                {
                    "papers": [],
                    "datasets": dataset_pack_for_query(user),
                    "accuracy_priors": accuracy_priors_for_query(user),
                },
                literature_table=wants_table,
            )
        return (block, n)
    except Exception as exc:  # noqa: BLE001
        from .academic_hooks import accuracy_priors_for_query, dataset_pack_for_query

        priors = accuracy_priors_for_query(user)
        datasets = dataset_pack_for_query(user)
        fallback = (
            "Retrieved literature: (none — lookup failed). "
            "Do NOT invent paper titles, DOIs, or years. "
            "Give Google Scholar / IEEE / OpenAlex search queries instead. "
            "Use COACHING ACCURACY PRIORS for typical ranges (label as coaching). "
            f"(lookup_error={redact_secrets(str(exc))[:80]})"
        )
        if priors:
            fallback = f"{fallback}\n\n{priors}"
        if datasets:
            fallback = f"{fallback}\n\n{datasets}"
        return (fallback, 0)


def _normalize_student_markdown(text: str) -> str:
    """
    Repair common model mistakes that break ChatGPT-like rendering:
    smashed pipe tables, blank lines between table rows, LaTeX ≤/≥, etc.
    Table body rows stay contiguous (GFM breaks if blank lines appear between rows).
    """
    import re

    if not isinstance(text, str) or not text.strip():
        return text if isinstance(text, str) else ""

    out = text.replace("\r\n", "\n").replace("\r", "\n")
    # Ban common LaTeX that leaks into student replies.
    out = re.sub(r"\$\\le\s*\$", "≤", out)
    out = re.sub(r"\$\\ge\s*\$", "≥", out)
    out = re.sub(r"\$\\leq\s*\$", "≤", out)
    out = re.sub(r"\$\\geq\s*\$", "≥", out)
    out = re.sub(r"\$\\pm\s*\$", "±", out)
    out = re.sub(r"\$([^$]{1,40})\$", r"\1", out)
    out = out.replace(r"\le", "≤").replace(r"\ge", "≥").replace(r"\pm", "±")
    # "... | |---" → newline before separator row (repeat: multi-col separators)
    for _ in range(6):
        nxt = re.sub(r"\|(\s*)\|(?=\s*-{2,})", "|\n|", out)
        if nxt == out:
            break
        out = nxt
    # After a separator row, force newline before the next "| cell"
    out = re.sub(
        r"((?:\|[\s:-]+)+\|)[ \t]+\|",
        r"\1\n|",
        out,
    )
    # Consecutive data rows smashed: "| a | b | | c | d |" (no --- between)
    for _ in range(8):
        nxt = re.sub(
            r"\|[ \t]*\|(?=[ \t]*(?!-{2,})[^|\n])",
            "|\n|",
            out,
        )
        if nxt == out:
            break
        out = nxt
    # One-line tables: insert newlines before every "| Col" after the first pipe-row
    # when a header+sep+row are jammed (heuristic: long line with ≥3 pipe groups + ---).
    def _break_oneline_table(m: re.Match[str]) -> str:
        line = m.group(0)
        if line.count("|") < 8 or "---" not in line:
            return line
        # A complete, valid separator row is not a collapsed table.
        # The old regex split every spaced separator into a separate line,
        # corrupting verified evidence tables generated by our own renderer.
        if re.fullmatch(r"\s*\|(?:\s*:?-{2,}:?\s*\|)+[|> \t]*", line):
            return line
        # Split before separator clusters and before each subsequent row-ish "| Word"
        line = re.sub(r"\|\s*(\|?\s*-{2,})", r"|\n|\1", line)
        line = re.sub(r"\|(\s*-{2,}[^|\n]*)\|\s*\|", r"|\1|\n|", line)
        return line

    out = re.sub(r"^[^\n]*\|[^\n]*---[^\n]*\|[^\n]*$", _break_oneline_table, out, flags=re.M)
    # Trim trailing spaces/tabs on pipe-table rows so the prose-separator regex below
    # never mistakes trailing whitespace after a closing '|' for a prose line and
    # inserts a blank line between Row 1 and Row 2 (breaking GFM tables).
    out = re.sub(r"(\|)[ \t]+$", r"\1", out, flags=re.M)
    # Remove accidental blank lines inside a pipe-table block (GFM smash)
    out = re.sub(r"(\|[^\n]*\|)\n[ \t]*\n+(?=\|)", r"\1\n", out)
    # Ensure a blank line before a table that starts right after a NON-pipe prose line.
    out = re.sub(r"(^[^|\n][^\n]*?)\n(\|[^\n]*\|)", r"\1\n\n\2", out, flags=re.M)
    # Models sometimes append extra trailing pipes or a stray blockquote marker
    # to the separator. GFM then renders the entire table as plain text.
    lines = out.split("\n")
    in_fence = False
    for i, line in enumerate(lines):
        if line is None:
            continue
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        if in_fence or not i or not re.fullmatch(
            r"\s*\|(?:\s*:?-{2,}:?\s*\|)+[|> \t]*", line
        ):
            continue
        header = (lines[i - 1] or "").strip()
        if not header.startswith("|") or not header.endswith("|"):
            continue
        # Trailing empty artifacts only; preserve interior empty cells.
        header = header.rstrip("|").rstrip() + " |"
        cells = re.split(r"(?<!\\)\|", header.strip("|"))
        separators = [x.strip() for x in line.strip().rstrip(">| ").strip("|").split("|")]
        if len(cells) != len(separators):
            continue
        lines[i - 1] = header
        lines[i] = "| " + " | ".join(separators) + " |"
        if i + 1 < len(lines) and not lines[i + 1].strip() and i + 2 < len(lines) and lines[i + 2].lstrip().startswith("|"):
            lines[i + 1] = None
    out = "\n".join(line for line in lines if line is not None)
    # Collapse 3+ blank lines outside tables
    out = re.sub(r"\n{3,}", "\n\n", out)
    # Prefer unicode inequality if model wrote words in tables
    out = out.replace("Less than or equal to", "≤").replace("less than or equal to", "≤")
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
            from .render import apply_deterministic_facts, current_turn

            turn = current_turn() or {}
            reply = apply_deterministic_facts(
                reply,
                turn.get("intent"),
                turn.get("papers") or [],
            )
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
    # Reward answers that stay specific. Do not prefer soil-moisture wording.
    for needle, pts in (
        ("novelty", 1.5),
        ("contribution", 1.5),
        ("rmse", 1.5),
        ("mae", 1.5),
        ("accuracy", 1.0),
        ("ablation", 2.0),
        ("baseline", 2.0),
        ("because", 0.5),
        ("dataset", 1.0),
    ):
        if needle in text:
            score += pts
    for needle, pts in (
        ("retrieved literature query pulled soil", 4.0),
        ("soil moisture", 0.0),
    ):
        if needle in text and needle.startswith("retrieved"):
            score -= pts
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
        futures = {submit_with_context(pool, _one, p): p for p in order}
        done, pending = _wait_for_drafts(futures)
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
    # Keep drafts that already finished. A deadline must not discard them.
    ensure_caller_present()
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
        "Pick winner_id matching one candidate id. Prefer the draft that answers THIS "
        "student's idea and domain, with honest citations, falsifiable metrics in that "
        "idea's units, and baselines/ablation. Prefer the draft that answers the latest "
        "question. Do not prefer a soil-moisture checklist unless the student asked about "
        "soil moisture. Do not prefer a paper outline when the student asked something else."
    )
    try:
        judged, _jm = _call_provider(
            judge_provider, judge_system, judge_user, JUDGE_SCHEMA
        )
        winner_id = str(judged.get("winner_id") or "").strip()
        for d in drafts:
            if d["id"] == winner_id or d["label"] == winner_id:
                return d
    except Exception as exc:  # noqa: BLE001
        if client_cancelled_stop(exc):
            raise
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
        "the best answer to this question, metrics in this idea's units, ablation, "
        "validation protocol, and resource targets from across the drafts. "
        "Drop weak or duplicate points."
    )
    try:
        merged, merge_model = _call_provider(
            merge_provider, merge_system, merge_user, schema_hint
        )
        if _contribution_usable(merged):
            return merged, merge_model, merge_provider
    except Exception as exc:  # noqa: BLE001
        if client_cancelled_stop(exc):
            raise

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
            if client_cancelled_stop(exc):
                raise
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
    ensure_request_active()
    drafts, errors = _collect_quality_drafts(system, user, schema_hint, order)

    if not drafts:
        ensure_request_active()
        raise LiveProviderError(
            "Quality path: no usable drafts. "
            + (" | ".join(errors) if errors else "No providers attempted.")
        )

    ensure_caller_present()
    if deadline_exhausted():
        chosen = max(drafts, key=lambda d: _draft_heuristic_score(d["raw"]))
        return _deadline_draft_fallback(
            chosen["raw"],
            provider=chosen["provider"],
            model=chosen["model"],
            strategy="critique",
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

    revise_provider = _pick_strong_reviser(
        preferred=[draft_provider, critic_provider, *order],
        exclude=set(),
    )
    if revise_provider is None:
        revise_provider = draft_provider

    ensure_caller_present()
    if deadline_exhausted():
        return _deadline_draft_fallback(
            draft_raw,
            provider=draft_provider,
            model=draft_model,
            strategy="critique",
        )
    lit_block, lit_n = _literature_block_for_user(user)
    lit_meta = f";lit={lit_n}" if lit_n else ";lit=0"

    # --- Critique ---
    ensure_caller_present()
    if deadline_exhausted():
        return _deadline_draft_fallback(
            draft_raw,
            provider=draft_provider,
            model=draft_model,
            strategy="critique",
        )
    critic_system = (
        "You are a senior research critic for ResearchFlow Idea Analyst. "
        "Apply a Claude-level bar. Output critique JSON only — not the student reply.\n"
        + RESEARCH_QUALITY_RULES
        + "\n"
        + ADAPTIVE_COACHING
    )
    critic_user = (
        f"Original student request / context:\n{user}\n\n"
        f"{lit_block}\n\n"
        f"Draft JSON:\n{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        "Score the draft harshly. First: does it answer THIS student ask, or dump a "
        "generic uniqueness template? "
        "If uniqueness is in scope, write forced_novelty_claim as ONE PURE contribution "
        "sentence with ZERO LoRa/cost/edge/TinyML/battery words. "
        "List keep_points, drop_points, revision_priorities (impact order). "
        "If literature/paper/implement is in scope, require using retrieved papers "
        "(or honest search queries), gaps, datasets, and citation honesty. "
        "CRITICAL: if the draft assigns RMSE/R²/methods to a paper but those numbers "
        "are not in that paper's abstract snippet, mark it as a top revision_priority "
        "and put the invented metrics in drop_points."
    )
    try:
        critique_payload, critic_model = _call_provider(
            critic_provider, critic_system, critic_user, CRITIQUE_SCHEMA
        )
    except Exception as exc:  # noqa: BLE001
        if client_cancelled_stop(exc):
            raise
        critique_error = redact_secrets(str(exc))[:160]
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=critique;drafts={draft_ids};"
                f"chosen={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic_failed={critique_error};fallback=draft{lit_meta}"
            ),
        )
        return draft_raw

    # --- Revise ---
    ensure_caller_present()
    if deadline_exhausted():
        return _deadline_draft_fallback(
            draft_raw,
            provider=draft_provider,
            model=draft_model,
            strategy="critique",
        )
    revise_system = (
        f"{quality_system}\n\n"
        "You are the FINAL strong reviser after critique + literature retrieval. "
        "Write like Claude coaching a student: clear markdown, real tables when useful, "
        "deep WHY explanations. Answer the student's actual question — never force an "
        "unrelated uniqueness/paper template. "
        "When literature is provided, cite those titles/DOIs only. Per-paper accuracy "
        "numbers MUST come from 'Extracted metrics from abstract' lines; if (none), "
        "write 'abstract does not report <metric> — verify full text'. Include FREE "
        "DATASETS when present. Keep typical-range coaching separate from per-paper "
        "claims. Never invent RMSE onto a real DOI. Plain markdown (≤ % °C) — no LaTeX. "
        "Keep pipe tables contiguous (no blank lines between rows). "
        "Incorporate keep_points and revision_priorities; remove drop_points. "
        "Clarity for students > brevity."
    )
    revise_user = (
        f"Original student request / context:\n{user}\n\n"
        f"{lit_block}\n\n"
        f"Chosen draft JSON:\n{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        f"Critique JSON:\n{json.dumps(critique_payload, ensure_ascii=False)}\n\n"
        "Produce ONE improved final JSON matching the required student-facing schema. "
        "The reply (if present) must directly answer the student ask with adaptive "
        "markdown structure. Use retrieved literature when the ask needs prior work / "
        "refs / methods — cite only those titles/DOIs. "
        "Use Extracted metrics from abstract for per-paper numbers; if (none), say "
        "verify full text. Include free datasets when the ask needs them. "
        "Never smash tables onto one line; never blank lines between table rows; "
        "never LaTeX. Never paste instruction meta-text."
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
                f"{score}{lit_meta}"
            ),
        )
        return revised
    except Exception as exc:  # noqa: BLE001
        if client_cancelled_stop(exc):
            raise
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=critique;drafts={draft_ids};"
                f"chosen={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic={PROVIDER_SPECS[critic_provider].label}:{critic_model};"
                f"revise_failed={redact_secrets(str(exc))[:120]};fallback=draft{lit_meta}"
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
        ensure_request_active()
        raise LiveProviderError(
            "Ensemble path: no usable drafts. "
            + (" | ".join(errors) if errors else "No providers attempted.")
        )

    ensure_caller_present()
    if deadline_exhausted():
        chosen = max(drafts, key=lambda d: _draft_heuristic_score(d["raw"]))
        return _deadline_draft_fallback(
            chosen["raw"],
            provider=chosen["provider"],
            model=chosen["model"],
            strategy="ensemble",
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

    revise_provider = _pick_strong_reviser(
        preferred=[draft_provider, critic_provider, *order],
        exclude=set(),
    )
    if revise_provider is None:
        revise_provider = draft_provider

    ensure_caller_present()
    if deadline_exhausted():
        return _deadline_draft_fallback(
            draft_raw,
            provider=draft_provider,
            model=draft_model,
            strategy="ensemble",
        )
    lit_block, lit_n = _literature_block_for_user(user)
    lit_meta = f";lit={lit_n}" if lit_n else ";lit=0"

    ensure_caller_present()
    if deadline_exhausted():
        return _deadline_draft_fallback(
            draft_raw,
            provider=draft_provider,
            model=draft_model,
            strategy="ensemble",
        )

    critic_system = (
        "You are a senior research critic for ResearchFlow Idea Analyst. "
        "Apply a Claude-level bar. Output critique JSON only — not the student reply.\n"
        + RESEARCH_QUALITY_RULES
        + "\n"
        + ADAPTIVE_COACHING
    )
    critic_user = (
        f"Original student request / context:\n{user}\n\n"
        f"{lit_block}\n\n"
        f"Ensemble-merged draft JSON (built from drafts: {draft_ids}):\n"
        f"{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        "Score the draft harshly. First: does it answer THIS student ask, or dump a "
        "generic uniqueness template? "
        "If uniqueness is in scope, write forced_novelty_claim as ONE PURE contribution "
        "sentence with ZERO LoRa/cost/edge/TinyML/battery words. "
        "List keep_points, drop_points, revision_priorities (impact order). "
        "If literature/paper/implement is in scope, require using retrieved papers "
        "(or honest search queries), gaps, datasets, and citation honesty. "
        "CRITICAL: if the draft assigns RMSE/R²/methods to a paper but those numbers "
        "are not in that paper's abstract snippet, mark it as a top revision_priority "
        "and put the invented metrics in drop_points."
    )
    try:
        critique_payload, critic_model = _call_provider(
            critic_provider, critic_system, critic_user, CRITIQUE_SCHEMA
        )
    except Exception as exc:  # noqa: BLE001
        if client_cancelled_stop(exc):
            raise
        critique_error = redact_secrets(str(exc))[:160]
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=ensemble;drafts={draft_ids};"
                f"merged={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic_failed={critique_error};fallback=merged{lit_meta}"
            ),
        )
        return draft_raw

    revise_system = (
        f"{quality_system}\n\n"
        "You are the FINAL strong reviser after ensemble merge + critique + literature "
        "retrieval. Write like Claude coaching a student: clear markdown, real tables "
        "when useful, deep WHY explanations. Answer the student's actual question — "
        "never force an unrelated uniqueness/paper template. "
        "When literature is provided, cite those titles/DOIs only. Per-paper accuracy "
        "numbers MUST come from 'Extracted metrics from abstract' lines; if (none), "
        "write 'abstract does not report <metric> — verify full text'. Include FREE "
        "DATASETS when present. Keep typical-range coaching separate from per-paper "
        "claims. Never invent RMSE onto a real DOI. Plain markdown (≤ % °C) — no LaTeX. "
        "Keep pipe tables contiguous (no blank lines between rows). "
        "Incorporate keep_points and revision_priorities; remove drop_points. "
        "Clarity for students > brevity."
    )
    ensure_caller_present()
    if deadline_exhausted():
        return _deadline_draft_fallback(
            draft_raw,
            provider=draft_provider,
            model=draft_model,
            strategy="ensemble",
        )
    revise_user = (
        f"Original student request / context:\n{user}\n\n"
        f"{lit_block}\n\n"
        f"Ensemble-merged draft JSON:\n{json.dumps(draft_raw, ensure_ascii=False)}\n\n"
        f"Critique JSON:\n{json.dumps(critique_payload, ensure_ascii=False)}\n\n"
        "Produce ONE improved final JSON matching the required student-facing schema. "
        "The reply (if present) must directly answer the student ask with adaptive "
        "markdown structure. Use retrieved literature when the ask needs prior work / "
        "refs / methods — cite only those titles/DOIs. "
        "Use Extracted metrics from abstract for per-paper numbers; if (none), say "
        "verify full text. Include free datasets when the ask needs them. "
        "Never smash tables onto one line; never blank lines between table rows; "
        "never LaTeX. Never paste instruction meta-text."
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
                f"{score}{lit_meta}"
            ),
        )
        return revised
    except Exception as exc:  # noqa: BLE001
        if client_cancelled_stop(exc):
            raise
        _set_live_meta(
            provider=f"debate:{PROVIDER_SPECS[draft_provider].label}",
            model=draft_model,
            orchestration="debate",
            roles_contributed=(
                f"strategy=ensemble;drafts={draft_ids};"
                f"merged={PROVIDER_SPECS[draft_provider].label}:{draft_model};"
                f"critic={PROVIDER_SPECS[critic_provider].label}:{critic_model};"
                f"revise_failed={redact_secrets(str(exc))[:120]};fallback=merged{lit_meta}"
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
        futures = {submit_with_context(pool, _one, p): p for p in order}
        done, pending = _wait_for_drafts(futures)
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
    # Keep drafts that already finished. A deadline must not discard them.
    ensure_caller_present()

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
        ensure_request_active()
        raise LiveProviderError(
            "Debate collect failed — no valid provider answers. "
            + (" | ".join(errors) if errors else "No providers attempted.")
        )

    if deadline_exhausted():
        best = max(usable, key=lambda d: _draft_heuristic_score(d["raw"]))
        return _deadline_draft_fallback(
            best["raw"],
            provider=best["provider"],
            model=best["model"],
            strategy="merge",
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
        if client_cancelled_stop(exc):
            raise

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
    if custom_only():
        raw, model = _call_provider("researchflow", system, user, schema_hint)
        _set_live_meta(provider="researchflow", model=model, orchestration="single")
        return raw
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
        except LiveProviderError as exc:
            if request_stopped(exc) or deadline_exhausted():
                raise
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


_STUDENT_ERROR_DETAIL = {
    "timeout": "Idea Analyst took too long. The reply was not saved. Please retry.",
    "model_unavailable": "Idea Analyst is temporarily unavailable. The reply was not saved. Please retry.",
    "unavailable": "Idea Analyst is temporarily unavailable. The reply was not saved. Please retry.",
    "rate_limit": "Idea Analyst is busy. Please retry in a moment.",
    "auth": "Idea Analyst could not reach the research model. Please retry.",
    "quota": "Idea Analyst is temporarily unavailable. Please retry.",
    "internal_error": "Idea Analyst hit an internal error. The reply was not saved. Please retry.",
    "invalid_response": "Idea Analyst returned an unreadable reply. Please retry.",
    "client_cancelled": "The request was cancelled. The reply was not saved.",
    "not_configured": "Idea Analyst is not configured.",
}


def live_http_error(exc: LiveProviderError) -> HTTPException:
    detail = redact_secrets(str(exc))
    lower = detail.lower()
    category = failure_category_safe()
    if "[client_cancelled]" in lower or category == "client_cancelled" or request_cancelled():
        status = 499
        set_failure_category("client_cancelled")
    elif "[timeout]" in lower or category == "timeout" or "deadline exhausted" in lower:
        status = 504
        set_failure_category("timeout")
    elif "[auth]" in lower or category == "auth":
        status = 502
        set_failure_category("auth")
    elif "[quota]" in lower or category == "quota":
        status = 503
        set_failure_category("quota")
    elif "[rate_limit]" in lower or category == "rate_limit":
        status = 429
        set_failure_category("rate_limit")
    elif "[model_unavailable]" in lower or category == "model_unavailable":
        status = 503
        set_failure_category("model_unavailable")
    elif "[unavailable]" in lower or category == "unavailable":
        status = 503
        set_failure_category("unavailable")
    elif "[internal_error]" in lower or category == "internal_error":
        status = 500
        set_failure_category("internal_error")
    elif "[invalid_response]" in lower or category == "invalid_response":
        status = 502
        set_failure_category("invalid_response")
    elif (
        "not configured" in lower
        or "no llm api keys" in lower
        or "requires" in lower
        or "missing" in lower
    ):
        status = 503
        set_failure_category("not_configured")
    else:
        status = 502
        if not category:
            set_failure_category("unavailable")
    public = _STUDENT_ERROR_DETAIL.get(failure_category_safe() or category, "")
    return HTTPException(status_code=status, detail=public or "Idea Analyst could not complete this reply. Please retry.")


def failure_category_safe() -> str:
    from .observability import failure_category

    return failure_category()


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
        if custom_only():
            raise live_http_error(LiveProviderError("[invalid_response] ResearchFlow model returned no output"))
        return fixture_fn()
    try:
        return validate(raw)
    except Exception as exc:
        if ai_mode() == "live":
            raise live_http_error(
                LiveProviderError(f"Live {phase} JSON failed schema validation: {exc}")
            ) from exc
        return fixture_fn()


ADAPTIVE_CHAT_SCHEMA = (
    'Shape: {"status":"ok","evidence_refs":[],"warnings":[string],"confidence":0-1,'
    '"output":{"reply":string}} . '
    "Respond with a single valid JSON object. "
    "reply must be clean GitHub-flavored markdown adapted to the user's actual request "
    "(contiguous pipe tables without blank lines between rows when comparing options). "
    "Cite ONLY retrieved verified papers/DOIs; never invent metrics, datasets, or DOIs. "
    "If no verified papers were retrieved, state that clearly instead of inventing reported numbers."
)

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
    "Adapt structure to THEIR question and domain — never a fixed section template. "
    "When literature is retrieved, cite those papers with titles/years/DOIs and do not "
    "invent other citations. Attribute RMSE/methods only from each paper's abstract "
    "snippet; otherwise say verify full text. "
    "End with at most 1 optional follow-up."
)


def run_chat_compare(req: ChatRequest) -> dict[str, Any]:
    """Run the same chat prompt on every configured provider (no first-wins)."""
    import time

    if custom_only():
        # Comparison is a legacy feature. In owned-model mode it must not spend
        # tokens on any other provider or silently return a fixture.
        started = time.perf_counter()
        out = run_chat(req)
        return {"prompt": req.user_message, "raw_idea": req.raw_idea, "missing_brands": [],
                "results": [{"provider": "researchflow", "brand": "ResearchFlow", "model": custom_model_id(),
                             "ok": True, "latency_ms": int((time.perf_counter()-started)*1000),
                             "reply": out.output.get("reply", ""), "error": None}]}

    history = "\n".join(
        f"{m.role.upper()}: {m.content}" for m in req.messages[-12:]
    )
    from .research_intent import parse_research_intent, search_context_from_intent

    compare_intent = parse_research_intent(
        req.user_message, idea=req.raw_idea or "", domain_hint=req.domain
    )
    lit_block, _lit_n = _literature_block_for_user(
        search_context_from_intent(compare_intent) or f"{req.raw_idea} {req.user_message}",
        ask_text=req.user_message,
    )
    ask_block = coaching_for_asks(req.user_message, req.raw_idea)
    user = (
        f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\n"
        f"Core research idea:\n{req.raw_idea}\n\n"
        f"Conversation so far:\n{history or '(none yet)'}\n\n"
        f"Student's latest message:\n{req.user_message}\n\n"
        f"{ask_block}\n\n"
        f"{lit_block}\n\n"
        "Answer that message helpfully and specifically. Adapt structure to THEIR ask — "
        "never a fixed uniqueness/paper template. Cite retrieved papers only; "
        "attribute metrics only from abstract snippets or say verify full text. "
        "If this is the first assistant turn, welcome the idea and invite follow-ups."
    )
    system = (
        "You are ResearchFlow Idea Analyst in ChatGPT mode: a knowledgeable research "
        "coach in a normal chat. Students should see their question and get a real "
        "answer about the idea — not a form, not a brief dump unless they ask for one.\n"
        + ADAPTIVE_COACHING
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
        futs = [submit_with_context(pool, _one, p) for p in order]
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


def _call_routed_json(
    tier: Literal["fast", "balanced", "strong"],
    system: str,
    user: str,
    schema_hint: str,
    *,
    exclude_providers: set[str] | None = None,
    timeout_cap: float | None = None,
) -> tuple[dict[str, Any], ProviderId, str]:
    """Select the healthiest, capability-matched provider for `tier` with bounded failover."""
    from .provider_router import get_router

    if custom_only():
        if not custom_configured():
            raise LiveProviderError("[not_configured] ResearchFlow checkpoint endpoint not configured")
        if exclude_providers and "researchflow" in exclude_providers:
            raise LiveProviderError("[model_unavailable] ResearchFlow checkpoint excluded")
        raw, model = _call_provider("researchflow", system, user, schema_hint, timeout_cap=timeout_cap)
        return raw, "researchflow", model
    configured = list(live_cascade_order())
    if not configured:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured."
        )
    ranked = get_router().rank_providers(
        configured,
        _models_to_try,
        tier=tier,
        exclude=exclude_providers,
    )
    if not ranked:
        ranked = [p for p in configured if not exclude_providers or p not in exclude_providers]
    if not ranked:
        raise LiveProviderError("[model_unavailable] No healthy providers available for tier.")

    errors: list[str] = []
    pin = pinned_provider() is not None
    # One bounded outer backoff pass when every candidate reports rate_limit.
    for wave in range(2):
        wave_categories: list[str] = []
        for provider in ranked:
            ensure_request_active()
            try:
                raw, model = _call_provider(
                    provider,  # type: ignore[arg-type]
                    system,
                    user,
                    schema_hint,
                    timeout_cap=timeout_cap,
                )
                return raw, provider, model  # type: ignore[return-value]
            except LiveProviderError as exc:
                err_str = str(exc)
                errors.append(err_str)
                if "[rate_limit]" in err_str.lower():
                    wave_categories.append("rate_limit")
                else:
                    wave_categories.append("other")
                if pin or request_stopped(exc) or deadline_exhausted():
                    raise LiveProviderError(
                        "All routed live providers failed. "
                        + (" | ".join(errors) if errors else "No providers attempted.")
                    ) from exc
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{provider}: {redact_secrets(str(exc))}")
                wave_categories.append("other")
                if deadline_exhausted():
                    break
        rem = remaining_budget_sec()
        if (
            wave == 0
            and wave_categories
            and all(c == "rate_limit" for c in wave_categories)
            and (rem is None or rem >= 20.0)
            and not request_cancelled()
        ):
            time.sleep(1.5)
            continue
        break
    raise LiveProviderError(
        "All routed live providers failed. "
        + (" | ".join(errors) if errors else "No providers attempted.")
    )


def _adaptive_fixture_reply(req: ChatRequest, plan: Any, evidence: Any) -> str:
    """Plan-aware deterministic reply for fixture mode and offline tests."""
    u = plan.understanding
    mode = plan.response_mode
    if mode == "conversational":
        return (
            "Hi! I'm ResearchFlow Idea Analyst. Tell me what you're curious about — "
            "a rough research idea, a paper you're comparing, a dataset question, or "
            "constraints like time and compute — and we'll shape it together."
        )
    if mode == "collaborative_clarification":
        qs = "\n".join(f"- {q}" for q in (u.clarification_questions or [
            "Which field or problem area interests you most?",
            "What constraints apply (timeline, compute/hardware, data access)?",
        ])[:2])
        return (
            "I'd love to help, and I want to avoid guessing the wrong direction for you.\n\n"
            f"A quick starting point:\n{qs}\n\n"
            "Even a rough one-line answer is enough for me to suggest realistic directions, "
            "baselines, and evaluation plans."
        )
    if mode == "exploratory_ideas":
        if not u.domain_specified:
            return (
                "Because you haven't picked a domain yet, here are 4 diverse, feasible candidate directions "
                "across different problem families (these are **promising candidate directions**, not verified "
                "novelty claims — prior work must be checked once you pick one):\n\n"
                "### 1. Software Reliability — Automated Test Flakiness Triage\n"
                "- **Testable hypothesis:** Lightweight execution-trace features may predict flaky CI test failures better than a simple rerun-frequency rule.\n"
                "- **Baseline vs improvement:** Compare failure-rate threshold against a compact tabular classifier.\n"
                "- **Evaluation metric:** Precision/recall and PR-AUC (plain accuracy is misleading because most tests are stable).\n"
                "- **Data & feasibility:** Mine public open-source CI logs; laptop-friendly and low compute.\n\n"
                "### 2. Document / NLP — Domain-Specific Error Detection in Extracted Tables\n"
                "- **Testable hypothesis:** Structural consistency checks combined with a small language model may reduce silent parsing errors relative to heuristic parsers alone.\n"
                "- **Baseline vs improvement:** Compare rule-based extractor vs rule + verifier pipeline on a held-out document split.\n"
                "- **Evaluation metric:** Field-level F1 and exact-match error rate rather than overall accuracy.\n"
                "- **Data & feasibility:** Public document benchmarks or manually audited open PDFs; modest compute.\n\n"
                "### 3. Time-Series / Energy — Building-Level Short-Term Load Forecasting\n"
                "- **Testable hypothesis:** Calendar and weather-aware residual models may improve generalization to unseen weeks over seasonal naive persistence.\n"
                "- **Baseline vs improvement:** Compare seasonal naive forecast against regularized regression or gradient boosting on time-blocked splits.\n"
                "- **Evaluation metric:** MAE and RMSE in energy units (not classification accuracy) plus peak-hour error.\n"
                "- **Data & feasibility:** Open smart-meter archives; runs easily on a standard laptop.\n\n"
                "### 4. Computer Vision — Robustness Under Real-World Distribution Shift\n"
                "- **Testable hypothesis:** Simple data-centric augmentation or calibration checks may improve out-of-distribution reliability more than increasing model size.\n"
                "- **Baseline vs improvement:** Compare a standard pretrained baseline against a calibration-aware training protocol evaluated on shifted splits.\n"
                "- **Evaluation metric:** Calibration error (ECE), macro-F1, and worst-group performance alongside accuracy.\n"
                "- **Data & feasibility:** Public benchmark splits with existing corruption/shift sets; free notebook GPU suffices for small models.\n\n"
                "No improvement percentage is promised before running fair comparisons against a baseline.\n\n"
                "To narrow this down:\n"
                "1. Which broad area interests you most (or another field entirely)?\n"
                "2. What constraints apply (time left, laptop vs GPU, solo vs team)?"
            )
        theme = u.research_domain or u.scientific_topic or "your theme"
        return (
            f"Since **{theme}** is still broad, here are 3 distinct candidate directions to consider "
            "(these are **promising candidate directions**, not verified novelty claims):\n\n"
            f"### 1. Robust Baseline & Error Analysis in {theme}\n"
            "- Compare a simple interpretable baseline against one stronger model using a held-out split that reflects real deployment, focusing on failure modes rather than headline accuracy alone.\n\n"
            f"### 2. Data Quality & Generalization Study in {theme}\n"
            "- Test how label noise, missingness, or distribution shift affects evaluation validity, and measure improvement using task-appropriate metrics (e.g., macro-F1, MAE/RMSE, or calibration error).\n\n"
            f"### 3. Resource-Constrained Feasibility Study in {theme}\n"
            "- Evaluate compute/latency/data-efficiency trade-offs against an unoptimized baseline on reproducible benchmarks.\n\n"
            "Which angle fits your timeline, available data, and tools best?"
        )
    # focused_answer or evidence_grounded
    topic = u.scientific_topic or (req.raw_idea or "").strip()[:120] or "your request"
    if evidence.retrieval_executed and evidence.papers:
        lines = [
            f"Here is an evidence-grounded starting point for **{topic}** using the "
            f"{len(evidence.papers)} verified relevant paper(s) retrieved:"
        ]
        for p in evidence.papers[:5]:
            doi_bit = f" (https://doi.org/{p.doi})" if p.doi else ""
            if p.extracted_results:
                m = p.extracted_results[0]
                metric_note = f"{m.get('method', 'unknown')}: {m.get('metric')} = {m.get('value')}"
            else:
                metric_note = "no quantitative metric extracted from abstract — verify full text"
            lines.append(f"- **{p.title}** ({p.year or 'n/a'}){doi_bit} — {metric_note}")
        lines.append(
            "\nNote: compare numbers only when datasets, protocols, and metrics are compatible. "
            "Missing abstract metrics require full-text verification and do not imply a research gap."
        )
        return "\n".join(lines)
    if evidence.retrieval_executed and not evidence.papers:
        return (
            f"On **{topic}**: no candidate papers passed strict relevance verification for this query, "
            "so I won't cite unrelated literature or invent benchmarks.\n\n"
            "You can still define a solid study by stating: (1) a clear testable hypothesis, "
            "(2) a simple baseline, (3) an evaluation metric matched to the task (not blindly accuracy), "
            "and (4) a held-out validation split."
        )
    constraints_note = (
        f" Keeping your constraints in mind ({'; '.join(u.explicit_constraints)})."
        if u.explicit_constraints
        else ""
    )
    return (
        f"Here's a focused take on **{topic}**.{constraints_note}\n\n"
        "Start by making the decision criteria concrete: define the task, pick a simple baseline "
        "to compare against, choose a metric that matches the actual cost of errors, and validate "
        "on a split that reflects how the solution would be tested in practice. Share any extra "
        "constraints or target outputs and I can go deeper."
    )


def _retrieve_evidence_for_plan(plan: Any) -> Any:
    """Execute universal retrieval ONLY when the ExecutionPlan warrants it."""
    from .academic_hooks import search_literature_candidates
    from .retrieval_intelligence import (
        EvidencePackage,
        build_scientific_queries,
        filter_and_package_evidence,
    )

    if not plan.run_literature_retrieval or not plan.understanding.domain_specified:
        status = (
            "skipped_no_topic"
            if not plan.understanding.domain_specified
            else "not_required"
        )
        return EvidencePackage(
            retrieval_executed=False,
            retrieval_status=status,
            queries_used=[],
            evidence_summary_note="Skipped retrieval: no concrete scientific topic or unnecessary for turn.",
            # Published claims remain subject to publication integrity even
            # when explicit retrieval is skipped. An empty allowlist is not
            # authorization to assert findings from a model's memory.
            published_only=True,
        )
    queries = build_scientific_queries(plan)
    if not queries:
        return EvidencePackage(
            retrieval_executed=False,
            retrieval_status="skipped_no_topic",
            queries_used=[],
            evidence_summary_note="Skipped retrieval: no substantive scientific query terms.",
            published_only=True,
        )
    limit = int(os.getenv("LITERATURE_RETRIEVAL_LIMIT", "8") or "8")
    raw_papers, failures = search_literature_candidates(queries, limit=limit)

    rerank_fn = None
    rem = remaining_budget_sec()
    if (
        not custom_only()
        and ai_mode() == "live"
        and len(raw_papers) >= 3
        and (rem is None or rem >= 30.0)
        and live_cascade_order()
    ):
        def _rerank_call(sys_p: str, usr_p: str, schema_h: str) -> dict[str, Any]:
            raw, _prov, _mod = _call_routed_json(
                "fast", sys_p, usr_p, schema_h, timeout_cap=18.0
            )
            return raw

        rerank_fn = _rerank_call

    return filter_and_package_evidence(
        raw_papers,
        plan,
        queries_used=queries,
        provider_failures=failures,
        rerank_llm_call=rerank_fn,
        max_papers=limit,
        require_published=True,
    )


def _evidence_to_legacy_papers(evidence: Any) -> list[dict[str, Any]]:
    """Convert verified EvaluatedPaper objects to dicts compatible with render.py."""
    from .evidence import ExtractedResult, PaperEvidence

    out: list[dict[str, Any]] = []
    for p in evidence.papers:
        results = [
            ExtractedResult.model_validate(r)
            for r in (p.extracted_results or [])
            if isinstance(r, dict)
        ]
        ev = PaperEvidence(
            source_id=p.source_id,
            title=p.title,
            methods=list(p.extracted_methods),
            datasets=[],
            results=results,
            limitations=list(p.stated_limitations),
            findings=[],
        )
        out.append(
            {
                "title": p.title,
                "doi": p.doi or "",
                "year": p.year or "",
                "url": p.url or "",
                "abstract": p.abstract,
                "topic_relevant": True,
                "evidence_status": p.evidence_status if evidence.published_only else "accepted",
                "publication_status": p.publication_status,
                "license_status": p.license_status,
                "retraction_status": p.retraction_status,
                "relevance_type": p.relevance_type,
                "_evidence": ev,
            }
        )
    return out


def _run_universal_chat(req: ChatRequest) -> ChatOutput:
    """Stage 5.3 Universal Research Intelligence chat pipeline."""
    from .adaptive_prompts import build_adaptive_prompts
    from .conversation_memory import (
        build_conversation_memory,
        format_conversation_memory_for_prompt,
        resolve_references,
    )
    from .provider_router import get_router
    from .render import apply_deterministic_facts, remember_intent, remember_papers, reset_turn
    from .response_verifier import verify_and_repair
    from .published_response import publication_attribution_issues
    from .semantic_planner import plan_request, plan_telemetry, plan_to_compat_intent

    reset_turn()
    # Standalone, explicitly bound calculations must not depend on a model
    # draft, retrieved source text, or stale conversation operands.
    from .research_math import (
        parse_standalone, recognize_calculation_request, unsupported_standalone_clarification,
    )

    math_result = parse_standalone(req.user_message)
    if math_result is None:
        math_result = unsupported_standalone_clarification(req.user_message)
    unrouted_math = math_result is None and recognize_calculation_request(req.user_message) is not None
    if math_result is not None:
        if ai_mode() == "live":
            _set_live_meta(
                provider="researchflow-local",
                model="not_used",
                orchestration="deterministic:research_math",
            )
            _current_live_meta()["answer_source"] = "deterministic_research_math"
        return ChatOutput(
            status="ok" if math_result.status in ("computed", "undefined") else "needs_input",
            evidence_refs=[],
            warnings=[
                "Computed or declined from explicit current-turn inputs only. No model, external sources, or independent scientific review were used.",
                "Unsupported wording or compound research requests do not qualify for this calculator.",
            ],
            confidence=0.5,
            output={"reply": math_result.reply, "calculation_status": math_result.status,
                    "calculation_operation": math_result.operation},
        )
    # An explicit sufficiency question about correlation/observational evidence
    # can be answered without a model. Never route a compound task, a request
    # involving identification assumptions, or a negated question here.
    from .source_claim_scope import (extract_source_question, is_causal_support_question,
                                     causal_assessment_reply, assess_natural_study_design)
    supplied_scope = extract_source_question(req.user_message)
    natural_design = assess_natural_study_design(req.user_message)
    causal_scope = ((supplied_scope is not None and supplied_scope.kind == "causal_support")
                    or is_causal_support_question(req.user_message) or natural_design is not None)
    if causal_scope:
        if ai_mode() == "live":
            _set_live_meta(provider="researchflow-local", model="not_used",
                           orchestration="deterministic:causal_sufficiency")
            _current_live_meta()["answer_source"] = "bounded_causal_sufficiency"
        return ChatOutput(status="ok", evidence_refs=[], confidence=0.5,
            warnings=["This assesses the stated design or association only; no source or causal assumptions were independently verified."],
            output={"reply": natural_design.reply if natural_design else causal_assessment_reply(), "evidence_assessment": "not_justified_from_stated_design",
                    **({"study_design": natural_design.design} if natural_design else {})})
    # Explicit single-source factual asks use a dedicated extractive contract,
    # not a full research generation prompt. The model can select an immutable
    # passage ID, never author the displayed evidence or expand retrieval scope.
    if supplied_scope is not None and supplied_scope.kind in ("exact_numeric", "specific_fact"):
        from .source_span_grounding import (
            source_candidates, selection_prompts, selected_span, span_reply,
        )
        candidates = source_candidates(supplied_scope)
        selected = None
        provider_label, model_label = "researchflow-local", "not_used"
        attempted = False
        generation_failed = False
        if candidates and ai_mode() == "live":
            sys_p, usr_p, schema_h = selection_prompts(supplied_scope, candidates)
            attempted = True
            try:
                raw, actual_provider, actual_model = _call_routed_json("balanced", sys_p, usr_p, schema_h)
                provider_label, model_label = PROVIDER_SPECS[actual_provider].label, actual_model
                selected = selected_span(raw, candidates)
            except LiveProviderError:
                generation_failed = True
                provider_label, model_label = "researchflow", "unavailable"
        if ai_mode() == "live":
            _set_live_meta(provider=provider_label, model=model_label,
                           orchestration="bounded:source_span_selection")
            _current_live_meta()["answer_source"] = "bounded_source_span_selection"
        warnings = ["Only a candidate literal source quotation or scoped abstention is returned; the requested result was not independently verified."]
        if generation_failed:
            warnings.append("Source-selection generation was unavailable; no result is certified.")
        return ChatOutput(
            status="ok" if selected is not None else "needs_input",
            evidence_refs=[],  # user-supplied source metadata is not independently verified
            warnings=warnings, confidence=0.5,
            output={
                "reply": span_reply(supplied_scope, selected),
                "evidence_assessment": "candidate_quote_only" if selected is not None else "unverified",
                "source_selection_attempted": attempted,
            },
        )
    # Index the COMPLETE persisted conversation before slicing the recent window
    # so older candidate lists, decisions, and constraints are never silently lost.
    full_history_dicts = [
        {"role": m.role, "content": m.content}
        for m in req.messages
        if (m.content or "").strip()
    ]
    from .topic_scope import active_topic_history
    active_history, epoch_seed, _ = active_topic_history(full_history_dicts, req.user_message)
    history_dicts = active_history[-12:]
    active_idea = epoch_seed or req.raw_idea or ""
    active_domain = None if epoch_seed else req.domain
    active_title = None if epoch_seed else req.project_title
    conv_memory = build_conversation_memory(
        full_history_dicts, req.user_message, recent_window=12
    )
    ref_resolution = resolve_references(req.user_message, conv_memory)
    memory_block = format_conversation_memory_for_prompt(conv_memory, ref_resolution)

    # 1. Universal semantic understanding & dynamic execution planning.
    # Quota-safe default: run the deterministic planner first (0 LLM calls, <2ms).
    # Invoke the LLM planner ONLY when multilingual input or ambiguous phrasing
    # genuinely benefits from semantic disambiguation (or UNIVERSAL_LLM_PLANNER=always).
    from .semantic_planner import build_deterministic_plan

    resolved_ent_labels = (
        [e.label for e in ref_resolution.resolved_entities[:12]]
        if ref_resolution.resolved and ref_resolution.resolved_entities
        else None
    )
    resolved_op = (
        ref_resolution.operation
        if ref_resolution.resolved and ref_resolution.operation not in ("none", "topic_change")
        else None
    )

    det_plan = build_deterministic_plan(
        req.user_message,
        raw_idea=active_idea,
        history=full_history_dicts,
        domain_hint=active_domain,
        project_title=active_title,
        resolved_entities=resolved_ent_labels,
        resolved_operation=resolved_op,
    )
    llm_planner_policy = os.getenv("UNIVERSAL_LLM_PLANNER", "auto").strip().lower()
    needs_llm_planner = (
        llm_planner_policy == "always"
        or (
            llm_planner_policy != "off"
            and (
                det_plan.understanding.language != "en"
                or (det_plan.understanding.ambiguity_level == "medium" and len(req.user_message.split()) >= 5)
            )
        )
    )
    planner_llm = None
    rem = remaining_budget_sec()
    if not custom_only() and needs_llm_planner and ai_mode() == "live" and live_cascade_order() and (rem is None or rem >= 15.0):
        def _planner_call(sys_p: str, usr_p: str, schema_h: str) -> dict[str, Any]:
            raw, _prov, _mod = _call_routed_json(
                "fast", sys_p, usr_p, schema_h, timeout_cap=18.0
            )
            return raw

        planner_llm = _planner_call

    plan = (
        plan_request(
            user_message=req.user_message,
            raw_idea=active_idea,
            history=full_history_dicts,
            domain_hint=active_domain,
            project_title=active_title,
            resolved_entities=resolved_ent_labels,
            resolved_operation=resolved_op,
            llm_call=planner_llm,
        )
        if planner_llm is not None
        else det_plan
    )
    # Synchronize full-history ConversationMemory into the ExecutionPlan so
    # older constraints and exact document-ordered entities survive slicing.
    if ref_resolution.resolved and ref_resolution.resolved_entities:
        cs = plan.understanding.conversation_state
        cs.referenced_entities = [e.label for e in ref_resolution.resolved_entities[:15]]
        cs.selection_lock = True
        if ref_resolution.operation not in ("none", "topic_change"):
            cs.conversation_operation = ref_resolution.operation  # type: ignore[assignment]
        cs.is_follow_up = True
        cs.references_prior_turn = True
    elif ref_resolution.ambiguous and ref_resolution.clarification_question:
        plan.understanding.clarification_needed = True
        plan.understanding.clarification_questions = [ref_resolution.clarification_question]
    if not plan.understanding.budget and conv_memory.retained_budget:
        plan.understanding.budget = conv_memory.retained_budget
    if not plan.understanding.timeline and conv_memory.retained_timeline:
        plan.understanding.timeline = conv_memory.retained_timeline
    for rc in conv_memory.retained_constraints:
        if rc not in plan.understanding.explicit_constraints:
            plan.understanding.explicit_constraints.append(rc)

    compat_intent = plan_to_compat_intent(plan)
    remember_intent(compat_intent)

    # 2. Universal retrieval intelligence (ONLY when ExecutionPlan warrants it).
    from .dataset_intelligence import (format_datasets_for_prompt, retrieve_dataset_records,
        render_catalog_records, scrub_unconfirmed_dataset_links)

    evidence = _retrieve_evidence_for_plan(plan)
    # A compact evidence-plus-experiment task can use a two-part typed
    # projection. Never display the model's free-form published claims.
    from .evidence_workflow import (
        eligible_workflow, candidate_spans, workflow_selection_prompts,
        selected_workflow_span, workflow_plan_prompts, workflow_payload, render_workflow,
    )
    if eligible_workflow(plan, req.user_message) and ai_mode() == "live":
        spans = candidate_spans(evidence, plan)
        selected = None
        raw_proposal = None
        provider_label, model_label = "researchflow-local", "not_used"
        warnings = [
            "The quoted source passage is literal catalog text; its scientific interpretation and the proposed experiment were not independently verified."
        ]
        # Independent source selection uses the adapter's trained reply-string
        # contract. No model-generated paper claim is emitted as evidence.
        if spans:
            sys_p, usr_p, schema_h = workflow_selection_prompts(req.user_message, plan, spans)
            try:
                raw_selection, proc_provider, proc_model = _call_routed_json(
                    plan.model_tier, sys_p, usr_p, schema_h)
                provider_label, model_label = PROVIDER_SPECS[proc_provider].label, proc_model
                selected = selected_workflow_span(raw_selection, spans)
            except LiveProviderError as exc:
                if request_stopped(exc):
                    raise live_http_error(exc) from exc
                warnings.append("Evidence selection was unavailable; no finding is certified.")
        # Preserve the source even if the separately generated plan fails.
        rem_workflow = remaining_budget_sec()
        if rem_workflow is None or rem_workflow >= 10.0:
            sys_p, usr_p, schema_h = workflow_plan_prompts(req.user_message, plan, selected)
            try:
                raw_proposal, proc_provider, proc_model = _call_routed_json(
                    plan.model_tier, sys_p, usr_p, schema_h)
                provider_label, model_label = PROVIDER_SPECS[proc_provider].label, proc_model
            except LiveProviderError as exc:
                if request_stopped(exc):
                    raise live_http_error(exc) from exc
                warnings.append("The proposed follow-up could not be completed within the available model service.")
        raw_workflow = workflow_payload(selected, raw_proposal)
        projected, refs, complete = render_workflow(raw_workflow, req.user_message, spans)
        _set_live_meta(provider=provider_label, model=model_label,
                       orchestration="bounded:evidence_workflow")
        _current_live_meta()["answer_source"] = "bounded_evidence_workflow_projection"
        return ChatOutput(status="ok" if complete else "needs_input", evidence_refs=refs,
                          confidence=0.5, warnings=warnings,
                          output={"reply": projected, "evidence_assessment": "candidate_quote_only" if refs else "unverified",
                                  "workflow_contract_complete": complete})
    legacy_papers = _evidence_to_legacy_papers(evidence) if (plan.include_literature_table and evidence.papers) else []
    remember_papers(
        legacy_papers,
        rejected_dois=evidence.rejected_dois,
        allowed_dois=evidence.allowed_dois,
    )

    dataset_block = ""
    ds_pkg = None
    if plan.include_dataset_sources and plan.understanding.domain_specified and ai_mode() == "live":
        ds_pkg = retrieve_dataset_records(plan)
        dataset_block = format_datasets_for_prompt(ds_pkg)
        # The universal pipeline renders actual records (or an honest empty
        # result), not the legacy seven-portal filler section.
        if ds_pkg.retrieval_executed:
            compat_intent = compat_intent.model_copy(update={
                "requested_sections":[s for s in compat_intent.requested_sections if s != "datasets"]
            })

    # 3. Adaptive prompt synthesis (no forced domain checklists or rigid templates).
    sys_prompt, usr_prompt = build_adaptive_prompts(
        plan=plan,
        evidence=evidence,
        user_message=req.user_message,
        raw_idea=active_idea,
        project_title=active_title,
        domain_hint=active_domain,
        history=history_dicts,
        dataset_block=dataset_block,
        memory_block=memory_block,
    )

    # 4. Minimum-sufficient generation via capability-aware free-provider router.
    if ai_mode() == "fixture":
        reply_text = _adaptive_fixture_reply(req, plan, evidence)
        gen_provider = "fixture"
        gen_model = "deterministic"
        orch_label = "fixture"
        raw_payload: dict[str, Any] = {
            "status": "ok",
            "evidence_refs": list(evidence.allowed_dois),
            "warnings": (
                ["Candidate ideas only — verify prior work after selecting a direction."]
                if plan.response_mode == "exploratory_ideas"
                else []
            ),
            "confidence": 0.6,
            "output": {"reply": reply_text},
        }
    else:
        try:
            configured = live_cascade_order()
            # Free-tier quota protection: do NOT fan out to all 4 providers on
            # every complex turn unless UNIVERSAL_ALLOW_MULTI_DRAFT=1 is explicitly set.
            # Deterministic P0/Stage 5.4 verification gates run unconditionally on
            # every single-provider response and repair pass.
            allow_multi_draft = os.getenv("UNIVERSAL_ALLOW_MULTI_DRAFT", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            if (
                allow_multi_draft
                and plan.use_multi_draft
                and orchestration_mode() == "debate"
                and len(configured) >= 2
                and (remaining_budget_sec() is None or (remaining_budget_sec() or 0.0) >= 60.0)
            ):
                raw_payload = _llm_json_debate(sys_prompt, usr_prompt, CHAT_SCHEMA)
                gen_provider = str(_current_live_meta().get("provider") or "debate").replace("debate:", "")
                gen_model = str(_current_live_meta().get("model") or "unknown")
                orch_label = "universal:debate"
            else:
                raw_payload, gen_provider_id, gen_model = _call_routed_json(
                    plan.model_tier,
                    sys_prompt,
                    usr_prompt,
                    ADAPTIVE_CHAT_SCHEMA,
                )
                gen_provider = PROVIDER_SPECS[gen_provider_id].label
                orch_label = f"universal:{plan.model_tier}"
        except LiveProviderError as exc:
            raise live_http_error(exc) from exc

        if not isinstance(raw_payload, dict):
            raise live_http_error(LiveProviderError("[invalid_response] Non-object chat payload"))
        out_obj = raw_payload.get("output")
        reply_text = str(out_obj.get("reply") or "") if isinstance(out_obj, dict) else ""

    # Independently computed standalone comparisons replace the draft's arithmetic
    # with a bounded, complete deterministic answer. The actual model was called;
    # disclose the replacement and do not fabricate model-review status.
    from .task_scope import standalone_comparison, local_task, grouped_observation, group_isolation_explicit, group_protocol_anchor, ungrounded_dataset_directive, integrity_plan_anchor
    from .comparison_math import parse_comparison, render_comparison
    computed_reply = False
    group_anchor_added = False
    integrity_draft_replaced = False
    scoped_answer = None
    if standalone_comparison(req.user_message):
        calculation = parse_comparison(req.user_message)
        if calculation:
            reply_text = render_comparison(calculation)
            computed_reply = True
    # Owned SFT checkpoint has no independent semantic reviewer. Do not combine
    # a guaranteed procedural constraint with a contradictory unreviewed draft.
    from .scoped_answer import bounded_owned_answer
    if custom_only() and not computed_reply:
        scoped_answer = bounded_owned_answer(req.user_message,
            timeline=plan.understanding.timeline,budget=plan.understanding.budget)
    if scoped_answer:
        reply_text = scoped_answer.reply
    group = grouped_observation(req.user_message)
    if not scoped_answer and group and not group_isolation_explicit(reply_text, group):
        reply_text = group_protocol_anchor(group) + "\n\n" + reply_text
        group_anchor_added = True
    if not scoped_answer and local_task(req.user_message) == "integrity_planning" and ungrounded_dataset_directive(
            reply_text, req.user_message + "\n" + active_idea + "\n" + json.dumps(history_dicts,ensure_ascii=False)):
        # A named record may be real, but task fit has not been established.
        # Return a transparent conditional plan instead of the ungrounded draft.
        reply_text = integrity_plan_anchor()
        integrity_draft_replaced = True
    # A timeline constraint informs the user's experiment design, not a generic
    # appended checklist that falsely implies papers or data were collected.
    if local_task(req.user_message) in ("grouped_validation", "integrity_planning"):
        compat_intent = compat_intent.model_copy(update={"requested_sections":[
            section for section in compat_intent.requested_sections if section != "timeline"]})

    # 5. Deterministic fact rendering ONLY for sections approved by the ExecutionPlan
    # and strictly bounded by the accepted/rejected evidence lifecycle.
    # Never append boilerplate timeline/dataset blocks while still asking for clarification.
    # Check generated source claims before the legacy renderer can strip an
    # invalid DOI or a rejected line (which would hide the original violation
    # from the final verifier). Bounded repair can still fix the original text.
    raw_source_issues = publication_attribution_issues(reply_text, evidence)
    if not raw_source_issues and plan.response_mode != "collaborative_clarification" and (
        (plan.include_literature_table and legacy_papers)
        or plan.include_dataset_sources
        or plan.include_timeline
    ):
        reply_text = apply_deterministic_facts(
            reply_text,
            compat_intent,
            legacy_papers,
            rejected_dois=set(evidence.rejected_dois),
            allowed_dois=set(evidence.allowed_dois),
        )
    reply_text = _normalize_student_markdown(reply_text)

    # 6. Independent response quality verification (+ at most 1 bounded targeted repair).
    verifier_llm = None
    verifier_provider_label = ""
    repair_llm = None
    if ai_mode() == "live" and live_cascade_order():
        rem_v = remaining_budget_sec()
        if not custom_only() and plan.use_independent_verifier and (rem_v is None or rem_v >= 28.0):
            # Prefer a DIFFERENT provider than the generator for independence.
            alt_providers = get_router().rank_providers(
                list(live_cascade_order()),
                _models_to_try,
                tier="fast",
                exclude={gen_provider} if len(live_cascade_order()) > 1 else None,
            )
            verifier_provider_label = alt_providers[0] if alt_providers else gen_provider

            def _verifier_call(sys_p: str, usr_p: str, schema_h: str) -> dict[str, Any]:
                excl = {gen_provider} if len(live_cascade_order()) > 1 else None
                raw_v, _pv, _mv = _call_routed_json(
                    "fast",
                    sys_p,
                    usr_p,
                    schema_h,
                    exclude_providers=excl,
                    timeout_cap=18.0,
                )
                return raw_v

            verifier_llm = _verifier_call

        # A 35-second repair call is unsuitable for the unvalidated single-T4
        # checkpoint: it can outlive its HTTP request and block the next turn.
        # Deterministic checking/sanitization remains enabled.
        if not custom_only() and (rem_v is None or rem_v >= 22.0):
            def _repair_call(sys_p: str, usr_p: str, _schema_h: str) -> str:
                raw_r, _pr, _mr = _call_routed_json(
                    plan.model_tier,
                    sys_p,
                    usr_p,
                    ADAPTIVE_CHAT_SCHEMA,
                    timeout_cap=35.0,
                )
                if isinstance(raw_r, dict) and isinstance(raw_r.get("output"), dict):
                    return str(raw_r["output"].get("reply") or "")
                return ""

            repair_llm = _repair_call

    verified_reply, v_report = verify_and_repair(
        reply=reply_text,
        user_message=req.user_message,
        plan=plan,
        evidence=evidence,
        verifier_llm_call=verifier_llm,
        verifier_provider_label=verifier_provider_label,
        repair_llm_call=repair_llm,
        context=("" if plan.understanding.conversation_state.stale_context_discarded else
                 memory_block + "\nRECENT MESSAGES:\n" + json.dumps(history_dicts, ensure_ascii=False)),
    )
    verified_reply = _normalize_student_markdown(verified_reply)
    omitted_dataset_links = 0
    if ds_pkg is not None and ds_pkg.retrieval_executed:
        verified_reply, omitted_dataset_links = scrub_unconfirmed_dataset_links(verified_reply, ds_pkg)
        catalog = render_catalog_records(ds_pkg)
        if catalog:
            verified_reply = (verified_reply + "\n\n" + catalog).strip()

    # Preserve verified evidence DOIs only (never invent evidence_refs).
    warnings = list(raw_payload.get("warnings") or []) if isinstance(raw_payload.get("warnings"), list) else []
    review_warnings = []
    if unrouted_math:
        warning = "This request includes a calculation outside the verified calculator format. Any numerical calculation in the model reply is unverified; provide explicit inputs to the calculator separately."
        review_warnings.append(warning)
        # The warning travels with prose even on clients that do not display
        # separate warning metadata. Preserve other requested research work.
        verified_reply = "**Calculation not verified:** " + warning + "\n\n" + verified_reply
    if scoped_answer:
        warnings = []
        review_warnings.append(scoped_answer.warning)
    if computed_reply:
        warnings = []  # model draft was superseded, not the returned answer
        review_warnings.append("Numerical answer computed from the supplied counts independently of the model draft; not independent model review.")
    if integrity_draft_replaced:
        warnings = []
        review_warnings.append("A specific dataset recommendation was not grounded in the supplied task. Returned a conditional planning scaffold instead; actual dataset suitability remains unverified.")
    if group_anchor_added:
        review_warnings.append("The draft did not explicitly establish individual-source isolation. Follow the validation requirement above; check model suggestions for conflicts.")
    if omitted_dataset_links:
        review_warnings.append("Unconfirmed dataset record links were omitted; inspect the returned catalog metadata.")
    if not v_report.passed:
        review_warnings.append("The final answer has not passed all applicable integrity checks; verify before relying on it.")
    if v_report.model_review_status == "unavailable":
        review_warnings.append("Independent model review was unavailable; the response is not independently verified.")
    elif v_report.model_review_status == "stale_after_edit":
        review_warnings.append("Response was edited after model review; the final version has not been independently reviewed.")
    if v_report.repaired:
        review_warnings.append("Response was automatically refined; this does not establish factual correctness.")
    if v_report.numeric_status == "unverified":
        review_warnings.append("Explicit numerical results could not be fully checked by the arithmetic verifier.")
    if any(i.code == "phantom_source_reference" for i in v_report.issues):
        review_warnings.append("The model referred to source material not supplied or retrieved. That attribution is unsupported.")
    if v_report.context_review_spans and (plan.direct_diagnostic or plan.understanding.conversation_state.is_follow_up) and v_report.model_review_status != "reviewed":
        review_warnings.append("The answer introduces terms not found in the supplied context; verify any asserted facts.")
    # Put integrity warnings first so generator-supplied warnings cannot hide them.
    warnings = review_warnings + warnings
    final_payload: dict[str, Any] = {
        "status": "ok" if computed_reply or integrity_draft_replaced or scoped_answer else (raw_payload.get("status") if raw_payload.get("status") in ("ok", "needs_input", "failed") else "ok"),
        "evidence_refs": list(evidence.allowed_dois),
        "warnings": [str(w) for w in warnings[:6]],
        "confidence": 0.5 if (scoped_answer or computed_reply or integrity_draft_replaced or unrouted_math or not v_report.passed) else (
            float(raw_payload.get("confidence", 0.6))
            if isinstance(raw_payload.get("confidence"), (int, float)) else 0.6),
        "output": {"reply": verified_reply},
    }

    # Safe, non-sensitive telemetry (no private reasoning traces).
    tele = plan_telemetry(plan)
    router_snap = get_router().health_snapshot()
    roles_info = (
        f"planner={tele['planner_source']};mode={tele['response_mode']};"
        f"op={plan.understanding.conversation_state.conversation_operation};"
        f"lock={plan.understanding.conversation_state.selection_lock};"
        f"tier={tele['model_tier']};domain_specified={tele['domain_specified']};"
        f"retrieval={evidence.retrieval_executed};retrieval_status={evidence.retrieval_status};"
        f"kept={len(evidence.papers)};"
        f"rejected={evidence.rejected_count};reranked={evidence.reranker_used};"
        f"verified={v_report.passed};severity={v_report.severity};"
        f"issues={len(v_report.issues)};repaired={v_report.repaired};"
        f"sanitized={v_report.sanitized};model_check={v_report.model_check_used};"
        f"open_circuits={router_snap['open_circuit_count']}"
    )
    if ai_mode() == "live":
        _set_live_meta(
            provider=gen_provider,
            model=gen_model,
            orchestration=orch_label,
            roles_contributed=roles_info,
        )

    if ai_mode() == "live":
        _current_live_meta()["answer_source"] = (
            scoped_answer.source if scoped_answer else "deterministic_comparison" if computed_reply else
            "deterministic_integrity_plan" if integrity_draft_replaced else
            "model_draft_with_group_anchor" if group_anchor_added else "model_draft_verified_pipeline"
        )

    return _run_with_validate(
        final_payload,
        ChatOutput.model_validate,
        lambda: fixture_chat(req),
        "chat",
    )


def _run_legacy_chat(req: ChatRequest) -> ChatOutput:
    from .render import remember_intent, reset_turn
    from .research_intent import parse_research_intent, search_context_from_intent

    # Isolate each request so retries cannot inherit another project's papers.
    reset_turn()
    history_bits = [
        m.content for m in req.messages[-12:] if getattr(m, "role", "") == "user"
    ]
    intent = parse_research_intent(
        req.user_message,
        idea=req.raw_idea or "",
        history=history_bits,
        domain_hint=req.domain,
    )
    remember_intent(intent)
    history = "\n".join(
        f"{m.role.upper()}: {m.content}" for m in req.messages[-12:]
    )
    search_q = search_context_from_intent(intent) or (
        f"{req.raw_idea} {req.user_message}"
    )
    if intent.exploratory:
        from .render import remember_papers
        remember_papers([], query=search_q)
        lit_block = (
            "Retrieved literature: (none — research direction not yet defined). "
            "COACHING ACCURACY PRIORS: none until the task is defined. "
            "This is an exploratory turn. Offer 2–4 feasible candidate tasks; for each "
            "give the problem, a data acquisition route, a simple baseline and a "
            "possible measurable contribution. No paper titles, citations or claims "
            "of confirmed novelty. Explain what must be checked after a task is chosen. "
            "Ask about budget, available data or preferred topic, not all at once."
        )
    elif not intent.search_terms and not intent.sensors_or_technologies and not intent.methods_named:
        from .render import remember_papers
        remember_papers([], query="")
        lit_block = (
            "Retrieved literature: (none — no research topic specified). "
            "COACHING ACCURACY PRIORS: none. Answer the question directly; ask for "
            "the missing research topic only if needed. Do not invent papers."
        )
    else:
        lit_block, _lit_n = _literature_block_for_user(
            search_q,
            ask_text=req.user_message,
            resolved_intent=intent,
        )
    # Explicit current turn constraints take precedence over stale title/history.
    # Never prescribe tools, datasets or experiments the student cannot access.
    resolved_block = (
        "CURRENT RESEARCH SCOPE (latest explicit student decisions supersede older context):\n"
        f"Topic: {intent.problem_statement or 'not specified'}\n"
        f"Budget: {intent.budget or 'not specified'}\n"
        f"Timeline: {intent.timeline or 'not specified'}\n"
        f"Resources/constraints: {', '.join(intent.technical_constraints) or 'not specified'}\n"
        f"Requested sections for this turn: {', '.join(intent.requested_sections)}.\n"
        "Respect the latest stated limits; do not treat missing budget as unlimited. "
        "If a target is infeasible, propose a smaller experiment that fits the limits. "
        "Do not repeat an old literature or dataset request when the latest ask is different. "
        "For proposed experiments, distinguish testable hypothesis, baseline, measurement "
        "protocol, held-out validation and success criteria from published findings. "
        "Offer at most one blocking clarification if it changes the recommended next action."
    )
    ask_block = coaching_for_asks(req.user_message, intent.problem_statement)
    user = (
        f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\n"
        f"Core research idea:\n{req.raw_idea}\n\n"
        f"Conversation so far:\n{history or '(none yet)'}\n\n"
        f"Student's latest message:\n{req.user_message}\n\n"
        f"{resolved_block}\n\n"
        f"{ask_block}\n\n"
        f"{lit_block}\n\n"
        "Answer that message like Claude/ChatGPT for a student: clear markdown, real "
        "tables, and deep explanations of WHY. If this is the first assistant turn, "
        "welcome the idea, explain what is interesting as research, and invite follow-ups. "
        "Cite retrieved papers only; never invent citations. "
        "If an abstract snippet lacks a metric, say verify full text — do not invent RMSE."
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
            + ADAPTIVE_COACHING
            + "\n"
            + ask_block,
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


def run_chat(req: ChatRequest) -> ChatOutput:
    """Feature-flagged entrypoint for Stage 5.3 Universal Research Intelligence.

    UNIVERSAL_INTELLIGENCE_MODE:
      - on (default): dynamic semantic planner, universal retrieval & reranking,
                      capability-aware free-provider routing, adaptive prompts,
                      and independent response verification.
      - shadow:       computes & logs safe planner telemetry, executes legacy path.
      - off:          instant rollback to pre-Stage-5.3 legacy chat path.
    """
    from .observability import log_ai_event
    from .semantic_planner import build_deterministic_plan, plan_telemetry, universal_intelligence_mode

    if custom_only():
        if not custom_configured():
            raise live_http_error(LiveProviderError("[not_configured] ResearchFlow checkpoint endpoint not configured"))
        return _run_universal_chat(req)
    mode = universal_intelligence_mode()
    if mode == "off":
        return _run_legacy_chat(req)
    if mode == "shadow":
        try:
            history_dicts = [
                {"role": m.role, "content": m.content}
                for m in req.messages[-12:]
                if (m.content or "").strip()
            ]
            shadow_plan = build_deterministic_plan(
                req.user_message,
                raw_idea=req.raw_idea or "",
                history=history_dicts,
                domain_hint=req.domain,
                project_title=req.project_title,
            )
            log_ai_event(
                request_type="/v1/idea/chat#shadow_plan",
                success=True,
                extra=plan_telemetry(shadow_plan),
            )
        except Exception:  # noqa: BLE001
            pass
        return _run_legacy_chat(req)
    return _run_universal_chat(req)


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
