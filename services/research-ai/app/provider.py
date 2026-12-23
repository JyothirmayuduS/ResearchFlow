from __future__ import annotations

import json
import os
import re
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


PROMPT_VERSION = "idea-analyst-v15.2-exploration-relevance"
AiMode = Literal["fixture", "live"]
ProviderId = Literal["groq", "gemini", "huggingface", "openrouter", "openai", "anthropic"]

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
) -> tuple[dict[str, Any], str]:
    spec = PROVIDER_SPECS[provider]
    key = _env_first(*spec.key_envs)
    if not key and provider != "huggingface":
        raise LiveProviderError(f"{spec.label}: API key not configured.")

    errors: list[str] = []
    models = _models_to_try(provider)
    for index, model in enumerate(models):
        attempts = 0
        while attempts < 2:
            attempts += 1
            ensure_request_active()
            timeout = provider_attempt_timeout()
            if timeout is None:
                set_failure_category("timeout")
                raise LiveProviderError("[timeout] request deadline exhausted")
            try:
                raw = _invoke_provider_model(
                    provider, model, system, user, schema_hint, key, timeout
                )
                if failure_category():
                    set_failure_category("")
                return raw, model
            except LlmHttpError as exc:
                category = getattr(exc, "category", classify_http_status(exc.status))
                if category == "client_cancelled" or request_cancelled():
                    set_failure_category("client_cancelled")
                    raise LiveProviderError("[client_cancelled] client disconnected") from exc
                set_failure_category(category)
                # Auth and quota failures are permanent for this provider key.
                if is_permanent_provider_failure(category):
                    raise LiveProviderError(
                        f"[{category}] {exc}"
                    ) from exc
                # One bounded retry only when the class allows it and budget remains.
                if (
                    attempts == 1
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


_PROMPT_LEAK = re.compile(
    r"\s*\((?:a\s+)?(?:real\s+)?multiline\s+(?:pipe|markdown)\s+tables?\)"
    r"|\b(?:real|REAL)\s+multiline\s+(?:pipe|markdown)\s+tables?\b",
    re.I,
)


def _convert_tsv_tables(text: str) -> str:
    """Turn tab-separated row blocks into GitHub-flavored markdown tables."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.count("\t") >= 2:
            block = [line]
            j = i + 1
            while j < len(lines) and lines[j].count("\t") >= 2:
                block.append(lines[j])
                j += 1
            if len(block) >= 2:
                rows = [row.split("\t") for row in block]
                width = max(len(row) for row in rows)
                rows = [row + [""] * (width - len(row)) for row in rows]
                header = "| " + " | ".join(cell.strip() or " " for cell in rows[0]) + " |"
                sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
                body = [
                    "| " + " | ".join(cell.strip() or " " for cell in row) + " |"
                    for row in rows[1:]
                ]
                if out and out[-1].strip():
                    out.append("")
                out.extend([header, sep, *body])
                i = j
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


_SEP_LINE = re.compile(r"^\s*(?:\|?\s*:?-{2,}:?\s*)+\|?\s*$")
_HEADING_SMALL = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "for",
        "to",
        "in",
        "on",
        "vs",
        "vs.",
        "with",
        "from",
        "your",
        "via",
        "into",
        "by",
    }
)


def _pipe_cells(line: str) -> list[str]:
    raw = line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|"):
        raw = raw[:-1]
    return [cell.strip() for cell in raw.split("|")]


def _looks_like_header_row(line: str) -> bool:
    stripped = line.strip()
    if stripped.count("|") < 2 or _SEP_LINE.match(stripped):
        return False
    cells = _pipe_cells(stripped)
    return len(cells) >= 2 and any(cells)


def _format_pipe_row(cells: list[str], width: int) -> str:
    padded = list(cells) + [""] * max(0, width - len(cells))
    return "| " + " | ".join((cell or "").strip() for cell in padded[:width]) + " |"


def _body_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped or stripped.lstrip().startswith(("#", "```", "~~~", ">", "- ", "* ")):
        return None
    if _SEP_LINE.match(stripped):
        return None
    if stripped.count("|") >= 1:
        return _pipe_cells(stripped)
    if stripped.count("\t") >= 1:
        return [cell.strip() for cell in stripped.split("\t")]
    if stripped.endswith((".", "?", "!")) and len(stripped) > 90:
        return None
    return [stripped]


_WEEK_LABEL = re.compile(r"^(weeks?|days?|months?)\s*[\d]", re.I)


def _is_title_heading(line: str, *, min_words: int = 2) -> bool:
    stripped = line.strip().strip("*").strip()
    if stripped.startswith(("#", "|", "-", "*", ">", "`", "http")):
        return False
    if not (8 <= len(stripped) <= 90) or ":" in stripped or "/" in stripped:
        return False
    if stripped.endswith((".", "?", "!")):
        return False
    if _WEEK_LABEL.match(stripped):
        return False
    words = stripped.replace("—", " ").replace("–", "-").split()
    if len(words) < min_words:
        return False

    def _ok(word: str) -> bool:
        token = word.strip("()[],/")
        if not token:
            return True
        if token[0].isdigit() or token.lower() in _HEADING_SMALL:
            return True
        return token[0].isupper()

    return all(_ok(word) for word in words)


def _is_table_section_break(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith("#"):
        return True
    if stripped.lower().startswith("would you like"):
        return True
    return _is_title_heading(stripped, min_words=4)


def _repair_detached_tables(text: str) -> str:
    """Rebuild header / --- / name-list blocks into contiguous GFM tables."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    in_fence = False
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence or not _looks_like_header_row(line):
            out.append(line)
            i += 1
            continue
        j = i + 1
        blank = 0
        while j < len(lines) and not lines[j].strip():
            blank += 1
            j += 1
        if j >= len(lines) or not _SEP_LINE.match(lines[j].strip()):
            out.append(line)
            i += 1
            continue
        header = _pipe_cells(line)
        width = max(2, len(header))
        sep_start = j
        while j < len(lines) and _SEP_LINE.match(lines[j].strip() or ""):
            j += 1
        sep_count = j - sep_start
        first_sep = lines[sep_start]
        matching_sep = (
            sep_count == 1
            and first_sep.count("|") >= 2
            and len(_pipe_cells(first_sep)) == width
        )
        while j < len(lines) and not lines[j].strip():
            j += 1
        body: list[list[str]] = []
        body_at = j
        while j < len(lines) and lines[j].strip():
            raw = lines[j]
            look_ahead = j + 1
            while look_ahead < len(lines) and not lines[look_ahead].strip():
                look_ahead += 1
            if _is_table_section_break(raw):
                break
            if _looks_like_header_row(raw) and look_ahead < len(lines) and _SEP_LINE.match(
                lines[look_ahead].strip()
            ):
                break
            cells = _body_cells(raw)
            if cells is None:
                break
            body.append(cells)
            j += 1
        unpiped = any(
            not row or not lines[body_at + idx].strip().startswith("|")
            for idx, row in enumerate(body)
        )
        if matching_sep and blank == 0 and not unpiped:
            out.append(line)
            i += 1
            continue
        if out and out[-1].strip():
            out.append("")
        out.append(_format_pipe_row(header, width))
        out.append("| " + " | ".join("---" for _ in range(width)) + " |")
        out.extend(_format_pipe_row(row, width) for row in body)
        if j < len(lines) and lines[j].strip():
            out.append("")
        i = j
    return "\n".join(out)


def _promote_bare_headings(text: str) -> str:
    """Turn Title Case section labels into markdown headings."""
    lines = text.split("\n")
    out: list[str] = []
    in_fence = False
    in_table = False
    for line in lines:
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            in_table = False
            out.append(line)
            continue
        stripped = line.strip()
        if in_fence:
            out.append(line)
            continue
        if stripped.startswith("|"):
            in_table = True
            out.append(line)
            continue
        if in_table:
            if not stripped:
                in_table = False
            out.append(line)
            continue
        if _is_title_heading(stripped):
            title = stripped.strip("*").strip()
            out.append(f"## {title}")
            continue
        out.append(line)
    return "\n".join(out)


_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?:[^)\s]+)\)")
_BARE_URL = re.compile(r"https?://[^\s<>[\]()|]+", re.I)
_BARE_DOI = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.I)


def _linkify_urls_and_dois(text: str) -> str:
    """Turn bare URLs and DOIs into markdown links that open in the client."""
    saved: list[str] = []

    def stash(chunk: str) -> str:
        saved.append(chunk)
        return f"\x00L{len(saved) - 1}\x00"

    out = re.sub(r"```[\s\S]*?```", lambda m: stash(m.group(0)), text)
    out = re.sub(r"`[^`\n]+`", lambda m: stash(m.group(0)), out)
    out = _MD_LINK.sub(lambda m: stash(m.group(0)), out)

    def wrap_url(match: re.Match[str]) -> str:
        url = match.group(0)
        trimmed = re.sub(r"[.,;:]+$", "", url)
        return stash(f"[{trimmed}]({trimmed})") + url[len(trimmed) :]

    out = _BARE_URL.sub(wrap_url, out)

    def wrap_doi(match: re.Match[str]) -> str:
        doi = match.group(1)
        clean = re.sub(r"[.,;)]+$", "", doi)
        return stash(f"[{clean}](https://doi.org/{clean})") + doi[len(clean) :]

    out = _BARE_DOI.sub(wrap_doi, out)
    return re.sub(r"\x00L(\d+)\x00", lambda m: saved[int(m.group(1))], out)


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
    out = _PROMPT_LEAK.sub("", out)
    out = _convert_tsv_tables(out)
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
        r"((?:\|\s*:?-{2,}:?\s*)+\|)[ \t]+\|",
        r"\1\n|",
        out,
    )
    # Consecutive data rows smashed: "| a | b | | c | d |" (no --- between)
    for _ in range(8):
        nxt = re.sub(
            r"\|[ \t]*\|(?=[ \t]*(?!-{2,})[^|\s])",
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
    # Remove accidental blank lines inside a pipe-table block (GFM smash)
    out = re.sub(r"(\|[^\n]*\|)\n[ \t]*\n+(?=\|)", r"\1\n", out)
    # Ensure a blank line before a table that starts right after prose
    out = re.sub(r"([^\n|])\n(\|[^\n]*\|)", r"\1\n\n\2", out)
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
    out = _repair_detached_tables(out)
    out = _promote_bare_headings(out)
    if re.search(
        r"\bweek(?:s)?\s*\d+\b|\bweek-by-week\b|\b\d+\s*-?\s*week\b|\bweeks?\s*\d+\s*[–-]\s*\d+\b",
        out,
        re.I,
    ):
        out = re.sub(
            r"\n## Requested timeline\n[\s\S]*?(?=\n## |\s*$)",
            "\n",
            out,
            flags=re.I,
        )
    out = _linkify_urls_and_dois(out)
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
    "Adapt structure to THEIR question and domain — never a fixed section template. "
    "When literature is retrieved, cite those papers with titles/years/DOIs and do not "
    "invent other citations. Attribute RMSE/methods only from each paper's abstract "
    "snippet; otherwise say verify full text. "
    "End with at most 1 optional follow-up."
)


def run_chat_compare(req: ChatRequest) -> dict[str, Any]:
    """Run the same chat prompt on every configured provider (no first-wins)."""
    import time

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


def run_chat(req: ChatRequest) -> ChatOutput:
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
