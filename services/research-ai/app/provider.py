from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Literal

import httpx
from fastapi import HTTPException

from .idea_analyst import brief as fixture_brief
from .idea_analyst import clarify as fixture_clarify
from .idea_analyst import questions as fixture_questions
from .schemas import (
    BriefOutput,
    BriefRequest,
    ClarifyOutput,
    ClarifyRequest,
    QuestionsOutput,
    QuestionsRequest,
)


PROMPT_VERSION = "idea-analyst-v1"
AiMode = Literal["fixture", "live"]
ProviderId = Literal["groq", "gemini", "openrouter", "openai", "anthropic"]

# Updated after each successful live LLM call (for response _meta).
_last_live_meta: dict[str, str] = {
    "provider": "fixture",
    "model": "deterministic",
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
        "llama-3.3-70b-versatile",
        ("GROQ_API_KEY",),
    ),
    "gemini": ProviderSpec(
        "gemini",
        "gemini",
        "GEMINI_MODEL",
        "gemini-2.0-flash",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    ),
    "openrouter": ProviderSpec(
        "openrouter",
        "openrouter",
        "OPENROUTER_MODEL",
        "meta-llama/llama-3.3-70b-instruct:free",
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

# Default live cascade: free tiers first, paid optional last.
DEFAULT_CASCADE: tuple[ProviderId, ...] = (
    "groq",
    "gemini",
    "openrouter",
    "openai",
    "anthropic",
)


def _env_first(*names: str) -> str:
    for name in names:
        v = os.getenv(name, "").strip()
        if v:
            return v
    return ""


def _has_provider_key(spec: ProviderSpec) -> bool:
    return bool(_env_first(*spec.key_envs))


def any_live_key_configured() -> bool:
    return any(_has_provider_key(PROVIDER_SPECS[p]) for p in DEFAULT_CASCADE)


def ai_mode() -> AiMode:
    raw = os.getenv("AI_MODE", "").strip().lower()
    if raw in ("fixture", "live"):
        return raw  # type: ignore[return-value]
    if any_live_key_configured():
        return "live"
    return "fixture"


def pinned_provider() -> ProviderId | None:
    explicit = os.getenv("AI_PROVIDER", "").strip().lower()
    if explicit == "fixture":
        return None
    aliases: dict[str, ProviderId] = {
        "groq": "groq",
        "gemini": "gemini",
        "google": "gemini",
        "openrouter": "openrouter",
        "openai": "openai",
        "anthropic": "anthropic",
    }
    return aliases.get(explicit)


def live_cascade_order() -> list[ProviderId]:
    pin = pinned_provider()
    if pin:
        return [pin]
    return [p for p in DEFAULT_CASCADE if _has_provider_key(PROVIDER_SPECS[p])]


def model_for_provider(provider: ProviderId) -> str:
    spec = PROVIDER_SPECS[provider]
    return os.getenv(spec.model_env, spec.default_model).strip() or spec.default_model


def active_provider() -> str:
    if ai_mode() == "fixture":
        return "fixture"
    order = live_cascade_order()
    if not order:
        return "none"
    if pinned_provider():
        return PROVIDER_SPECS[order[0]].label
    return f"cascade:{order[0]}"


def active_model() -> str:
    if ai_mode() == "fixture":
        return "deterministic"
    order = live_cascade_order()
    if not order:
        return "none"
    return model_for_provider(order[0])


def response_meta() -> dict[str, str]:
    """Meta for the last successful generation (or health snapshot)."""
    base = {
        "ai_mode": ai_mode(),
        "prompt_version": PROMPT_VERSION,
    }
    if ai_mode() == "fixture":
        return {
            **base,
            "provider": "fixture",
            "model": "deterministic",
        }
    # After a live call, _last_live_meta has the winner.
    if _last_live_meta.get("provider") not in ("fixture", ""):
        return {**base, **_last_live_meta}
    return {
        **base,
        "provider": active_provider(),
        "model": active_model(),
    }


def _set_live_meta(provider: ProviderId, model: str) -> None:
    _last_live_meta["provider"] = PROVIDER_SPECS[provider].label
    _last_live_meta["model"] = model


def _system_text(system: str, schema_hint: str) -> str:
    return (
        system
        + " Respond with a single JSON object only. "
        + schema_hint
        + " Never invent citations, DOIs, or paper titles. "
        "Use candidate/provisional language. evidence_refs must be []."
    )


def _parse_json_content(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


# Per-provider HTTP budget. Cascade can still try the next key, but one hung
# vendor must not burn a full minute before failover / error.
_PROVIDER_HTTP_TIMEOUT = httpx.Timeout(12.0, connect=5.0)


def _openai_compatible_json(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _system_text(system, schema_hint)},
            {"role": "user", "content": user},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }
    with httpx.Client(timeout=_PROVIDER_HTTP_TIMEOUT) as client:
        res = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
        )
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"]
    return _parse_json_content(content)


def _gemini_json(
    *,
    api_key: str,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
) -> dict[str, Any]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": _system_text(system, schema_hint)}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    with httpx.Client(timeout=_PROVIDER_HTTP_TIMEOUT) as client:
        res = client.post(url, params={"key": api_key}, json=payload)
        res.raise_for_status()
        data = res.json()
        parts = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [])
        )
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return _parse_json_content(text)


def _anthropic_json(
    *,
    api_key: str,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "max_tokens": 2000,
        "temperature": 0.2,
        "system": _system_text(system, schema_hint),
        "messages": [{"role": "user", "content": user}],
    }
    with httpx.Client(timeout=_PROVIDER_HTTP_TIMEOUT) as client:
        res = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        res.raise_for_status()
        blocks = res.json().get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    return _parse_json_content(text)


def _call_provider(
    provider: ProviderId,
    system: str,
    user: str,
    schema_hint: str,
) -> tuple[dict[str, Any], str]:
    spec = PROVIDER_SPECS[provider]
    model = model_for_provider(provider)
    key = _env_first(*spec.key_envs)
    if not key:
        raise LiveProviderError(f"{spec.label}: API key not configured.")

    if provider == "groq":
        raw = _openai_compatible_json(
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    elif provider == "openrouter":
        raw = _openai_compatible_json(
            base_url=os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
            extra_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "https://researchflow-nine.vercel.app"),
                "X-Title": "ResearchFlow research-ai",
            },
        )
    elif provider == "openai":
        raw = _openai_compatible_json(
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    elif provider == "gemini":
        raw = _gemini_json(
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    elif provider == "anthropic":
        raw = _anthropic_json(
            api_key=key,
            model=model,
            system=system,
            user=user,
            schema_hint=schema_hint,
        )
    else:
        raise LiveProviderError(f"Unknown provider {provider!r}")

    return raw, model


def _llm_json(system: str, user: str, schema_hint: str) -> dict[str, Any] | None:
    """Return LLM JSON, or None in fixture mode. Live errors raise after cascade."""
    if ai_mode() == "fixture":
        return None

    order = live_cascade_order()
    if not order:
        raise LiveProviderError(
            "AI_MODE=live but no LLM API keys are configured. "
            "Add a free key: GROQ_API_KEY (https://console.groq.com), "
            "GEMINI_API_KEY or GOOGLE_API_KEY (https://aistudio.google.com/apikey), "
            "or optional OPENROUTER_API_KEY (https://openrouter.ai). "
            "Paid optional: OPENAI_API_KEY / ANTHROPIC_API_KEY."
        )

    errors: list[str] = []
    pin = pinned_provider() is not None

    for provider in order:
        try:
            raw, model = _call_provider(provider, system, user, schema_hint)
            _set_live_meta(provider, model)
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


def live_http_error(exc: LiveProviderError) -> HTTPException:
    detail = str(exc)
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
    '"question":string,"required":bool}]}} with 4-6 questions.'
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


def run_clarify(req: ClarifyRequest) -> ClarifyOutput:
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (clarification phase).",
            f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\nIdea:\n{req.raw_idea}",
            CLARIFY_SCHEMA,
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
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (research brief phase).",
            f"Domain: {req.domain or ''}\nIdea:\n{req.raw_idea}\n\nClarification answers:\n{answers}",
            BRIEF_SCHEMA,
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
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (research questions phase).",
            f"Brief title: {req.brief_title}\nBrief body JSON:\n{req.brief_body.model_dump_json()}",
            QUESTIONS_SCHEMA,
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    return _run_with_validate(
        raw,
        QuestionsOutput.model_validate,
        lambda: fixture_questions(req),
        "questions",
    )