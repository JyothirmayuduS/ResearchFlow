from __future__ import annotations

import json
import os
from typing import Any, Literal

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


class LiveProviderError(Exception):
    """Raised when AI_MODE=live cannot complete a real LLM call."""


def ai_mode() -> AiMode:
    raw = os.getenv("AI_MODE", "").strip().lower()
    if raw in ("fixture", "live"):
        return raw  # type: ignore[return-value]
    # Default: fixture when no keys; live when a key is present (compat with PR #5).
    if os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "live"
    return "fixture"


def preferred_provider() -> str:
    explicit = os.getenv("AI_PROVIDER", "").strip().lower()
    if explicit in ("openai", "anthropic", "fixture"):
        return explicit
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    return "fixture"


def active_provider() -> str:
    mode = ai_mode()
    if mode == "fixture":
        return "fixture"
    provider = preferred_provider()
    # Live without a usable key is not "fixture" — surface none so /health is honest.
    if provider == "fixture":
        return "none"
    return provider


def active_model() -> str:
    provider = active_provider()
    if provider == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if provider == "anthropic":
        return os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    return "deterministic"


def _openai_json(system: str, user: str, schema_hint: str) -> dict[str, Any]:
    api_key = os.environ["OPENAI_API_KEY"].strip()
    model = active_model()
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    system
                    + " Respond with a single JSON object only. "
                    + schema_hint
                    + " Never invent citations, DOIs, or paper titles. "
                    "Use candidate/provisional language. evidence_refs must be []."
                ),
            },
            {"role": "user", "content": user},
        ],
    }
    with httpx.Client(timeout=60.0) as client:
        res = client.post(
            f"{base}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def _anthropic_json(system: str, user: str, schema_hint: str) -> dict[str, Any]:
    api_key = os.environ["ANTHROPIC_API_KEY"].strip()
    model = active_model()
    payload = {
        "model": model,
        "max_tokens": 2000,
        "temperature": 0.2,
        "system": (
            system
            + " Respond with a single JSON object only. "
            + schema_hint
            + " Never invent citations, DOIs, or paper titles. "
            "Use candidate/provisional language. evidence_refs must be []."
        ),
        "messages": [{"role": "user", "content": user}],
    }
    with httpx.Client(timeout=60.0) as client:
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
    # Strip accidental fences
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def _llm_json(system: str, user: str, schema_hint: str) -> dict[str, Any] | None:
    """Return LLM JSON, or None when fixture mode / no provider. Live errors raise."""
    mode = ai_mode()
    if mode == "fixture":
        return None

    provider = preferred_provider()
    if provider == "fixture":
        raise LiveProviderError(
            "AI_MODE=live requires OPENAI_API_KEY or ANTHROPIC_API_KEY "
            "(or AI_PROVIDER=openai|anthropic with the matching key)."
        )
    if provider == "openai" and not os.getenv("OPENAI_API_KEY", "").strip():
        raise LiveProviderError("AI_MODE=live / AI_PROVIDER=openai but OPENAI_API_KEY is missing.")
    if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY", "").strip():
        raise LiveProviderError(
            "AI_MODE=live / AI_PROVIDER=anthropic but ANTHROPIC_API_KEY is missing."
        )

    try:
        if provider == "openai":
            return _openai_json(system, user, schema_hint)
        if provider == "anthropic":
            return _anthropic_json(system, user, schema_hint)
    except LiveProviderError:
        raise
    except Exception as exc:  # noqa: BLE001 — surface as live failure
        raise LiveProviderError(f"Live LLM call failed ({provider}): {exc}") from exc

    raise LiveProviderError(f"Unsupported AI_PROVIDER={provider!r} in live mode.")


def live_http_error(exc: LiveProviderError) -> HTTPException:
    detail = str(exc)
    # Missing keys / misconfig → 503 so Next can fail loud without treating as auth.
    status = 503 if "missing" in detail.lower() or "requires" in detail.lower() else 502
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


def run_clarify(req: ClarifyRequest) -> ClarifyOutput:
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (clarification phase).",
            f"Project title: {req.project_title or ''}\nDomain: {req.domain or ''}\nIdea:\n{req.raw_idea}",
            CLARIFY_SCHEMA,
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    if raw is None:
        return fixture_clarify(req)
    try:
        return ClarifyOutput.model_validate(raw)
    except Exception as exc:
        if ai_mode() == "live":
            raise live_http_error(
                LiveProviderError(f"Live clarify JSON failed schema validation: {exc}")
            ) from exc
        return fixture_clarify(req)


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
    if raw is None:
        return fixture_brief(req)
    try:
        return BriefOutput.model_validate(raw)
    except Exception as exc:
        if ai_mode() == "live":
            raise live_http_error(
                LiveProviderError(f"Live brief JSON failed schema validation: {exc}")
            ) from exc
        return fixture_brief(req)


def run_questions(req: QuestionsRequest) -> QuestionsOutput:
    try:
        raw = _llm_json(
            "You are ResearchFlow Idea Analyst (research questions phase).",
            f"Brief title: {req.brief_title}\nBrief body JSON:\n{req.brief_body.model_dump_json()}",
            QUESTIONS_SCHEMA,
        )
    except LiveProviderError as exc:
        raise live_http_error(exc) from exc
    if raw is None:
        return fixture_questions(req)
    try:
        return QuestionsOutput.model_validate(raw)
    except Exception as exc:
        if ai_mode() == "live":
            raise live_http_error(
                LiveProviderError(f"Live questions JSON failed schema validation: {exc}")
            ) from exc
        return fixture_questions(req)
