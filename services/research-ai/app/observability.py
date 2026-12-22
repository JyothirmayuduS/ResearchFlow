"""Request-scoped AI observability. Never log secrets or research content."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger("research_ai")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

_BLOCKED_EXTRA_KEYS = {
    "authorization",
    "api_key",
    "apikey",
    "token",
    "service_token",
    "prompt",
    "messages",
    "raw_idea",
    "user_message",
    "content",
    "password",
    "secret",
}


def _safe_extra(extra: dict[str, Any] | None) -> dict[str, Any]:
    if not extra:
        return {}
    safe: dict[str, Any] = {}
    for key, value in extra.items():
        lowered = str(key).lower()
        if lowered in _BLOCKED_EXTRA_KEYS or any(
            part in lowered for part in ("secret", "token", "password", "authorization")
        ):
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
    return safe

class _RequestState:
    """Mutable so FastAPI threadpool mutations remain visible to async handlers."""

    __slots__ = ("request_id", "fallback_attempts", "failure_category", "started_at")

    def __init__(self) -> None:
        self.request_id = ""
        self.fallback_attempts = 0
        self.failure_category = ""
        self.started_at = 0.0


_STATE: ContextVar[_RequestState] = ContextVar(
    "research_ai_request_state",
    default=_RequestState(),
)


def new_request_id(incoming: str | None = None) -> str:
    value = (incoming or "").strip()
    if value and len(value) <= 128 and all(ch.isalnum() or ch in "-_" for ch in value):
        return value
    return uuid.uuid4().hex


def begin_request(request_id: str) -> None:
    state = _RequestState()
    state.request_id = request_id
    state.started_at = time.perf_counter()
    _STATE.set(state)


def current_request_id() -> str:
    return _STATE.get().request_id or ""


def note_fallback() -> None:
    _STATE.get().fallback_attempts += 1


def fallback_attempts() -> int:
    return _STATE.get().fallback_attempts


def set_failure_category(category: str) -> None:
    _STATE.get().failure_category = category or ""


def failure_category() -> str:
    return _STATE.get().failure_category


def latency_ms() -> int:
    started = _STATE.get().started_at
    if not started:
        return 0
    return max(0, int((time.perf_counter() - started) * 1000))


def log_ai_event(
    *,
    request_type: str,
    success: bool,
    provider: str = "",
    model: str = "",
    failure_category_value: str = "",
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "event": "research_ai_request",
        "request_id": current_request_id(),
        "request_type": request_type,
        "provider": provider,
        "model": model,
        "latency_ms": latency_ms(),
        "success": success,
        "failure_category": failure_category_value or failure_category(),
        "fallback_attempts": fallback_attempts(),
    }
    payload.update(_safe_extra(extra))
    logger.info(json.dumps(payload, separators=(",", ":")))
