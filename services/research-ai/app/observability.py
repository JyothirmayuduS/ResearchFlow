"""Request-scoped AI observability. Never log secrets or research content."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextvars import ContextVar, copy_context
from typing import Any, Callable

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

# Provider call < FastAPI deadline < Next.js wait (240s) < Vercel max (300s).
DEFAULT_REQUEST_DEADLINE_SEC = 220.0
DEFAULT_RESPONSE_RESERVE_SEC = 5.0
DEFAULT_PROVIDER_TIMEOUT_SEC = 90.0
MIN_PROVIDER_ATTEMPT_SEC = 1.0


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def request_deadline_sec() -> float:
    return _env_float("RESEARCH_AI_REQUEST_DEADLINE_SEC", DEFAULT_REQUEST_DEADLINE_SEC)


def response_reserve_sec() -> float:
    return _env_float("RESEARCH_AI_RESPONSE_RESERVE_SEC", DEFAULT_RESPONSE_RESERVE_SEC)


def provider_timeout_cap_sec() -> float:
    return _env_float("RESEARCH_AI_PROVIDER_TIMEOUT_SEC", DEFAULT_PROVIDER_TIMEOUT_SEC)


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
        elif isinstance(value, list) and all(
            isinstance(item, (str, int, float, bool)) or item is None for item in value
        ):
            safe[key] = value
    return safe


class _RequestState:
    """Mutable so FastAPI threadpool mutations remain visible to async handlers."""

    __slots__ = (
        "request_id",
        "fallback_attempts",
        "failure_category",
        "recovered_failure_categories",
        "started_at",
        "deadline_at",
        "cancelled",
        "backend_completed",
        "delivery",
        "clients",
        "lock",
    )

    def __init__(self) -> None:
        self.request_id = ""
        self.fallback_attempts = 0
        self.failure_category = ""
        self.recovered_failure_categories: list[str] = []
        self.started_at = 0.0
        self.deadline_at = 0.0
        self.cancelled = threading.Event()
        self.backend_completed = False
        self.delivery = "unknown"
        self.clients: list[Any] = []
        self.lock = threading.Lock()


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
    state.deadline_at = state.started_at + request_deadline_sec()
    state.delivery = "unknown"
    _STATE.set(state)


def current_state() -> _RequestState:
    return _STATE.get()


def current_request_id() -> str:
    return _STATE.get().request_id or ""


def note_fallback() -> None:
    state = _STATE.get()
    with state.lock:
        state.fallback_attempts += 1


def fallback_attempts() -> int:
    return _STATE.get().fallback_attempts


def note_recovered_failure(category: str) -> None:
    if not category:
        return
    state = _STATE.get()
    with state.lock:
        state.recovered_failure_categories.append(category)


def recovered_failure_categories() -> list[str]:
    return list(_STATE.get().recovered_failure_categories)


def set_failure_category(category: str) -> None:
    state = _STATE.get()
    with state.lock:
        state.failure_category = category or ""


def failure_category() -> str:
    return _STATE.get().failure_category


def clear_failure_category() -> None:
    """Final success must not keep an earlier provider failure as the outcome."""
    state = _STATE.get()
    with state.lock:
        if state.failure_category:
            state.recovered_failure_categories.append(state.failure_category)
        state.failure_category = ""


def mark_cancelled() -> None:
    state = _STATE.get()
    state.cancelled.set()
    close_request_clients()


def request_cancelled() -> bool:
    return _STATE.get().cancelled.is_set()


def mark_backend_completed() -> None:
    _STATE.get().backend_completed = True


def backend_completed() -> bool:
    return _STATE.get().backend_completed


def set_delivery(value: str) -> None:
    _STATE.get().delivery = value or "unknown"


def delivery_status() -> str:
    return _STATE.get().delivery or "unknown"


def remaining_budget_sec() -> float | None:
    """Seconds left before the request deadline, or None when no request deadline is active."""
    state = _STATE.get()
    if not state.deadline_at:
        return None
    return state.deadline_at - time.perf_counter()


def provider_attempt_timeout() -> float | None:
    """Timeout for the next provider call, or None when the attempt must not start.

    The call uses the remaining request budget after reserving time for response
    handling. A missing deadline (direct unit-test calls) keeps the 90s cap.
    """
    remaining = remaining_budget_sec()
    cap = provider_timeout_cap_sec()
    if remaining is None:
        return cap
    usable = remaining - response_reserve_sec()
    if usable < MIN_PROVIDER_ATTEMPT_SEC:
        return None
    return min(cap, usable)


def register_client(client: Any) -> None:
    state = _STATE.get()
    with state.lock:
        state.clients.append(client)


def unregister_client(client: Any) -> None:
    state = _STATE.get()
    with state.lock:
        state.clients = [item for item in state.clients if item is not client]


def close_request_clients() -> None:
    """Close only this request's provider clients. Do not touch other requests."""
    state = _STATE.get()
    with state.lock:
        clients = list(state.clients)
        state.clients.clear()
    for client in clients:
        try:
            client.close()
        except Exception:  # noqa: BLE001
            continue


def submit_with_context(pool: Any, fn: Callable[..., Any], /, *args: Any) -> Any:
    """Run a worker with this request's context so fallback counts stay on the request."""
    ctx = copy_context()
    return pool.submit(ctx.run, fn, *args)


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
    if success:
        category = ""
    else:
        category = failure_category_value or failure_category() or "unknown"
    payload = {
        "event": "research_ai_request",
        "request_id": current_request_id(),
        "request_type": request_type,
        "provider": provider,
        "model": model,
        "latency_ms": latency_ms(),
        "success": success,
        "failure_category": category,
        "recovered_failure_categories": recovered_failure_categories(),
        "fallback_attempts": fallback_attempts(),
        "backend_completed": backend_completed(),
        "delivery": delivery_status(),
    }
    payload.update(_safe_extra(extra))
    logger.info(json.dumps(payload, separators=(",", ":")))
