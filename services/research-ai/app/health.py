"""Operational health reporting. Never treat a configured key as provider availability."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import httpx

from .huggingface import huggingface_api_key, huggingface_base_url, huggingface_configured
from .custom_model import custom_only, custom_base_url, custom_model_id
from .observability import log_ai_event
from .provider import (
    PROVIDER_SPECS,
    _env_first,
    _has_provider_key,
    ai_mode,
    any_live_key_configured,
)

PROBE_TIMEOUT_SEC = 3.0
DIAGNOSTIC_MIN_INTERVAL_SEC = 30.0

_diag_lock = threading.Lock()
_last_diagnostic_at = 0.0


def process_status() -> str:
    return "up"


def ai_mode_source() -> str:
    raw = os.getenv("AI_MODE", "").strip().lower()
    if raw in ("fixture", "live"):
        return "explicit"
    return "inferred"


def provider_key_status() -> dict[str, str]:
    status: dict[str, str] = {}
    for provider_id, spec in PROVIDER_SPECS.items():
        if custom_only() and provider_id != "researchflow":
            continue
        if not custom_only() and provider_id == "researchflow":
            continue
        status[provider_id] = "configured" if _has_provider_key(spec) else "missing"
    return status


def health_snapshot() -> dict[str, Any]:
    keys = provider_key_status()
    configured = [name for name, value in keys.items() if value == "configured"]
    return {
        "process": process_status(),
        "ai_mode": ai_mode(),
        "ai_mode_source": ai_mode_source(),
        "provider_keys": keys,
        "provider_keys_configured": "yes" if configured else "no",
        # Health never probes vendors. Availability stays unverified here.
        "provider_availability": "unverified",
        "configured_providers": configured,
        "model_mode": "custom" if custom_only() else "legacy",
        "custom_model_id": custom_model_id() if custom_only() else None,
    }


def diagnostic_allowed() -> tuple[bool, int]:
    """Return (allowed, retry_after_seconds)."""
    global _last_diagnostic_at
    now = time.monotonic()
    with _diag_lock:
        elapsed = now - _last_diagnostic_at
        if _last_diagnostic_at and elapsed < DIAGNOSTIC_MIN_INTERVAL_SEC:
            retry = max(1, int(DIAGNOSTIC_MIN_INTERVAL_SEC - elapsed))
            return False, retry
        _last_diagnostic_at = now
        return True, 0


def reset_diagnostic_rate_limit() -> None:
    global _last_diagnostic_at
    with _diag_lock:
        _last_diagnostic_at = 0.0


def _probe_get(url: str, headers: dict[str, str]) -> str:
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT_SEC) as client:
            response = client.get(url, headers=headers)
    except httpx.TimeoutException:
        return "timeout"
    except httpx.HTTPError:
        return "unavailable"
    if response.status_code in (401, 403):
        return "auth_failed"
    if response.status_code == 429:
        return "rate_limit"
    if response.status_code >= 500:
        return "unavailable"
    if response.status_code >= 400:
        return "error"
    return "reachable"


def _probe_provider(provider_id: str) -> dict[str, str]:
    spec = PROVIDER_SPECS[provider_id]  # type: ignore[index]
    if not _has_provider_key(spec):
        return {
            "configured": "no",
            "probe": "skipped",
            "availability": "not_configured",
        }

    if provider_id == "researchflow":
        result = _probe_get(f"{custom_base_url()}/models", {"Authorization": f"Bearer {_env_first(*spec.key_envs)}"})
    elif provider_id == "gemini":
        key = _env_first("GEMINI_API_KEY", "GOOGLE_API_KEY")
        result = _probe_get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            {"x-goog-api-key": key},
        )
    elif provider_id == "huggingface":
        result = _probe_get(
            f"{huggingface_base_url().rstrip('/')}/models",
            {"Authorization": f"Bearer {huggingface_api_key()}"},
        )
    elif provider_id == "anthropic":
        key = _env_first("ANTHROPIC_API_KEY")
        result = _probe_get(
            os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/")
            + "/models",
            {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
        )
    else:
        base = {
            "groq": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            "openrouter": os.getenv(
                "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            "openai": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        }.get(provider_id, "")
        key = _env_first(*spec.key_envs)
        result = _probe_get(
            f"{base.rstrip('/')}/models",
            {"Authorization": f"Bearer {key}"},
        )

    # A models-list success means the vendor API accepted the key.
    # It still does not prove a specific chat model will complete.
    availability = "api_reachable" if result == "reachable" else result
    return {
        "configured": "yes",
        "probe": "models_list",
        "availability": availability,
    }


def run_provider_diagnostic() -> dict[str, Any]:
    providers = {
        provider_id: _probe_provider(provider_id) for provider_id in provider_key_status()
    }
    log_ai_event(
        request_type="/v1/diagnostics/providers",
        success=True,
        extra={
            "diagnostic": "provider_probe",
            "configured_count": sum(
                1 for item in providers.values() if item["configured"] == "yes"
            ),
        },
    )
    return {
        "process": process_status(),
        "ai_mode": ai_mode(),
        "provider_availability_checked": "yes",
        "note": (
            "reachable means the vendor models endpoint accepted the configured key. "
            "It is not proof that a chat model will complete a request."
        ),
        "providers": providers,
        "any_live_key_configured": "yes" if any_live_key_configured() else "no",
        "huggingface_configured": "yes" if not custom_only() and huggingface_configured() else "no",
    }
