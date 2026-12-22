"""Classify provider and gateway failures without leaking secrets."""

from __future__ import annotations

from typing import Literal

FailureCategory = Literal[
    "auth",
    "quota",
    "rate_limit",
    "timeout",
    "unavailable",
    "invalid_response",
    "model_unavailable",
    "not_configured",
    "client_cancelled",
    "internal_error",
    "unknown",
]


def classify_http_status(status: int | None) -> FailureCategory:
    """Map an HTTP status to a stable failure category.

    401/403 are authentication failures and must not be retried.
    402 is quota/billing and must not be retried.
    429 is rate limiting: one bounded retry is allowed, then fallback.
    A missing status is a transport failure, not a timeout.
    """
    if status is None:
        return "unavailable"
    if status in (401, 403):
        return "auth"
    if status == 402:
        return "quota"
    if status == 429:
        return "rate_limit"
    if status in (400, 404, 422):
        return "model_unavailable"
    if status >= 500:
        return "unavailable"
    if status >= 400:
        return "invalid_response"
    return "unknown"


def is_permanent_provider_failure(category: FailureCategory) -> bool:
    """Auth and quota failures will not succeed on retry or the next model."""
    return category in ("auth", "quota", "not_configured")


def allows_model_fallback(category: FailureCategory) -> bool:
    """Keep the existing model-fallback statuses, plus honest 5xx failover."""
    return category in (
        "model_unavailable",
        "rate_limit",
        "unavailable",
        "timeout",
        "invalid_response",
    )


def allows_same_model_retry(category: str) -> bool:
    """model_unavailable must move to the next model. Do not retry the same one."""
    return category in ("rate_limit", "unavailable", "timeout")
