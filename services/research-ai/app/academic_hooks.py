"""
Thin stubs for future academic discovery APIs (Stage 3+).

FastAPI does not own literature search or approvals — Next/Supabase does.
These hooks exist so orchestration can log intent without building Stage 3 UI.
"""

from __future__ import annotations

from typing import Any


def literature_discovery_available() -> bool:
    """True when academic integrations are wired (not yet)."""
    return False


def prefetch_literature_context(
    *,
    query: str,
    domain: str | None = None,
) -> dict[str, Any]:
    """Return empty context until academic APIs are integrated."""
    _ = (query, domain)
    return {
        "available": False,
        "papers": [],
        "note": "Literature discovery deferred to Stage 3; no sources prefetched.",
    }