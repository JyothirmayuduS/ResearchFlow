"""Explicit, fail-closed configuration for the owned ResearchFlow checkpoint."""
from __future__ import annotations

import os
import re
from urllib.parse import urlsplit


def custom_only() -> bool:
    # Unknown nonempty mode must also block external routing, not silently
    # switch a deployment back to a legacy provider.
    return os.getenv("RESEARCHFLOW_MODEL_MODE", "legacy").strip().lower() != "legacy"


def custom_model_id() -> str:
    return os.getenv("RESEARCHFLOW_MODEL_ID", "").strip()


def custom_base_url() -> str:
    return os.getenv("RESEARCHFLOW_MODEL_BASE_URL", "").strip().rstrip("/")


def custom_configured() -> bool:
    try:
        endpoint = urlsplit(custom_base_url())
        secure = endpoint.scheme == "https" or (
            endpoint.scheme == "http" and endpoint.hostname in ("localhost", "127.0.0.1", "::1")
        )
        return bool(
            os.getenv("RESEARCHFLOW_MODEL_MODE", "legacy").strip().lower() == "custom"
            and secure and endpoint.hostname and not endpoint.username and not endpoint.password
            and not endpoint.query and not endpoint.fragment and endpoint.path.endswith("/v1")
            and re.fullmatch(r"researchflow-[a-zA-Z0-9][a-zA-Z0-9._-]*", custom_model_id())
            and os.getenv("RESEARCHFLOW_MODEL_API_KEY", "").strip()
        )
    except ValueError:
        return False
