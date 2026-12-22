"""Hugging Face Inference Providers (OpenAI-compatible router)."""

from __future__ import annotations

import os

from .llm import openai_compatible_json


def huggingface_api_key() -> str:
    return (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or "").strip()


def huggingface_configured() -> bool:
    return bool(huggingface_api_key())


def huggingface_base_url() -> str:
    return os.getenv(
        "HF_INFERENCE_BASE_URL", "https://router.huggingface.co/v1"
    ).strip()


def call_huggingface_json(
    *,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    timeout: float = 90.0,
) -> dict:
    """Chat completion via HF router (serverless Inference Providers)."""
    key = huggingface_api_key()
    if not key:
        raise RuntimeError("HF_TOKEN or HUGGINGFACE_API_KEY not configured")
    return openai_compatible_json(
        base_url=huggingface_base_url(),
        api_key=key,
        model=model,
        system=system,
        user=user,
        schema_hint=schema_hint,
        timeout=timeout,
        provider_label="huggingface",
        extra_headers={"X-Title": "ResearchFlow research-ai"},
    )