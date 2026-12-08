"""Shared LLM HTTP clients for OpenAI-compatible and native APIs."""

from __future__ import annotations

import json
from typing import Any


def system_text(system: str, schema_hint: str) -> str:
    return (
        system
        + " Respond with a single JSON object only. "
        + schema_hint
        + " Never invent citations, DOIs, or paper titles. "
        "Use candidate/provisional language. evidence_refs must be []."
    )


def parse_json_content(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def openai_compatible_json(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    import httpx

    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_text(system, schema_hint)},
            {"role": "user", "content": user},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }
    with httpx.Client(timeout=timeout) as client:
        res = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
        )
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"]
    return parse_json_content(content)


def gemini_json(
    *,
    api_key: str,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    timeout: float = 90.0,
) -> dict[str, Any]:
    import httpx

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": system_text(system, schema_hint)}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    with httpx.Client(timeout=timeout) as client:
        res = client.post(url, params={"key": api_key}, json=payload)
        res.raise_for_status()
        data = res.json()
        parts = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [])
        )
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return parse_json_content(text)


def anthropic_json(
    *,
    api_key: str,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
    timeout: float = 90.0,
) -> dict[str, Any]:
    import httpx

    payload = {
        "model": model,
        "max_tokens": 2000,
        "temperature": 0.2,
        "system": system_text(system, schema_hint),
        "messages": [{"role": "user", "content": user}],
    }
    with httpx.Client(timeout=timeout) as client:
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
    return parse_json_content(text)