"""Shared LLM HTTP clients for OpenAI-compatible and native APIs."""

from __future__ import annotations

import json
import re
from typing import Any

from .errors import classify_http_status
from .observability import (
    register_client,
    request_cancelled,
    unregister_client,
)


class LlmHttpError(RuntimeError):
    """Provider HTTP failure with secrets stripped from the message."""

    def __init__(
        self,
        provider: str,
        status: int | None,
        detail: str,
        category: str | None = None,
    ):
        self.provider = provider
        self.status = status
        self.detail = detail
        self.category = category or classify_http_status(status)
        status_bit = f" HTTP {status}" if status is not None else ""
        super().__init__(f"{provider}:{status_bit} {detail}".strip())


_SECRET_PATTERNS = (
    re.compile(r"(?i)([?&]key=)[^&\s\"']+"),
    re.compile(r"(?i)(api[_-]?key=)[^&\s\"']+"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(x-api-key[\"']?\s*[:=]\s*[\"']?)[^\"'\s]+"),
    re.compile(r"(?i)(sk-[A-Za-z0-9\-_]{8,})"),
    re.compile(r"(?i)(gsk_[A-Za-z0-9]{8,})"),
    re.compile(r"(?i)(AIza[A-Za-z0-9_\-]{8,})"),
    re.compile(r"(?i)(AQ\.[A-Za-z0-9_\-]{8,})"),
)


def redact_secrets(text: str) -> str:
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub(r"\1[REDACTED]", out)
    # Drop full request URLs that often embed keys
    out = re.sub(r"https?://\S+", "[url]", out)
    return out


def system_text(system: str, schema_hint: str) -> str:
    return (
        system
        + " Respond with a single JSON object only. "
        + schema_hint
        + " Never invent citations, DOIs, or paper titles. "
        "Use candidate/provisional language. evidence_refs must be []."
    )


def parse_json_content(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise LlmHttpError(
            "llm", None, "empty model response", category="invalid_response"
        )
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LlmHttpError(
            "llm", None, "malformed JSON from model", category="invalid_response"
        ) from exc
    if not isinstance(parsed, dict):
        raise LlmHttpError(
            "llm", None, "model JSON was not an object", category="invalid_response"
        )
    return parsed


def _raise_http(provider: str, res: Any) -> None:
    detail = ""
    try:
        body = res.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("code") or err)
            elif err:
                detail = str(err)
            else:
                detail = str(body.get("detail") or body)[:300]
        else:
            detail = str(body)[:300]
    except Exception:  # noqa: BLE001
        detail = (res.text or "")[:300]
    raise LlmHttpError(provider, res.status_code, redact_secrets(detail or "request failed"))


def _timeout_error(provider: str, exc: Exception) -> LlmHttpError:
    return LlmHttpError(
        provider, None, redact_secrets(f"timeout: {exc}"), category="timeout"
    )


def _transport_error(provider: str, exc: Exception) -> LlmHttpError:
    if request_cancelled():
        return LlmHttpError(
            provider,
            None,
            "client disconnected",
            category="client_cancelled",
        )
    return LlmHttpError(
        provider,
        None,
        redact_secrets(str(exc)),
        category="unavailable",
    )


def _open_client(timeout: float):
    import httpx

    client = httpx.Client(timeout=timeout)
    register_client(client)
    return client


def _close_client(client: Any) -> None:
    unregister_client(client)
    try:
        client.close()
    except Exception:  # noqa: BLE001
        return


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
    provider_label: str = "openai-compatible",
    use_json_object: bool = True,
    require_model_match: bool = False,
) -> dict[str, Any]:
    import httpx

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_text(system, schema_hint)},
            {"role": "user", "content": user},
        ],
    }
    if use_json_object:
        payload["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }
    client = None
    try:
        import httpx

        client = _open_client(timeout)
        res = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
        )
        if res.status_code >= 400:
            # Some free models reject response_format — retry once without it.
            if use_json_object and res.status_code in (400, 422):
                return openai_compatible_json(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    system=system,
                    user=user,
                    schema_hint=schema_hint,
                    extra_headers=extra_headers,
                    timeout=timeout,
                    provider_label=provider_label,
                    use_json_object=False,
                    require_model_match=require_model_match,
                )
            _raise_http(provider_label, res)
        try:
            body = res.json()
            if require_model_match and body.get("model") != model:
                raise LlmHttpError(provider_label, None, "served model identity does not match the requested checkpoint", category="model_unavailable")
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LlmHttpError(
                provider_label,
                None,
                "malformed provider response",
                category="invalid_response",
            ) from exc
    except httpx.TimeoutException as exc:
        raise _timeout_error(provider_label, exc) from exc
    except LlmHttpError:
        raise
    except httpx.HTTPError as exc:
        raise _transport_error(provider_label, exc) from exc
    finally:
        if client is not None:
            _close_client(client)
    if request_cancelled():
        raise LlmHttpError(
            provider_label, None, "client disconnected", category="client_cancelled"
        )
    return parse_json_content(content if isinstance(content, str) else str(content or ""))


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
    # Prefer header so keys never appear in request URLs / httpx error strings.
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    client = None
    text = ""
    try:
        import httpx

        client = _open_client(timeout)
        res = client.post(url, headers=headers, json=payload)
        if res.status_code >= 400:
            _raise_http("gemini", res)
        data = res.json()
        parts = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [])
        )
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    except httpx.TimeoutException as exc:
        raise _timeout_error("gemini", exc) from exc
    except LlmHttpError:
        raise
    except httpx.HTTPError as exc:
        raise _transport_error("gemini", exc) from exc
    finally:
        if client is not None:
            _close_client(client)
    if request_cancelled():
        raise LlmHttpError("gemini", None, "client disconnected", category="client_cancelled")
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
    client = None
    text = ""
    try:
        import httpx

        client = _open_client(timeout)
        res = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if res.status_code >= 400:
            _raise_http("anthropic", res)
        blocks = res.json().get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    except httpx.TimeoutException as exc:
        raise _timeout_error("anthropic", exc) from exc
    except LlmHttpError:
        raise
    except httpx.HTTPError as exc:
        raise _transport_error("anthropic", exc) from exc
    finally:
        if client is not None:
            _close_client(client)
    if request_cancelled():
        raise LlmHttpError(
            "anthropic", None, "client disconnected", category="client_cancelled"
        )
    return parse_json_content(text)
