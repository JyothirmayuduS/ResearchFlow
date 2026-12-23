"""Stage 3 production AI foundation: auth, error classes, fallback, fixtures."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.errors import (  # noqa: E402
    allows_model_fallback,
    classify_http_status,
    is_permanent_provider_failure,
)
from app.llm import LlmHttpError, parse_json_content  # noqa: E402
from app.main import app  # noqa: E402
from app.provider import (  # noqa: E402
    GROQ_UNAVAILABLE_MODELS,
    PROVIDER_MODEL_FALLBACKS,
    PROVIDER_SPECS,
    LiveProviderError,
    _call_provider,
    _models_to_try,
    live_http_error,
)


CHAT_BODY = {
    "raw_idea": "Monitor hostel tank turbidity",
    "user_message": "Which papers should I read?",
    "messages": [],
}


class ServiceAuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self._token = os.environ.get("RESEARCH_AI_SERVICE_TOKEN")
        os.environ["RESEARCH_AI_SERVICE_TOKEN"] = "test-service-token"
        os.environ["AI_MODE"] = "fixture"
        self.client = TestClient(app)

    def tearDown(self) -> None:
        if self._token is None:
            os.environ.pop("RESEARCH_AI_SERVICE_TOKEN", None)
        else:
            os.environ["RESEARCH_AI_SERVICE_TOKEN"] = self._token

    def test_missing_service_token_config_fails_closed(self) -> None:
        os.environ["RESEARCH_AI_SERVICE_TOKEN"] = ""
        res = self.client.post("/v1/idea/chat", json=CHAT_BODY)
        self.assertEqual(res.status_code, 503)
        self.assertIn("RESEARCH_AI_SERVICE_TOKEN", res.json()["detail"])

    def test_missing_incoming_credentials_are_rejected(self) -> None:
        res = self.client.post("/v1/idea/chat", json=CHAT_BODY)
        self.assertEqual(res.status_code, 401)

    def test_invalid_service_token_is_rejected(self) -> None:
        res = self.client.post(
            "/v1/idea/chat",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer wrong-token"},
        )
        self.assertEqual(res.status_code, 401)

    def test_valid_service_token_allows_fixture_chat(self) -> None:
        res = self.client.post(
            "/v1/idea/chat",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer test-service-token"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("reply", body["output"])
        self.assertEqual(body["_meta"]["provider"], "fixture")
        self.assertTrue(body["_meta"].get("request_id"))
        self.assertIn("latency_ms", body["_meta"])

    def test_health_reports_auth_configuration_without_secrets(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["service_auth"], "configured")
        self.assertIn(body["live_ready"], ("yes", "no"))
        self.assertNotIn("test-service-token", res.text)

    def test_protected_routes_reject_missing_token(self) -> None:
        payloads = {
            "/v1/idea/clarify": {"raw_idea": "Monitor hostel tank turbidity"},
            "/v1/idea/chat": CHAT_BODY,
            "/v1/idea/chat/compare": CHAT_BODY,
            "/v1/idea/brief": {
                "raw_idea": "Monitor hostel tank turbidity",
                "answers": [],
            },
            "/v1/idea/questions": {
                "brief_title": "Hostel tank turbidity",
                "brief_body": {
                    "problem": "Tank water quality is unchecked",
                    "motivation": "Students need safe water",
                    "scope": "One hostel tank",
                    "assumptions": [],
                    "constraints": [],
                    "candidate_directions": [],
                    "risks": [],
                    "open_questions": [],
                },
            },
        }
        for path, payload in payloads.items():
            res = self.client.post(path, json=payload)
            self.assertEqual(res.status_code, 401, path)

    def test_production_host_rejects_fixture_mode(self) -> None:
        previous_render = os.environ.get("RENDER")
        os.environ["RENDER"] = "true"
        try:
            res = self.client.post(
                "/v1/idea/chat",
                json=CHAT_BODY,
                headers={"Authorization": "Bearer test-service-token"},
            )
            self.assertEqual(res.status_code, 503)
            self.assertIn("AI_MODE=live", res.json()["detail"])
        finally:
            if previous_render is None:
                os.environ.pop("RENDER", None)
            else:
                os.environ["RENDER"] = previous_render


class ProviderReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def tearDown(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def test_status_classification(self) -> None:
        self.assertEqual(classify_http_status(401), "auth")
        self.assertEqual(classify_http_status(403), "auth")
        self.assertEqual(classify_http_status(402), "quota")
        self.assertEqual(classify_http_status(429), "rate_limit")
        self.assertEqual(classify_http_status(503), "unavailable")
        self.assertEqual(classify_http_status(None), "unavailable")
        self.assertTrue(is_permanent_provider_failure("auth"))
        self.assertTrue(is_permanent_provider_failure("quota"))
        self.assertFalse(is_permanent_provider_failure("rate_limit"))
        self.assertTrue(allows_model_fallback("model_unavailable"))

    def test_auth_failure_does_not_try_fallback_models(self) -> None:
        calls: list[str] = []

        def boom(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            raise LlmHttpError(provider, 401, "invalid api key")

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=boom):
                with self.assertRaises(LiveProviderError) as ctx:
                    _call_provider("groq", "sys", "user", "schema")
        self.assertIn("[auth]", str(ctx.exception))
        self.assertEqual(calls, [_models_to_try("groq")[0]])

    def test_rate_limit_retries_once_then_falls_back(self) -> None:
        calls: list[str] = []
        models = _models_to_try("groq")
        self.assertGreaterEqual(len(models), 2)

        def flaky(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            if model == models[0]:
                raise LlmHttpError(provider, 429, "rate limited")
            return {"status": "ok", "output": {"reply": "fallback model answered well"}}

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch("app.provider.time.sleep", return_value=None):
                with patch("app.provider._invoke_provider_model", side_effect=flaky):
                    raw, model = _call_provider("groq", "sys", "user", "schema")
        self.assertEqual(model, models[1])
        self.assertEqual(calls[0], models[0])
        self.assertEqual(calls[1], models[0])  # one bounded retry
        self.assertEqual(calls[2], models[1])
        self.assertIn("reply", raw["output"])

    def test_existing_fallback_order_is_unchanged(self) -> None:
        self.assertEqual(
            PROVIDER_SPECS["groq"].default_model,
            "openai/gpt-oss-20b",
        )
        self.assertEqual(
            PROVIDER_SPECS["gemini"].default_model,
            "gemini-3.5-flash-lite",
        )
        self.assertEqual(
            PROVIDER_SPECS["openrouter"].default_model,
            "google/gemma-4-31b-it:free",
        )
        self.assertEqual(
            PROVIDER_SPECS["huggingface"].default_model,
            "Qwen/Qwen2.5-7B-Instruct",
        )
        self.assertEqual(
            PROVIDER_MODEL_FALLBACKS["openrouter"],
            (
                "google/gemma-4-31b-it:free",
                "google/gemma-4-26b-a4b-it:free",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "meta/muse-ember-1.1:free",
            ),
        )
        self.assertEqual(
            PROVIDER_MODEL_FALLBACKS["huggingface"],
            (
                "Qwen/Qwen2.5-7B-Instruct",
                "meta-llama/Meta-Llama-3.1-8B-Instruct",
            ),
        )
        self.assertEqual(
            PROVIDER_MODEL_FALLBACKS["groq"],
            (
                "openai/gpt-oss-20b",
                "openai/gpt-oss-120b",
            ),
        )
        self.assertNotIn("llama-3.1-8b-instant", PROVIDER_MODEL_FALLBACKS["groq"])
        self.assertIn("llama-3.1-8b-instant", GROQ_UNAVAILABLE_MODELS)

    def test_groq_skips_enterprise_model_even_when_env_pins_it(self) -> None:
        with patch.dict(os.environ, {"GROQ_MODEL": "llama-3.1-8b-instant"}, clear=False):
            models = _models_to_try("groq")
        self.assertNotIn("llama-3.1-8b-instant", models)
        self.assertGreaterEqual(len(models), 1)
        self.assertEqual(models[0], "openai/gpt-oss-20b")

    def test_student_error_hides_groq_model_ids(self) -> None:
        exc = LiveProviderError(
            "All configured live providers failed. "
            "[model_unavailable] groq: HTTP 404 The model `llama-3.1-8b-instant` "
            "does not exist or you do not have access to it. | "
            "[timeout] request deadline exhausted"
        )
        http = live_http_error(exc)
        self.assertNotIn("llama-3.1-8b-instant", str(http.detail))
        self.assertNotIn("HTTP 404", str(http.detail))
        self.assertNotIn("deadline exhausted", str(http.detail).lower())
        self.assertIn("retry", str(http.detail).lower())

    def test_malformed_json_is_invalid_response(self) -> None:
        with self.assertRaises(LlmHttpError) as ctx:
            parse_json_content("not-json")
        self.assertIn("malformed JSON", str(ctx.exception))
        self.assertEqual(ctx.exception.category, "invalid_response")
        with self.assertRaises(LlmHttpError):
            parse_json_content("")


if __name__ == "__main__":
    unittest.main()
