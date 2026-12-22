"""Stage 5 health and observability checks. No production secrets required."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.health import reset_diagnostic_rate_limit  # noqa: E402
from app.main import app  # noqa: E402
from app.observability import begin_request, log_ai_event, logger  # noqa: E402


class HealthReportingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._token = os.environ.get("RESEARCH_AI_SERVICE_TOKEN")
        self._mode = os.environ.get("AI_MODE")
        self._groq = os.environ.get("GROQ_API_KEY")
        os.environ["RESEARCH_AI_SERVICE_TOKEN"] = "test-service-token"
        os.environ["AI_MODE"] = "live"
        os.environ["GROQ_API_KEY"] = "gsk_health_test_key_do_not_leak"
        reset_diagnostic_rate_limit()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        reset_diagnostic_rate_limit()
        if self._token is None:
            os.environ.pop("RESEARCH_AI_SERVICE_TOKEN", None)
        else:
            os.environ["RESEARCH_AI_SERVICE_TOKEN"] = self._token
        if self._mode is None:
            os.environ.pop("AI_MODE", None)
        else:
            os.environ["AI_MODE"] = self._mode
        if self._groq is None:
            os.environ.pop("GROQ_API_KEY", None)
        else:
            os.environ["GROQ_API_KEY"] = self._groq

    def test_health_separates_keys_from_availability(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["process"], "up")
        self.assertEqual(body["service_auth"], "configured")
        self.assertEqual(body["ai_mode"], "live")
        self.assertEqual(body["ai_mode_source"], "explicit")
        self.assertEqual(body["live_ready"], "yes")
        self.assertEqual(body["provider_keys"]["groq"], "configured")
        self.assertEqual(body["provider_availability"], "unverified")
        self.assertNotIn("gsk_health_test_key_do_not_leak", res.text)
        self.assertNotIn("test-service-token", res.text)

    def test_health_does_not_call_providers(self) -> None:
        with patch("app.health.httpx.Client") as client_cls:
            res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        client_cls.assert_not_called()

    def test_diagnostics_require_service_token(self) -> None:
        res = self.client.get("/v1/diagnostics/providers")
        self.assertEqual(res.status_code, 401)

    def test_diagnostics_probe_without_leaking_keys(self) -> None:
        class FakeResponse:
            status_code = 200

        class FakeClient:
            def __init__(self, timeout=None):
                self.timeout = timeout

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, headers=None):
                self.headers = headers or {}
                return FakeResponse()

        with patch("app.health.httpx.Client", FakeClient):
            res = self.client.get(
                "/v1/diagnostics/providers",
                headers={"Authorization": "Bearer test-service-token"},
            )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["providers"]["groq"]["configured"], "yes")
        self.assertEqual(body["providers"]["groq"]["availability"], "api_reachable")
        self.assertEqual(body["providers"]["gemini"]["availability"], "not_configured")
        self.assertNotIn("gsk_health_test_key_do_not_leak", res.text)
        self.assertNotIn("test-service-token", res.text)

    def test_diagnostics_are_rate_limited(self) -> None:
        class FakeResponse:
            status_code = 200

        class FakeClient:
            def __init__(self, timeout=None):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, headers=None):
                return FakeResponse()

        headers = {"Authorization": "Bearer test-service-token"}
        with patch("app.health.httpx.Client", FakeClient):
            first = self.client.get("/v1/diagnostics/providers", headers=headers)
            second = self.client.get("/v1/diagnostics/providers", headers=headers)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 429)
        self.assertIn("Retry-After", second.headers)


class ObservabilityRedactionTests(unittest.TestCase):
    def test_structured_log_drops_secrets_and_research_content(self) -> None:
        begin_request("req-obs-1")
        stream = io.StringIO()
        handler = logger.handlers[0]
        previous = handler.stream
        handler.stream = stream
        try:
            log_ai_event(
                request_type="/v1/idea/chat",
                success=False,
                provider="groq",
                model="openai/gpt-oss-20b",
                failure_category_value="timeout",
                extra={
                    "authorization": "Bearer super-secret",
                    "api_key": "gsk_secret",
                    "raw_idea": "private student idea",
                    "user_message": "private follow up",
                    "fallback_note": "retry",
                },
            )
        finally:
            handler.stream = previous
        line = stream.getvalue().strip()
        payload = json.loads(line)
        self.assertEqual(payload["request_id"], "req-obs-1")
        self.assertEqual(payload["request_type"], "/v1/idea/chat")
        self.assertEqual(payload["provider"], "groq")
        self.assertEqual(payload["model"], "openai/gpt-oss-20b")
        self.assertEqual(payload["failure_category"], "timeout")
        self.assertFalse(payload["success"])
        self.assertIn("latency_ms", payload)
        self.assertIn("fallback_attempts", payload)
        self.assertEqual(payload["fallback_note"], "retry")
        self.assertNotIn("super-secret", line)
        self.assertNotIn("gsk_secret", line)
        self.assertNotIn("private student idea", line)
        self.assertNotIn("private follow up", line)
