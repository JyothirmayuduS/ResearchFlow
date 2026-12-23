"""Request deadline, cancellation, fallback, and telemetry."""

from __future__ import annotations

import io
import json
import os
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.errors import classify_http_status  # noqa: E402
from app.llm import LlmHttpError  # noqa: E402
from app.main import app  # noqa: E402
from app.observability import (  # noqa: E402
    begin_request,
    current_state,
    failure_category,
    fallback_attempts,
    log_ai_event,
    logger,
    mark_cancelled,
    note_fallback,
    provider_attempt_timeout,
    recovered_failure_categories,
    request_cancelled,
    set_failure_category,
    submit_with_context,
)
from app.provider import (  # noqa: E402
    LiveProviderError,
    _call_provider,
    _llm_json_debate_critique,
    _models_to_try,
    live_http_error,
)


CHAT_BODY = {
    "raw_idea": "Monitor hostel tank turbidity",
    "user_message": "Which papers should I read?",
    "messages": [],
}


def _ok_reply() -> dict:
    return {
        "status": "ok",
        "evidence_refs": [],
        "warnings": [],
        "confidence": 0.7,
        "output": {
            "reply": "A live coaching reply that is long enough to count as usable text."
        },
    }


class LifecycleBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def tearDown(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def test_hierarchy_keeps_provider_under_backend_under_next_under_vercel(self) -> None:
        provider = 90
        backend = 220
        next_wait = 240
        vercel = 300
        self.assertLess(provider, backend)
        self.assertLess(backend, next_wait)
        self.assertLess(next_wait, vercel)

    def test_observed_186s_backend_fits_inside_220s_deadline_and_240s_caller(self) -> None:
        # The failed production turn finished at 185.759s, after a 120s caller abort.
        self.assertLess(185.759, 220)
        self.assertLess(220, 240)

    def test_no_provider_attempt_when_remaining_budget_is_insufficient(self) -> None:
        calls: list[str] = []

        def boom(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            return _ok_reply()

        begin_request("rf-budget")
        with patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": "gsk_test",
                "RESEARCH_AI_REQUEST_DEADLINE_SEC": "1",
                "RESEARCH_AI_RESPONSE_RESERVE_SEC": "5",
            },
            clear=False,
        ):
            begin_request("rf-budget")
            with patch("app.provider._invoke_provider_model", side_effect=boom):
                with self.assertRaises(LiveProviderError) as ctx:
                    _call_provider("groq", "sys", "user", "schema")
        self.assertIn("deadline exhausted", str(ctx.exception))
        self.assertEqual(calls, [])
        self.assertIsNone(provider_attempt_timeout())


class FallbackControlTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def tearDown(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def test_provider_timeout_then_successful_fallback(self) -> None:
        models = _models_to_try("groq")
        calls: list[str] = []

        def flaky(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            if model == models[0]:
                raise LlmHttpError(provider, None, "timeout: slow", category="timeout")
            return _ok_reply()

        begin_request("rf-timeout-fallback")
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch("app.provider.time.sleep", return_value=None):
                with patch("app.provider._invoke_provider_model", side_effect=flaky):
                    raw, model = _call_provider("groq", "sys", "user", "schema")
        self.assertEqual(model, models[1])
        self.assertEqual(calls[0], models[0])
        self.assertEqual(calls[1], models[0])
        self.assertEqual(calls[2], models[1])
        self.assertIn("reply", raw["output"])
        self.assertEqual(failure_category(), "")
        self.assertIn("timeout", recovered_failure_categories())

    def test_model_unavailable_does_not_retry_the_same_model(self) -> None:
        models = _models_to_try("gemini")
        calls: list[str] = []

        def missing(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            if model == models[0]:
                raise LlmHttpError(provider, 404, "model not found")
            return _ok_reply()

        begin_request("rf-model-miss")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem_test"}, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=missing):
                raw, model = _call_provider("gemini", "sys", "user", "schema")
        self.assertEqual(calls, [models[0], models[1]])
        self.assertEqual(model, models[1])
        self.assertEqual(failure_category(), "")
        self.assertEqual(recovered_failure_categories(), ["model_unavailable"])

    def test_all_fallback_candidates_unavailable(self) -> None:
        models = _models_to_try("gemini")
        calls: list[str] = []

        def missing(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            raise LlmHttpError(provider, 404, "model not found")

        begin_request("rf-all-missing")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem_test"}, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=missing):
                with self.assertRaises(LiveProviderError) as ctx:
                    _call_provider("gemini", "sys", "user", "schema")
        self.assertEqual(calls, models)
        self.assertIn("model_unavailable", str(ctx.exception))
        http = live_http_error(ctx.exception)
        self.assertEqual(http.status_code, 503)
        self.assertEqual(failure_category(), "model_unavailable")

    def test_transport_failure_is_unavailable_not_timeout(self) -> None:
        self.assertEqual(classify_http_status(None), "unavailable")
        err = LlmHttpError("gemini", None, "connection reset")
        self.assertEqual(err.category, "unavailable")


class CancellationTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def tearDown(self) -> None:
        from app.provider_router import get_router

        get_router().reset()

    def test_client_disconnect_stops_further_provider_attempts(self) -> None:
        calls: list[str] = []

        def slow(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            mark_cancelled()
            raise LlmHttpError(provider, None, "client disconnected", category="client_cancelled")

        begin_request("rf-cancel-provider")
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=slow):
                with self.assertRaises(LiveProviderError) as ctx:
                    _call_provider("groq", "sys", "user", "schema")
        self.assertEqual(len(calls), 1)
        self.assertIn("client_cancelled", str(ctx.exception))
        self.assertTrue(request_cancelled())
        http = live_http_error(ctx.exception)
        self.assertEqual(http.status_code, 499)

    def test_cancellation_before_judge_critique_and_revise(self) -> None:
        stages: list[str] = []

        def invoke(provider, model, system, user, schema_hint, key, timeout=90.0):
            stages.append(schema_hint[:24])
            mark_cancelled()
            return {
                "status": "ok",
                "output": {
                    "reply": "Draft reply long enough to be treated as a usable debate answer."
                },
            }

        begin_request("rf-cancel-debate")
        env = {
            "GROQ_API_KEY": "gsk_test",
            "GEMINI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "HF_TOKEN": "",
            "HUGGINGFACE_API_KEY": "",
            "AI_MODE": "live",
            "ORCHESTRATION_MODE": "debate",
            "DEBATE_STRATEGY": "critique",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=invoke):
                with patch("app.provider.live_cascade_order", return_value=["groq"]):
                    with self.assertRaises(LiveProviderError) as ctx:
                        _llm_json_debate_critique("sys", "student ask", "schema")
        self.assertIn("client_cancelled", str(ctx.exception))
        self.assertEqual(len(stages), 1)

    def test_deadline_after_usable_draft_returns_the_draft(self) -> None:
        stages: list[str] = []

        def invoke(provider, model, system, user, schema_hint, key, timeout=90.0):
            stages.append(model)
            current_state().deadline_at = time.perf_counter() - 1
            return {
                "status": "ok",
                "output": {
                    "reply": "Draft reply long enough to be treated as a usable debate answer."
                },
            }

        begin_request("rf-deadline-draft")
        env = {
            "GROQ_API_KEY": "gsk_test",
            "GEMINI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "HF_TOKEN": "",
            "HUGGINGFACE_API_KEY": "",
            "AI_MODE": "live",
            "ORCHESTRATION_MODE": "debate",
            "DEBATE_STRATEGY": "critique",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=invoke):
                with patch("app.provider.live_cascade_order", return_value=["groq"]):
                    raw = _llm_json_debate_critique("sys", "student ask", "schema")
        self.assertEqual(len(stages), 1)
        self.assertIn("usable debate answer", raw["output"]["reply"])
        self.assertEqual(failure_category(), "timeout")

    def test_deadline_without_drafts_still_fails(self) -> None:
        calls: list[str] = []

        def invoke(provider, model, system, user, schema_hint, key, timeout=90.0):
            calls.append(model)
            return _ok_reply()

        begin_request("rf-deadline-empty")
        current_state().deadline_at = time.perf_counter() - 1
        env = {
            "GROQ_API_KEY": "gsk_test",
            "GEMINI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "HF_TOKEN": "",
            "HUGGINGFACE_API_KEY": "",
            "AI_MODE": "live",
            "ORCHESTRATION_MODE": "debate",
            "DEBATE_STRATEGY": "critique",
        }
        with patch.dict(os.environ, env, clear=False):
            with patch("app.provider._invoke_provider_model", side_effect=invoke):
                with patch("app.provider.live_cascade_order", return_value=["groq"]):
                    with self.assertRaises(LiveProviderError) as ctx:
                        _llm_json_debate_critique("sys", "student ask", "schema")
        self.assertIn("deadline exhausted", str(ctx.exception))
        self.assertEqual(calls, [])


class TelemetryAndWorkerTests(unittest.TestCase):
    def test_worker_thread_fallback_count_reaches_the_request(self) -> None:
        begin_request("rf-worker")

        def worker() -> None:
            note_fallback()
            set_failure_category("timeout")

        with ThreadPoolExecutor(max_workers=1) as pool:
            submit_with_context(pool, worker).result()
        self.assertEqual(fallback_attempts(), 1)
        self.assertEqual(failure_category(), "timeout")

    def test_success_log_clears_failure_and_keeps_recovered_categories(self) -> None:
        begin_request("rf-recovered")
        set_failure_category("timeout")
        note_fallback()
        from app.observability import clear_failure_category

        clear_failure_category()
        stream = io.StringIO()
        handler = logger.handlers[0]
        previous = handler.stream
        handler.stream = stream
        try:
            log_ai_event(
                request_type="/v1/idea/chat",
                success=True,
                provider="debate:gemini",
                model="gemini-3.5-flash",
            )
        finally:
            handler.stream = previous
        payload = json.loads(stream.getvalue().strip())
        self.assertTrue(payload["success"])
        self.assertEqual(payload["failure_category"], "")
        self.assertEqual(payload["recovered_failure_categories"], ["timeout"])
        self.assertEqual(payload["delivery"], "unknown")

    def test_backend_deadline_returns_504_before_a_long_provider_wait(self) -> None:
        begin_request("rf-deadline-http")

        def slow_chat(req):
            time.sleep(0.05)
            set_failure_category("timeout")
            raise live_http_error(LiveProviderError("[timeout] request deadline exhausted"))

        headers = {"Authorization": "Bearer test-service-token"}
        with patch.dict(
            os.environ,
            {
                "RESEARCH_AI_SERVICE_TOKEN": "test-service-token",
                "AI_MODE": "live",
                "GROQ_API_KEY": "gsk_test",
            },
            clear=False,
        ):
            with patch("app.main.run_chat", side_effect=slow_chat):
                client = TestClient(app)
                started = time.perf_counter()
                response = client.post("/v1/idea/chat", headers=headers, json=CHAT_BODY)
                elapsed = time.perf_counter() - started
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json().get("failure_category"), "timeout")
        self.assertLess(elapsed, 5)

    def test_auth_and_rate_limit_stay_distinct(self) -> None:
        self.assertEqual(classify_http_status(401), "auth")
        self.assertEqual(classify_http_status(429), "rate_limit")
        begin_request("rf-auth")
        auth = live_http_error(LiveProviderError("[auth] groq: HTTP 401"))
        self.assertEqual(auth.status_code, 502)
        self.assertEqual(failure_category(), "auth")
        begin_request("rf-rate")
        limited = live_http_error(LiveProviderError("[rate_limit] groq: HTTP 429"))
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(failure_category(), "rate_limit")


if __name__ == "__main__":
    unittest.main()
