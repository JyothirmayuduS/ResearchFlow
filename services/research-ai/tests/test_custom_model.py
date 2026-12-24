import json
import os
import unittest
from unittest.mock import patch, MagicMock

from app import provider
from app.custom_model import custom_configured
from app.health import health_snapshot
from app.llm import LlmHttpError, openai_compatible_json
from app.schemas import ChatRequest
from app.provider_router import get_router


CONFIG = {"RESEARCHFLOW_MODEL_MODE": "custom", "RESEARCHFLOW_MODEL_ID": "researchflow-qwen25-7b-v1",
          "RESEARCHFLOW_MODEL_BASE_URL": "https://model.example.test/v1", "RESEARCHFLOW_MODEL_API_KEY": "test-secret",
          "GROQ_API_KEY": "legacy-key", "GEMINI_API_KEY": "legacy-key", "HF_TOKEN": "legacy-key",
          "AI_PROVIDER": "groq", "ORCHESTRATION_MODE": "panel", "AI_MODE": "fixture", "UNIVERSAL_INTELLIGENCE_MODE": "off"}


class CustomModelTests(unittest.TestCase):
    def setUp(self):
        get_router().reset()
        provider.reset_live_meta()
        self.env = patch.dict(os.environ, CONFIG, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_custom_mode_overrides_every_legacy_setting(self):
        self.assertTrue(custom_configured())
        self.assertEqual(provider.ai_mode(), "live")
        self.assertEqual(provider.orchestration_mode(), "single")
        self.assertEqual(provider.live_cascade_order(), ["researchflow"])
        self.assertEqual(provider._models_to_try("groq"), [])
        self.assertEqual(provider._models_to_try("researchflow"), [CONFIG["RESEARCHFLOW_MODEL_ID"]])
        self.assertEqual(health_snapshot()["configured_providers"], ["researchflow"])

    def test_missing_owned_checkpoint_fails_closed(self):
        with patch.dict(os.environ, {"RESEARCHFLOW_MODEL_ID": ""}):
            self.assertEqual(provider.live_cascade_order(), [])
            with self.assertRaises(Exception) as caught:
                provider.run_chat(ChatRequest(raw_idea="", user_message="hello"))
            self.assertEqual(caught.exception.status_code, 503)

    def test_insecure_endpoint_and_base_model_are_rejected(self):
        for field, value in [("RESEARCHFLOW_MODEL_BASE_URL", "http://remote.example/v1"),
                             ("RESEARCHFLOW_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")]:
            with patch.dict(os.environ, {field: value}):
                self.assertFalse(custom_configured())

    def test_unknown_mode_cannot_enable_legacy_providers(self):
        with patch.dict(os.environ, {"RESEARCHFLOW_MODEL_MODE": "custmo"}):
            self.assertFalse(custom_configured())
            self.assertEqual(provider.ai_mode(), "live")
            self.assertEqual(provider.live_cascade_order(), [])

    def test_outage_never_calls_external_model(self):
        with patch("app.provider._call_provider", side_effect=provider.LiveProviderError("[unavailable] offline")) as call:
            with self.assertRaises(provider.LiveProviderError):
                provider._call_routed_json("balanced", "system", "user", "schema")
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.args[0], "researchflow")

    def test_owned_model_identity_mismatch_fails(self):
        response = MagicMock(status_code=200)
        response.json.return_value = {"model": "base-model", "choices": [{"message": {"content": json.dumps({"ok": True})}}]}
        client = MagicMock()
        client.post.return_value = response
        with patch("app.llm._open_client", return_value=client), patch("app.llm._close_client"):
            with self.assertRaises(LlmHttpError) as caught:
                openai_compatible_json(base_url=CONFIG["RESEARCHFLOW_MODEL_BASE_URL"], api_key="key", model=CONFIG["RESEARCHFLOW_MODEL_ID"],
                                       system="system", user="user", schema_hint="schema", require_model_match=True)
            self.assertEqual(caught.exception.category, "model_unavailable")

    def test_chat_and_compare_use_only_our_model(self):
        reply = {"status": "ok", "output": {"reply": "Hello! What research problem would you like to investigate?"}}
        request = ChatRequest(raw_idea="", user_message="hello")
        with patch("app.provider._invoke_provider_model", return_value=reply) as invoke:
            result = provider.run_chat(request)
            self.assertIn("Hello", result.output["reply"])
            compared = provider.run_chat_compare(request)
            self.assertEqual(compared["results"][0]["provider"], "researchflow")
            self.assertTrue(all(call.args[0] == "researchflow" and call.args[1] == CONFIG["RESEARCHFLOW_MODEL_ID"] for call in invoke.call_args_list))

    def test_owned_gpu_timeout_and_busy_do_not_retry(self):
        for category, status in [("timeout", None), ("rate_limit", 429), ("unavailable", 503)]:
            get_router().reset()
            with self.subTest(category=category), patch(
                "app.provider._invoke_provider_model",
                side_effect=LlmHttpError("researchflow", status, "temporary failure", category=category),
            ) as invoke:
                with self.assertRaises(provider.LiveProviderError) as caught:
                    provider._call_provider("researchflow", "system", "user", "schema")
                self.assertIn(category, str(caught.exception))
                self.assertEqual(invoke.call_count, 1)
                if category == "rate_limit":
                    self.assertTrue(get_router().is_model_available("researchflow", CONFIG["RESEARCHFLOW_MODEL_ID"]))

    def test_retrieval_does_not_launch_short_gpu_reranking(self):
        from app.semantic_planner import build_deterministic_plan
        plan = build_deterministic_plan("Compare published papers about smartphone respiratory rate estimation")
        self.assertTrue(plan.run_literature_retrieval)
        with patch("app.academic_hooks.search_literature_candidates", return_value=([{}, {}, {}], [])), patch(
            "app.retrieval_intelligence.filter_and_package_evidence"
        ) as package:
            provider._retrieve_evidence_for_plan(plan)
        self.assertTrue(package.called)
        self.assertIsNone(package.call_args.kwargs["rerank_llm_call"])

    def test_owned_chat_uses_no_short_repair_callback(self):
        from app.response_verifier import verify_and_repair
        reply = {"status": "ok", "output": {"reply": "Hello! What research problem would you like to investigate?"}}
        with patch("app.provider._invoke_provider_model", return_value=reply), patch(
            "app.response_verifier.verify_and_repair", wraps=verify_and_repair
        ) as checker:
            provider.run_chat(ChatRequest(raw_idea="", user_message="hello"))
        self.assertTrue(checker.called)
        self.assertIsNone(checker.call_args.kwargs["repair_llm_call"])
