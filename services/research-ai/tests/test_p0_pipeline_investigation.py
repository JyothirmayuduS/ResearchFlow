"""P0 End-to-End Intelligence Pipeline Investigation — regression & generalization tests.

Covers:
1. Multi-entity shortlist + literature retrieval (e.g. 4-idea shortlist where
   follow-up phrasing contains meta-words like 'shortlist two from these four').
2. Per-entity relevance evaluation so a paper on Entity A is not rejected for
   not mentioning Entity B, while unrelated domains (e.g. IoT/ESP32) are rejected.
3. Explicit retrieval_status states:
   not_required | skipped_no_topic | attempted_failed | completed_empty | completed_with_evidence.
4. Provider fallback parity (context + evidence preserved across fallback models).
5. Held-out unseen discipline multi-turn shortlisting.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.conversation_memory import build_conversation_memory, resolve_references  # noqa: E402
from app.provider import run_chat  # noqa: E402
from app.provider_router import get_router  # noqa: E402
from app.retrieval_intelligence import (  # noqa: E402
    build_scientific_queries,
    filter_and_package_evidence,
    format_evidence_for_prompt,
)
from app.schemas import ChatMessage, ChatRequest  # noqa: E402
from app.semantic_planner import build_deterministic_plan  # noqa: E402


class P0PipelineInvestigationTests(unittest.TestCase):
    def setUp(self) -> None:
        get_router().reset()

    def test_four_idea_shortlist_generates_entity_queries_not_meta_words(self) -> None:
        prior = (
            "Here are four candidate directions:\n\n"
            "1. **Low-light object detection** — improving detection under severe illumination drop.\n"
            "2. **Code-mixed sentiment classification** — handling bilingual social text.\n"
            "3. **Electricity demand forecasting** — short-term grid load prediction.\n"
            "4. **Graph-based recommendation systems** — modeling user-item interaction graphs.\n"
        )
        msg = (
            "Shortlist two from these four ideas based on feasibility, and for each "
            "find published literature, methods, datasets, experimental results and limitations."
        )
        history = [
            {"role": "user", "content": "Give me 4 BTech final year project ideas."},
            {"role": "assistant", "content": prior},
        ]
        mem = build_conversation_memory(history, msg)
        res = resolve_references(msg, mem)
        self.assertTrue(res.resolved)
        self.assertEqual(len(res.resolved_entities), 4)

        plan = build_deterministic_plan(
            msg,
            raw_idea="Give me 4 BTech final year project ideas.",
            history=history,
            resolved_entities=[e.label for e in res.resolved_entities],
            resolved_operation=res.operation,
        )
        self.assertTrue(plan.understanding.domain_specified)
        self.assertTrue(plan.run_literature_retrieval)
        self.assertEqual(plan.response_mode, "evidence_grounded")
        queries = build_scientific_queries(plan)
        joined = " | ".join(queries).lower()
        self.assertIn("low-light object detection", joined)
        self.assertIn("code-mixed sentiment classification", joined)
        self.assertIn("electricity demand forecasting", joined)
        self.assertIn("graph-based recommendation systems", joined)
        for meta in ("shortlist", "feasibility", "published", "limitations"):
            self.assertNotIn(meta, joined.split())

        # Verify per-entity relevance keeps papers matching ANY of the 4 entities
        # and rejects unrelated IoT/ESP32 papers.
        pool = [
            {
                "title": "Retinex-guided low-light object detection for autonomous perception",
                "doi": "10.1000/lowlight-2024",
                "year": 2024,
                "abstract": "Evaluated on ExDark dataset; achieved mAP of 78.4%.",
                "source": "openalex",
                "authors": ["A. Vision"],
            },
            {
                "title": "Transformer models for code-mixed sentiment classification on social media",
                "doi": "10.1000/codemixed-2023",
                "year": 2023,
                "abstract": "Evaluated on Sentimix; achieved F1 of 0.81.",
                "source": "arxiv",
                "authors": ["B. NLP"],
            },
            {
                "title": "ESP32 industrial IoT air quality anomaly detection",
                "doi": "10.1000/iot-air-2025",
                "year": 2025,
                "abstract": "PM2.5 sensor anomaly detection using ESP32 microcontroller.",
                "source": "openalex",
                "authors": ["C. IoT"],
            },
        ]
        pkg = filter_and_package_evidence(pool, plan, queries_used=queries)
        self.assertEqual(pkg.retrieval_status, "completed_with_evidence")
        self.assertEqual(
            set(pkg.allowed_dois),
            {"10.1000/lowlight-2024", "10.1000/codemixed-2023"},
        )
        self.assertIn("10.1000/iot-air-2025", pkg.rejected_dois)

    def test_retrieval_status_states_distinguished_explicitly(self) -> None:
        # 1. skipped_no_topic
        p_no_topic = build_deterministic_plan("give me 4 project ideas")
        pkg_skip = filter_and_package_evidence([], p_no_topic)
        self.assertEqual(pkg_skip.retrieval_status, "skipped_no_topic")
        self.assertIn("skipped_no_topic", format_evidence_for_prompt(pkg_skip))

        # 2. not_required
        p_code = build_deterministic_plan("Debug this Python traceback", raw_idea="Segmentation")
        pkg_not_req = filter_and_package_evidence([], p_code)
        self.assertEqual(pkg_not_req.retrieval_status, "not_required")
        self.assertIn("not_required", format_evidence_for_prompt(pkg_not_req))

        # 3. attempted_failed
        p_lit = build_deterministic_plan(
            "Find papers on photocatalytic CO2 reduction on TiO2",
            raw_idea="Photocatalytic CO2 reduction TiO2",
        )
        pkg_fail = filter_and_package_evidence(
            [], p_lit, queries_used=["photocatalytic CO2 reduction TiO2"], provider_failures=["openalex:TimeoutError"]
        )
        self.assertEqual(pkg_fail.retrieval_status, "attempted_failed")
        self.assertIn("attempted_failed", format_evidence_for_prompt(pkg_fail))

        # 4. completed_empty
        pkg_empty = filter_and_package_evidence(
            [{"title": "Unrelated coffee roasting", "doi": "10.1000/coffee", "abstract": "Coffee beans.", "source": "openalex"}],
            p_lit,
            queries_used=["photocatalytic CO2 reduction TiO2"],
        )
        self.assertEqual(pkg_empty.retrieval_status, "completed_empty")
        self.assertIn("completed_empty", format_evidence_for_prompt(pkg_empty))

    def test_live_shortlist_end_to_end_across_provider_fallback(self) -> None:
        """Primary provider fails with 429; fallback provider receives full resolved context + retrieved evidence."""
        self._assert_shortlist_fallback(429, "rate limited")

    def test_live_shortlist_survives_provider_capacity_503(self) -> None:
        """Capacity exhaustion must preserve evidence and entity context on failover."""
        self._assert_shortlist_fallback(503, "No capacity available for model on the server")

    def _assert_shortlist_fallback(self, http_status: int, error_message: str) -> None:
        prior = (
            "1. **Speleothem monsoon isotope reconstruction**\n"
            "2. **Aerospace composite ultrasonic delamination**\n"
            "3. **Maritime whale bioacoustic detection**\n"
        )
        messages = [
            ChatMessage(role="user", content="Suggest 3 research directions."),
            ChatMessage(role="assistant", content=prior),
        ]
        captured_prompts: list[str] = []

        def fake_candidates(queries, limit=8, budget_sec=None):
            return (
                [
                    {
                        "title": "Ultrasonic phased-array inspection of aerospace composite delamination",
                        "doi": "10.1000/ndt-2024",
                        "year": 2024,
                        "abstract": "CNN achieved accuracy of 94.2% on composite delamination scans.",
                        "source": "openalex",
                        "authors": ["D. NDT"],
                    }
                ],
                [],
            )

        def fake_invoke(provider, model, system, user, schema_hint, key, timeout=90.0):
            if provider == "groq":
                from app.llm import LlmHttpError

                raise LlmHttpError("groq", http_status, error_message)
            captured_prompts.append(user)
            return {
                "status": "ok",
                "output": {
                    "reply": (
                        "Shortlisting from your 3 directions: Aerospace composite ultrasonic delamination "
                        "(10.1000/ndt-2024 reports CNN accuracy of 94.2%) and Maritime whale bioacoustic detection."
                    )
                },
            }

        req = ChatRequest(
            raw_idea="Research ideas",
            messages=messages,
            user_message="Shortlist two from these three ideas and find published literature and results.",
        )
        with patch.dict(
            os.environ,
            {
                "AI_MODE": "live",
                "UNIVERSAL_INTELLIGENCE_MODE": "on",
                "UNIVERSAL_LLM_PLANNER": "off",
                "GROQ_API_KEY": "gsk_test",
                "GEMINI_API_KEY": "gem_test",
                "OPENROUTER_API_KEY": "",
                "HF_TOKEN": "",
            },
            clear=False,
        ), patch("app.academic_hooks.search_literature_candidates", side_effect=fake_candidates), \
             patch("app.provider._invoke_provider_model", side_effect=fake_invoke):
            out = run_chat(req)

        self.assertTrue(captured_prompts)
        prompt = captured_prompts[0]
        self.assertIn("Speleothem monsoon isotope reconstruction", prompt)
        self.assertIn("Aerospace composite ultrasonic delamination", prompt)
        self.assertIn("10.1000/ndt-2024", prompt)
        self.assertIn("10.1000/ndt-2024", out.evidence_refs)
        self.assertIn("Aerospace composite ultrasonic delamination", out.output["reply"])


if __name__ == "__main__":
    unittest.main()
