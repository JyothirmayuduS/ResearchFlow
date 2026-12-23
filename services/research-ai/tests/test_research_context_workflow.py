"""Shared project-context flow across Idea Analyst operations."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.provider import (  # noqa: E402
    run_brief,
    run_chat,
    run_chat_compare,
    run_clarify,
    run_questions,
)
from app.research_context import context_as_dict, resolve_research_context  # noqa: E402
from app.schemas import (  # noqa: E402
    BriefBody,
    BriefRequest,
    ChatRequest,
    ClarifyRequest,
    QuestionsRequest,
)


IDEA = "Measure nitrate concentration in seawater samples using voltammetry."


class ResearchContextWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._token = os.environ.get("RESEARCH_AI_SERVICE_TOKEN")
        os.environ["RESEARCH_AI_SERVICE_TOKEN"] = "test-service-token"
        os.environ["AI_MODE"] = "fixture"
        self.client = TestClient(app)
        self.headers = {"Authorization": "Bearer test-service-token"}

    def tearDown(self) -> None:
        if self._token is None:
            os.environ.pop("RESEARCH_AI_SERVICE_TOKEN", None)
        else:
            os.environ["RESEARCH_AI_SERVICE_TOKEN"] = self._token

    def test_clarify_establishes_context_consumed_by_later_chat(self) -> None:
        clarified = run_clarify(ClarifyRequest(raw_idea=IDEA))
        self.assertIsNotNone(clarified.research_context)
        established = clarified.research_context or {}
        self.assertTrue(
            any(
                "seawater" in str(item).lower()
                for item in (established.get("sample_or_population") or {}).get("values") or []
            )
        )

        chat = run_chat(
            ChatRequest(
                raw_idea=IDEA,
                user_message="Which papers should I read?",
                messages=[],
                prior_context=established,
            )
        )
        sample_values = (
            (chat.research_context or {}).get("sample_or_population") or {}
        ).get("values") or []
        self.assertTrue(any("seawater" in str(item).lower() for item in sample_values))

    def test_clarification_correction_updates_shared_context(self) -> None:
        prior = resolve_research_context(IDEA)
        updated = resolve_research_context(
            "Use stormwater instead.",
            idea=IDEA,
            prior_context=context_as_dict(prior),
        )
        values = [item.lower() for item in updated.sample_or_population.values]
        self.assertTrue(any("stormwater" in item for item in values))
        self.assertFalse(any("seawater" in item for item in values))

        brief = run_brief(
            BriefRequest(
                raw_idea=IDEA,
                answers=[{"question": "Which sample?", "answer": "Use stormwater instead."}],
                prior_context=context_as_dict(updated),
            )
        )
        brief_values = [
            str(item).lower()
            for item in ((brief.research_context or {}).get("sample_or_population") or {}).get(
                "values"
            )
            or []
        ]
        self.assertTrue(any("stormwater" in item for item in brief_values))
        self.assertFalse(any("seawater" in item for item in brief_values))

    def test_compare_receives_the_same_established_context(self) -> None:
        prior = resolve_research_context(IDEA)
        compared = run_chat_compare(
            ChatRequest(
                raw_idea=IDEA,
                user_message="What should I measure first?",
                messages=[],
                prior_context=context_as_dict(prior),
            )
        )
        values = (
            (compared.get("research_context") or {}).get("sample_or_population") or {}
        ).get("values") or []
        self.assertTrue(any("seawater" in str(item).lower() for item in values))

    def test_questions_use_approved_brief_without_rewriting_it(self) -> None:
        brief_body = BriefBody(
            problem="Nitrate in seawater is hard to monitor",
            motivation="Coastal students need a low-cost check",
            scope="One shoreline site",
            assumptions=[],
            constraints=[],
            candidate_directions=[],
            risks=[],
            open_questions=[],
        )
        original = brief_body.model_dump()
        prior = resolve_research_context(IDEA)
        result = run_questions(
            QuestionsRequest(
                brief_title="Seawater nitrate",
                brief_body=brief_body,
                prior_context=context_as_dict(prior),
                raw_idea=IDEA,
            )
        )
        self.assertEqual(brief_body.model_dump(), original)
        self.assertIsNotNone(result.research_context)
        values = (
            (result.research_context or {}).get("sample_or_population") or {}
        ).get("values") or []
        self.assertTrue(any("seawater" in str(item).lower() for item in values))

    def test_questions_do_not_revive_a_superseded_sample(self) -> None:
        prior = resolve_research_context(IDEA)
        corrected = resolve_research_context(
            "Use stormwater instead.",
            idea=IDEA,
            prior_context=context_as_dict(prior),
        )
        brief_body = BriefBody(
            problem="Nitrate in stormwater is hard to monitor",
            motivation="Coastal students need a low-cost check",
            scope="One shoreline site",
            assumptions=[],
            constraints=[],
            candidate_directions=[],
            risks=[],
            open_questions=[],
        )
        result = run_questions(
            QuestionsRequest(
                brief_title="Stormwater nitrate",
                brief_body=brief_body,
                prior_context=context_as_dict(corrected),
                raw_idea=IDEA,
            )
        )
        sample = (result.research_context or {}).get("sample_or_population") or {}
        values = [str(item).lower() for item in sample.get("values") or []]
        self.assertEqual(sample.get("status"), "known")
        self.assertTrue(any("stormwater" in item for item in values))
        self.assertFalse(any("seawater" in item for item in values))
        self.assertFalse((result.research_context or {}).get("needs_clarification"))

    def test_conflicting_follow_up_sets_needs_clarification(self) -> None:
        prior = resolve_research_context("Measure metals in seawater samples.")
        conflicted = resolve_research_context(
            "The samples are stormwater.",
            prior_context=context_as_dict(prior),
        )
        self.assertEqual(conflicted.sample_or_population.status, "conflicting")
        self.assertTrue(conflicted.needs_clarification)

        clarified = run_clarify(
            ClarifyRequest(
                raw_idea="Measure metals in seawater samples. The samples are stormwater.",
                prior_context=context_as_dict(prior),
            )
        )
        self.assertEqual(clarified.status, "needs_input")
        questions = " ".join(
            str(item.get("question") or "")
            for item in (clarified.output.get("questions") or [])
        ).lower()
        self.assertIn("conflicting", questions)

    def test_context_endpoint_requires_auth_and_returns_merged_context(self) -> None:
        denied = self.client.post("/v1/idea/context", json={"text": IDEA})
        self.assertEqual(denied.status_code, 401)

        first = self.client.post(
            "/v1/idea/context",
            json={"text": IDEA, "idea": IDEA},
            headers=self.headers,
        )
        self.assertEqual(first.status_code, 200)
        body = first.json()["research_context"]
        second = self.client.post(
            "/v1/idea/context",
            json={
                "text": "Which papers should I read?",
                "idea": IDEA,
                "history": [],
                "prior_context": body,
            },
            headers=self.headers,
        )
        self.assertEqual(second.status_code, 200)
        values = (
            second.json()["research_context"].get("sample_or_population") or {}
        ).get("values") or []
        self.assertTrue(any("seawater" in str(item).lower() for item in values))


if __name__ == "__main__":
    unittest.main()
