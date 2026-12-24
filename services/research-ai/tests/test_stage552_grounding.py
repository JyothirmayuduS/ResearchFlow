"""Regression and boundary tests, not model-quality evaluation."""
import unittest
from decimal import Decimal
from unittest.mock import patch

from app.adaptive_prompts import build_adaptive_prompts
from app.reasoning_scope import split_comparison, phantom_source_reference, inconsistent_gap
from app.retrieval_intelligence import EvidencePackage, build_scientific_queries
from app.semantic_planner import build_deterministic_plan, plan_request
from app.response_verifier import run_deterministic_checks

QUESTION = ("My machine learning model achieves 98% training accuracy but only 65% "
            "test accuracy. Why is this happening, and how can I improve its generalization?")


class ScopeTests(unittest.TestCase):
    def test_unseen_disciplines_supplied_results_need_no_literature(self):
        cases = [
            (QUESTION, "33"),
            ("My dataset gives training accuracy 90% and test accuracy 70%. Why?", "20"),
            ("My soil sensor gives training RMSE = 1.25 and validation RMSE = 3.80. Why?", "-2.55"),
            ("Training F1-score 0.91 and test F1-score 0.64. Explain the difference.", "0.27"),
            ("For a manuscript classification model, test accuracy is 81%, training accuracy is 89%. What does this mean?", "8"),
            ("For acoustics, training MAE=0.5 and test MAE=2.3. How should I diagnose this?", "-1.8"),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                pair = split_comparison(question)
                self.assertIsNotNone(pair)
                self.assertEqual(pair.difference, Decimal(expected))
                plan = build_deterministic_plan(question)
                self.assertTrue(plan.direct_diagnostic)
                self.assertFalse(plan.run_literature_retrieval)
                self.assertEqual(build_scientific_queries(plan), [])
                self.assertEqual(plan.response_mode, "focused_answer")

    def test_mixed_metrics_units_and_multiple_models_abstain(self):
        for question in [
            "Train accuracy 91% and test F1 80%. Why?",
            "Training accuracy is 91%, test accuracy is 0.82. Why?",
            "Training RMSE is 2 cm, test RMSE is 5 mm. Why?",
            "Model A training accuracy 90% and test accuracy 70%; model B training accuracy 80% and test accuracy 77%. Why?",
            "Training accuracy is 123%, test accuracy is 90%. Why?",
            "Training MAE is 2,000, test MAE is 3. Why?",
            "-2 training loss and 4 test loss. Why?",
        ]:
            with self.subTest(question=question):
                self.assertIsNone(split_comparison(question))
                self.assertFalse(build_deterministic_plan(question).direct_diagnostic)

    def test_explicit_research_requests_preserved(self):
        for q in [
            QUESTION + " Search published research and cite papers.",
            QUESTION + " Find a public dataset for this task.",
            "Compare published methods for smartphone camera-based respiratory rate estimation, including verified papers, public datasets, evaluation metrics and limitations.",
        ]:
            with self.subTest(q=q):
                plan = build_deterministic_plan(q)
                self.assertFalse(plan.direct_diagnostic)
                self.assertTrue(plan.run_literature_retrieval or plan.include_dataset_sources)
        q = "Compare published methods for smartphone camera-based respiratory rate estimation, including verified papers and public datasets."
        self.assertNotIn("including", " ".join(build_scientific_queries(build_deterministic_plan(q))).lower())
        self.assertNotIn("verified", " ".join(build_scientific_queries(build_deterministic_plan(q))).lower())

    def test_direct_observation_does_not_call_llm_planner(self):
        with patch("app.semantic_planner._apply_plan_guardrails") as merge:
            callback = unittest.mock.Mock()
            self.assertTrue(plan_request(user_message=QUESTION, llm_call=callback).direct_diagnostic)
            callback.assert_not_called()
            merge.assert_not_called()

    def test_prompt_contains_computed_fact_and_no_irrelevant_paper_boilerplate(self):
        sys, user = build_adaptive_prompts(plan=build_deterministic_plan(QUESTION),
                                         evidence=EvidencePackage(), user_message=QUESTION)
        self.assertIn("33 percentage points", user)
        self.assertNotIn("missing abstract", sys.lower() + user.lower())
        self.assertNotIn("EXTERNAL LITERATURE", user)
        self.assertIn("plausible explanations", sys)

    def test_explicit_topic_change_discards_recovered_memory(self):
        q = "New research topic: optical character recognition for archival scripts. Find papers."
        p = build_deterministic_plan(q, raw_idea="old spectroscopy topic")
        self.assertTrue(p.understanding.conversation_state.stale_context_discarded)
        _, user = build_adaptive_prompts(plan=p, evidence=EvidencePackage(), user_message=q,
                raw_idea="old spectroscopy topic", memory_block="RECOVERED OLDER CONTEXT: old spectroscopy topic")
        self.assertNotIn("old spectroscopy topic", user)


class GroundingTests(unittest.TestCase):
    def test_observed_bad_reply_not_certified(self):
        reply = ("The 98% training accuracy vs 65% test accuracy cannot be attributed to a "
                 "missing abstract metric; we don't have quantitative details from the papers above. "
                 "Check for spurious correlations with `subject ID` and `recording room acoustics`.")
        report = run_deterministic_checks(reply, build_deterministic_plan(QUESTION),
                                          EvidencePackage(), user_message=QUESTION)
        self.assertFalse(report.passed)
        self.assertIn("phantom_source_reference", [i.code for i in report.issues])
        self.assertIn("subject ID", report.context_review_spans)

    def test_conditional_new_ideas_are_not_automatically_hallucinations(self):
        reply = ("The gap is 33 percentage points. It suggests possible overfitting or distribution shift. "
                 "If this is grouped data, try grouped validation; investigate the learning curves first.")
        report = run_deterministic_checks(reply, build_deterministic_plan(QUESTION), EvidencePackage(), user_message=QUESTION)
        self.assertTrue(report.deterministic_checks["no_phantom_source_reference"])
        self.assertTrue(report.deterministic_checks["supplied_comparison_consistent"])

    def test_gap_check_and_scope(self):
        self.assertTrue(inconsistent_gap(QUESTION, "The gap is 12 percentage points."))
        self.assertFalse(inconsistent_gap(QUESTION, "The difference is 33 percentage points."))
        self.assertFalse(inconsistent_gap(QUESTION, "Aim to reduce the gap by 10 percentage points."))
        self.assertFalse(phantom_source_reference("I cannot verify any papers.", QUESTION, False))
        self.assertFalse(phantom_source_reference("According to the papers above", "Here are the papers we supplied", False))
        self.assertFalse(phantom_source_reference("According to the papers above", QUESTION, True))

    def test_owned_route_never_retrieves_for_diagnostic_and_warns(self):
        from app import provider
        from app.schemas import ChatRequest
        from app.provider_router import get_router
        from test_custom_model import CONFIG
        get_router().reset()
        bad = {"status":"ok", "output":{"reply":"This difference is due to the data from the papers above. Check `recording room acoustics`."}}
        with patch.dict("os.environ", CONFIG, clear=True), patch(
            "app.academic_hooks.search_literature_candidates"
        ) as search, patch("app.provider._invoke_provider_model", return_value=bad) as invoke:
            out = provider.run_chat(ChatRequest(raw_idea="", user_message=QUESTION))
        search.assert_not_called()
        self.assertEqual(invoke.call_count, 1)
        self.assertTrue(any("unsupported" in x for x in out.warnings))
        self.assertTrue(any("terms not found" in x for x in out.warnings))
