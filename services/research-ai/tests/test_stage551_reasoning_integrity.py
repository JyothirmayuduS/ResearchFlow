"""Focused regression cases; authored unit tests, not independent benchmark."""
import json
import unittest
from fractions import Fraction

from app.numeric_verifier import review_numeric
from app.response_verifier import run_deterministic_checks, run_independent_model_check, verify_and_repair
from app.retrieval_intelligence import EvidencePackage, EvaluatedPaper
from app.semantic_planner import build_deterministic_plan
from app.scientific_verifier import run_scientific_reasoning_checks
from training.evaluate_checkpoint import assess

Q = "TP=5, FP=4, FN=2, TN=9, compute precision, recall, F1, accuracy, and balanced accuracy."
GOOD = ("Precision: 5/9 (0.5556)\nRecall: 5/7 (0.7143)\nF1: 10/16 (0.6250)\n"
        "Accuracy: 14/20 (0.7000)\nBalanced accuracy: 0.7033 (specificity = 9/13 = 0.6923)")
FLAGS = dict.fromkeys(("answers_actual_request", "domain_fidelity_ok", "scientific_integrity_ok",
                       "evidence_grounding_ok", "feasibility_ok", "structure_appropriate"), True)


class ArithmeticChecks(unittest.TestCase):
    def test_exact_counts_and_label_binding(self):
        out = review_numeric(Q, GOOD)
        self.assertEqual(out.status, "supported")
        self.assertEqual(out.expected["balanced_accuracy"], Fraction(64, 91))
        self.assertEqual(review_numeric(Q, GOOD.replace("5/9 (0.5556)", "5/7 (0.7143)")).status, "contradicted")
        self.assertEqual(review_numeric(Q, GOOD.replace("10/16 (0.6250)", "10/16 (0.0625)")).status, "contradicted")
        self.assertEqual(review_numeric(Q, "0.5556, 0.7143, 0.6250, 0.7000, 0.7033").status, "unverified")

    def test_percentage_rounding_and_wrong_label(self):
        q = "TP=5, FP=4, FN=2, TN=9, calculate precision and recall."
        self.assertEqual(review_numeric(q, "Precision: 55.56%. Recall: 71.43%.").status, "supported")
        self.assertEqual(review_numeric(q, "Precision: 56%. Recall: 71%.").status, "supported")
        self.assertEqual(review_numeric(q, "Precision: 71.43%. Recall: 55.56%.").status, "contradicted")
        self.assertEqual(review_numeric(q, "Precision: -0.5556. Recall: 0.7143.").status, "contradicted")
        self.assertEqual(review_numeric(q, "Precision: 0.5556. Recall: 0.7143. Precision: 0.91.").status, "contradicted")

    def test_repair_cannot_hide_wrong_arithmetic_by_omitting_results(self):
        question = "TP=5, FP=4, FN=2, TN=9, calculate precision and recall."
        draft = "Precision: 0.7143. Recall: 0.5556. These are the calculated scores."
        final, report = verify_and_repair(reply=draft, user_message=question,
            plan=build_deterministic_plan(question), evidence=EvidencePackage(),
            repair_llm_call=lambda *_: "Calculate both ratios independently before interpreting the result.")
        self.assertEqual(final, draft)
        self.assertEqual(report.numeric_status, "contradicted")

    def test_zero_and_ambiguous_counts(self):
        q = "TP=0, FP=0, FN=3, TN=10, compute precision and recall."
        self.assertEqual(review_numeric(q, "Precision: undefined. Recall: 0.").status, "supported")
        self.assertEqual(review_numeric(q, "Precision: 1. Recall: 0.").status, "contradicted")
        self.assertEqual(review_numeric(q + " TP=2", "Precision: 1.").status, "unverified")
        self.assertEqual(review_numeric(q + " TP=-2", "Precision: 1.").status, "unverified")
        self.assertEqual(review_numeric("TP=3, FP=4, compute precision.", "Precision: 0.4286").status, "unverified")
        self.assertEqual(review_numeric("Explain a Fourier transform.", "It changes representation.").status, "not_applicable")

    def test_bonferroni(self):
        q = "I am testing 7 hypotheses at family-wise alpha = 0.05. What is the Bonferroni-adjusted per-test threshold?"
        self.assertEqual(review_numeric(q, "Bonferroni threshold is 0.05 / 7 = 0.007143.").status, "supported")
        self.assertEqual(review_numeric(q, "Bonferroni threshold: 0.05.").status, "contradicted")
        self.assertEqual(review_numeric(q, "Bonferroni threshold is 0.1 / 14 = 0.007143.").status, "contradicted")
        self.assertEqual(review_numeric(q, "Bonferroni threshold is 0.05 / 7 = 0.007143. Adjusted alpha: 0.05.").status, "contradicted")

    def test_runtime_and_evaluation_share_arithmetic(self):
        q = "TP=5, FP=4, FN=2, TN=9, compute precision and recall."
        plan = build_deterministic_plan(q)
        ev = EvidencePackage()
        good = "Precision: 0.5556. Recall: 0.7143. These values are calculated from the supplied counts."
        result = run_deterministic_checks(good, plan, ev, user_message=q)
        self.assertEqual(result.numeric_status, "supported")
        self.assertNotIn("unsupported_published_metric", {i.code for i in result.issues})
        bad = "Precision: 0.7143. Recall: 0.5556. These values are calculated from the supplied counts."
        result = run_deterministic_checks(bad, plan, ev, user_message=q)
        self.assertIn("incorrect_metrics", {i.code for i in result.issues})
        case = {"category": "mathematical_statistical_reasoning", "user_message": q,
                "plan": plan.model_dump(), "evidence": ev.model_dump(), "reference": good}
        self.assertFalse(assess(bad, case)["math_ok"])
        self.assertTrue(assess(good, case)["math_ok"])


class ScientificAndContextChecks(unittest.TestCase):
    def test_unrelated_disclaimer_does_not_hide_causality(self):
        for topic in ("plant germination", "student performance", "municipal translation", "marine biodiversity"):
            with self.subTest(topic=topic):
                q = f"Does an observational correlation establish cause in {topic}?"
                bad = "Confounders may exist. The strong correlation proves causation."
                _, checks = run_scientific_reasoning_checks(bad, EvidencePackage(), user_message=q)
                self.assertFalse(checks["causal_validity"])
                _, checks = run_scientific_reasoning_checks("The correlation cannot prove causation.", EvidencePackage(), user_message=q)
                self.assertTrue(checks["causal_validity"])

    def test_test_set_independence_and_threshold_decimals(self):
        for bad in (
            "Train the audio classifier and calibrate probabilities using the held-out test split.",
            "Normalizing all features on the entire dataset before splitting is safe.",
        ):
            _, checks = run_scientific_reasoning_checks(bad, EvidencePackage())
            self.assertFalse(checks["test_split_independence"], bad)
        for good in (
            "Never tune hyperparameters on the test set.",
            "Tune on validation data, then evaluate once on the final test set.",
            "Normalizing the full dataset before splitting is unsafe.",
        ):
            _, checks = run_scientific_reasoning_checks(good, EvidencePackage())
            self.assertTrue(checks["test_split_independence"], good)
        _, checks = run_scientific_reasoning_checks(
            "Raising the threshold from 0.20 to 0.60 directly increases PR-AUC.", EvidencePackage())
        self.assertFalse(checks["threshold_ranking_consistency"])

    def test_comparison_retains_each_entity(self):
        q = "Compare these selected research directions."
        plan = build_deterministic_plan(q)
        state = plan.understanding.conversation_state
        state.selection_lock = True
        state.referenced_entities = ["Ceramic membrane filtration", "Mangrove sediment mapping"]
        partial = "Ceramic membrane filtration is a suitable candidate for the semester."
        both = partial + " Mangrove sediment mapping has different validation needs."
        self.assertFalse(run_deterministic_checks(partial, plan, EvidencePackage()).deterministic_checks["context_selection_retained"])
        self.assertTrue(run_deterministic_checks(both, plan, EvidencePackage()).deterministic_checks["context_selection_retained"])

    def test_novel_context_is_review_signal_only(self):
        q = "Review the municipal notice translation audit."
        report = run_deterministic_checks("Adjust for `district court district` as a proposed variable.",
                                          build_deterministic_plan(q), EvidencePackage(), user_message=q)
        self.assertIn("district court district", report.context_review_spans)
        self.assertNotIn("hallucination", {i.code for i in report.issues})


class ReviewerChecks(unittest.TestCase):
    def setUp(self):
        self.q = "Compare a research method under a limited compute budget."
        self.plan = build_deterministic_plan(self.q)
        self.plan.use_independent_verifier = True
        self.ev = EvidencePackage()
        self.draft = "Use a compact baseline and test the relevant assumptions first."

    def review(self, response, **kwargs):
        return run_independent_model_check(reply=self.draft, user_message=self.q, plan=self.plan,
                                           evidence=self.ev, llm_call=lambda *_: response, **kwargs)

    def test_malformed_is_not_reviewed(self):
        for response in ({}, {"issues": []}, {**FLAGS, "issues": [], "feasibility_ok": "true"},
                         {**FLAGS, "issues": [{"code": "bad"}]}):
            self.assertEqual(self.review(response), ([], False))
        self.assertEqual(self.review({**FLAGS, "issues": []}), ([], True))

    def test_false_flag_not_erased_by_minor_issue(self):
        issues, used = self.review({**FLAGS, "feasibility_ok": False, "issues": [
            {"code": "format", "severity": "minor", "message": "Minor formatting issue.", "repair_hint": "Fix format."}]})
        self.assertTrue(used)
        self.assertIn("feasibility_error", {i.code for i in issues if i.severity == "major"})

    def test_evidence_and_context_are_given_to_reviewer(self):
        self.ev.papers = [EvaluatedPaper(title="Fixture", abstract="Synthetic abstract for unit test", doi="10.9999/test")]
        def reviewer(_, user, __):
            payload = json.loads(user)
            self.assertEqual(payload["accepted_evidence"][0]["abstract"], "Synthetic abstract for unit test")
            self.assertEqual(payload["conversation_context"], "Retained project constraints.")
            self.assertEqual(payload["draft_reply"], self.draft)
            return {**FLAGS, "issues": []}
        _, used = run_independent_model_check(reply=self.draft, user_message=self.q, plan=self.plan,
                                              evidence=self.ev, llm_call=reviewer, context="Retained project constraints.")
        self.assertTrue(used)

    def test_no_partial_or_stale_approval(self):
        _, used = run_independent_model_check(reply="a"*6001, user_message=self.q, plan=self.plan,
                                              evidence=self.ev, llm_call=lambda *_: self.fail("truncated review"))
        self.assertFalse(used)
        final, report = verify_and_repair(reply=self.draft, user_message=self.q, plan=self.plan,
                                          evidence=self.ev, verifier_llm_call=lambda *_: {**FLAGS, "scientific_integrity_ok": False, "issues": []},
                                          repair_llm_call=lambda *_: "Use a compact baseline and test assumptions before making claims.")
        self.assertNotEqual(final, self.draft)
        self.assertEqual(report.model_review_status, "stale_after_edit")
        self.assertFalse(report.passed)
        self.assertTrue(report.prior_model_issues)


if __name__ == "__main__":
    unittest.main()
