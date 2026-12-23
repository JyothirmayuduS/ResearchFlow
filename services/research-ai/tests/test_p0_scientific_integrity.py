"""P0 Universal Scientific Integrity & Model-Independent Regression Tests.

Directly guards against all 8 confirmed live v15.2 regressions across arbitrary
disciplines and fallback models — strictly offline/deterministic.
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

from app.provider import run_chat  # noqa: E402
from app.provider_router import get_router  # noqa: E402
from app.response_verifier import run_deterministic_checks, verify_and_repair  # noqa: E402
from app.retrieval_intelligence import EvaluatedPaper, EvidencePackage  # noqa: E402
from app.schemas import ChatRequest  # noqa: E402
from app.scientific_verifier import run_scientific_reasoning_checks  # noqa: E402
from app.semantic_planner import build_deterministic_plan  # noqa: E402


class P0ScientificIntegrityTests(unittest.TestCase):
    def _student_evidence_with_unknown_method(self) -> EvidencePackage:
        return EvidencePackage(
            retrieval_executed=True,
            lifecycle_stage="filtered",
            papers=[
                EvaluatedPaper(
                    source_id="10.54254/2753-7048/40/20240691",
                    title="Comparison and Analysis of Multiple Machine Learning Algorithms for Predicting Student Adaptation Levels in Online Education",
                    year=2024,
                    doi="10.54254/2753-7048/40/20240691",
                    extracted_methods=["Random Forest", "XGBoost", "Logistic Regression"],
                    extracted_results=[
                        {
                            "method": "unknown",
                            "metric": "accuracy",
                            "value": "89.6",
                            "unit": "%",
                            "dataset": "unknown",
                            "protocol": "unknown",
                        }
                    ],
                )
            ],
            allowed_dois=["10.54254/2753-7048/40/20240691"],
            rejected_dois=["10.1038/s41406-023-0943-9", "10.64628/aa.4634p33mt"],
            rejected_titles=[
                "Calling all final year dental students!",
                "Five tips to help year 12 students set better goals in the final year of school",
            ],
        )

    def test_catches_method_unknown_reattributed_to_random_forest(self) -> None:
        ev = self._student_evidence_with_unknown_method()
        bad = "Best reported model (Random Forest) hits 89.6% accuracy on the student dataset."
        issues, checks = run_scientific_reasoning_checks(bad, ev)
        self.assertFalse(checks["method_metric_attribution_integrity"])
        self.assertIn("contradictory_method_attribution", {i["code"] for i in issues})

    def test_allows_honest_unknown_method_attribution(self) -> None:
        ev = self._student_evidence_with_unknown_method()
        good = "The abstract reports accuracy of 89.6% (method=unknown; verify full text before attributing to a specific model)."
        issues, checks = run_scientific_reasoning_checks(good, ev)
        self.assertTrue(checks["method_metric_attribution_integrity"])
        self.assertNotIn("contradictory_method_attribution", {i["code"] for i in issues})

    def test_catches_unsupported_published_baseline_numbers(self) -> None:
        ev = EvidencePackage(retrieval_executed=False, papers=[])
        bad = (
            "Simple baseline Logistic Regression (~68.8% to 77.1%) vs "
            "published 2-view fusion (~86.5% accuracy) and XGBoost + SMOTE (~92.5% recall)."
        )
        issues, checks = run_scientific_reasoning_checks(bad, ev)
        self.assertFalse(checks["published_numeric_grounding"])
        self.assertIn("unsupported_published_metric", {i["code"] for i in issues})

    def test_allows_explicitly_labeled_hypothetical_example(self) -> None:
        ev = EvidencePackage(retrieval_executed=False, papers=[])
        good = "As an illustrative example only, a hypothetical target might aim for 85% recall against your own measured baseline."
        _issues, checks = run_scientific_reasoning_checks(good, ev)
        self.assertTrue(checks["published_numeric_grounding"])

    def test_catches_unverified_novelty_claim_and_allows_candidate_hypothesis(self) -> None:
        ev = EvidencePackage(retrieval_executed=False, papers=[])
        bad = "Novelty Claim (Single Sentence): A dual-attention fusion network is the first to combine four mammographic views."
        issues_bad, checks_bad = run_scientific_reasoning_checks(bad, ev)
        self.assertFalse(checks_bad["novelty_claim_honesty"])
        self.assertIn("unverified_novelty_claim", {i["code"] for i in issues_bad})

        good = "Candidate hypothesis (unverified — pending literature check): a dual-attention fusion network may improve cross-view representation."
        _issues_good, checks_good = run_scientific_reasoning_checks(good, ev)
        self.assertTrue(checks_good["novelty_claim_honesty"])

    def test_catches_statistical_guarantee_overclaim(self) -> None:
        bad = "Perform a paired t-test across 5 folds to prove your accuracy gain is statistically significant (p < 0.05)."
        issues, checks = run_scientific_reasoning_checks(bad, EvidencePackage())
        self.assertFalse(checks["no_statistical_guarantee"])
        self.assertIn("statistical_guarantee_overclaim", {i["code"] for i in issues})

    def test_catches_missing_abstract_opportunity_gap(self) -> None:
        bad = "Proposes four-view fusion but abstract lacks quantitative metrics; opportunity to establish a rigorous public benchmark."
        issues, checks = run_scientific_reasoning_checks(bad, EvidencePackage())
        self.assertFalse(checks["no_missing_abstract_gap"])
        self.assertIn("missing_metric_gap_fabrication", {i["code"] for i in issues})

    def test_strips_rejected_title_even_without_doi(self) -> None:
        ev = self._student_evidence_with_unknown_method()
        plan = build_deterministic_plan(
            "Which papers predict student adaptation levels in online education?",
            raw_idea="Student adaptation levels in online education",
        )
        leaked = (
            "Relevant study: Comparison and Analysis of Multiple Machine Learning Algorithms "
            "for Predicting Student Adaptation Levels in Online Education.\n"
            "Five tips to help year 12 students set better goals in the final year of school (2019)\n"
            "Calling all final year dental students! (2023)"
        )
        cleaned, report = verify_and_repair(
            reply=leaked,
            user_message="Which papers predict student adaptation levels in online education?",
            plan=plan,
            evidence=ev,
        )
        self.assertTrue(report.sanitized)
        self.assertNotIn("dental students", cleaned.lower())
        self.assertNotIn("year 12 students", cleaned.lower())
        self.assertIn("Student Adaptation Levels", cleaned)

    def test_catches_unsupported_published_decimal_metrics(self) -> None:
        ev = EvidencePackage(retrieval_executed=True, papers=[])
        bad = "| MFCC + SVM | Precision ≈ 0.80, Recall ≈ 0.75 |\n| ResNet-50 | F1 ≈ 0.89 |"
        issues, checks = run_scientific_reasoning_checks(bad, ev)
        self.assertFalse(checks["published_numeric_grounding"])
        self.assertIn("unsupported_published_metric", {i["code"] for i in issues})

    def test_whale_prompt_excludes_hardware_constraints_from_search_queries(self) -> None:
        from app.retrieval_intelligence import build_scientific_queries

        msg = (
            "Compare published methods for underwater acoustic whale vocalization detection, "
            "including datasets, evaluation metrics, limitations, and a realistic baseline "
            "I can run on an 8 GB RAM laptop in 4 weeks."
        )
        plan = build_deterministic_plan(msg, raw_idea=msg)
        queries = " ".join(build_scientific_queries(plan)).lower().split()
        for tok in ("underwater", "acoustic", "whale", "vocalization"):
            self.assertIn(tok, queries)
        for noise in ("laptop", "ram", "gb", "realistic", "published"):
            self.assertNotIn(noise, queries)

    def test_weaker_fallback_model_cannot_bypass_integrity_gate(self) -> None:
        """Even if a weak fallback model hallucinates on the live path, P0 gates catch & sanitize it."""
        get_router().reset()
        weak_reply = (
            "Novelty Claim (Single Sentence): First to combine everything.\n"
            "Calling all final year dental students! https://doi.org/10.1038/s41406-023-0943-9\n"
            "Published baseline hits 89.6% accuracy using Random Forest.\n"
            "Perform a paired t-test to prove your accuracy gain is statistically significant."
        )

        def fake_routed(tier, sys_p, usr_p, schema_h, exclude_providers=None, timeout_cap=None):
            if "semantic understanding" in sys_p.lower():
                return (
                    {
                        "user_goal": "Explore diverse BTech ideas",
                        "language": "en",
                        "domain_specified": False,
                        "research_domain": None,
                        "scientific_topic": None,
                        "scientific_concepts": [],
                        "run_literature_retrieval": False,
                        "retrieval_queries": [],
                        "generate_candidate_ideas": True,
                        "target_idea_count": 3,
                        "response_mode": "exploratory_ideas",
                        "complexity": "moderate",
                        "ambiguity_level": "high",
                        "clarification_needed": True,
                        "clarification_questions": ["Which field?"],
                    },
                    "openrouter",
                    "weak-fallback-model",
                )
            return ({"status": "ok", "output": {"reply": weak_reply}}, "openrouter", "weak-fallback-model")

        req = ChatRequest(
            raw_idea="hi give me best paper ideas for my btech final year",
            user_message="hi give me best paper ideas for my btech final year",
        )
        with patch.dict(
            os.environ,
            {
                "AI_MODE": "live",
                "UNIVERSAL_INTELLIGENCE_MODE": "on",
                "OPENROUTER_API_KEY": "or_test",
                "GROQ_API_KEY": "",
                "GEMINI_API_KEY": "",
                "HF_TOKEN": "",
            },
            clear=False,
        ), patch("app.provider._call_routed_json", side_effect=fake_routed):
            out = run_chat(req)

        # Unverified DOI must be scrubbed deterministically even if repair fails/returns weak text.
        self.assertNotIn("10.1038/s41406-023-0943-9", out.output["reply"])
        self.assertEqual(out.evidence_refs, [])


if __name__ == "__main__":
    unittest.main()
