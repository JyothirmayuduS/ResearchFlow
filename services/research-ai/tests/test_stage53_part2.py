"""Stage 5.3 Part 2 — evidence lifecycle, relationship extraction, dataset records,
scientific reasoning verification, and adaptive composition tests.

All tests run offline/deterministic (no paid keys, no external network calls).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adaptive_prompts import build_adaptive_prompts  # noqa: E402
from app.dataset_intelligence import (  # noqa: E402
    format_datasets_for_prompt,
    retrieve_dataset_records,
)
from app.evidence import extract_results  # noqa: E402
from app.render import (  # noqa: E402
    apply_deterministic_facts,
    build_fact_block,
    render_citations,
    render_literature_table,
    reset_turn,
)
from app.research_intent import parse_research_intent  # noqa: E402
from app.response_verifier import run_deterministic_checks, verify_and_repair  # noqa: E402
from app.retrieval_intelligence import (  # noqa: E402
    EvidencePackage,
    filter_and_package_evidence,
)
from app.scientific_verifier import run_scientific_reasoning_checks  # noqa: E402
from app.semantic_planner import build_deterministic_plan  # noqa: E402


class EvidenceLifecycleConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_turn()

    def tearDown(self) -> None:
        reset_turn()

    def test_rejected_paper_never_reappears_in_renderer(self) -> None:
        intent = parse_research_intent("Compare quantum error correction surface codes. Include literature.")
        accepted = {
            "title": "Fault-tolerant surface code decoding",
            "doi": "10.1000/qec-accepted",
            "year": 2025,
            "abstract": "Decoder achieved accuracy of 99.1% on rotated surface codes.",
            "topic_relevant": True,
            "evidence_status": "accepted",
        }
        rejected_flag = {
            "title": "Dental student anxiety survey",
            "doi": "10.1000/dental-rejected",
            "year": 2024,
            "abstract": "Survey of dental students.",
            "verification_status": "topic_rejected",
        }
        rejected_by_list = {
            "title": "Wildlife camera traps",
            "doi": "10.1000/wildlife-rejected",
            "year": 2023,
            "abstract": "Wildlife tracking.",
            "topic_relevant": True,
        }
        rejected_rel_class = {
            "title": "Stock market forecasting",
            "doi": "10.1000/stock-rejected",
            "year": 2025,
            "abstract": "Stock market prediction.",
            "relevance_class": "irrelevant",
        }
        pool = [accepted, rejected_flag, rejected_by_list, rejected_rel_class]
        rej_set = {"10.1000/wildlife-rejected"}
        allow_set = {"10.1000/qec-accepted"}

        table = render_literature_table(pool, rejected_dois=rej_set, allowed_dois=allow_set)
        cites = render_citations(pool, rejected_dois=rej_set, allowed_dois=allow_set)
        block = build_fact_block(intent, pool, rejected_dois=rej_set, allowed_dois=allow_set)
        rendered = apply_deterministic_facts(
            "Unrelated papers were omitted.",
            intent,
            pool,
            rejected_dois=rej_set,
            allowed_dois=allow_set,
        )

        for output in (table, cites, block, rendered):
            self.assertIn("10.1000/qec-accepted", output)
            self.assertNotIn("10.1000/dental-rejected", output)
            self.assertNotIn("10.1000/wildlife-rejected", output)
            self.assertNotIn("10.1000/stock-rejected", output)

    def test_reranker_rejected_dois_tracked_and_blocked_in_verifier(self) -> None:
        plan = build_deterministic_plan(
            "Which papers study urban heat island roof albedo cooling?",
            raw_idea="Urban heat island roof albedo cooling",
        )
        raw_pool = [
            {
                "title": "Cool roof albedo mitigation of urban heat island intensity",
                "doi": "10.1000/uhi-good",
                "year": 2024,
                "abstract": "Cool roof albedo study across urban heat island zones.",
                "source": "openalex",
            },
            {
                "title": "Urban roof albedo aesthetics in historic heat island neighborhoods",
                "doi": "10.1000/uhi-dropped",
                "year": 2023,
                "abstract": "Qualitative aesthetics of urban roof albedo and heat island perception.",
                "source": "openalex",
            },
        ]

        def fake_reranker(sys_p, usr_p, schema_h):
            return {
                "evaluations": [
                    {"index": 0, "relevance_score": 0.92, "relevance_type": "direct", "keep": True, "reason": "direct match"},
                    {"index": 1, "relevance_score": 0.2, "relevance_type": "irrelevant", "keep": False, "reason": "aesthetics only"},
                ]
            }

        pkg = filter_and_package_evidence(raw_pool, plan, rerank_llm_call=fake_reranker)
        self.assertEqual(pkg.lifecycle_stage, "reranked")
        self.assertEqual(pkg.allowed_dois, ["10.1000/uhi-good"])
        self.assertIn("10.1000/uhi-dropped", pkg.rejected_dois)

        bad_reply = "See https://doi.org/10.1000/uhi-dropped for cooling numbers and https://doi.org/10.1000/uhi-good."
        cleaned, report = verify_and_repair(
            reply=bad_reply,
            user_message="Which papers study urban heat island roof albedo cooling?",
            plan=plan,
            evidence=pkg,
        )
        self.assertNotIn("10.1000/uhi-dropped", cleaned)
        self.assertIn("10.1000/uhi-good", cleaned)
        self.assertTrue(report.sanitized)


class EvidenceRelationshipExtractionTests(unittest.TestCase):
    def test_extracts_method_dataset_protocol_condition_uncertainty(self) -> None:
        abstract = (
            "Random Forest achieved MAE of 3.2 ± 0.4 bpm on the PPG-DaLiA dataset "
            "using leave-one-subject-out validation during walking."
        )
        rows = extract_results(abstract, source_id="10.1000/rel-test")
        self.assertTrue(rows)
        r = rows[0]
        self.assertEqual(r.method, "Random Forest")
        self.assertEqual(r.metric, "MAE")
        self.assertEqual(r.value, "3.2 ± 0.4")
        self.assertEqual(r.uncertainty, "0.4")
        self.assertEqual(r.unit, "bpm")
        self.assertIn("PPG-DaLiA", r.dataset)
        self.assertEqual(r.protocol, "leave-one-subject-out")
        self.assertEqual(r.condition, "during walking")
        self.assertEqual(r.relationship_confidence, "high")

    def test_preserves_unknown_when_context_missing(self) -> None:
        abstract = "Across trials, RMSE was 1.85."
        rows = extract_results(abstract, source_id="10.1000/sparse")
        self.assertTrue(rows)
        r = rows[0]
        self.assertEqual(r.method, "unknown")
        self.assertEqual(r.dataset, "unknown")
        self.assertEqual(r.protocol, "unknown")
        self.assertEqual(r.condition, "")
        self.assertEqual(r.relationship_confidence, "low")


class DatasetIntelligenceTests(unittest.TestCase):
    def test_retrieves_verified_records_with_honest_missing_licenses(self) -> None:
        plan = build_deterministic_plan(
            "Where can I get datasets for glacier mass balance SAR imagery?",
            raw_idea="Glacier mass balance SAR imagery",
        )
        self.assertTrue(plan.include_dataset_sources)

        def fake_fetch(url: str):
            if "zenodo.org" in url:
                return {
                    "hits": {
                        "hits": [
                            {
                                "doi": "10.5281/zenodo.99999",
                                "links": {"self_html": "https://zenodo.org/records/99999"},
                                "metadata": {
                                    "title": "Glacier Mass Balance SAR Imagery Archive",
                                    "description": "<p>Multi-year glacier mass balance observations with SAR imagery.</p>",
                                    "license": {"id": "cc-by-4.0"},
                                    "publication_date": "2024-06-01",
                                    "access_right": "open",
                                },
                                "files": [{"size": 10 * 1024 * 1024}],
                            },
                            {
                                "doi": "10.5281/zenodo.11111",
                                "links": {"self_html": "https://zenodo.org/records/11111"},
                                "metadata": {
                                    "title": "Coffee Bean Color Dataset",
                                    "description": "Roasted coffee photos.",
                                },
                            },
                        ]
                    }
                }
            if "huggingface.co" in url:
                return [
                    {
                        "id": "org/glacier-sar-balance",
                        "description": "SAR imagery benchmark for glacier mass balance estimation.",
                        "downloads": 420,
                        "tags": ["task_categories:image-segmentation"],
                    }
                ]
            if "openml.org" in url:
                return {"data": {"dataset": []}}
            return {}

        pkg = retrieve_dataset_records(plan, fetch_json=fake_fetch)
        self.assertTrue(pkg.retrieval_executed)
        self.assertEqual(len(pkg.records), 2)
        self.assertEqual(pkg.rejected_count, 1)
        by_source = {r.source: r for r in pkg.records}
        self.assertEqual(by_source["zenodo"].license, "cc-by-4.0")
        self.assertEqual(by_source["zenodo"].characteristics["total_size_mb"], 10.0)
        # Missing HF license is explicitly reported — never fabricated.
        self.assertEqual(by_source["huggingface"].license, "not specified in API metadata")
        self.assertIn("image-segmentation", by_source["huggingface"].task_suitability)
        formatted = format_datasets_for_prompt(pkg)
        self.assertIn("https://zenodo.org/records/99999", formatted)
        self.assertIn("not specified in API metadata", formatted)
        self.assertNotIn("Coffee Bean", formatted)

    def test_skipped_when_domain_unspecified(self) -> None:
        plan = build_deterministic_plan("hi give me best paper ideas for my final year")
        pkg = retrieve_dataset_records(plan, fetch_json=lambda _u: (_ for _ in ()).throw(AssertionError("should not fetch")))
        self.assertFalse(pkg.retrieval_executed)
        self.assertEqual(pkg.records, [])


class ScientificReasoningVerifierTests(unittest.TestCase):
    def test_detects_threshold_vs_pr_auc_fallacy(self) -> None:
        bad = "Simply tuning the classification threshold will improve PR-AUC significantly."
        issues, checks = run_scientific_reasoning_checks(bad, EvidencePackage())
        codes = {i["code"] for i in issues}
        self.assertFalse(checks["threshold_ranking_consistency"])
        self.assertIn("threshold_ranking_metric_fallacy", codes)

    def test_allows_correct_threshold_explanation(self) -> None:
        good = (
            "Changing the classification threshold alters precision and recall at one operating point, "
            "but does not improve PR-AUC or ROC-AUC when underlying prediction scores are unchanged."
        )
        issues, checks = run_scientific_reasoning_checks(good, EvidencePackage())
        self.assertTrue(checks["threshold_ranking_consistency"])
        self.assertEqual(issues, [])

    def test_detects_causal_overclaim_and_allows_caveated_statement(self) -> None:
        bad = "The strong correlation in observational data proves that sleep duration causes higher grades."
        issues_bad, checks_bad = run_scientific_reasoning_checks(bad, EvidencePackage())
        self.assertFalse(checks_bad["causal_validity"])
        self.assertIn("invalid_causal_conclusion", {i["code"] for i in issues_bad})

        good = "This observational association does not prove causation because of potential confounders."
        _issues_good, checks_good = run_scientific_reasoning_checks(good, EvidencePackage())
        self.assertTrue(checks_good["causal_validity"])

    def test_detects_imbalanced_accuracy_task_mismatch_and_incompatible_metrics(self) -> None:
        bad = (
            "On this severely imbalanced dataset, report only overall accuracy. "
            "For this continuous regression task, evaluate with classification accuracy. "
            "RMSE is directly comparable to F1 across studies. "
            "Always use a paired t-test on non-normal data."
        )
        issues, checks = run_scientific_reasoning_checks(bad, EvidencePackage())
        codes = {i["code"] for i in issues}
        self.assertFalse(checks["imbalanced_metric_fit"])
        self.assertFalse(checks["task_metric_alignment"])
        self.assertFalse(checks["metric_compatibility"])
        self.assertFalse(checks["statistical_test_validity"])
        self.assertIn("inappropriate_metric_imbalance", codes)
        self.assertIn("task_metric_mismatch", codes)
        self.assertIn("incompatible_metric_comparison", codes)
        self.assertIn("unjustified_statistical_test", codes)

    def test_integrated_into_response_verifier(self) -> None:
        plan = build_deterministic_plan(
            "How should I evaluate an imbalanced classifier?",
            raw_idea="Fraud detection",
        )
        report = run_deterministic_checks(
            "Simply adjusting the classification threshold will boost PR-AUC on your model.",
            plan,
            EvidencePackage(),
        )
        self.assertFalse(report.passed)
        self.assertIn("threshold_ranking_metric_fallacy", {i.code for i in report.issues})


class AdaptiveResponseCompositionTests(unittest.TestCase):
    def test_exploratory_prompt_discourages_bloated_report_sections(self) -> None:
        plan = build_deterministic_plan(
            "hi give me best paper ideas for my btech final year so that i can improve the existing ones with better accurcy and all"
        )
        sys_p, _usr_p = build_adaptive_prompts(
            plan=plan,
            evidence=EvidencePackage(),
            user_message="hi give me best paper ideas for my btech final year so that i can improve the existing ones with better accurcy and all",
        )
        self.assertIn("Do NOT write a full research report", sys_p)
        self.assertIn("not verified novelty", sys_p)
        self.assertNotIn("Include a literature table", sys_p)


if __name__ == "__main__":
    unittest.main()
