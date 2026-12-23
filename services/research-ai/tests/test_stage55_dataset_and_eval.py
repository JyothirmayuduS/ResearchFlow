"""Unit tests for Stage 5.5 dataset generation, topic-disjointness, and release benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.build_dataset import build_datasets  # noqa: E402
from training.evaluate_checkpoint import (  # noqa: E402
    RELEASE_TARGETS,
    assess,
    passes_release_gate,
    summarize_metrics,
)
from training.reviewer_curriculum import build_stage55_reviewer  # noqa: E402
from training.stage55_corpus import (  # noqa: E402
    HELDOUT_TOPICS,
    TARGET_COUNTS,
    TRAIN_TOPICS,
    generate_stage55_scenarios,
)


class Stage55DatasetAndEvalTests(unittest.TestCase):
    def test_train_and_heldout_topics_are_strictly_disjoint(self) -> None:
        train_slugs = {t.slug for t in TRAIN_TOPICS}
        heldout_slugs = {t.slug for t in HELDOUT_TOPICS}
        self.assertEqual(train_slugs & heldout_slugs, set())
        self.assertGreaterEqual(len(train_slugs), 40)
        self.assertGreaterEqual(len(heldout_slugs), 18)

    def test_stage55_corpus_counts_and_disjoint_splits(self) -> None:
        train_rows = generate_stage55_scenarios(split="train")
        eval_rows = generate_stage55_scenarios(split="eval")
        self.assertEqual(len(train_rows), sum(TARGET_COUNTS.values()))
        self.assertGreaterEqual(len(eval_rows), 300)

        train_topics = {r["topic_slug"] for r in train_rows}
        eval_topics = {r["topic_slug"] for r in eval_rows}
        self.assertEqual(train_topics & eval_topics, set())

    def test_build_datasets_small_slice_passes_verifier_and_evaluator(self) -> None:
        counts = {k: 4 for k in TARGET_COUNTS}
        train_slice = generate_stage55_scenarios(counts=counts, split="train")
        eval_slice = generate_stage55_scenarios(counts=counts, split="eval")
        self.assertEqual(len(train_slice), 28)
        self.assertEqual(len(eval_slice), 28)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = build_datasets(out_dir, profile="seed")
            self.assertEqual(manifest["verifier_pass_rate"], 1.0)
            self.assertTrue((out_dir / "dataset_manifest.json").exists())

            rev_path = out_dir / "reviewer.jsonl"
            rev_n = build_stage55_reviewer(rev_path, max_pairs=10)
            self.assertEqual(rev_n, 20)

    def test_release_gate_thresholds_and_citation_check(self) -> None:
        good_metrics = {
            "structured_response_validity": 1.0,
            "user_constraint_adherence": 0.96,
            "mathematical_correctness": 0.99,
            "evidence_grounding": 0.97,
            "conversation_reference_resolution": 0.96,
            "research_methodology_quality": 0.93,
            "fabricated_citations": 0,
        }
        self.assertTrue(passes_release_gate(good_metrics, case_count=320, min_cases=300))
        self.assertFalse(passes_release_gate(good_metrics, case_count=200, min_cases=300))

        bad_cite = {**good_metrics, "fabricated_citations": 1}
        self.assertFalse(passes_release_gate(bad_cite, case_count=320, min_cases=300))

        low_math = {**good_metrics, "mathematical_correctness": RELEASE_TARGETS["mathematical_correctness"] - 0.02}
        self.assertFalse(passes_release_gate(low_math, case_count=320, min_cases=300))

    def test_assess_catches_fabricated_doi_and_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            build_datasets(out_dir, profile="seed")
            cases = [
                json.loads(line)
                for line in (out_dir / "heldout_eval.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            case = cases[0]
            invalid = assess("not json", case)
            self.assertFalse(invalid["json_ok"])

            ref_ok = assess(case["reference"], case)
            self.assertTrue(ref_ok["json_ok"])
            self.assertEqual(ref_ok["fabricated_citations"], 0)

            fake_doi_reply = json.dumps({
                "status": "ok",
                "evidence_refs": [],
                "warnings": [],
                "confidence": 0.8,
                "output": {"reply": "A paper (DOI: 10.9999/fake-citation) proved 99.1% accuracy."},
            })
            bad = assess(fake_doi_reply, case)
            self.assertEqual(bad["fabricated_citations"], 1)
            self.assertFalse(bad["grounded"])

            summary = summarize_metrics([{"category": "seed", "ref": ref_ok}], "ref")
            self.assertEqual(summary["fabricated_citations"], 0)


if __name__ == "__main__":
    unittest.main()
