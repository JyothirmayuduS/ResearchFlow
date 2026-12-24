import json
from pathlib import Path
import tempfile
import unittest

from app.retrieval_intelligence import EvidencePackage
from app.semantic_planner import build_deterministic_plan
from training.claim_screen import causal_overclaim, feasibility_overclaim, novel_literal_spans
from training.evaluate_checkpoint import assess, extract_reply, audit_negative_pairs, evaluation_metadata
from training.train_hf_lora import require_reviewed_dataset


def case(question, category="scientific_technical_reasoning", reference=""):
    return {
        "user_message": question,
        "messages": [{"role": "user", "content": question}],
        "category": category,
        "reference": reference,
        "plan": build_deterministic_plan(question, raw_idea=question, history=[]).model_dump(mode="json"),
        "evidence": EvidencePackage(retrieval_status="not_required").model_dump(mode="json"),
    }


class EvaluationIntegrityTests(unittest.TestCase):
    def test_negation_local_to_claim(self):
        for text in (
            "Correlation cannot prove causation.",
            "An association does not establish a causal effect.",
            "Observational data cannot reliably demonstrate causality.",
            "Does an association establish causation?",
        ):
            with self.subTest(text=text):
                self.assertFalse(causal_overclaim(text))
        self.assertTrue(causal_overclaim("Confounders exist. Correlation proves causation."))
        self.assertTrue(causal_overclaim("Correlation cannot prove causation, but this association confirms a causal effect."))

    def test_feasibility_guarantees(self):
        self.assertTrue(feasibility_overclaim("The file fits in flash, which guarantees real-time deployment."))
        self.assertTrue(feasibility_overclaim("Use a cheap instrument and guarantee clinical-grade accuracy."))
        self.assertFalse(feasibility_overclaim("Fitting in flash does not guarantee it will run."))
        self.assertFalse(feasibility_overclaim("There is no guarantee of deployment."))

    def test_plain_text_is_scored_and_citation_scanned(self):
        question = "Does observational association establish causation?"
        reply = "No. Observational association does not establish causation."
        result = assess(reply, case(question))
        self.assertFalse(result["json_ok"])
        self.assertTrue(result["methodology_ok"])
        self.assertEqual(result["substantive_status"], "unverified")
        bad = assess(reply + " DOI: 10.9999/unverified-source", case(question))
        self.assertEqual(bad["fabricated_citations"], 1)
        self.assertFalse(bad["grounded"])

    def test_fenced_json_is_readable_but_not_strict_envelope(self):
        raw = '{"output":{"reply":"Example answer"}}'
        valid, reply = extract_reply("```json\n" + raw + "\n```")
        self.assertFalse(valid)
        self.assertEqual(reply, "Example answer")

    def test_context_review_signal_is_not_factual_verdict(self):
        self.assertEqual(novel_literal_spans("Adjust for `district court district`.",
            "translation audit", "Adjust for document batch."), ["district court district"])
        self.assertEqual(novel_literal_spans("Consider `document batch`.",
            "translation audit", "Adjust for document batch."), [])

    def test_category_specific_audit(self):
        audit = audit_negative_pairs([{
            "category": "hardware_software_feasibility",
            "reference": {"constraint_ok": True},
            "negative": {"constraint_ok": False},
        }])
        self.assertEqual(audit["hardware_software_feasibility"]["negative_detection_rate"], 1)
        self.assertFalse(evaluation_metadata()["release_gate_passed"])

    def test_generated_manifest_cannot_authorize_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "sft.jsonl"
            manifest = Path(tmp) / "dataset_manifest.json"
            with self.assertRaises(ValueError):
                require_reviewed_dataset(str(dataset))
            manifest.write_text(json.dumps({
                "profile": "stage55", "release_eligible": True,
                "independent_human_review_completed": True,
                "synthetic_evidence_fixture_count": 0,
            }))
            with self.assertRaises(ValueError):
                require_reviewed_dataset(str(dataset))
            manifest.write_text(json.dumps({
                "profile": "independent", "release_eligible": True,
                "independent_human_review_completed": True,
                "synthetic_evidence_fixture_count": 0,
            }))
            with self.assertRaises(ValueError):
                require_reviewed_dataset(str(dataset))


if __name__ == "__main__":
    unittest.main()
