"""Stage 5.7.1: test general lexical gates without model or GPU use."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from training.development_quarantine import audit_reserved, load_reserved, REQUIRED
from training.reviewed_curriculum import Bundle, audit_bundle, read_json
from training.template_audit import reviewed_shape_audit

PROBE = "I collected 900 time windows from 15 industrial machines. The windows overlap by 80%."
PILOT = Path(__file__).resolve().parents[1]/"training/curriculum_data/stage551c_pilot.json"


def case(**kwargs):
    return NS(**dict(dict(id="case", split="train", question="What is the research plan?",
                          chosen="A different useful answer.", rejected="Incorrect answer.",
                          history=[], source_ids=[]), **kwargs))


class QuarantineTests(unittest.TestCase):
    def test_exact_masked_embedded_across_fields_and_splits(self):
        p = load_reserved()[0][0]["user_message"]
        modified = p.replace("240", "480").replace("24 relevant", "48 relevant")
        cases = [
            case(id="a", question=p),
            case(id="b", split="eval", rejected=modified),
            case(id="c", history=[NS(content="Consider this scenario: " + modified + " Explain.")]),
            case(id="d", source_ids=["source"]),
        ]
        result = audit_reserved(cases, {"source":NS(content=p)})
        self.assertEqual(result["affected_case_count"], 4)
        self.assertEqual({x["kind"] for x in result["matches"]},
                         {"exact", "masked", "embedded_masked"})
        self.assertFalse(result["semantic_independence_proven"])

    def test_near_variant_blocked(self):
        p = load_reserved()[0][0]["user_message"]
        modified = p.replace("document screening", "document filtering")
        report = audit_reserved([case(question=modified)], {})
        self.assertEqual(report["matches"][0]["kind"], "near")

    def test_unrelated_not_blocked(self):
        result = audit_reserved([case()], {})
        self.assertEqual(result["match_count"], 0)
        self.assertEqual(result["reserved_probes"], 8)
        self.assertIn(REQUIRED, result["registry_sha256"])

    def test_registry_missing_empty_or_malformed(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                load_reserved(root)
            path = root/REQUIRED
            for text in ("", '{"id":"x","id":"y"}', json.dumps({"id":"x","user_message":PROBE})):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_reserved(root)

    def test_compiler_blocks_exposed_probe(self):
        bundle = Bundle.model_validate(read_json(PILOT))
        probe = load_reserved()[0][0]["user_message"]
        bundle.cases[0].question = probe
        audit, _ = audit_bundle(bundle)
        self.assertEqual(audit["development_probe_quarantine"]["affected_case_count"], 1)
        self.assertTrue(any("exposed development probe overlap" in r
                            for r in audit["candidate_block_reasons"]))
        self.assertFalse(audit["candidate_training_eligible"])

    def test_cross_role_masked_leakage(self):
        pattern = "The screening procedure retrieves 100 relevant objects from independent groups before estimating the overall validation score."
        cases = [case(id="a", chosen=pattern), case(id="b", split="eval", rejected=pattern.replace("100","200"))]
        report = reviewed_shape_audit(cases)
        self.assertEqual(report["cross_split_flags"], 1)
        self.assertEqual(report["examples"][0]["field"], "cross_role")


if __name__ == "__main__":
    unittest.main()
