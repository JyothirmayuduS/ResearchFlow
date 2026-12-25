"""Mock assembly fixtures only, not verified publications or real research runs."""
import hashlib
import json
import subprocess
import sys
import unittest
from copy import deepcopy

from app.manuscript import ManuscriptInput, compile_manuscript


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fixture():
    snapshot = "A fixture paragraph reports a method. No real publication."
    artifact = dict(run_id="run-1", dataset="Fixture dataset", method="Baseline",
                    metric="MAE", value="2.5", unit="units", protocol="Fixture held-out split")
    raw = json.dumps(artifact)
    return {
        "title": "Illustrative draft",
        "mode": "original",
        "sources": [{"id": "paper-1", "title": "Fixture source", "authors": ["Fixture Author"],
                     "year": 2026, "locator": "Fixture pages 1–2", "snapshot": snapshot,
                     "snapshot_sha256": sha(snapshot), "publication_status": "unknown"}],
        "observations": [dict(id="result-1", **artifact, artifact_snapshot=raw, artifact_sha256=sha(raw))],
        "sections": [
            {"name": "related_work", "paragraphs": [{"id": "lit", "kind": "literature",
                "text": "The fixture source describes a method.",
                "evidence": [{"source_id": "paper-1", "excerpt": "A fixture paragraph reports a method.",
                              "section_or_page": "Methods"}]}]},
            {"name": "results", "paragraphs": [{"id": "res", "kind": "observation",
                                              "observation_ids": ["result-1"]}]}
        ],
    }


def compile_input(data):
    return compile_manuscript(ManuscriptInput.model_validate(data))


class ManuscriptTest(unittest.TestCase):
    def test_draft_and_traceable_references(self):
        result = compile_input(fixture())
        self.assertEqual(result["status"], "draft_not_for_submission")
        self.assertEqual(result["reported_result_count"], 1)
        self.assertEqual(result["citation_count"], 1)
        self.assertIn("NOT FOR SUBMISSION", result["markdown"])
        self.assertIn("Reported observation", result["markdown"])
        self.assertIn("MAE = 2", result["markdown"])
        self.assertIn("Missing section: methodology", result["blockers"])
        self.assertEqual(result["ledger"][0]["source_links"][0]["offset"], 0)
        self.assertEqual(result["ledger"][1]["observations"][0]["value"], "2.5")
        self.assertNotIn("artifact_snapshot", result["ledger"][1]["observations"][0])

    def test_missing_original_results_remains_draft(self):
        data = fixture()
        data["observations"] = []
        data["sections"].pop()
        result = compile_input(data)
        self.assertIn("No original run observations", " ".join(result["blockers"]))
        self.assertEqual(0, result["reported_result_count"])

    def test_wrong_source_ref(self):
        data = fixture()
        data["sections"][0]["paragraphs"][0]["evidence"][0]["source_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "Missing or retracted"):
            compile_input(data)

    def test_invented_excerpt(self):
        data = fixture()
        data["sections"][0]["paragraphs"][0]["evidence"][0]["excerpt"] = "invented"
        with self.assertRaisesRegex(ValueError, "excerpt not present"):
            compile_input(data)

    def test_tampered_snapshot(self):
        data = fixture()
        data["sources"][0]["snapshot"] += " Changed."
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            compile_input(data)

    def test_retracted_source(self):
        data = fixture()
        data["sources"][0]["publication_status"] = "retracted"
        with self.assertRaisesRegex(ValueError, "retracted"):
            compile_input(data)

    def test_invented_result(self):
        data = fixture()
        data["observations"][0]["value"] = "99"
        with self.assertRaisesRegex(ValueError, "do not match run artifact"):
            compile_input(data)

    def test_tampered_run_artifact(self):
        data = fixture()
        data["observations"][0]["artifact_snapshot"] += " "
        with self.assertRaisesRegex(ValueError, "Run artifact digest mismatch"):
            compile_input(data)

    def test_free_text_result_rejected(self):
        data = fixture()
        data["sections"][1]["paragraphs"][0]["text"] = "Achieved 99%."
        with self.assertRaisesRegex(ValueError, "no free-text results"):
            compile_input(data)

    def test_original_results_not_literature(self):
        data = fixture()
        p = deepcopy(data["sections"][0]["paragraphs"][0])
        p["id"] = "lit2"
        data["sections"][1]["paragraphs"] = [p]
        with self.assertRaisesRegex(ValueError, "Original Results"):
            compile_input(data)

    def test_proposal_does_not_include_results(self):
        data = fixture()
        data["mode"] = "proposal"
        data["observations"] = []
        data["sections"].pop()
        result = compile_input(data)
        self.assertNotIn("## Results", result["markdown"])
        self.assertNotIn("Missing section: results", result["blockers"])

    def test_proposal_rejects_run_data(self):
        data = fixture()
        data["mode"] = "proposal"
        with self.assertRaisesRegex(ValueError, "Only original"):
            compile_input(data)

    def test_review_can_summarize_literature_results(self):
        data = fixture()
        data["mode"] = "review"
        data["observations"] = []
        data["sections"].pop()
        data["sections"][0]["name"] = "results"
        result = compile_input(data)
        self.assertEqual(result["reported_result_count"], 0)
        self.assertEqual(result["citation_count"], 1)

    def test_duplicate_source_doi(self):
        data = fixture()
        data["sources"][0]["doi"] = "10.1234/mock"
        data["sources"].append(dict(data["sources"][0], id="paper-2", doi="10.1234/MOCK"))
        with self.assertRaisesRegex(ValueError, "Duplicate source DOI"):
            compile_input(data)

    def test_duplicate_paragraph_id(self):
        data = fixture()
        data["sections"][1]["paragraphs"][0]["id"] = "lit"
        with self.assertRaisesRegex(ValueError, "Duplicate paragraph"):
            compile_input(data)

    def test_injection_rendered_as_literal(self):
        data = fixture()
        data["sections"][0]["paragraphs"][0]["text"] = "Claim.\n# Fake heading [99](http://example.com) <script>"
        result = compile_input(data)
        self.assertNotIn("\n# Fake heading", result["markdown"])
        self.assertNotIn("<script>", result["markdown"])
        self.assertIn(r"\[99\]", result["markdown"])

    def test_interpretation_must_reference_visible_result(self):
        data = fixture()
        data["sections"].pop()
        data["sections"].append({"name": "discussion", "paragraphs": [
            {"id": "d1", "kind": "interpretation", "text": "A possible finding.",
             "observation_ids": ["result-1"]}]})
        with self.assertRaisesRegex(ValueError, "absent from Results"):
            compile_input(data)

    def test_cli(self):
        proc = subprocess.run([sys.executable, "-m", "app.manuscript", "--format", "markdown"],
                              input=json.dumps(fixture()), text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("NOT FOR SUBMISSION", proc.stdout)


if __name__ == "__main__":
    unittest.main()
