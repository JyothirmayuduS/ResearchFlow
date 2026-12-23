"""Regressions from a live researcher conversation; no model calls."""
import unittest
from app.evidence import extract_results
from app.provider import _normalize_student_markdown
from app.render import apply_deterministic_facts
from app.research_intent import parse_research_intent

class AnswerIntegrityTests(unittest.TestCase):
    def test_uncertainty_is_not_the_primary_accuracy(self):
        for sentence, expected in (
            ("Cross-validation yielded 97.41% ± 0.91% accuracy.", "97.41 ± 0.91"),
            ("Mean validation accuracy was 95.75% ± 3.88%.", "95.75 ± 3.88"),
            ("Across runs, 91% +/- 2% accuracy was observed.", "91 ± 2"),
        ):
            with self.subTest(sentence=sentence):
                values = [r.value for r in extract_results(sentence) if r.metric == "accuracy"]
                self.assertEqual(values, [expected])

    def test_unrelated_number_is_not_a_metric(self):
        self.assertFalse(extract_results("Accuracy was evaluated using 120 samples."))
        self.assertFalse(extract_results("The accuracy of the approach is discussed in 2024."))

    def test_malformed_table_separator_is_repaired(self):
        for raw in (
            "| Dataset | Portal | Goal | Notes |\n|---|---|---|---|>\n\n| A | B | C | D |",
            "| Dataset | Portal | Goal | Notes ||\n|---|---|---|---||\n| A | B | C | D |",
        ):
            repaired = _normalize_student_markdown(raw)
            self.assertEqual(repaired.splitlines(), [
                "| Dataset | Portal | Goal | Notes |",
                "| --- | --- | --- | --- |",
                "| A | B | C | D |",
            ])
            self.assertEqual(_normalize_student_markdown(repaired), repaired)

    def test_prompt_leak_and_tsv_tables_are_repaired(self):
        leaked = (
            "## Quick comparison table (real multiline pipe table)\n\n"
            "Electrode\tCost\tWhy\n"
            "SPCE\t₹200\tDisposable carbon\n"
            "Copper wire\t₹20\tFouls quickly\n"
        )
        repaired = _normalize_student_markdown(leaked)
        self.assertNotIn("multiline pipe table", repaired.lower())
        self.assertIn("| Electrode | Cost | Why |", repaired)
        self.assertIn("| --- | --- | --- |", repaired)
        self.assertIn("| SPCE | ₹200 | Disposable carbon |", repaired)

    def test_week_plan_does_not_need_generic_timeline_block(self):
        intent = parse_research_intent(
            "The project must be completed within 12 weeks. Compare methods."
        )
        reply = (
            "## 12-week plan\n\n"
            "| Phase | Weeks | Tasks |\n"
            "| --- | --- | --- |\n"
            "| Setup | Weeks 1–2 | Lock the protocol |\n"
        )
        out = apply_deterministic_facts(reply, intent, [])
        self.assertNotIn("Plan the work across two weeks", out)
        self.assertEqual(out.count("## Requested timeline"), 0)

    def test_deterministic_sections_are_idempotent(self):
        intent = parse_research_intent("I need datasets and a timeline for crop disease classification.")
        once = apply_deterministic_facts("Start with a baseline.", intent, [])
        twice = apply_deterministic_facts(once, intent, [])
        self.assertEqual(once, twice)
        self.assertEqual(twice.count("## Dataset sources"), 1)
        self.assertEqual(twice.count("## Requested timeline"), 1)

if __name__ == "__main__":
    unittest.main()
