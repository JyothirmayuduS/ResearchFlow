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

    def test_bare_urls_and_dois_become_markdown_links(self):
        repaired = _normalize_student_markdown(
            "Read 10.1109/tbcas.2021.3122017 and https://physionet.org/content/challenge-2017/\n"
        )
        self.assertIn(
            "[10.1109/tbcas.2021.3122017](https://doi.org/10.1109/tbcas.2021.3122017)",
            repaired,
        )
        self.assertIn(
            "[https://physionet.org/content/challenge-2017/](https://physionet.org/content/challenge-2017/)",
            repaired,
        )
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

    def test_detached_dataset_and_week_tables_are_repaired(self):
        raw = (
            "Public Datasets You Can Download\n\n"
            "Lab-only sets fail in the field.\n\n"
            "| Dataset Name | Portal URL | What it is good for | What it lacks |\n"
            "\n"
            "---\n"
            "---\n"
            "---\n"
            "PlantVillage (Tomato subset)\n"
            "PlantCity / Field Tomato Sets\n"
            "Self-Collected Farm Set\n"
            "Method Comparison and Baseline Selection\n\n"
            "Method / Model\tStrengths\tFailure Modes\tFit for 12 weeks\n"
            "Simple CNN\tFast baseline\tUnderfits lesions\tMandatory first step\n"
            "MobileNetV2\tFits a phone\tNeeds augmentation\tBest deploy target\n\n"
            "12-Week Step-by-Step Execution Plan\n\n"
            "| Week | Milestone | Must finish first | What can slip |\n"
            "---\n"
            "---\n"
            "---\n"
            "Weeks 1–2\n"
            "Weeks 3–4\n"
            "Suggested Search Queries for Further Reading\n"
        )
        repaired = _normalize_student_markdown(raw)
        self.assertIn("## Public Datasets You Can Download", repaired)
        self.assertIn("## Method Comparison and Baseline Selection", repaired)
        self.assertIn("## 12-Week Step-by-Step Execution Plan", repaired)
        self.assertIn("## Suggested Search Queries for Further Reading", repaired)
        self.assertNotIn("## Weeks 1–2", repaired)
        self.assertIn(
            "| Dataset Name | Portal URL | What it is good for | What it lacks |",
            repaired,
        )
        self.assertIn("| PlantVillage (Tomato subset) |", repaired)
        self.assertIn("| PlantCity / Field Tomato Sets |", repaired)
        self.assertIn("| Self-Collected Farm Set |", repaired)
        self.assertNotIn("## PlantCity", repaired)
        self.assertNotIn("## Self-Collected Farm Set", repaired)
        self.assertIn("| Method / Model | Strengths | Failure Modes | Fit for 12 weeks |", repaired)
        self.assertIn("| Simple CNN | Fast baseline | Underfits lesions | Mandatory first step |", repaired)
        self.assertIn("| Weeks 1–2 |", repaired)
        self.assertEqual(repaired.count("| --- | --- | --- | --- |"), 3)
        self.assertEqual(_normalize_student_markdown(repaired), repaired)

    def test_split_separator_rows_keep_body_cells(self):
        raw = (
            "| Dataset Name | Portal URL | What it is good for | What it lacks |\n"
            "|--- |\n"
            "| --- |\n"
            "| --- |\n"
            "| --- |\n"
            "| PlantVillage (Tomato subset) | https://www.kaggle.com/datasets | Lab baseline | Solid backgrounds |\n"
            "| PlantCity / Field Tomato Sets | https://www.kaggle.com/datasets | Farm clutter | Regional gaps |\n"
        )
        repaired = _normalize_student_markdown(raw)
        self.assertEqual(
            [line for line in repaired.splitlines() if line.startswith("|")],
            [
                "| Dataset Name | Portal URL | What it is good for | What it lacks |",
                "| --- | --- | --- | --- |",
                "| PlantVillage (Tomato subset) | [https://www.kaggle.com/datasets](https://www.kaggle.com/datasets) | Lab baseline | Solid backgrounds |",
                "| PlantCity / Field Tomato Sets | [https://www.kaggle.com/datasets](https://www.kaggle.com/datasets) | Farm clutter | Regional gaps |",
            ],
        )
        self.assertEqual(_normalize_student_markdown(repaired), repaired)

    def test_unpiped_week_rows_keep_columns(self):
        raw = (
            "| Week | Milestone | What can slip |\n"
            "| --- | --- | --- |\n"
            "Weeks 1–2 | Download PlantVillage | Extra field photos\n"
            "Weeks 3–4 | Train MobileNetV2 | Extra augmentations\n"
        )
        repaired = _normalize_student_markdown(raw)
        self.assertEqual(
            repaired.splitlines(),
            [
                "| Week | Milestone | What can slip |",
                "| --- | --- | --- |",
                "| Weeks 1–2 | Download PlantVillage | Extra field photos |",
                "| Weeks 3–4 | Train MobileNetV2 | Extra augmentations |",
            ],
        )

    def test_duplicate_requested_timeline_is_dropped_when_week_plan_exists(self):
        raw = (
            "## 12-Week Step-by-Step Execution Plan\n\n"
            "| Week | Task |\n"
            "| --- | --- |\n"
            "| Weeks 1–2 | Download data |\n\n"
            "## Requested timeline\n"
            "Plan the work across 12 weeks.\n"
            "- First: lock the question.\n"
        )
        repaired = _normalize_student_markdown(raw)
        self.assertNotIn("Requested timeline", repaired)
        self.assertIn("| Weeks 1–2 | Download data |", repaired)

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
