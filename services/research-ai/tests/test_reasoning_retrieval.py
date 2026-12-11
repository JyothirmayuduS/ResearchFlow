"""Regression tests for intent, retrieval planning, evidence, ranking, and rendering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.academic_hooks import (  # noqa: E402
    _idea_seed_query,
    _search_queries,
    extract_abstract_metrics,
)
from app.evidence import extract_results  # noqa: E402
from app.provider import classify_student_asks  # noqa: E402
from app.ranking import rank_papers  # noqa: E402
from app.render import apply_deterministic_facts  # noqa: E402
from app.research_intent import parse_research_intent, plan_search_queries  # noqa: E402


PROMPTS: list[tuple[str, str, str]] = [
    (
        "soil",
        "hey, can you help? I want capacitive soil moisture sensing with on-device calibration. Show papers, free data, and the numbers they reported.",
        "Capacitive soil moisture sensing with on-device calibration. Please include literature, datasets, and RMSE.",
    ),
    (
        "soil",
        "hi, compare gravimetric VWC against a cheap soil probe. Which methods, and what accuracy?",
        "Compare gravimetric VWC against a cheap soil moisture probe. Include methods and evaluation.",
    ),
    (
        "air",
        "hello, our classroom PM2.5 sensor looks noisy. I need papers and free data.",
        "Classroom PM2.5 low-cost sensor calibration. Include literature and datasets.",
    ),
    (
        "air",
        "hey, indoor air quality with a Plantower and I need free data",
        "Indoor air quality monitoring with a Plantower PM2.5 sensor. I need datasets.",
    ),
    (
        "water",
        "hey, my guide said this idea is too thin and I panicked a bit. I want to watch hostel tank water with a turbidity sensor and a pH probe. Show papers and free data.",
        "Monitor hostel drinking-water tank turbidity and pH with a cheap sensor. Include literature and datasets.",
    ),
    (
        "water",
        "hi, dissolved oxygen in a fish pond, what papers already did this, and what accuracy?",
        "Dissolved oxygen monitoring in a fish pond. Include prior work and evaluation.",
    ),
    (
        "healthcare",
        "hey, wrist PPG heart rate during walking, which methods work and what accuracy?",
        "Wrist PPG heart-rate estimation during walking. Include methods and accuracy.",
    ),
    (
        "healthcare",
        "hello, ECG arrhythmia detection for a student project, need datasets and the numbers they reported",
        "ECG arrhythmia detection. I need datasets and evaluation metrics.",
    ),
    (
        "vision",
        "hey, tomato leaf disease photos, can a CNN tell them apart? I need public data and accuracy.",
        "Tomato leaf disease classification from photos using a CNN. Include datasets and accuracy.",
    ),
    (
        "vision",
        "hi, crop disease images and I want public data",
        "Plant leaf disease classification from images. I need datasets.",
    ),
    (
        "iot",
        "hey, fall detection with an accelerometer, what can I finish in the next two weeks?",
        "Wearable accelerometer fall detection. Give a two-week timeline.",
    ),
    (
        "iot",
        "hello, ESP32 room occupancy with a cheap sensor, need a timeline",
        "ESP32 room occupancy detection. Include a timeline and hardware notes.",
    ),
    (
        "ml",
        "hey, I want to predict student dropout with tabular features and compare models, and report accuracy",
        "Predict student dropout from tabular features. Compare methods and evaluation.",
    ),
    (
        "ml",
        "hi, house price regression, which baseline should I beat, and what RMSE?",
        "House price regression. Include methods, baseline, and RMSE.",
    ),
    (
        "water",
        "hey, river water quality forecasting, papers and free data please",
        "River water quality forecasting. Include literature and datasets.",
    ),
    (
        "healthcare",
        "hello, glucose trend prediction from wearable signals, which methods and what accuracy?",
        "Glucose trend prediction from wearable signals. Include methods and evaluation.",
    ),
    (
        "soil",
        "hey, irrigation advice from soil moisture and weather, next two weeks",
        "Irrigation advice from soil moisture and weather. Give a two-week timeline.",
    ),
    (
        "air",
        "hi, outdoor PM10 mapping with low-cost sensors, papers and free data",
        "Outdoor PM10 mapping with low-cost sensors. Include literature and datasets.",
    ),
    (
        "vision",
        "hey, detect cracked concrete from phone photos, public data and accuracy",
        "Concrete crack detection from phone photos. Include datasets and accuracy.",
    ),
    (
        "iot",
        "hello, LoRa soil nodes for a campus garden, free data if possible",
        "Campus garden soil monitoring with LoRa nodes. I need datasets.",
    ),
]


class IntentTests(unittest.TestCase):
    def test_at_least_twenty_prompts(self) -> None:
        self.assertGreaterEqual(len(PROMPTS), 20)

    def test_informal_and_structured_cover_the_same_asks(self) -> None:
        for domain, informal, structured in PROMPTS:
            left = parse_research_intent(informal)
            right = parse_research_intent(structured)
            left_sections = set(left.requested_sections) - {"direct", "hardware", "compare"}
            right_sections = set(right.requested_sections) - {"direct", "hardware", "compare"}
            self.assertEqual(
                left_sections,
                right_sections,
                (domain, informal, left.requested_sections, right.requested_sections),
            )
            self.assertTrue(left.search_terms, informal)
            self.assertTrue(right.search_terms, structured)
            self.assertTrue(left.problem_statement)
            self.assertFalse(left.problem_statement.lower().startswith(("hey", "hi", "hello")))

    def test_greeting_first_matches_idea_first(self) -> None:
        idea = "Monitor hostel drinking water with a turbidity sensor and a pH probe. Include literature and datasets."
        greeting = "hey, my guide said this idea is too thin and I panicked a bit. " + idea
        a = parse_research_intent(greeting)
        b = parse_research_intent(idea)
        self.assertIn("turbidity", a.problem_statement.lower())
        self.assertEqual(set(a.requested_sections), set(b.requested_sections))
        seed = _idea_seed_query(greeting)
        self.assertNotIn("hey", seed.lower().split())
        self.assertTrue(any(term in seed.lower() for term in ("turbidity", "water", "hostel", "probe")))

    def test_free_data_matches_datasets(self) -> None:
        free = parse_research_intent("Where can I get free data for soil moisture calibration?")
        named = parse_research_intent("Where can I get datasets for soil moisture calibration?")
        self.assertIn("datasets", free.requested_sections)
        self.assertIn("datasets", named.requested_sections)
        self.assertIn("datasets", classify_student_asks("I need free data for this soil project"))
        self.assertIn("datasets", classify_student_asks("I need datasets for this soil project"))

    def test_next_two_weeks_matches_two_week_timeline(self) -> None:
        short = parse_research_intent("What should I finish in the next two weeks for this water sensor?")
        named = parse_research_intent("Give a two-week timeline for this water sensor.")
        self.assertIn("timeline", short.requested_sections)
        self.assertIn("timeline", named.requested_sections)
        self.assertEqual(short.timeline, "two weeks")
        self.assertEqual(named.timeline, "two weeks")
        self.assertIn("timeline", classify_student_asks("plan the next two weeks"))
        self.assertIn("timeline", classify_student_asks("give a two-week timeline"))

    def test_papers_match_prior_work(self) -> None:
        papers = parse_research_intent("Which papers already studied turbidity sensors?")
        prior = parse_research_intent("Which prior work already studied turbidity sensors?")
        self.assertIn("literature", papers.requested_sections)
        self.assertIn("literature", prior.requested_sections)

    def test_query_plan_uses_problem_terms(self) -> None:
        intent = parse_research_intent(
            "hey, I want hostel tank turbidity and pH monitoring. Include datasets and evaluation."
        )
        queries = plan_search_queries(intent)
        joined = " ".join(queries).lower()
        self.assertGreaterEqual(len(queries), 3)
        self.assertIn("turbidity", joined)
        self.assertTrue(any("dataset" in q.lower() for q in queries))
        self.assertTrue(any("limitation" in q.lower() for q in queries))
        planned = _search_queries(
            "hey, my guide said this idea is too thin. Monitor hostel tank turbidity and pH."
        )
        self.assertTrue(any("turbidity" in q.lower() for q in planned))
        self.assertFalse(planned[0].lower().startswith("hey"))


class EvidenceTests(unittest.TestCase):
    def test_decision_tree_stays_decision_tree(self) -> None:
        abstract = (
            "The Decision Tree (DT) and XGBoost models were compared on water turbidity. "
            "DT achieved RMSE of 1.181, nRMSE of 0.065, MAE of 0.657, and MAPE of 10.561."
        )
        rows = extract_results(abstract, source_id="10.1016/j.pce.2026.104319")
        by_metric = {row.metric: row for row in rows}
        self.assertIn("RMSE", by_metric)
        self.assertEqual(by_metric["RMSE"].method, "Decision Tree")
        self.assertEqual(by_metric["RMSE"].value, "1.181")
        self.assertNotEqual(by_metric["RMSE"].method, "XGBoost")
        self.assertIn("nRMSE", by_metric)
        self.assertEqual(by_metric["nRMSE"].value, "0.065")
        self.assertNotEqual(by_metric["nRMSE"].metric, "RMSE")
        lines = extract_abstract_metrics(abstract)
        joined = " | ".join(lines)
        self.assertIn("Decision Tree", joined)
        self.assertIn("nRMSE", joined)
        self.assertNotRegex(joined, r"method=XGBoost \| RMSE = 1\.181")

    def test_nrmse_stays_distinct(self) -> None:
        rows = extract_results("The calibrated model reached nRMSE of 0.065 and RMSE of 1.181.")
        metrics = {row.metric: row.value for row in rows}
        self.assertEqual(metrics.get("nRMSE"), "0.065")
        self.assertEqual(metrics.get("RMSE"), "1.181")

    def test_both_accuracy_phrasings(self) -> None:
        first = extract_results("The classifier reported accuracy of 97% on the held-out set.")
        second = extract_results("The classifier reported 96% accuracy on the held-out set.")
        self.assertTrue(any(row.metric == "accuracy" and row.value.startswith("97") for row in first))
        self.assertTrue(any(row.metric == "accuracy" and row.value.startswith("96") for row in second))

    def test_mae_with_special_character(self) -> None:
        rows = extract_results("The sensor model had MAE of 14.37\u00a0NTU and MAE of 42.27.")
        values = {row.value for row in rows if row.metric == "MAE"}
        self.assertIn("14.37", values)
        self.assertIn("42.27", values)

    def test_unknown_when_producer_is_not_stated(self) -> None:
        rows = extract_results("Across the test folds, RMSE was 2.40 and accuracy was 91%.")
        self.assertTrue(rows)
        self.assertTrue(all(row.method == "unknown" for row in rows))

    def test_densenet_keeps_its_own_rmse(self) -> None:
        abstract = (
            "Several networks were trained, with DenseNet121 showing the highest accuracy "
            "(R² = 97.3%, RMSE = 4.14). The random forest regression model achieved the "
            "best performance (R² = 90.6%, RMSE = 4.97)."
        )
        rows = extract_results(abstract)
        dense = [row for row in rows if row.metric == "RMSE" and row.value == "4.14"]
        forest = [row for row in rows if row.metric == "RMSE" and row.value == "4.97"]
        self.assertTrue(dense)
        self.assertEqual(dense[0].method, "DenseNet121")
        self.assertTrue(forest)
        self.assertEqual(forest[0].method, "Random Forest")

    def test_xgboost_accuracy_and_lstm_r2(self) -> None:
        abstract = (
            "XGBoost achieving an accuracy range of 99.07-99.99%, while LSTM attaining an R2 of 0.9999."
        )
        rows = extract_results(abstract)
        acc = [row for row in rows if row.metric == "accuracy"]
        r2 = [row for row in rows if row.metric == "R2"]
        self.assertTrue(acc)
        self.assertEqual(acc[0].method, "XGBoost")
        self.assertTrue(r2)
        self.assertEqual(r2[0].method, "LSTM")


class RankingTests(unittest.TestCase):
    def test_closer_paper_with_fewer_metrics_ranks_first(self) -> None:
        intent = parse_research_intent(
            "Capacitive soil moisture calibration against gravimetric VWC. Include RMSE."
        )
        closer = {
            "title": "Capacitive soil moisture calibration against gravimetric VWC",
            "abstract": "A capacitive soil moisture probe was calibrated against gravimetric VWC. RMSE was 3.1.",
            "year": 2024,
            "cited_by_count": 4,
            "doi": "10.1000/closer",
        }
        weaker = {
            "title": "Image classification benchmark with many reported scores",
            "abstract": (
                "A vision benchmark reports accuracy of 91%, accuracy of 92%, RMSE of 0.4, "
                "MAE of 0.3, F1 of 0.88, and precision of 0.9 on unrelated photographs."
            ),
            "year": 2023,
            "cited_by_count": 80,
            "doi": "10.1000/weaker",
        }
        ranked = rank_papers([weaker, closer], intent)
        self.assertEqual(ranked[0]["doi"], "10.1000/closer")
        self.assertIn("relevance", ranked[0])
        self.assertIn("evidence_completeness", ranked[0])
        self.assertGreater(ranked[0]["relevance"], ranked[1]["relevance"])
        self.assertNotEqual(ranked[0]["relevance"], ranked[0]["evidence_completeness"])


class RenderTests(unittest.TestCase):
    def test_renderer_restores_changed_method_and_keeps_dataset_urls(self) -> None:
        intent = parse_research_intent(
            "Monitor hostel tank turbidity. Include literature, datasets, and evaluation."
        )
        papers = [
            {
                "title": "Decision tree turbidity estimation",
                "doi": "10.1016/j.pce.2026.104319",
                "year": 2026,
                "abstract": (
                    "The Decision Tree (DT) and XGBoost models were compared. "
                    "DT achieved RMSE of 1.181 and nRMSE of 0.065."
                ),
            }
        ]
        revised = (
            "The retrieved paper reports XGBoost RMSE of 1.181.\n\n"
            "<!-- researchflow-verified-facts -->\n"
            "| Paper | DOI | Year | Method | Metric | Value | Quote |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| Decision tree turbidity estimation | 10.1016/j.pce.2026.104319 | 2026 | XGBoost | RMSE | 1.181 | changed |\n"
            "<!-- /researchflow-verified-facts -->\n"
        )
        rendered = apply_deterministic_facts(revised, intent, papers)
        self.assertIn("Decision Tree", rendered)
        self.assertIn("1.181", rendered)
        self.assertIn("10.1016/j.pce.2026.104319", rendered)
        self.assertIn("https://zenodo.org", rendered)
        self.assertIn("https://archive.ics.uci.edu", rendered)
        fact = rendered.split("<!-- researchflow-verified-facts -->", 1)[1]
        self.assertIn("Decision Tree", fact)
        self.assertNotIn("| XGBoost | RMSE | 1.181 |", fact)

    def test_timeline_section_is_kept_when_requested(self) -> None:
        intent = parse_research_intent("Plan the next two weeks for the turbidity sensor.")
        rendered = apply_deterministic_facts("Start by reading one paper.", intent, [])
        self.assertIn("Requested timeline", rendered)
        self.assertIn("two weeks", rendered)


if __name__ == "__main__":
    unittest.main()
