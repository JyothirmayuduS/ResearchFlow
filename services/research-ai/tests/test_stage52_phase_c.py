"""Phase C regressions for publication integrity and research-target understanding.

These tests lock the remaining-defects review. They do not replace the earlier
Stage 5.2 contracts, and they do not modify the frozen production fixture.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.academic_hooks import _modality_queries, _rank_and_trim, _search_queries  # noqa: E402
from app.doi_verify import classify_relevance  # noqa: E402
from app.evidence import extract_paper_evidence, extract_results  # noqa: E402
from app.overlap import classify_literature_overlap  # noqa: E402
from app.provider import _normalize_student_markdown  # noqa: E402
from app.render import apply_deterministic_facts  # noqa: E402
from app.research_intent import parse_research_intent  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stage52"
PPG_PROMPT = (FIXTURES / "ppg" / "prompt.txt").read_text()
PPG_REPLY = (FIXTURES / "ppg" / "production-reply.md").read_text()
PPG_PAPERS = json.loads((FIXTURES / "ppg" / "papers.json").read_text())


def _pool() -> list[dict]:
    return [dict(paper) for paper in PPG_PAPERS.values()]


def _ranked() -> list[dict]:
    return _rank_and_trim(_pool(), limit=8, query=PPG_PROMPT)


def _render(reply: str, papers: list[dict], prompt: str = PPG_PROMPT) -> str:
    live = apply_deterministic_facts(reply, parse_research_intent(prompt), papers)
    return _normalize_student_markdown(live)


def _rows(evidence, value: str):
    return [row for row in evidence.results if row.value == value]


class MetricIntegrityTests(unittest.TestCase):
    def test_relative_improvement_is_not_an_absolute_mae(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.1109/tim.2025.3606047"]))
        self.assertTrue(any(row.metric == "MAE" and row.value == "0.93" for row in evidence.results))
        false_mae = [
            row
            for row in evidence.results
            if row.metric == "MAE" and "7.92" in row.value
        ]
        self.assertEqual(false_mae, [])
        self.assertFalse(any(row.value == "7.92" and (row.unit or "") == "%" and row.metric == "MAE" for row in evidence.results))

    def test_maep_keeps_its_own_value_and_unit(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.3390/s22249955"]))
        mae = [row for row in evidence.results if row.metric == "MAE" and row.value == "1.22"]
        maep = [row for row in evidence.results if row.metric == "MAEP"]
        self.assertTrue(mae)
        self.assertEqual((mae[0].unit or "").lower(), "bpm")
        self.assertTrue(any(row.value == "0.95" and (row.unit or "") == "%" for row in maep))
        self.assertFalse(any(row.value == "1.22" for row in maep))

    def test_recording_count_is_not_a_performance_metric(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.1109/tbme.2017.2676243"]))
        self.assertFalse(any(row.value == "23" for row in evidence.results))
        self.assertTrue(any(row.value == "2.95" and "bpm" in (row.unit or "").lower() for row in evidence.results))

    def test_entropy_ratio_is_not_published_as_mse(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.1109/jbhi.2025.3561323"]))
        self.assertFalse(
            any(row.value == "1.29" and "mse" in row.metric.lower() for row in evidence.results)
        )
        self.assertTrue(any(row.metric == "MAE" and row.value == "4.99" for row in evidence.results))

    def test_unfamiliar_relative_and_count_results_stay_distinct(self) -> None:
        relative = extract_paper_evidence(
            {
                "title": "probe",
                "abstract": "LeafLens improved F1 by 12% relative to the colour baseline. LeafLens reached F1 of 0.81.",
                "doi": "",
            }
        )
        self.assertFalse(any(row.metric == "F1" and row.value == "12" for row in relative.results))
        self.assertTrue(any(row.metric == "F1" and row.value == "0.81" for row in relative.results))

        counted = extract_paper_evidence(
            {
                "title": "probe",
                "abstract": "The interview corpus contains 40 interviews. The coder agreement score was 0.74.",
                "doi": "",
            }
        )
        self.assertFalse(any(row.value == "40" for row in counted.results))

    def test_dash_before_a_measurement_is_not_a_minus_sign(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.83056/mmu.32483298"]))
        self.assertFalse(any(row.value == "-1.3" for row in evidence.results))
        self.assertTrue(any(row.value == "1.3" and "bpm" in (row.unit or "").lower() for row in evidence.results))

    def test_defined_index_keeps_the_named_metric(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.3390/s22249955"]))
        self.assertFalse(any(row.metric.lower() == "hr ground truth" for row in evidence.results))
        self.assertTrue(
            any(
                "performance index" in row.metric.lower() or row.metric.lower() == "pi"
                for row in evidence.results
                if row.value == "95.88"
            )
        )
        improvement = extract_paper_evidence(dict(PPG_PAPERS["10.54392/bsr2613"]))
        hit = next(row for row in improvement.results if row.value == "10.49")
        self.assertNotEqual(hit.metric, "MAE")
        self.assertIn("improve", hit.metric.lower())
        self.assertNotEqual(hit.method, "CCC")

    def test_unfamiliar_parenthetical_definition_does_not_rename_the_metric(self) -> None:
        evidence = extract_paper_evidence(
            {
                "title": "probe",
                "abstract": (
                    "CanopyNet reached a stability index (SI) "
                    "(the share of plots within 2 units of the reference score) of 0.88."
                ),
                "doi": "",
            }
        )
        hit = next(row for row in evidence.results if row.value == "0.88")
        self.assertIn("stability", hit.metric.lower())
        self.assertNotIn("reference score", hit.metric.lower())

    def test_metric_does_not_steal_the_next_metric_value(self) -> None:
        cases = (
            "The model reached 0.93 MAE, RMSE 1.2.",
            "The model reached 0.93 MAE and later RMSE 1.2.",
            "Error was 0.93 MAE, while RMSE was 1.2.",
            "CanopyNet reached 0.88 stability index, coverage 1.4.",
        )
        for sentence in cases[:3]:
            rows = extract_results(sentence)
            mae = next(row for row in rows if row.metric == "MAE")
            rmse = next(row for row in rows if row.metric == "RMSE")
            self.assertEqual(mae.value, "0.93", sentence)
            self.assertEqual(rmse.value, "1.2", sentence)
        unfamiliar = extract_results(cases[3])
        stability = next(row for row in unfamiliar if "stability" in row.metric.lower())
        self.assertEqual(stability.value, "0.88")
        self.assertNotEqual(stability.value, "1.4")

    def test_metric_name_continuation_keeps_its_own_value(self) -> None:
        cases = (
            ("The classifier reached an F1 score of 0.81.", "F1", "0.81"),
            ("Accuracy score of 0.91 was reported.", "accuracy", "0.91"),
            ("The model reached a precision score of 0.84.", "precision", "0.84"),
            ("MAE error of 4.81 BPM.", "MAE", "4.81"),
            ("The segmenter reached a Dice score of 0.86.", "dice", "0.86"),
            ("The detector reached a mAP score of 0.63.", "map", "0.63"),
        )
        for sentence, metric, value in cases:
            rows = extract_results(sentence)
            hit = next(row for row in rows if metric.lower() in row.metric.lower())
            self.assertEqual(hit.value, value, sentence)
        glossed = (
            ("The classifier reached an F1 (macro) score of 0.81.", "f1", "0.81"),
            ("Accuracy (balanced) score of 0.91.", "accuracy", "0.91"),
            ("MAE (absolute) error of 4.81 BPM.", "mae", "4.81"),
            ("The model reached precision (macro) score of 0.84.", "precision", "0.84"),
        )
        for sentence, metric, value in glossed:
            rows = extract_results(sentence)
            hit = next(row for row in rows if metric in row.metric.lower())
            self.assertEqual(hit.value, value, sentence)
            self.assertFalse(any(row.metric.lower() in {"score", "error"} for row in rows), sentence)
        paired = extract_results("The classifier reached an F1 score of 0.81, with accuracy of 0.90.")
        f1 = next(row for row in paired if row.metric == "F1")
        accuracy = next(row for row in paired if row.metric == "accuracy")
        self.assertEqual(f1.value, "0.81")
        self.assertEqual(accuracy.value, "0.90")

    def test_comma_separated_metric_does_not_take_the_next_metric_value(self) -> None:
        cases = (
            ("The classifier reached F1, accuracy of 0.91.", "F1", "accuracy", "0.91"),
            ("The classifier reached F1, loss of 0.12.", "F1", "loss", "0.12"),
            ("The classifier reached F1 (macro), accuracy of 0.91.", "F1", "accuracy", "0.91"),
            ("The model reached precision, recall of 0.79.", "precision", "recall", "0.79"),
            ("The detector reached recall, accuracy of 0.88.", "recall", "accuracy", "0.88"),
        )
        for sentence, earlier, later, value in cases:
            rows = extract_results(sentence)
            stolen = [row for row in rows if earlier in row.metric.lower() and row.value == value]
            self.assertEqual(stolen, [], sentence)
            hit = next(row for row in rows if later in row.metric.lower())
            self.assertEqual(hit.value, value, sentence)

    def test_value_before_a_metric_is_not_replaced_by_a_later_comparison(self) -> None:
        rows = extract_results("The model reached 0.93 MAE compared with a baseline of 1.2.")
        mae = next(row for row in rows if row.metric == "MAE")
        self.assertEqual(mae.value, "0.93")
        unfamiliar = extract_results(
            "The logger reached 1.4 nitrate error compared with a baseline of 3.8."
        )
        hit = next(row for row in unfamiliar if "nitrate" in row.metric.lower() or row.metric.lower() == "error")
        self.assertEqual(hit.value, "1.4")
        self.assertNotEqual(hit.value, "3.8")

    def test_cited_table_does_not_publish_false_metric_rows(self) -> None:
        reply = (
            "## Research Problem\n\nHeart-rate error during walking.\n\n"
            "## Closely Related Academic Research\n\n"
            "| Paper | Source | Year | Method | Metric | Value |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Dual Wavelength Photoplethysmography Framework for Heart Rate Calculation | 10.3390/s22249955 | 2022 | DWL | MAE | 1.22 BPM |\n"
            "| Heart Rate and HRV Estimation Using PPG Based on Superlet Transform and LSTM Network | 10.1109/tim.2025.3606047 | 2025 | LSTM | MAE | 1 bpm |\n"
            "| Accurate Heart Rate Monitoring During Physical Exercises Using PPG | 10.1109/tbme.2017.2676243 | 2017 | WFPV | error | 2 BPM |\n"
            "| Weighted Iterative Complex Demodulation for High-Resolution Instantaneous Frequencies in Low-Frequency PPG Signals From Wearable Devices | 10.1109/jbhi.2025.3561323 | 2025 | wi-TFCD | MAE | 4.99 bpm |\n\n"
            "## Methods Comparison\n\nBaseline only.\n"
        )
        rendered = _render(reply, _ranked())
        self.assertNotIn("7.92 to 66.06", rendered)
        self.assertNotIn("| MAEP | 1.22", rendered)
        self.assertNotIn("publically available database", rendered)
        self.assertNotIn("mean square error MSE", rendered)
        self.assertIn("0.93", rendered)
        self.assertIn("1.22", rendered)
        self.assertIn("4.99", rendered)


class ConditionAndAssociationTests(unittest.TestCase):
    def test_conditional_range_keeps_the_reporting_condition(self) -> None:
        paper = dict(PPG_PAPERS["arxiv:2607.18818"])
        evidence = extract_paper_evidence(paper)
        hit = next(row for row in evidence.results if "10.8" in row.value and "6.2" in row.value)
        condition = f"{hit.condition} {hit.protocol} {hit.quote}".lower()
        self.assertTrue("most-confident" in condition or "50%" in condition)
        rendered = _render(
            "## Research Problem\n\nMotion error.\n\n"
            "## Closely Related Academic Research\n\n"
            "| Paper | Source | Year | Method | Metric | Value |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sensing of Wearable Heart Rate under Motion | arXiv:2607.18818 | 2026 | unknown | MAE | 10.8 BPM |\n\n"
            "## Methods Comparison\n\nBaseline only.\n",
            [paper],
        )
        row = next(line for line in rendered.splitlines() if "10.8" in line and line.startswith("|"))
        self.assertTrue("most-confident" in row.lower() or "50%" in row)

    def test_unfamiliar_subset_condition_is_preserved(self) -> None:
        evidence = extract_paper_evidence(
            {
                "title": "probe",
                "abstract": "On the night-shift subset only, the scheduler reduced waiting time from 18 to 11 minutes.",
                "doi": "",
            }
        )
        hit = next(row for row in evidence.results if "18" in row.value and "11" in row.value)
        blob = f"{hit.condition} {hit.protocol}".lower()
        self.assertIn("night-shift", blob)

    def test_dataset_and_protocol_can_come_from_the_evaluation_context(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.54392/bsr2613"]))
        hit = next(row for row in evidence.results if row.value == "14.12")
        self.assertIn("dali", f"{hit.dataset} {hit.quote}".lower())
        self.assertIn("dali", hit.dataset.lower())

        split = extract_paper_evidence(
            {
                "title": "probe",
                "abstract": "Evaluation used a 20-subject primary set. The proposed estimator achieved MAE of 2.43 bpm.",
                "doi": "",
            }
        )
        row = next(item for item in split.results if item.value == "2.43")
        self.assertIn("20-subject", row.protocol)

    def test_transfer_result_keeps_the_proposed_method(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS["10.1109/access.2026.3730182"]))
        hit = next(row for row in evidence.results if row.value == "16.55")
        self.assertEqual(hit.method, "SMD-NLMS")
        self.assertIn("dali", hit.dataset.lower())


class LiteratureTableTests(unittest.TestCase):
    def test_ranked_papers_appear_in_the_frozen_reply_table(self) -> None:
        ranked = _ranked()
        rendered = _render(PPG_REPLY, ranked)
        literature = rendered.split("## Closely Related Academic Research", 1)[1].split("## Methods Comparison", 1)[0]
        self.assertIn("SMD-NLMS", literature)
        self.assertIn("2.43", literature)
        self.assertIn("SPECMAR", literature)
        self.assertIn("2.09", literature)
        for paper in ranked:
            marker = str(paper.get("doi") or paper.get("id") or "")
            self.assertTrue(marker)
            self.assertIn(marker.replace("arxiv:", ""), literature)
        published = [
            line
            for line in literature.splitlines()
            if line.startswith("|") and "---" not in line and not line.startswith("| Paper")
        ]
        self.assertEqual(len(published), len(set(published)))
        overlap = rendered.split("## Literature overlap", 1)[1]
        for line in overlap.splitlines():
            if line.startswith("- Checked against:"):
                title = line.split(":", 1)[1].split("(")[0].strip()
                self.assertIn(title[:24], literature)

    def test_paper_without_a_metric_is_not_given_an_invented_value(self) -> None:
        paper = {
            "title": "Wrist PPG heart-rate estimation during walking: a methods survey",
            "abstract": "This survey discusses wrist PPG heart-rate estimation during walking and jogging. It reports no numeric error.",
            "doi": "10.1000/survey.1",
            "year": 2024,
            "authors": ["A"],
            "venue": "Journal",
            "topic_relevant": True,
        }
        rendered = _render(
            "## Research Problem\n\nWalking error.\n\n"
            "## Closely Related Academic Research\n\n"
            "| Paper | Source | Year | Method | Metric | Value |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Wrist PPG heart-rate estimation during walking: a methods survey | 10.1000/survey.1 | 2024 | survey | MAE | 1.0 bpm |\n\n"
            "## Methods Comparison\n\nBaseline only.\n",
            [paper],
        )
        row = next(line for line in rendered.splitlines() if "10.1000/survey.1" in line)
        self.assertNotIn("1.0 bpm", row)
        self.assertTrue("not stated" in row.lower() or "verify" in row.lower())

    def test_unretrieved_citation_is_still_dropped(self) -> None:
        rendered = _render(PPG_REPLY, _ranked())
        self.assertNotIn("2610.30688", rendered)
        self.assertNotIn("9.09", rendered)
        full = _render(PPG_REPLY, _pool())
        literature = full.split("## Closely Related Academic Research", 1)[1].split("## Methods Comparison", 1)[0]
        self.assertNotIn("Respiratory Monitoring in Motion", literature)
        self.assertNotIn("Neonatal Blood Pressure", literature)


class TargetUnderstandingTests(unittest.TestCase):
    def test_glucose_and_heart_rate_are_not_direct_for_each_other(self) -> None:
        heart = parse_research_intent(PPG_PROMPT)
        glucose = parse_research_intent("Estimate glucose from wrist PPG without claiming novelty.")
        glucose_paper = {
            "title": "Wearable glucose estimation from wrist PPG",
            "abstract": "Wrist PPG features estimate blood glucose with MAE 12 mg/dL.",
            "doi": "10.1000/g.1",
        }
        heart_paper = {
            "title": "Wrist PPG heart rate estimation during walking",
            "abstract": "Wrist PPG heart rate MAE during walking.",
            "doi": "10.1000/h.1",
        }
        self.assertNotEqual(classify_relevance(glucose_paper, heart), "direct")
        self.assertNotEqual(classify_relevance(heart_paper, glucose), "direct")
        self.assertEqual(classify_relevance(glucose_paper, glucose), "direct")
        queries = _search_queries("Estimate glucose from wrist PPG without claiming novelty.")
        self.assertTrue(queries)
        self.assertNotIn("heart rate", queries[0].lower())
        self.assertNotIn("heart rate estimation motion", " ".join(_modality_queries(
            "Estimate glucose from wrist PPG without claiming novelty."
        )).lower())

    def test_nitrate_question_does_not_treat_moisture_paper_as_direct(self) -> None:
        intent = parse_research_intent(
            "Can a low-cost capacitive probe estimate soil nitrate rather than moisture?"
        )
        moisture = {
            "title": "Capacitive soil moisture sensor calibration",
            "abstract": "Capacitive probes estimate volumetric soil moisture.",
            "doi": "10.1000/m.1",
        }
        nitrate = {
            "title": "Capacitive probe estimation of soil nitrate",
            "abstract": "A capacitive probe estimates soil nitrate concentration.",
            "doi": "10.1000/n.1",
        }
        self.assertNotEqual(classify_relevance(moisture, intent), "direct")
        self.assertEqual(classify_relevance(nitrate, intent), "direct")

    def test_unfamiliar_target_is_not_direct_for_a_shared_sensor_only(self) -> None:
        intent = parse_research_intent(
            "Estimate leaf chlorophyll from canopy reflectance with a cheap camera."
        )
        moisture = {
            "title": "Canopy reflectance for soil moisture mapping",
            "abstract": "Canopy reflectance estimates soil moisture.",
            "doi": "10.1000/c.1",
        }
        chlorophyll = {
            "title": "Leaf chlorophyll estimation from canopy reflectance",
            "abstract": "Canopy reflectance estimates leaf chlorophyll.",
            "doi": "10.1000/ch.1",
        }
        self.assertNotEqual(classify_relevance(moisture, intent), "direct")
        self.assertEqual(classify_relevance(chlorophyll, intent), "direct")
        first = _search_queries(
            "Estimate leaf chlorophyll from canopy reflectance with a cheap camera."
        )[0].lower()
        self.assertIn("chlorophyll", first)
        self.assertNotIn("heart rate", first)
        self.assertNotIn("soil moisture", first)

    def test_existing_target_locks_still_hold(self) -> None:
        heart = parse_research_intent(PPG_PROMPT)
        bp = {
            "title": "Cuffless blood pressure estimation from wrist PPG",
            "abstract": "Wrist PPG blood pressure estimation with MAE 6 mmHg.",
            "doi": "10.1000/bp.1",
        }
        self.assertNotEqual(classify_relevance(bp, heart), "direct")
        bare = parse_research_intent("Analyse wrist PPG recordings collected during walking.")
        self.assertEqual(classify_relevance(bp, bare), "direct")


class ReportClaimTests(unittest.TestCase):
    def test_unsupported_absolute_failure_is_not_published(self) -> None:
        rendered = _render(PPG_REPLY, _ranked())
        self.assertNotIn("Completely fails", rendered)
        self.assertNotIn("completely fails", rendered.lower())
        self.assertIn("preliminary", rendered.lower())

    def test_supported_absolute_wording_can_remain_when_a_source_states_it(self) -> None:
        paper = {
            "title": "Peak detection fails during jogging",
            "abstract": "Conventional peak detection completely fails when motion artefacts overlap the cardiac frequency during jogging.",
            "doi": "10.1000/peak.fail",
            "year": 2021,
            "authors": ["A"],
            "venue": "Journal",
        }
        reply = (
            "## Research Problem\n\nJogging error.\n\n"
            "## Closely Related Academic Research\n\nA retrieved abstract is available.\n\n"
            "## Methods Comparison\n\n"
            "| Method | Fails At |\n| --- | --- |\n"
            "| Peak detection | Completely fails during jogging |\n"
        )
        rendered = _render(reply, [paper])
        self.assertIn("Completely fails", rendered)

    def test_legal_claim_is_not_methodological_similarity_to_ppg_papers(self) -> None:
        result = classify_literature_overlap(
            "A completely new legal citation method for EUR-Lex judgments.",
            _pool(),
        )
        self.assertNotEqual(result["label"], "methodological_similarity")
        self.assertNotEqual(result["label"], "direct_overlap")
        self.assertFalse(result["novelty_verified"])

    def test_search_terms_drop_instruction_words_and_phone_is_not_ph(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        for term in ("without", "claiming", "unverified", "novelty"):
            self.assertNotIn(term, intent.search_terms)
        leaf = parse_research_intent("Classify tomato leaf disease from phone photos.")
        self.assertNotIn("ph", leaf.sensors_or_technologies)
        queries = " ".join(_search_queries("Classify tomato leaf disease from phone photos.")).lower()
        self.assertNotRegex(queries, r"\bph\b")

    def test_research_question_is_one_question(self) -> None:
        question = parse_research_intent(PPG_PROMPT).research_questions[0]
        self.assertNotIn(";", question)
        low = question.lower()
        self.assertIn("ppg", low)
        self.assertTrue("walk" in low or "jog" in low)
        self.assertIn("peak", low)

    def test_plan_numbering_and_consent_survive_collection_rewrite(self) -> None:
        rendered = _render(PPG_REPLY, _ranked())
        plan = rendered.split("## Recommended Methodology", 1)[1].split("## Limitations", 1)[0]
        self.assertRegex(plan, r"(?m)^1\.")
        self.assertRegex(plan, r"(?m)^2\.")
        self.assertIn("consent", rendered.lower())
        self.assertNotIn("Record at least 5 subjects", rendered)

    def test_dataset_record_url_is_not_presented_as_verified(self) -> None:
        rendered = _render(PPG_REPLY, _ranked())
        self.assertIn("https://archive.ics.uci.edu/dataset/495/ppg+dalia", rendered)
        line = next(
            line
            for line in rendered.splitlines()
            if "archive.ics.uci.edu/dataset/495/ppg+dalia" in line
        )
        self.assertIn("unverified", line.lower())
        self.assertIn("](https://archive.ics.uci.edu/dataset/495/ppg+dalia)", line)
        self.assertNotIn("ppg+dalia (unverified", line)
        self.assertIn("](https://physionet.org/content/wrist/)", rendered)
        self.assertNotIn("wrist/ (unverified", rendered)
        self.assertIn("https://www.kaggle.com/datasets", rendered)


if __name__ == "__main__":
    unittest.main()
