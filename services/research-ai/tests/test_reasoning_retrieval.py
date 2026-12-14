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
    _merge_papers,
    _modality_queries,
    _rank_and_trim,
    _search_queries,
    _search_queries_tagged,
    extract_abstract_metrics,
)
from app.datasets import (  # noqa: E402
    clean_dataset_search_terms,
    render_verified_datasets,
    scrub_dataset_urls,
)
from app.claims import WATER_SAFEGUARDS, render_gap_validation  # noqa: E402
from app.doi_verify import (  # noqa: E402
    classify_relevance,
    filter_verified_papers,
    normalize_doi,
    verify_paper,
)
from app.evidence import extract_paper_evidence, extract_results  # noqa: E402
from app.novelty import (  # noqa: E402
    analyze_novelty_overlaps,
    has_already_done_overlap,
    scrub_overlapping_novelty_claims,
)
from app.provider import classify_student_asks  # noqa: E402
from app.ranking import rank_papers  # noqa: E402
from app.render import (  # noqa: E402
    FACT_END,
    FACT_START,
    apply_deterministic_facts,
    render_evaluation,
    reset_turn,
)
from app.research_intent import (  # noqa: E402
    intent_fingerprint,
    parse_research_intent,
    plan_search_queries,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ppg"


def _load_ppg_fixture(doi: str) -> dict:
    slug = doi.replace("/", "_").replace(".", "_")
    return __import__("json").loads((FIXTURES / f"{slug}.json").read_text())


PPG_PROMPT = (
    'hi — quick context: I\'m a final-year undergrad in ECE and my advisor said '
    '"wearable fitness tracking is saturated."\n\n'
    "I want to estimate heart rate from a cheap wrist PPG sensor while people walk "
    "and jog, and somehow beat a naive peak-detector baseline. Budget is low "
    "(no medical IRB yet), and I only have about three weeks before the proposal "
    "deadline.\n\n"
    "In plain words: what is the actual research question I should defend? What prior "
    "papers already did something close, what error numbers they reported (keep each "
    "number with its method), which free datasets I can start with, and a concrete "
    "three-week plan. Please stay on PPG / heart-rate estimation — don't turn this "
    "into ECG hospital monitoring or a general IoT dashboard."
)

HOSTEL_INFORMAL = (
    "hey, my guide said this idea is too thin and I panicked a bit.\n\n"
    "I want to watch the drinking water in our hostel tank with a cheap turbidity "
    "sensor and a pH probe, and ping the warden when it goes bad. I am not sure this "
    "is even a research question.\n\n"
    "Can you tell me, in plain words, what I should actually study? Also what papers "
    "already did something close, what numbers they reported, which free data I can "
    "start with, and what I should do in the next two weeks. Please stay on water "
    "quality. Don't turn this into a soil or farm project.\n\n"
    "If you cite a paper, keep each accuracy number with the method that produced it. "
    "If the abstract has no number, say verify full text."
)

HOSTEL_STRUCTURED = (
    "Monitor hostel drinking-water tank turbidity and pH with a cheap sensor. "
    "Include literature, datasets, evaluation numbers, and a two-week timeline. "
    "Stay on water quality."
)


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
            f"{FACT_START}\n"
            "| Paper | DOI | Year | Method | Metric | Value | Quote |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| Decision tree turbidity estimation | 10.1016/j.pce.2026.104319 | 2026 | XGBoost | RMSE | 1.181 | changed |\n"
            f"{FACT_END}\n"
        )
        rendered = apply_deterministic_facts(revised, intent, papers)
        self.assertIn("Decision Tree", rendered)
        self.assertIn("1.181", rendered)
        self.assertIn("10.1016/j.pce.2026.104319", rendered)
        self.assertIn("https://zenodo.org", rendered)
        self.assertIn("https://archive.ics.uci.edu", rendered)
        self.assertNotIn("researchflow-verified-facts", rendered)
        self.assertNotIn("<!--", rendered)
        self.assertNotIn("| XGBoost | RMSE | 1.181 |", rendered)

    def test_timeline_section_is_kept_when_requested(self) -> None:
        intent = parse_research_intent("Plan the next two weeks for the turbidity sensor.")
        rendered = apply_deterministic_facts("Start by reading one paper.", intent, [])
        self.assertIn("Requested timeline", rendered)
        self.assertIn("two weeks", rendered)
        self.assertNotIn("researchflow-verified-facts", rendered)


class ReliabilityTests(unittest.TestCase):
    def test_hostel_query_plan_excludes_hey(self) -> None:
        informal = parse_research_intent(HOSTEL_INFORMAL)
        structured = parse_research_intent(HOSTEL_STRUCTURED)
        for intent in (informal, structured):
            joined = " ".join(plan_search_queries(intent)).lower()
            self.assertIn("turbidity", joined)
            self.assertNotIn(" hey ", f" {joined} ")
            self.assertFalse(joined.startswith("hey"))
        planned = _search_queries(HOSTEL_INFORMAL)
        joined = " ".join(planned).lower()
        self.assertTrue(any("turbidity" in q.lower() or "water" in q.lower() for q in planned))
        self.assertNotIn("hey", joined.split())
        seed = _idea_seed_query(HOSTEL_INFORMAL)
        self.assertNotIn("hey", seed.lower().split())

    def test_informal_and_structured_share_query_fingerprint(self) -> None:
        left = parse_research_intent(HOSTEL_INFORMAL)
        right = parse_research_intent(HOSTEL_STRUCTURED)
        shared = set(left.search_terms) & set(right.search_terms)
        self.assertTrue(shared)
        self.assertTrue({"turbidity", "water"} & set(left.search_terms + right.search_terms))
        self.assertNotIn("hey", intent_fingerprint(left).split())
        self.assertNotIn("hey", intent_fingerprint(right).split())

    def test_circumpolar_doi_is_dropped_water_paper_kept(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        junk = {
            "title": "Proceedings of the 15th International Congress on Circumpolar Health",
            "doi": "10.3402/ijch.v72i0.22447",
            "year": 2013,
            "abstract": "Arctic public health proceedings covering circumpolar communities.",
            "source": "openalex",
        }
        good = {
            "title": "Low-cost turbidity and pH sensor calibration for drinking water tanks",
            "doi": "10.1016/j.pce.2026.104319",
            "year": 2026,
            "abstract": (
                "Cheap turbidity and pH sensors were calibrated for hostel drinking water "
                "monitoring. Decision Tree achieved RMSE of 1.181."
            ),
            "source": "openalex",
        }
        verified = filter_verified_papers([junk, good], intent)
        dois = {p["doi"] for p in verified}
        self.assertIn("10.1016/j.pce.2026.104319", dois)
        self.assertNotIn("10.3402/ijch.v72i0.22447", dois)
        ranked = _rank_and_trim([junk, good], limit=8, query=HOSTEL_INFORMAL)
        ranked_dois = [p.get("doi") for p in ranked]
        self.assertIn("10.1016/j.pce.2026.104319", ranked_dois)
        self.assertNotIn("10.3402/ijch.v72i0.22447", ranked_dois)

    def test_empty_verified_pool_cites_no_doi(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        junk = {
            "title": "Proceedings of the 15th International Congress on Circumpolar Health",
            "doi": "10.3402/ijch.v72i0.22447",
            "year": 2013,
            "abstract": "Arctic public health proceedings covering circumpolar communities.",
        }
        verified = filter_verified_papers([junk], intent)
        self.assertEqual(verified, [])
        rendered = apply_deterministic_facts(
            "No papers yet.",
            intent,
            [],
        )
        self.assertNotIn("10.3402/ijch.v72i0.22447", rendered)
        self.assertNotIn("Verified literature", rendered)

    def test_failed_provider_preserves_prior_successes(self) -> None:
        first = [{"title": "Water A", "doi": "10.1000/a"}]
        second = [{"title": "Water B", "doi": "10.1000/b"}]
        merged = _merge_papers(first, second, limit=8)
        self.assertEqual(len(merged), 2)
        # Simulating a failed provider returning [] must not clear the pool.
        merged = _merge_papers(merged, [], limit=8)
        self.assertEqual(len(merged), 2)
        self.assertEqual({p["doi"] for p in merged}, {"10.1000/a", "10.1000/b"})

    def test_duplicate_papers_are_deduped(self) -> None:
        a = {"title": "Turbidity sensor study", "doi": "10.1000/same"}
        b = {"title": "Turbidity sensor study copy", "doi": "10.1000/same"}
        merged = _merge_papers([a], [b], limit=8)
        self.assertEqual(len(merged), 1)

    def test_broken_uci_url_is_scrubbed(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        prose = (
            "Start with UCI Water Quality Data Set "
            "https://archive.ics.uci.edu/ml/datasets/Water+Quality for practice."
        )
        cleaned = scrub_dataset_urls(prose, intent)
        self.assertNotIn("/ml/datasets/Water+Quality", cleaned)
        self.assertIn("https://archive.ics.uci.edu", cleaned)
        rendered = apply_deterministic_facts(prose, intent, [])
        self.assertNotIn("/ml/datasets/Water+Quality", rendered)
        self.assertIn("https://archive.ics.uci.edu", rendered)
        self.assertIn("Dataset sources", rendered)
        self.assertIn("[status=verified_portal]", rendered)

    def test_html_comment_markers_are_stripped(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        papers = [
            {
                "title": "Low-cost turbidity sensor",
                "doi": "10.1000/water",
                "year": 2024,
                "abstract": "Turbidity and pH sensor calibration for drinking water.",
                "topic_relevant": True,
            }
        ]
        revised = (
            "Coaching prose.\n"
            "<!-- researchflow-verified-facts -->\n"
            "old block\n"
            "<!-- /researchflow-verified-facts -->\n"
        )
        rendered = apply_deterministic_facts(revised, intent, papers)
        self.assertNotIn("<!--", rendered)
        self.assertNotIn("researchflow-verified-facts", rendered)
        self.assertNotIn(FACT_START, rendered)
        self.assertNotIn(FACT_END, rendered)

    def test_reset_turn_clears_context(self) -> None:
        from app.render import current_turn, remember_papers

        remember_papers(
            [{"title": "x", "doi": "10.1000/x"}],
            query="turbidity water",
        )
        self.assertTrue(current_turn())
        reset_turn()
        self.assertIsNone(current_turn())

    def test_verify_paper_preserves_abstract(self) -> None:
        intent = parse_research_intent(HOSTEL_STRUCTURED)
        paper = {
            "title": "Turbidity drinking water sensor",
            "doi": "10.1000/water-good",
            "abstract": "Original abstract about turbidity and pH in drinking water tanks.",
            "source": "openalex",
        }
        verified = verify_paper(paper, intent)
        self.assertEqual(
            verified["abstract"],
            "Original abstract about turbidity and pH in drinking water tanks.",
        )
        self.assertTrue(verified["doi_verified"])
        self.assertTrue(verified["topic_relevant"])
        self.assertEqual(verified["provider"], "openalex")


class CoverageDiagnosisTests(unittest.TestCase):
    def test_negation_does_not_inject_soil_farm_terms(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        self.assertNotIn("soil", intent.search_terms)
        self.assertNotIn("farm", intent.search_terms)
        joined = " ".join(_search_queries(HOSTEL_INFORMAL)).lower()
        self.assertNotIn(" soil", f" {joined} ")

    def test_equivalent_hostel_prompts_share_coverage_terms(self) -> None:
        reworded = (
            "Please coach me on a low-cost hostel drinking-water monitor using "
            "turbidity and pH probes. I need prior papers, free datasets, metrics, "
            "and a two-week plan. Stay on water quality."
        )
        greeting = "hey, " + HOSTEL_STRUCTURED
        left = parse_research_intent(HOSTEL_INFORMAL)
        right = parse_research_intent(reworded)
        greet = parse_research_intent(greeting)
        for intent in (left, right, greet):
            bag = set(intent.search_terms + intent.sensors_or_technologies)
            self.assertTrue({"turbidity", "water"} & bag)
        shared = set(left.search_terms) & set(right.search_terms)
        self.assertTrue(shared)

    def test_water_modality_queries_cover_related_areas(self) -> None:
        modality = " ".join(_modality_queries(HOSTEL_INFORMAL)).lower()
        self.assertIn("turbidity", modality)
        self.assertTrue("drift" in modality or "biofouling" in modality)
        self.assertTrue("iot" in modality or "anomaly" in modality)
        tagged = _search_queries_tagged(HOSTEL_INFORMAL)
        self.assertEqual(tagged[0]["source"], "modality")
        sources = {row["source"] for row in tagged}
        self.assertIn("modality", sources)
        self.assertIn("planned", sources)

    def test_sensor_drift_and_iot_prompts_get_water_queries(self) -> None:
        drift = (
            "My optical turbidity sensor drifts from biofouling in a drinking water "
            "tank. Help me find papers on drift compensation and calibration."
        )
        iot = (
            "Low-cost IoT water quality monitoring with turbidity and pH anomaly "
            "detection for a hostel tank. Need literature and datasets."
        )
        for prompt in (drift, iot):
            joined = " ".join(_search_queries(prompt)).lower()
            self.assertTrue(
                any(k in joined for k in ("turbidity", "water", "drift", "iot", "anomaly")),
                msg=joined,
            )

    def test_narrow_topic_empty_pool_stays_empty(self) -> None:
        intent = parse_research_intent(
            "Ultra-niche underwater karaoke humidity harp calibration for Martian hostels."
        )
        junk = {
            "title": "Proceedings of the 15th International Congress on Circumpolar Health",
            "doi": "10.3402/ijch.v72i0.22447",
            "year": 2013,
            "abstract": "Arctic public health proceedings covering circumpolar communities.",
            "source": "openalex",
        }
        verified = filter_verified_papers([junk], intent)
        self.assertEqual(verified, [])
        ranked = _rank_and_trim([junk], limit=8, query=intent.problem_statement)
        self.assertEqual(ranked, [])

    def test_relevant_paper_without_doi_is_kept(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        paper = {
            "title": "Low-cost turbidity and pH IoT monitor for drinking water tanks",
            "doi": "",
            "year": 2024,
            "authors": ["A Researcher"],
            "venue": "arXiv:2401.00001",
            "url": "https://arxiv.org/abs/2401.00001",
            "abstract": (
                "We calibrate cheap turbidity and pH sensors for drinking water "
                "monitoring and report drift under biofouling."
            ),
            "source": "arxiv",
            "id": "2401.00001",
        }
        verified = filter_verified_papers([paper], intent)
        self.assertEqual(len(verified), 1)
        self.assertFalse(verified[0]["doi_verified"])
        self.assertEqual(verified[0]["verification_status"], "partial")
        ranked = _rank_and_trim([paper], limit=8, query=HOSTEL_INFORMAL)
        self.assertEqual(len(ranked), 1)

    def test_irrelevant_doi_is_rejected_with_reason(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        junk = {
            "title": "Proceedings of the 15th International Congress on Circumpolar Health",
            "doi": "https://doi.org/10.3402/ijch.v72i0.22447",
            "year": 2013,
            "abstract": "Arctic public health proceedings covering circumpolar communities.",
            "source": "openalex",
        }
        verified = verify_paper(junk, intent)
        self.assertFalse(verified["topic_relevant"])
        self.assertEqual(verified["verification_status"], "topic_rejected")
        self.assertIn("topic_gate", verified.get("rejection_reason") or "")
        self.assertEqual(normalize_doi(junk["doi"]), "10.3402/ijch.v72i0.22447")
        self.assertEqual(classify_relevance(junk, intent), "irrelevant")

    def test_doi_url_prefix_dedupes_across_providers(self) -> None:
        a = {
            "title": "Turbidity sensor study",
            "doi": "https://doi.org/10.1000/same",
            "source": "openalex",
        }
        b = {
            "title": "Turbidity sensor study copy",
            "doi": "10.1000/same",
            "source": "crossref",
        }
        merged = _merge_papers([a], [b], limit=8)
        self.assertEqual(len(merged), 1)

    def test_rank_and_trim_records_funnel_rejects(self) -> None:
        funnel: dict = {}
        junk = {
            "title": "Proceedings of the 15th International Congress on Circumpolar Health",
            "doi": "10.3402/ijch.v72i0.22447",
            "year": 2013,
            "abstract": "Arctic public health proceedings covering circumpolar communities.",
            "source": "openalex",
        }
        good = {
            "title": "Low-cost turbidity and pH sensor calibration for drinking water tanks",
            "doi": "10.1016/j.pce.2026.104319",
            "year": 2026,
            "abstract": (
                "Cheap turbidity and pH sensors were calibrated for hostel drinking water "
                "monitoring. Decision Tree achieved RMSE of 1.181."
            ),
            "source": "openalex",
        }
        ranked = _rank_and_trim([junk, good], limit=8, query=HOSTEL_INFORMAL, funnel=funnel)
        self.assertEqual([p.get("doi") for p in ranked], ["10.1016/j.pce.2026.104319"])
        self.assertGreaterEqual(funnel.get("presented", 0), 1)
        reasons = [row.get("reason", "") for row in funnel.get("topic_or_source_rejected") or []]
        self.assertTrue(any("topic_gate" in reason for reason in reasons))

    def test_hostel_gate_does_not_require_hostel_token(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        paper = {
            "title": "Optical turbidity sensor calibration for drinking water quality monitoring",
            "doi": "10.1000/no-hostel-word",
            "abstract": (
                "Low-cost optical turbidity and pH sensors are calibrated for drinking "
                "water quality monitoring with drift compensation."
            ),
            "source": "openalex",
        }
        verified = verify_paper(paper, intent)
        self.assertTrue(verified["topic_relevant"])
        self.assertNotEqual(classify_relevance(paper, intent), "irrelevant")


DOI_73066_ABSTRACT = (
    "Water quality monitoring protects human health, aquatic habitats, and sustainable "
    "water resource management. A proof-of-concept IoT-Enabled Water Quality Monitoring "
    "System that uses an IoT-based sensor architecture and machine learning for intelligent "
    "water quality evaluation is presented in this work. The framework predicts water "
    "potability using pH, hardness, total dissolved solids, chloramines, sulfate, "
    "conductivity, organic carbon, trihalomethanes, and turbidity. The publicly available "
    "Kaggle Water Potability dataset, comprising 3,276 water samples, was used for "
    "experimental assessment. After median-based missing-value imputation, Min-Max "
    "normalization, and an 80:20 training-testing split, performance assessment was "
    "performed. The suggested prediction model has 98.21% accuracy, 97.86% precision, "
    "98.04% recall, 97.95% F1-score, and a receiver operating characteristic area under "
    "the curve (ROC-AUC) of 0.991. The model showed steady and dependable performance "
    "with an average prediction latency of 0.18 s per sample and a mean accuracy of "
    "97.94% ± 0.42% after 10-fold cross-validation. Scalability investigation indicated "
    "that increasing the dataset size from 20% to 100% increased execution time from "
    "1.8 s to 7.9 s while keeping prediction accuracy above 97.5%."
)

DOI_SCIREP_ABSTRACT = (
    "This paper presents a low-cost real-time Smart Water Quality Monitoring System. "
    "A neural network, trained on a custom 6,000-point dataset and deployed using the "
    "TensorFlow Lite for Microcontrollers framework, distinguishes between Normal, "
    "Rainwater Runoff, and Chemical impurity profiles with 99.28% accuracy."
)

DOI_WER_ABSTRACT = (
    "This study uses data from the Rohri Canal in the Pakistani city of SBA to develop "
    "a combined IoT-based advanced deep learning model that can accurately forecast the "
    "water quality index (WQI) and water quality class (WQC). Indeed, one can see the "
    "incredible results of the proposed experimental research because the R2 score "
    "obtained therein equals 0.999, the mean absolute error (MAE) equals 0.008, and the "
    "overall water quality classification accuracy is equal to 99.96%."
)


class ClaimVerificationTests(unittest.TestCase):
    def test_doi_73066_preserves_precision_recall_f1_accuracy(self) -> None:
        rows = extract_results(DOI_73066_ABSTRACT, source_id="10.3791/73066")
        by_metric: dict[str, list] = {}
        for row in rows:
            by_metric.setdefault(row.metric, []).append(row)
        self.assertTrue(any(r.value == "98.21" for r in by_metric["accuracy"]))
        self.assertTrue(any(r.value == "97.86" for r in by_metric["precision"]))
        self.assertTrue(any(r.value == "98.04" for r in by_metric["recall"]))
        self.assertTrue(any(r.value == "97.95" for r in by_metric["F1"]))
        # Must not swap accuracy onto precision's 97.86.
        self.assertFalse(
            any(r.value == "97.86" for r in by_metric["accuracy"] if "±" not in r.value)
        )
        cv = [r for r in by_metric["accuracy"] if "±" in r.value]
        self.assertTrue(cv)
        self.assertEqual(cv[0].evaluation_protocol, "10-fold cross-validation")
        self.assertEqual(by_metric["precision"][0].prediction_target, "water potability")
        self.assertIn("Kaggle", by_metric["accuracy"][0].dataset or "")
        self.assertEqual(by_metric["F1"][0].evidence_location, "abstract")
        self.assertIn(by_metric["F1"][0].verification_status, {"abstract_only", "incomplete"})

    def test_doi_scirep_identifies_neural_network_method(self) -> None:
        rows = extract_results(DOI_SCIREP_ABSTRACT, source_id="10.1038/s41598-026-37287-3")
        acc = [r for r in rows if r.metric == "accuracy" and r.value.startswith("99.28")]
        self.assertTrue(acc)
        self.assertEqual(acc[0].method, "neural network")
        self.assertIn("6,000", acc[0].dataset or "")
        self.assertEqual(acc[0].prediction_target, "water impurity / anomaly class")
        evidence = extract_paper_evidence(
            {"abstract": DOI_SCIREP_ABSTRACT, "doi": "10.1038/s41598-026-37287-3"}
        )
        self.assertIn("neural network", evidence.methods)

    def test_doi_wer_mae_is_wqi_not_ntu(self) -> None:
        rows = extract_results(DOI_WER_ABSTRACT, source_id="10.1002/wer.70466")
        mae = [r for r in rows if r.metric == "MAE"]
        r2 = [r for r in rows if r.metric == "R2"]
        acc = [r for r in rows if r.metric == "accuracy"]
        self.assertTrue(mae)
        self.assertEqual(mae[0].value, "0.008")
        self.assertEqual(mae[0].prediction_target, "water quality index (WQI)")
        self.assertNotEqual((mae[0].unit or "").upper(), "NTU")
        self.assertTrue(r2)
        self.assertEqual(r2[0].value, "0.999")
        self.assertEqual(r2[0].prediction_target, "water quality index (WQI)")
        self.assertTrue(acc)
        self.assertEqual(acc[0].value, "99.96")
        self.assertEqual(acc[0].prediction_target, "water quality class (WQC)")

    def test_source_passage_preserved(self) -> None:
        rows = extract_results(DOI_73066_ABSTRACT, source_id="10.3791/73066")
        prec = next(r for r in rows if r.metric == "precision")
        self.assertIn("97.86% precision", prec.quote)
        self.assertIn("98.21% accuracy", prec.quote)

    def test_missing_and_duplicate_metrics(self) -> None:
        empty = extract_results("This abstract reports no numeric scores.")
        self.assertEqual(empty, [])
        rows = extract_results(
            "Model A achieved accuracy of 90%. Later they report accuracy of 90% again "
            "on the same split."
        )
        acc = [r for r in rows if r.metric == "accuracy"]
        self.assertEqual(len(acc), 1)

    def test_final_response_keeps_verified_numbers(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        papers = [
            {
                "title": "Internet of Things-Enabled Water Quality Monitoring System",
                "doi": "10.3791/73066",
                "year": 2026,
                "abstract": DOI_73066_ABSTRACT,
                "topic_relevant": True,
                "relevance_class": "methodological",
            },
            {
                "title": "An Intelligent, low-cost water quality monitoring system",
                "doi": "10.1038/s41598-026-37287-3",
                "year": 2026,
                "abstract": DOI_SCIREP_ABSTRACT,
                "topic_relevant": True,
                "relevance_class": "direct",
            },
            {
                "title": "IoT-Based Monitoring and Prediction of Water Quality",
                "doi": "10.1002/wer.70466",
                "year": 2026,
                "abstract": DOI_WER_ABSTRACT,
                "topic_relevant": True,
                "relevance_class": "methodological",
            },
        ]
        for paper in papers:
            paper["_evidence"] = extract_paper_evidence(paper)
        # Simulate a reviser that swaps labels and invents NTU.
        corrupted = (
            "Prior work reports accuracy 97.86% and precision 98.21% for DOI 10.3791/73066. "
            "The MAE of 0.008 NTU proves turbidity calibration. Novelty is confirmed."
        )
        rendered = apply_deterministic_facts(corrupted, intent, papers)
        self.assertIn("98.21", rendered)
        self.assertIn("97.86", rendered)
        self.assertIn("precision", rendered.lower())
        self.assertIn("water quality index (WQI)", rendered)
        self.assertNotIn("0.008 NTU", rendered)
        self.assertIn("WQI", rendered)
        self.assertIn("abstract", rendered.lower())
        self.assertIn("candidate", rendered.lower())  # gaps are candidates
        self.assertIn("pathogen", WATER_SAFEGUARDS.lower())
        self.assertIn(WATER_SAFEGUARDS.split("\n", 1)[0], rendered)
        eval_block = render_evaluation(papers)
        self.assertIn("98.21", eval_block)
        self.assertIn("neural network", eval_block)
        self.assertIn("water quality index (WQI)", eval_block)
        gap = render_gap_validation(papers, intent)
        self.assertIn("candidate gaps only", gap.lower())
        self.assertIn("not", gap.lower())
        self.assertIn("novelty", gap.lower())
        self.assertIn("Directly related", gap)

    def test_unsupported_novelty_not_in_gap_block(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        papers = [
            {
                "title": "IoT water monitor",
                "doi": "10.3791/73066",
                "abstract": DOI_73066_ABSTRACT,
                "topic_relevant": True,
                "relevance_class": "methodological",
            }
        ]
        gap = render_gap_validation(papers, intent)
        self.assertIn("candidate gaps only", gap.lower())
        self.assertIn("Do not present a gap as proven novelty", gap)
        self.assertNotIn("Novelty is confirmed", gap)


class PpgQueryHygieneTests(unittest.TestCase):
    def test_quick_context_undergrad_framing_stripped(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        joined = " ".join(intent.search_terms).lower()
        for bad in (
            "quick",
            "context",
            "undergrad",
            "undergraduate",
            "advisor",
            "ece",
            "final-year",
            "final",
            "year",
        ):
            self.assertNotIn(bad, intent.search_terms)
            self.assertNotIn(bad, joined.split())
        self.assertIn("ppg", intent.search_terms)
        self.assertIn("wrist", intent.search_terms)
        seed = _idea_seed_query(PPG_PROMPT).lower()
        self.assertNotIn("quick", seed.split())
        self.assertNotIn("undergrad", seed.split())
        self.assertNotIn("advisor", seed.split())
        self.assertIn("ppg", seed)
        terms = clean_dataset_search_terms(intent).lower()
        self.assertNotIn("quick", terms)
        self.assertNotIn("advisor", terms)
        self.assertIn("ppg", terms)

    def test_greeting_prefixed_ppg_matches_clean_seed(self) -> None:
        clean = (
            "Estimate heart rate from a cheap wrist PPG sensor while people walk and jog."
        )
        greeting = "hey, " + clean
        a = parse_research_intent(greeting)
        b = parse_research_intent(clean)
        self.assertIn("ppg", a.search_terms)
        self.assertIn("ppg", b.search_terms)
        self.assertTrue(set(a.search_terms) & set(b.search_terms))


class PpgDatasetRecordTests(unittest.TestCase):
    def test_ppg_intent_renders_records_not_generic_portals(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        block = render_verified_datasets(intent)
        self.assertIn("wrist PPG records", block)
        self.assertIn("physionet.org/content/wrist", block.lower())
        self.assertIn("ppg+dalia", block.lower())
        self.assertIn("IEEE Signal Processing Cup 2015", block)
        self.assertNotIn("Suggested search terms: quick", block)
        self.assertNotIn("https://www.kaggle.com/datasets", block)

    def test_water_intent_still_gets_portals(self) -> None:
        intent = parse_research_intent(HOSTEL_INFORMAL)
        block = render_verified_datasets(intent)
        self.assertIn("https://www.kaggle.com/datasets", block)
        self.assertIn("https://zenodo.org", block)


class PpgEvidenceTests(unittest.TestCase):
    def test_nlms_doi_metrics_and_method(self) -> None:
        d = _load_ppg_fixture("10.1109/access.2026.3730182")
        rows = extract_results(d["abstract"], source_id=d["doi"])
        mae = [r for r in rows if r.metric == "MAE"]
        self.assertTrue(any(r.value == "2.43" and r.unit == "bpm" for r in mae))
        self.assertTrue(any(r.value == "3.35" and r.unit == "bpm" for r in mae))
        self.assertTrue(all(r.method in {"SMD-NLMS", "NLMS"} for r in mae))
        self.assertTrue(all(r.prediction_target == "heart rate (bpm)" for r in mae))
        self.assertTrue(any("IEEE" in (r.dataset or "") for r in mae))
        self.assertFalse(any(r.value == "47.65" for r in mae))

    def test_qppg_does_not_steal_energy_as_mae(self) -> None:
        d = _load_ppg_fixture("10.1109/tbcas.2021.3122017")
        rows = extract_results(d["abstract"], source_id=d["doi"])
        mae = [r for r in rows if r.metric == "MAE"]
        self.assertTrue(any(r.value.startswith("4.41") and r.unit == "bpm" for r in mae))
        self.assertTrue(any(r.value == "8" and r.unit == "bpm" for r in mae))
        self.assertFalse(any(r.value.startswith("47.65") for r in mae))
        self.assertTrue(any(r.method in {"TCN", "quantization"} for r in mae))

    def test_lstm_superlet_mae(self) -> None:
        d = _load_ppg_fixture("10.1109/tim.2025.3606047")
        rows = extract_results(d["abstract"], source_id=d["doi"])
        mae = [r for r in rows if r.metric == "MAE" and r.value.startswith("0.93")]
        self.assertTrue(mae)
        self.assertEqual(mae[0].unit, "bpm")
        self.assertEqual(mae[0].method, "LSTM")
        self.assertIn("15 subjects", mae[0].evaluation_protocol or "")

    def test_deep_ppg_cnn_mae_on_dalia(self) -> None:
        d = _load_ppg_fixture("10.1109/icaet63349.2025.10932185")
        rows = extract_results(d["abstract"], source_id=d["doi"])
        mae = [r for r in rows if r.metric == "MAE"]
        self.assertTrue(mae)
        self.assertTrue(mae[0].value.startswith("7.1"))
        self.assertEqual(mae[0].unit, "bpm")
        self.assertEqual(mae[0].method, "CNN")
        self.assertIn("PPG-DaLiA", mae[0].dataset or "")

    def test_jbhi_pulse_mae_not_percent_as_bpm(self) -> None:
        d = _load_ppg_fixture("10.1109/jbhi.2025.3580474")
        rows = extract_results(d["abstract"], source_id=d["doi"])
        mae = [r for r in rows if r.metric == "MAE"]
        self.assertTrue(any(r.value.startswith("4.81") and r.unit == "bpm" for r in mae))
        # 22.6% relative reduction must not appear as a bpm MAE.
        self.assertFalse(any(r.value.startswith("22.6") for r in mae))
        self.assertFalse(any((r.unit or "").lower() == "%" for r in mae))


class PpgNoveltyOverlapTests(unittest.TestCase):
    def test_nlms_blocks_identical_novelty_claim(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        d = _load_ppg_fixture("10.1109/access.2026.3730182")
        paper = {
            "title": d["title"],
            "doi": d["doi"],
            "abstract": d["abstract"],
            "topic_relevant": True,
            "relevance_class": "direct",
        }
        paper["_evidence"] = extract_paper_evidence(paper)
        overlaps = analyze_novelty_overlaps([paper], intent)
        self.assertTrue(has_already_done_overlap(overlaps))
        gap = render_gap_validation([paper], intent)
        self.assertIn("Overlap with proposed contribution", gap)
        self.assertIn("already_done", gap)
        self.assertIn("10.1109/access.2026.3730182", gap)
        self.assertIn("peak-detector", gap.lower())
        corrupted = (
            "That is your contribution-pure novelty sentence. "
            "We propose single-channel NLMS adaptive filtering without auxiliary IMU "
            "as the novel contribution."
        )
        scrubbed = scrub_overlapping_novelty_claims(corrupted, overlaps)
        self.assertIn("10.1109/access.2026.3730182", scrubbed)
        rendered = apply_deterministic_facts(corrupted, intent, [paper])
        self.assertIn("Overlap with proposed contribution", rendered)
        self.assertIn("physionet.org/content/wrist", rendered.lower())


if __name__ == "__main__":
    unittest.main()
