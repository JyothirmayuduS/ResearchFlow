"""Regression tests for the Stage 5.2 Phase A/B review defects.

These tests lock the reproduced failures. They do not replace the Phase A
fixture locks or the existing compatibility contracts.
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
from app.doi_verify import (  # noqa: E402
    classify_relevance,
    filter_verified_papers,
    resolve_doi,
    verify_paper,
)
from app.evidence import extract_paper_evidence  # noqa: E402
from app.provider import _normalize_student_markdown  # noqa: E402
from app.render import apply_deterministic_facts, render_evaluation, render_literature_table  # noqa: E402
from app.research_intent import parse_research_intent, plan_search_queries  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stage52"
PPG_PROMPT = (FIXTURES / "ppg" / "prompt.txt").read_text()
PPG_REPLY = (FIXTURES / "ppg" / "production-reply.md").read_text()
PPG_PAPERS = json.loads((FIXTURES / "ppg" / "papers.json").read_text())
GENERALISATION = json.loads((FIXTURES / "generalisation" / "passages.json").read_text())
NLMS_DOI = "10.1109/access.2026.3730182"


def _pool() -> list[dict]:
    return [dict(paper) for paper in PPG_PAPERS.values()]


def _rendered_ppg() -> str:
    intent = parse_research_intent(PPG_PROMPT)
    live = apply_deterministic_facts(PPG_REPLY, intent, _pool())
    return _normalize_student_markdown(live)


def _evidence(abstract: str, title: str = "probe") -> object:
    return extract_paper_evidence({"title": title, "abstract": abstract, "doi": ""})


class ExtractionAssociationTests(unittest.TestCase):
    def test_nlms_false_relative_change_is_not_a_result(self) -> None:
        evidence = extract_paper_evidence(dict(PPG_PAPERS[NLMS_DOI]))
        false_rows = [
            row
            for row in evidence.results
            if row.value == "0.3" or "primary-set error" in row.metric.lower()
        ]
        self.assertEqual(false_rows, [])
        table = render_literature_table([dict(PPG_PAPERS[NLMS_DOI], topic_relevant=True)])
        evaluation = render_evaluation([dict(PPG_PAPERS[NLMS_DOI])])
        self.assertNotIn("0.3", table)
        self.assertNotIn("primary-set error", table)
        self.assertNotIn("0.3", evaluation)
        self.assertIn("2.43", table)
        self.assertIn("3.35", evaluation)

    def test_absolute_metric_survives_nearby_change_wording(self) -> None:
        reduced = _evidence(
            "Error was reduced by the adaptive filter to an MAE of 2.4 bpm."
        )
        published = _evidence(
            "The estimator changes the reported result by publishing MAE of 2.43 bpm."
        )
        self.assertTrue(any(row.value == "2.4" and row.metric == "MAE" for row in reduced.results))
        self.assertTrue(any(row.value == "2.43" and row.metric == "MAE" for row in published.results))
        relative = _evidence("PULSE reducing the mean absolute error by 22.6%.")
        self.assertFalse(any(row.value == "22.6" for row in relative.results))
        prefixed = _evidence(
            "The filter reduced error by 2.43 bpm and the estimator reports an MAE of 2 bpm."
        )
        self.assertTrue(any(row.value == "2" and row.metric == "MAE" for row in prefixed.results))
        self.assertFalse(any(row.value == "2.43" for row in prefixed.results))

    def test_dataset_is_not_copied_from_the_first_paper_mention(self) -> None:
        abstract = (
            "On the IEEE Signal Processing Cup 2015 dataset, SMD-NLMS achieves MAE of 2.43 bpm. "
            "A later bench note reports RMSE of 1.1 NTU with no dataset named."
        )
        evidence = _evidence(abstract)
        later = next(row for row in evidence.results if row.value == "1.1")
        self.assertEqual(later.dataset, "")
        cup = next(row for row in evidence.results if row.value == "2.43")
        self.assertIn("signal processing cup", cup.dataset.lower())

    def test_neon_dataset_is_one_mention(self) -> None:
        passage = next(row["passage"] for row in GENERALISATION if row["id"] == "environment-plsr")
        evidence = _evidence(passage)
        lowered = [name.lower() for name in evidence.datasets]
        self.assertIn("neon foliar dataset", lowered)
        self.assertNotIn("neon", lowered)

    def test_identical_metrics_from_different_methods_stay_separate(self) -> None:
        evidence = _evidence(
            "Method Alpha reaches MAE of 2.4 bpm. Method Beta reaches MAE of 2.4 bpm."
        )
        rows = [row for row in evidence.results if row.value == "2.4"]
        methods = {row.method.lower() for row in rows}
        self.assertEqual(len(rows), 2)
        self.assertTrue(any("alpha" in name for name in methods))
        self.assertTrue(any("beta" in name for name in methods))
        self.assertNotIn("unknown", methods)

    def test_non_accuracy_baseline_and_prior_method_are_associated(self) -> None:
        soil = _evidence(
            "SoilNet-Lite reaches R2 of 0.81 for soil moisture, compared with 0.74 for the linear baseline."
        )
        proposed = next(row for row in soil.results if row.value == "0.81")
        baseline = next(row for row in soil.results if row.value == "0.74")
        self.assertIn("soilnet-lite", proposed.method.lower())
        self.assertIn("linear", baseline.method.lower())
        self.assertEqual(baseline.role, "baseline")

        forest = _evidence(
            "We evaluate a random forest. The model achieved accuracy of 91.2% on the held-out plot set."
        )
        hit = next(row for row in forest.results if row.value == "91.2")
        self.assertIn("random forest", hit.method.lower())

    def test_unfamiliar_method_dataset_and_transfer_result_extract(self) -> None:
        water = _evidence("AquaSense-Q reports RMSE of 1.4 NTU on the campus tank corpus.")
        self.assertTrue(any("aquasense-q" in name.lower() for name in water.methods))
        self.assertTrue(any("campus tank corpus" in name.lower() for name in water.datasets))
        hit = next(row for row in water.results if row.value == "1.4")
        self.assertIn("campus tank", hit.dataset.lower())
        self.assertEqual((hit.unit or "").lower(), "ntu")

        smoother = _evidence(
            "A Kalman smoother reduces bias to -0.3 degrees on held-out greenhouse logs."
        )
        self.assertTrue(any("kalman smoother" in name.lower() for name in smoother.methods))
        bias = next(row for row in smoother.results if row.value == "-0.3")
        self.assertIn("kalman smoother", bias.method.lower())

        nlms = extract_paper_evidence(dict(PPG_PAPERS[NLMS_DOI]))
        transfer = [row for row in nlms.results if row.value == "16.55"]
        self.assertTrue(transfer)
        self.assertIn("nlms", transfer[0].method.lower())
        self.assertIn("dali", transfer[0].dataset.lower())
        self.assertIn("bpm", (transfer[0].unit or "").lower())

    def test_proposed_role_and_fixture_protocol_fields(self) -> None:
        passage = next(row for row in GENERALISATION if row["id"] == "cs-graphsage-lite")
        evidence = _evidence(passage["passage"])
        proposed = next(row for row in evidence.results if row.value == "71.4")
        baseline = next(row for row in evidence.results if row.value == "69.8")
        self.assertEqual(proposed.role, "proposed")
        self.assertEqual(baseline.role, "baseline")

        nlms_fixture = next(row for row in GENERALISATION if row["id"] == "signal-smd-nlms")
        nlms = _evidence(nlms_fixture["passage"])
        for expected in nlms_fixture["expect"]["results"]:
            hit = next(row for row in nlms.results if row.value == expected["value"])
            self.assertIn(expected["protocol_contains"], hit.protocol)

        stats = next(row for row in GENERALISATION if row["id"] == "stats-mixed-effects")
        effect = next(row for row in _evidence(stats["passage"]).results if row.value == "-1.7")
        self.assertIn("95% CI", effect.uncertainty)

        bio = next(row for row in GENERALISATION if row["id"] == "biomed-cvodot")
        systolic = next(row for row in _evidence(bio["passage"]).results if "11.4" in row.value)
        self.assertEqual(systolic.sample, "n = 42")


class RenderedReplyTests(unittest.TestCase):
    def test_complete_frozen_reply_is_well_formed_after_normalisation(self) -> None:
        rendered = _rendered_ppg()
        self.assertNotIn("10.8to6.2", rendered)
        self.assertNotIn("9.09to4.45", rendered)
        self.assertNotIn("method=unknown", rendered)
        self.assertNotIn("| PPG-DaLiA |", rendered)
        self.assertNotIn("| LSTM | MAE | 13.00", rendered)
        self.assertFalse(any(line.startswith("| method=") for line in rendered.splitlines()))
        self.assertNotIn("||", rendered)
        self.assertNotIn("@@RFSEP", rendered)
        self.assertNotIn("## Verified literature", rendered)
        self.assertNotIn("Record at least 5 subjects", rendered)
        self.assertNotIn("We propose an adaptive signal-processing pipeline", rendered)
        self.assertNotIn("9.09", rendered)
        self.assertNotIn("2610.30688", rendered)
        self.assertNotIn("Agent Architecture", rendered)
        self.assertNotIn("controlled trials", rendered.lower())
        self.assertIn("Evaluate first on public recordings.", rendered)
        self.assertIn("4.81", rendered)
        self.assertIn("5.33", rendered)

        lines = rendered.splitlines()
        for index, line in enumerate(lines):
            if not line.startswith("|"):
                continue
            self.assertTrue(line.endswith("|"), msg=line)
            if index + 1 < len(lines) and lines[index + 1].startswith("|"):
                self.assertNotEqual(lines[index + 1].strip(), "")
            if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                self.assertGreater(index, 0)
                self.assertTrue(lines[index - 1].startswith("|"))
                if index + 1 < len(lines):
                    self.assertTrue(lines[index + 1].startswith("|"))
                    self.assertNotEqual(lines[index + 1].strip(), "")

        lit = rendered.split("## Closely Related Academic Research", 1)[1].split("## Methods Comparison", 1)[0]
        table_rows = [line for line in lit.splitlines() if line.startswith("|")]
        self.assertGreaterEqual(len(table_rows), 3)
        width = table_rows[0].count("|")
        for row in table_rows:
            self.assertEqual(row.count("|"), width, msg=row)

    def test_collection_rewrite_does_not_match_inside_another_word(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        reply = (
            "## Research Problem\n\n"
            "Use an analog synchronized front end during controlled trials.\n\n"
            "## Closely Related Academic Research\n\n"
            "Check the catalog synchronized list before controlled trials.\n\n"
            "## Methods Comparison\n\n"
            "Keep the sentence intact.\n"
        )
        rendered = apply_deterministic_facts(reply, intent, _pool())
        self.assertIn("analog synchronized front end", rendered)
        self.assertIn("catalog synchronized list", rendered)
        self.assertNotIn("ana Evaluate first", rendered)
        self.assertNotIn("cata Evaluate first", rendered)

    def test_split_citation_year_follows_the_retrieved_record(self) -> None:
        paper = dict(PPG_PAPERS["10.1109/percom56429.2023.10099317"])
        rendered = apply_deterministic_facts(
            "## Research Problem\n\n"
            "hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones (2021)\n"
            "DOI: 10.1109/percom56429.2023.10099317\n\n"
            "## Methods Comparison\n\ntext\n",
            parse_research_intent(PPG_PROMPT),
            [paper],
        )
        self.assertNotIn("(2021)", rendered)
        self.assertIn("(2023)", rendered)

    def test_arxiv_identity_is_not_left_as_missing(self) -> None:
        rendered = _rendered_ppg()
        self.assertNotIn("n/a (arXiv:2607.18818v1)", rendered)
        self.assertIn("2607.18818", rendered)

    def test_plain_reply_does_not_publish_the_false_nlms_metric(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        rendered = apply_deterministic_facts(
            "| Note | Detail |\n| --- | --- |\n| Scope | Retrieved papers |\n",
            intent,
            [dict(PPG_PAPERS[NLMS_DOI])],
        )
        self.assertNotIn("primary-set error", rendered)
        self.assertNotIn("0.3 bpm", rendered)
        self.assertIn("2.43", rendered)


class OverlapAnalysisTests(unittest.TestCase):
    def test_overlap_classes_use_retrieved_paper_content(self) -> None:
        from app.overlap import classify_literature_overlap

        papers = [
            {
                "title": "Wrist PPG heart rate with SMD-NLMS",
                "abstract": "SMD-NLMS estimates heart rate from wrist PPG during walking and reports MAE of 2.43 bpm.",
                "doi": NLMS_DOI,
            },
            {
                "title": "Peak detection fails during jogging",
                "abstract": "Conventional peak detection fails when motion artefacts overlap the cardiac frequency during jogging.",
                "doi": "10.1000/peak.1",
            },
        ]
        direct = classify_literature_overlap(
            "SMD-NLMS estimates heart rate from wrist PPG during walking.",
            papers,
        )
        partial = classify_literature_overlap(
            "Wrist PPG heart-rate estimation during walking with a new motion gate.",
            papers,
        )
        method = classify_literature_overlap(
            "An adaptive filter for an unrelated audio denoising task.",
            [
                {
                    "title": "Adaptive filtering for speech",
                    "abstract": "An adaptive filter removes stationary noise from speech recordings.",
                    "doi": "10.1000/audio.1",
                }
            ],
        )
        counter = classify_literature_overlap(
            "Peak detection remains accurate during jogging.",
            papers,
        )
        gap = classify_literature_overlap(
            "No retrieved paper evaluates a sensor-less wrist PPG method on jogging with MAE below 3 bpm.",
            papers,
        )
        thin = classify_literature_overlap("A new wearable idea.", [])
        self.assertEqual(direct["label"], "direct_overlap")
        self.assertEqual(partial["label"], "partial_overlap")
        self.assertEqual(method["label"], "methodological_similarity")
        self.assertEqual(counter["label"], "counter_evidence")
        self.assertEqual(gap["label"], "candidate_gap")
        self.assertEqual(thin["label"], "unverified")
        self.assertFalse(direct["novelty_verified"])
        self.assertFalse(gap["novelty_verified"])

    def test_rendered_reply_reports_overlap_and_does_not_claim_novelty(self) -> None:
        from app.overlap import classify_literature_overlap

        rendered = _rendered_ppg()
        low = rendered.lower()
        self.assertIn("## literature overlap", low)
        overlap = low.split("## literature overlap", 1)[1]
        self.assertTrue(
            any(
                label in overlap
                for label in (
                    "direct overlap",
                    "partial overlap",
                    "methodological similarity",
                    "counter-evidence",
                    "candidate gap",
                )
            )
        )
        self.assertIn("unverified", overlap)
        self.assertIn("preliminary", overlap)
        self.assertIn("title", overlap)
        self.assertIn("abstract", overlap)
        self.assertNotIn("verified novelty", low)
        self.assertNotIn("this gap is novel", low)
        self.assertNotIn("methodological equivalence", overlap)
        self.assertNotIn("what is not novel", low)
        self.assertNotIn("you must still collect your own recordings", low)
        direct = classify_literature_overlap(
            "SMD-NLMS estimates heart rate from wrist PPG during walking.",
            [
                {
                    "title": "Wrist PPG heart rate with SMD-NLMS",
                    "abstract": "SMD-NLMS estimates heart rate from wrist PPG during walking and reports MAE of 2.43 bpm.",
                    "doi": NLMS_DOI,
                }
            ],
        )
        self.assertFalse(direct["novelty_verified"])
        self.assertIn("preliminary", direct["reason"].lower())
        self.assertNotIn("already present", direct["reason"].lower())


class TopicAndIdentityTests(unittest.TestCase):
    def test_hyphenated_blood_pressure_and_respiratory_targets(self) -> None:
        bp_paper = {
            "title": "Cuffless blood pressure estimation from wrist PPG",
            "abstract": "Wrist PPG blood pressure estimation with MAE 6 mmHg.",
            "doi": "10.1000/bp.1",
        }
        resp_paper = {
            "title": "Respiratory-rate estimation from wrist PPG",
            "abstract": "Breathing rate is estimated from wrist photoplethysmography.",
            "doi": "10.1000/resp.1",
        }
        hyphen_bp = parse_research_intent("Estimate blood-pressure from wrist PPG during walking.")
        hyphen_resp = parse_research_intent("Estimate respiratory-rate from wrist PPG during sleep.")
        self.assertEqual(classify_relevance(bp_paper, hyphen_bp), "direct")
        self.assertEqual(classify_relevance(resp_paper, hyphen_resp), "direct")
        heart = parse_research_intent(PPG_PROMPT)
        self.assertNotEqual(classify_relevance(bp_paper, heart), "direct")

    def test_bare_ppg_question_is_not_forced_to_heart_rate(self) -> None:
        intent = parse_research_intent("Analyse wrist PPG recordings collected during walking.")
        bp_paper = {
            "title": "Cuffless blood pressure estimation from wrist PPG",
            "abstract": "Wrist PPG estimates blood pressure during walking.",
            "doi": "10.1000/bp.2",
        }
        self.assertEqual(classify_relevance(bp_paper, intent), "direct")

    def test_greenhouse_temperature_does_not_treat_heart_rate_as_direct(self) -> None:
        intent = parse_research_intent(
            "Build a wearable temperature logger for a greenhouse. Include literature."
        )
        ppg = dict(PPG_PAPERS[NLMS_DOI])
        temp = {
            "title": "Wearable temperature logger for greenhouse workers",
            "abstract": "A wearable temperature logger records skin and air temperature.",
            "doi": "10.1000/temp.1",
            "year": 2023,
        }
        self.assertNotEqual(classify_relevance(ppg, intent), "direct")
        aside = {
            "title": "Wrist photoplethysmography during walking",
            "abstract": "Wrist PPG was recorded during walking. The session log also notes skin temperature.",
            "doi": "10.1000/ppg.aside",
            "year": 2024,
            "authors": ["A"],
            "source": "openalex",
        }
        heart = parse_research_intent(PPG_PROMPT)
        self.assertNotEqual(classify_relevance(aside, heart), "irrelevant")
        from app.doi_verify import _target_mismatch
        from app.ranking import score_paper

        self.assertFalse(_target_mismatch(aside, heart))
        self.assertGreaterEqual(float(score_paper(aside, heart)["relevance"]), 0.4)
        ranked = _rank_and_trim(
            [temp, ppg],
            limit=4,
            query="Build a wearable temperature logger for a greenhouse. Include literature.",
        )
        titles = [paper.get("title") for paper in ranked]
        self.assertIn(temp["title"], titles)
        self.assertNotIn(ppg["title"], titles)

    def test_same_work_is_deduped_by_doi_and_bibliographic_identity(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        original = dict(PPG_PAPERS[NLMS_DOI])
        clone = dict(original)
        clone["doi"] = "10.1000/clone.1"
        kept = filter_verified_papers([original, clone], intent)
        self.assertEqual(len(kept), 1)
        ranked = _rank_and_trim([original, clone], limit=8, query=PPG_PROMPT)
        self.assertEqual(len(ranked), 1)

    def test_doi_syntax_is_distinct_from_metadata_verification(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        paper = dict(PPG_PAPERS[NLMS_DOI])
        verified = verify_paper(paper, intent)
        self.assertTrue(verified["doi_verified"])
        self.assertNotEqual(verified.get("verification_status"), "verified")
        self.assertIn(verified.get("doi_resolution"), {"resolved", "metadata_matched", "unresolved"})
        self.assertNotEqual(verified.get("doi_resolution"), "syntax_only")

        mismatched = dict(paper)
        mismatched["year"] = 1999
        mismatched["title"] = "An unrelated soil chemistry survey"
        checked = verify_paper(mismatched, intent, resolved_record={
            "doi": NLMS_DOI,
            "title": paper["title"],
            "year": paper["year"],
        })
        self.assertEqual(checked.get("doi_resolution"), "metadata_mismatch")
        self.assertNotEqual(checked.get("verification_status"), "verified")
        self.assertEqual(checked.get("resolved_year"), paper["year"])

    def test_registry_year_mismatch_is_visible_in_the_rendered_table(self) -> None:
        paper = dict(PPG_PAPERS["10.1109/jbhi.2025.3580474"])
        paper["doi_resolution"] = "metadata_mismatch"
        paper["resolved_year"] = 2026
        pool = [paper if item.get("doi") == paper["doi"] else dict(item) for item in PPG_PAPERS.values()]
        rendered = _normalize_student_markdown(
            apply_deterministic_facts(PPG_REPLY, parse_research_intent(PPG_PROMPT), pool)
        )
        row = next(
            line
            for line in rendered.splitlines()
            if paper["doi"] in line and line.startswith("|")
        )
        self.assertIn("2025", row)
        self.assertIn("DOI registry 2026", row)
        self.assertNotIn("verified year", rendered.lower())

    def test_ranking_keeps_crossref_resolution(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        paper = dict(PPG_PAPERS[NLMS_DOI])
        resolved = verify_paper(
            paper,
            intent,
            resolved_record={
                "doi": NLMS_DOI,
                "title": paper["title"],
                "year": paper["year"],
            },
        )
        self.assertEqual(resolved.get("doi_resolution"), "resolved")
        kept = filter_verified_papers([resolved], intent)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].get("doi_resolution"), "resolved")
        self.assertEqual(kept[0].get("resolved_year"), paper["year"])

        def _record(doi: str) -> dict:
            return {"doi": doi, "title": paper["title"], "year": paper["year"]}

        from unittest.mock import patch

        with patch("app.doi_verify.resolve_doi", side_effect=_record):
            ranked = _rank_and_trim([paper], limit=4, query=PPG_PROMPT)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0].get("doi_resolution"), "resolved")
        self.assertEqual(ranked[0].get("resolved_year"), paper["year"])

    def test_failed_doi_lookup_is_not_cached(self) -> None:
        import app.doi_verify as doi_verify
        from unittest.mock import patch

        doi_verify._DOI_CACHE.clear()
        calls = {"n": 0}

        def _boom(*_args, **_kwargs):
            calls["n"] += 1
            raise TimeoutError("crossref timeout")

        with patch("app.doi_verify.urllib.request.urlopen", side_effect=_boom):
            self.assertIsNone(resolve_doi("10.1000/timeout.1"))
            self.assertIsNone(resolve_doi("10.1000/timeout.1"))
        self.assertEqual(calls["n"], 2)
        self.assertNotIn("10.1000/timeout.1", doi_verify._DOI_CACHE)


class IntentAndQueryTests(unittest.TestCase):
    def test_research_question_drops_conversational_framing(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        question = " ".join(intent.research_questions).lower()
        self.assertNotIn("i want to", question)
        self.assertNotIn("develop", question)
        self.assertIn("ppg", question)
        self.assertTrue("walk" in question or "jog" in question)
        self.assertIn("peak", question)
        self.assertTrue(question.endswith("?"))

    def test_search_terms_and_queries_drop_generic_framing(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        for term in ("improve", "compared", "conventional", "develop", "objective"):
            self.assertNotIn(term, intent.search_terms)
        queries = " ".join(plan_search_queries(intent) + _search_queries(PPG_PROMPT)).lower()
        self.assertNotIn("i want to develop", queries)
        self.assertIn("ppg", queries)
        self.assertIn("peak", queries)

    def test_combined_measurement_targets_keep_each_query_pack(self) -> None:
        combined_bp = " ".join(
            _modality_queries("Estimate heart rate and blood pressure from wrist PPG.")
        ).lower()
        combined_resp = " ".join(
            _modality_queries("Estimate heart-rate and respiratory-rate from wrist PPG.")
        ).lower()
        bp_only = " ".join(_modality_queries("Estimate blood pressure from wrist PPG.")).lower()
        resp_only = " ".join(
            _modality_queries("Estimate respiratory rate from wrist PPG during sleep.")
        ).lower()
        temperature = " ".join(
            _modality_queries(
                "Build a wearable temperature logger for a greenhouse. Include literature."
            )
        ).lower()
        self.assertIn("blood pressure", combined_bp)
        self.assertIn("heart rate", combined_bp)
        self.assertIn("respiratory rate", combined_resp)
        self.assertIn("heart rate", combined_resp)
        self.assertIn("blood pressure", bp_only)
        self.assertNotIn("heart rate estimation motion", bp_only)
        self.assertIn("respiratory rate", resp_only)
        self.assertNotIn("heart rate estimation motion", resp_only)
        self.assertIn("temperature", temperature)
        self.assertNotIn("heart rate estimation motion", temperature)
        incidental = _modality_queries(
            "Estimate heart rate from wrist PPG. The sensor also records temperature."
        )
        self.assertTrue(incidental)
        self.assertIn("heart rate", incidental[0].lower())
        self.assertNotIn("temperature logger", " ".join(incidental).lower())
        first_search = _search_queries(
            "Estimate heart rate from wrist PPG. The sensor also records temperature."
        )[0].lower()
        self.assertIn("heart rate", first_search)
        self.assertNotIn("temperature logger", first_search)

    def test_hostel_water_gate_still_drops_junk(self) -> None:
        hostel = (
            "Monitor hostel drinking-water tank turbidity and pH with a cheap sensor. "
            "Include literature, datasets, evaluation numbers, and a two-week timeline. "
            "Stay on water quality."
        )
        junk = {
            "title": "Proceedings of the 15th International Congress on Circumpolar Health",
            "doi": "10.3402/ijch.v72i0.22447",
            "year": 2013,
            "abstract": "Arctic public health proceedings covering circumpolar communities.",
            "source": "openalex",
        }
        self.assertEqual(_rank_and_trim([junk], limit=8, query=hostel), [])


if __name__ == "__main__":
    unittest.main()
