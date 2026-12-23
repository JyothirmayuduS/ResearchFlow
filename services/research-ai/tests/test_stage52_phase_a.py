"""Stage 5.2 fixtures, compatibility locks, and evidence contract tests.

The frozen PPG production reply is regression evidence. It must keep the
original defects. Live contract tests check the corrected renderer output
separately from that frozen input.

CI runs `python -m unittest discover -s tests -v`.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.academic_hooks import _rank_and_trim  # noqa: E402
from app.datasets import render_verified_datasets  # noqa: E402
from app.doi_verify import classify_relevance, filter_verified_papers, verify_paper  # noqa: E402
from app.evidence import extract_paper_evidence  # noqa: E402
from app.provider import PROMPT_VERSION, _normalize_student_markdown  # noqa: E402
from app.render import apply_deterministic_facts  # noqa: E402
from app.research_intent import parse_research_intent  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stage52"
PPG_PROMPT = (FIXTURES / "ppg" / "prompt.txt").read_text()
PPG_REPLY = (FIXTURES / "ppg" / "production-reply.md").read_text()
PPG_META = json.loads((FIXTURES / "ppg" / "meta.json").read_text())
PPG_PAPERS = json.loads((FIXTURES / "ppg" / "papers.json").read_text())
GENERALISATION = json.loads((FIXTURES / "generalisation" / "passages.json").read_text())

NLMS_DOI = "10.1109/access.2026.3730182"
SPECMAR_DOI = "10.1007/s11517-018-1909-x"
HOSTEL = (
    "Monitor hostel drinking-water tank turbidity and pH with a cheap sensor. "
    "Include literature, datasets, evaluation numbers, and a two-week timeline. "
    "Stay on water quality."
)


def _paper(doi: str) -> dict:
    return dict(PPG_PAPERS[doi])


def _pool() -> list[dict]:
    return [dict(paper) for paper in PPG_PAPERS.values()]


def _live_ppg_reply() -> str:
    intent = parse_research_intent(PPG_PROMPT)
    return apply_deterministic_facts(PPG_REPLY, intent, _pool())


class PhaseAFixtureTests(unittest.TestCase):
    def test_ppg_fixture_records_the_production_failure(self) -> None:
        self.assertEqual(PPG_META["project_id"], "8883cbb0-5eff-4c7f-b95b-6a5b8fe08789")
        self.assertEqual(PPG_META["prompt_version"], "idea-analyst-v15.1-retrieval-coverage")
        self.assertIn("without claiming unverified novelty", PPG_PROMPT)
        self.assertIn("final-year undergraduate", PPG_PROMPT)
        self.assertNotIn(NLMS_DOI, PPG_REPLY)
        self.assertNotIn(SPECMAR_DOI, PPG_REPLY)
        self.assertIn("method=unknown", PPG_REPLY)
        self.assertIn("10.8to6.2", PPG_REPLY)
        self.assertIn("MAE = 22.6 %", PPG_REPLY)
        self.assertIn("accelerometer-guided spectral subtraction", PPG_REPLY)
        self.assertIn("Record at least 5 subjects", PPG_REPLY)
        self.assertIn(
            "hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones (2021)",
            PPG_REPLY,
        )
        self.assertIn(
            "| hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones | 10.1109/percom56429.2023.10099317 | 2021 |",
            PPG_REPLY,
        )
        self.assertIn("We propose an adaptive signal-processing pipeline", PPG_REPLY)
        self.assertNotIn("unverified", PPG_REPLY.lower())
        self.assertEqual(PPG_REPLY.count("## Verified literature"), 1)
        self.assertEqual(PPG_REPLY.count("## Evaluation from retrieved abstracts"), 1)
        self.assertNotIn("research question", PPG_REPLY.lower())
        self.assertIn("specific dataset records are not claimed", PPG_REPLY)
        self.assertIn("https://www.kaggle.com/datasets", PPG_REPLY)
        self.assertIn("|--- |", PPG_REPLY)
        self.assertNotIn("?", PPG_REPLY.split("## Closely Related", 1)[0])

    def test_generalisation_fixture_covers_unseen_domains(self) -> None:
        domains = {row["domain"] for row in GENERALISATION}
        self.assertTrue(
            {
                "computer_science",
                "signal_processing",
                "electronics",
                "environmental_science",
                "statistics",
                "biomedical_engineering",
            }.issubset(domains)
        )
        joined = " ".join(row["passage"] for row in GENERALISATION)
        self.assertIn("Helioformer-XR", joined)
        self.assertIn("CVoD-T", joined)
        self.assertIn("THD+N", joined)


class PhaseACompatibilityTests(unittest.TestCase):
    def test_prompt_version_remains_v15_1_during_phase_a(self) -> None:
        self.assertEqual(PROMPT_VERSION, "idea-analyst-v15.1-retrieval-coverage")

    def test_retrieval_provider_sequence_is_unchanged(self) -> None:
        source = (ROOT / "app" / "academic_hooks.py").read_text()
        start = source.index("diversifiers:")
        block = source[start : source.index("def _run_diversifiers", start)]
        positions = [
            block.index(f'("{name}"')
            for name in ("arxiv", "europepmc", "pubmed", "semanticscholar", "crossref")
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('"openalex"', source)
        self.assertLess(
            source.index("early_openalex = min"),
            source.index("\n    _run_diversifiers()\n"),
        )

    def test_provider_ids_and_fallback_order_are_unchanged(self) -> None:
        from app.provider import DEBATE_SYNTHESIS_ORDER, DEFAULT_CASCADE, FAST_PROVIDER_ORDER

        self.assertEqual(
            FAST_PROVIDER_ORDER,
            ("groq", "gemini", "openrouter", "openai", "anthropic", "huggingface"),
        )
        self.assertEqual(
            DEBATE_SYNTHESIS_ORDER,
            ("groq", "gemini", "openrouter", "huggingface", "openai", "anthropic"),
        )
        self.assertEqual(DEFAULT_CASCADE[0], "groq")

    def test_v15_1_topic_gate_still_drops_off_topic_water_junk(self) -> None:
        intent = parse_research_intent(HOSTEL)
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
        kept = filter_verified_papers([junk, good], intent)
        self.assertEqual([paper["doi"] for paper in kept], ["10.1016/j.pce.2026.104319"])
        ranked = _rank_and_trim([junk], limit=8, query=HOSTEL)
        self.assertEqual(ranked, [])


class PhaseAContractTests(unittest.TestCase):
    """Required live behaviour. Frozen fixture defects are asserted separately."""

    def test_ppg_prompt_yields_a_defensible_research_question(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        self.assertTrue(intent.research_questions)
        question = " ".join(intent.research_questions).lower()
        self.assertIn("ppg", question)
        self.assertTrue("walk" in question or "jog" in question)
        self.assertIn("peak", question)

    def test_ppg_search_terms_drop_conversational_framing(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        self.assertNotIn("develop", intent.search_terms)
        self.assertNotIn("objective", intent.search_terms)
        self.assertIn("peak detection", " ".join(intent.methods_named).lower())
        self.assertIn("literature", intent.requested_sections)

    def test_nlms_and_specmar_survive_ranking_when_present_in_the_pool(self) -> None:
        ranked = _rank_and_trim(_pool(), limit=8, query=PPG_PROMPT)
        dois = {paper.get("doi") for paper in ranked}
        self.assertIn(NLMS_DOI, dois)
        self.assertIn(SPECMAR_DOI, dois)
        self.assertLessEqual(len(ranked), 8)

    def test_out_of_scope_papers_are_not_direct_for_the_wrist_ppg_question(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        neonatal = classify_relevance(_paper("10.1002/advs.76775"), intent)
        respiratory = classify_relevance(_paper("10.3390/bios16060306"), intent)
        in_ear = classify_relevance(_paper("10.1109/percom56429.2023.10099317"), intent)
        nlms = classify_relevance(_paper(NLMS_DOI), intent)
        self.assertEqual(nlms, "direct")
        self.assertNotEqual(neonatal, "direct")
        self.assertNotEqual(respiratory, "direct")
        self.assertNotEqual(in_ear, "direct")

    def test_ppg_target_follows_the_student_question(self) -> None:
        blood_pressure = parse_research_intent(
            "Estimate blood pressure from wrist PPG. Compare methods, datasets, and reported metrics."
        )
        respiration = parse_research_intent(
            "Estimate respiratory rate from wrist PPG during sleep."
        )
        oxygen = parse_research_intent("Estimate SpO2 from wrist PPG during walking.")
        bp_paper = {
            "title": "Cuffless blood pressure estimation from wrist PPG",
            "abstract": "We estimate systolic blood pressure from wrist photoplethysmography.",
            "doi": "10.1000/bp.1",
        }
        resp_paper = {
            "title": "Respiratory rate from wrist PPG",
            "abstract": "Breathing rate is estimated from wrist photoplethysmography.",
            "doi": "10.1000/resp.1",
        }
        spo2_paper = {
            "title": "Wrist PPG oxygen saturation and SpO2 estimation",
            "abstract": "SpO2 is estimated from wrist photoplethysmography.",
            "doi": "10.1000/spo2.1",
        }
        self.assertEqual(classify_relevance(bp_paper, blood_pressure), "direct")
        self.assertEqual(classify_relevance(resp_paper, respiration), "direct")
        self.assertEqual(classify_relevance(spo2_paper, oxygen), "direct")
        heart_rate = parse_research_intent(PPG_PROMPT)
        self.assertNotEqual(classify_relevance(bp_paper, heart_rate), "direct")
        self.assertNotEqual(classify_relevance(resp_paper, heart_rate), "direct")

    def test_presented_literature_uses_relevance_labels(self) -> None:
        ranked = _rank_and_trim(_pool(), limit=8, query=PPG_PROMPT)
        presented = {paper.get("doi") for paper in ranked}
        self.assertNotIn("10.1002/advs.76775", presented)
        self.assertNotIn("10.3390/bios16060306", presented)
        self.assertNotIn("10.1109/percom56429.2023.10099317", presented)

    def test_nlms_result_keeps_method_unit_dataset_and_protocol(self) -> None:
        evidence = extract_paper_evidence(_paper(NLMS_DOI))
        methods = " ".join(evidence.methods).lower()
        self.assertTrue("nlms" in methods or "smd-nlms" in methods)
        hit = next(row for row in evidence.results if row.value.startswith("2.43"))
        self.assertNotEqual(hit.method.lower(), "unknown")
        self.assertIn("nlms", hit.method.lower())
        self.assertEqual((hit.unit or "").lower() in {"bpm", "beats per minute"}, True)
        self.assertIn("signal processing cup", (getattr(hit, "dataset", "") or "").lower())
        self.assertIn("20", getattr(hit, "protocol", "") or "")
        self.assertIn("2.43", hit.quote)

    def test_relative_mae_reduction_is_not_stored_as_absolute_mae(self) -> None:
        evidence = extract_paper_evidence(_paper("10.1109/jbhi.2025.3580474"))
        absolute = [
            row
            for row in evidence.results
            if row.metric == "MAE" and row.value == "22.6" and (row.unit or "") in {"%", "percent"}
        ]
        self.assertEqual(absolute, [])
        pulse = next(row for row in evidence.results if row.value == "4.81")
        self.assertEqual(pulse.method, "PULSE")
        self.assertIn("bpm", (pulse.unit or "").lower())
        self.assertIn("dali", (getattr(pulse, "dataset", "") or "").lower())

    def test_metric_ranges_keep_spaces_and_units(self) -> None:
        evidence = extract_paper_evidence(_paper("arxiv:2607.18818"))
        ranged = [row for row in evidence.results if "10.8" in row.value and "6.2" in row.value]
        self.assertTrue(ranged)
        self.assertNotIn("10.8to6.2", ranged[0].value)
        self.assertIn("bpm", (ranged[0].unit or "").lower())

    def test_maep_is_not_extracted_as_a_second_mae(self) -> None:
        evidence = extract_paper_evidence(_paper("10.3390/s22249955"))
        mae_values = {row.value for row in evidence.results if row.metric == "MAE"}
        self.assertIn("1.22", mae_values)
        self.assertNotIn("0.95", mae_values)
        mae = next(row for row in evidence.results if row.metric == "MAE" and row.value == "1.22")
        self.assertIn("bpm", (mae.unit or "").lower())
        self.assertNotEqual(mae.method.lower(), "unknown")

    def test_blood_pressure_error_keeps_mmhg_and_is_not_a_heart_rate_result(self) -> None:
        evidence = extract_paper_evidence(_paper("10.1002/advs.76775"))
        hit = next(row for row in evidence.results if row.value == "9.67")
        self.assertEqual((hit.unit or "").lower(), "mmhg")
        self.assertNotEqual(hit.metric, "MAE")

    def test_specmar_error_keeps_method_value_and_unit(self) -> None:
        evidence = extract_paper_evidence(_paper(SPECMAR_DOI))
        self.assertTrue(any("specmar" in method.lower() for method in evidence.methods))
        hit = next(row for row in evidence.results if row.value == "2.09")
        self.assertIn("specmar", hit.method.lower())
        self.assertIn("bpm", (hit.unit or "").lower())
        self.assertIn("2.09", hit.quote)

    def test_doi_syntax_is_not_reported_as_full_verification(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        verified = verify_paper(_paper(NLMS_DOI), intent)
        self.assertTrue(verified["doi_verified"])
        self.assertNotEqual(verified["verification_status"], "verified")
        self.assertIn(
            verified.get("verification_status"),
            {"doi_syntax_ok", "metadata_partial", "abstract_available", "partial"},
        )

    def test_heart_year_matches_the_source_record(self) -> None:
        paper = _paper("10.1109/percom56429.2023.10099317")
        self.assertEqual(int(paper["year"]), 2023)
        wrong = "hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones (2021)"
        self.assertIn(wrong, PPG_REPLY)
        self.assertIn(
            "| hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones | 10.1109/percom56429.2023.10099317 | 2021 |",
            PPG_REPLY,
        )
        live = _live_ppg_reply()
        self.assertNotIn(wrong, live)
        self.assertNotIn(
            "| hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones | 10.1109/percom56429.2023.10099317 | 2021 |",
            live,
        )
        cited = apply_deterministic_facts(
            "## Research Problem\n\n"
            f"{wrong}. https://doi.org/{paper['doi']}\n\n"
            "| Paper | DOI | Year |\n"
            "| --- | --- | --- |\n"
            f"| hEARt | {paper['doi']} | 2021 |\n",
            parse_research_intent(PPG_PROMPT),
            [paper],
        )
        self.assertNotIn("(2021)", cited)
        self.assertNotIn("| 2021 |", cited)
        self.assertIn("(2023)", cited)
        self.assertIn("| 2023 |", cited)

    def test_markdown_separator_row_is_preserved(self) -> None:
        sample = (
            "| Paper | DOI | Year | Method | Metric | Value | Quote |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| Example | 10.1109/jbhi.2025.3580474 | 2026 | unknown | MAE | 4.81 BPM | quote |\n"
        )
        normalised = _normalize_student_markdown(sample)
        self.assertIn("| --- | --- | --- | --- | --- | --- | --- |", normalised)
        self.assertNotIn("|\n|--- |", normalised)
        self.assertIn(
            "| --- | --- | --- | --- | --- | --- | --- |\n| Example |",
            normalised,
        )
        self.assertNotIn(
            "| --- | --- | --- | --- | --- | --- | --- |\n\n| Example |",
            normalised,
        )

    def test_dataset_rendering_does_not_contradict_named_records(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        rendered = render_verified_datasets(intent)
        self.assertNotIn("specific dataset records are not claimed", rendered.lower())
        self.assertNotIn("develop low-cost wearable wrist ppg", rendered.lower())
        facts = apply_deterministic_facts(
            "PPG-DaLiA is available at https://archive.ics.uci.edu/dataset/495/ppg+dalia.",
            intent,
            [_paper(NLMS_DOI)],
        )
        self.assertNotIn("specific dataset records are not claimed", facts.lower())
        self.assertEqual(facts.lower().count("verified literature"), 0)

    def test_low_cost_undergraduate_prompt_does_not_require_human_collection(self) -> None:
        intent = parse_research_intent(PPG_PROMPT)
        joined = " ".join(intent.dataset_requirements).lower()
        self.assertNotIn("student-collected", joined)
        self.assertIn("Record at least 5 subjects", PPG_REPLY)
        live = _live_ppg_reply()
        self.assertNotIn("Record at least 5 subjects", live)

    def test_saved_reply_does_not_claim_unverified_novelty(self) -> None:
        claim = "We propose an adaptive signal-processing pipeline"
        self.assertIn(claim, PPG_REPLY)
        self.assertNotIn("unverified", PPG_REPLY.lower())
        live = _live_ppg_reply()
        self.assertNotIn(claim, live)
        self.assertIn("unverified", live.lower())

    def test_saved_reply_is_one_report_without_a_second_evidence_dump(self) -> None:
        self.assertEqual(PPG_REPLY.count("## Verified literature"), 1)
        self.assertEqual(PPG_REPLY.count("## Evaluation from retrieved abstracts"), 1)
        self.assertNotIn("research question", PPG_REPLY.lower())
        live = _live_ppg_reply()
        self.assertEqual(live.count("## Verified literature"), 0)
        self.assertEqual(live.count("## Evaluation from retrieved abstracts"), 0)
        self.assertIn("research question", live.lower())

    def test_generalisation_passages_extract_unseen_methods_and_metrics(self) -> None:
        for row in GENERALISATION:
            evidence = extract_paper_evidence(
                {"title": row["id"], "doi": "", "abstract": row["passage"]}
            )
            method_blob = " ".join(evidence.methods).lower()
            for method in row["expect"]["methods"]:
                self.assertIn(method.lower(), method_blob, msg=row["id"])
            for expected in row["expect"]["results"]:
                match = [
                    item
                    for item in evidence.results
                    if expected["value"] in item.value
                    and expected["metric"].lower() in item.metric.lower()
                ]
                self.assertTrue(match, msg=f"{row['id']} missing {expected}")
                hit = match[0]
                self.assertIn(expected["method"].lower(), hit.method.lower())
                self.assertIn(expected["unit"].lower(), (hit.unit or "").lower())
                if expected.get("dataset"):
                    self.assertIn(
                        expected["dataset"].lower(),
                        (getattr(hit, "dataset", "") or "").lower(),
                    )
                self.assertIn(expected["value"], hit.quote)


if __name__ == "__main__":
    unittest.main()
