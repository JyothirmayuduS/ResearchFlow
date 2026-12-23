"""Universal research-context extraction across unfamiliar domains."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.research_context import (  # noqa: E402
    context_as_dict,
    format_research_context_for_prompt,
    parse_research_context,
    resolve_research_context,
)
from app.research_intent import parse_research_intent  # noqa: E402


NITRATE = (
    "I'm a final-year B.Tech student. I want to estimate nitrate concentration "
    "in agricultural water samples using smartphone photography and colorimetric "
    "test strips. Include literature and datasets."
)


class ResearchContextTests(unittest.TestCase):
    def test_measurement_ask_keeps_named_target_sample_and_method(self) -> None:
        context = parse_research_context(NITRATE)
        self.assertEqual(context.problem.status, "known")
        self.assertTrue(any("nitrate" in item.lower() for item in context.targets.values))
        self.assertTrue(any("water" in item.lower() for item in context.sample_or_population.values))
        self.assertTrue(
            any("colorimetr" in item.lower() or "smartphone" in item.lower() for item in (
                context.methods.values + context.instruments.values
            ))
        )
        self.assertEqual(context.hypotheses.status, "unknown")
        self.assertIn("hypotheses", context.unknown_fields)

    def test_biomedical_ask_extracts_population_and_outcome_without_inventing_sensors(self) -> None:
        prompt = (
            "Does a 12-week walking program reduce HbA1c in adults with type 2 diabetes "
            "in rural clinics? Include literature and study design."
        )
        context = parse_research_context(prompt)
        blob = " ".join(
            context.sample_or_population.values
            + context.dependent_variables.values
            + context.metrics.values
            + context.protocols.values
        ).lower()
        self.assertIn("adults with type 2 diabetes", blob)
        self.assertTrue("hba1c" in blob)
        self.assertEqual(context.instruments.status, "unknown")
        self.assertNotIn("rmse", " ".join(context.metrics.values).lower())

    def test_humanities_ask_keeps_archival_sources_and_unknown_instruments(self) -> None:
        prompt = (
            "How did famine memory shape land-reform debates in 1950s West Bengal "
            "using archival newspapers?"
        )
        context = parse_research_context(prompt)
        self.assertEqual(context.sources_or_corpus.status, "known")
        self.assertTrue(
            any("archival newspaper" in item.lower() for item in context.sources_or_corpus.values)
        )
        self.assertEqual(context.instruments.status, "unknown")
        self.assertEqual(context.metrics.status, "unknown")

    def test_computer_science_ask_extracts_models_without_forcing_a_lab_sample(self) -> None:
        prompt = (
            "Compare transformer and LSTM models for extractive summarization of legal judgments."
        )
        context = parse_research_context(prompt)
        methods = " ".join(context.methods.values).lower()
        self.assertIn("lstm", methods)
        self.assertIn("transformer", methods)
        self.assertEqual(context.instruments.status, "unknown")
        self.assertTrue(
            any("legal judgment" in item.lower() for item in context.sources_or_corpus.values)
            or any("legal" in item.lower() for item in context.discovered_concepts)
        )

    def test_economics_ask_extracts_cause_and_outcome(self) -> None:
        prompt = (
            "Estimate the causal effect of a cash transfer on household food expenditure "
            "using difference-in-differences."
        )
        context = parse_research_context(prompt)
        independent = " ".join(context.independent_variables.values).lower()
        dependent = " ".join(context.dependent_variables.values).lower()
        methods = " ".join(context.methods.values).lower()
        self.assertIn("cash transfer", independent)
        self.assertIn("household food expenditure", dependent)
        self.assertIn("difference-in-differences", methods)

    def test_missing_information_stays_unknown_and_is_not_fabricated(self) -> None:
        context = parse_research_context("Help me think about a math proof.")
        self.assertEqual(context.hypotheses.status, "unknown")
        self.assertEqual(context.datasets.status, "unknown")
        self.assertEqual(context.metrics.status, "unknown")
        rendered = format_research_context_for_prompt(context)
        self.assertIn("hypotheses: unknown", rendered)
        self.assertIn("metrics: unknown", rendered)
        self.assertIn("metrics: unknown", rendered)
        self.assertNotIn("metrics: RMSE", rendered)

    def test_existing_intent_parser_still_leads_nitrate_search(self) -> None:
        intent = parse_research_intent(NITRATE)
        self.assertIn("nitrate", intent.search_terms)
        context = parse_research_context(NITRATE, intent=intent)
        self.assertEqual(context.problem.values[0], intent.problem_statement)


class ResearchContextIntegrityTests(unittest.TestCase):
    def test_unnamed_dataset_request_stays_unknown(self) -> None:
        context = parse_research_context(
            "Estimate canopy cover from drone images. Include literature and datasets."
        )
        self.assertEqual(context.datasets.status, "unknown")
        self.assertEqual(context.datasets.values, [])

    def test_named_dataset_is_kept_when_the_student_names_it(self) -> None:
        context = parse_research_context(
            "Train a classifier on the named Prairie Soil dataset and report F1."
        )
        self.assertEqual(context.datasets.status, "known")
        self.assertTrue(any("prairie soil" in item.lower() for item in context.datasets.values))
        self.assertTrue(all(item.provenance == "explicit" for item in context.datasets.items))

    def test_question_boundary_does_not_leak_later_sentences(self) -> None:
        context = parse_research_context(
            "Does canopy cover predict nest success in urban parks? "
            "Use a handheld recorder later. The dependent variable is nest success."
        )
        question_blob = " ".join(context.questions.values).lower()
        self.assertIn("canopy cover predict nest success", question_blob)
        self.assertNotIn("handheld recorder", question_blob)
        self.assertNotIn("dependent variable", question_blob)
        population_blob = " ".join(context.sample_or_population.values).lower()
        self.assertNotIn("recorder later", population_blob)

    def test_multiple_questions_stay_separate(self) -> None:
        context = parse_research_context(
            "What changed in the archive? Which catalog should I start with? "
            "Keep instruments unknown."
        )
        self.assertGreaterEqual(len(context.questions.values), 2)
        self.assertTrue(all(item.endswith("?") for item in context.questions.values))

    def test_negated_method_and_instrument_are_not_selected(self) -> None:
        context = parse_research_context(
            "Measure copper with voltammetry, not fluorescence. Do not use a microscope."
        )
        methods = " ".join(context.methods.values).lower()
        instruments = " ".join(context.instruments.values).lower()
        self.assertIn("voltammetry", methods)
        self.assertNotIn("fluorescence", methods)
        self.assertNotIn("microscope", instruments)

    def test_duration_keeps_original_twelve_week_meaning(self) -> None:
        context = parse_research_context(
            "Run a 12-week reading intervention with 40 students. Include literature."
        )
        constraints = " ".join(context.constraints.values).lower()
        self.assertIn("12-week", constraints)
        self.assertNotIn("two weeks", constraints)
        self.assertIn("40 students", constraints)

    def test_unrelated_year_is_not_converted_into_a_duration(self) -> None:
        context = parse_research_context(
            "How did 1950s land reform debates appear in regional newspapers?"
        )
        constraints = " ".join(context.constraints.values).lower()
        self.assertNotIn("two weeks", constraints)
        self.assertNotIn("12-week", constraints)

    def test_bare_change_verbs_do_not_invent_dependent_variables(self) -> None:
        context = parse_research_context("I want to reduce literature review time for my thesis.")
        self.assertEqual(context.dependent_variables.status, "unknown")

    def test_missing_metrics_stay_unknown(self) -> None:
        context = parse_research_context(
            "Compare two teaching methods for first-year writing seminars."
        )
        self.assertEqual(context.metrics.status, "unknown")
        rendered = format_research_context_for_prompt(context)
        self.assertIn("metrics: unknown", rendered)
        self.assertNotIn("RMSE", rendered)

    def test_contradictory_samples_become_an_explicit_conflict(self) -> None:
        context = parse_research_context(
            "Measure metals in stormwater and seawater before choosing a site."
        )
        self.assertEqual(context.sample_or_population.status, "conflicting")
        self.assertTrue(context.needs_clarification)
        self.assertIn("sample_or_population", context.conflict_fields)
        values = " ".join(context.sample_or_population.values).lower()
        self.assertIn("stormwater", values)
        self.assertIn("seawater", values)

    def test_correction_replaces_the_previous_sample(self) -> None:
        prior = parse_research_context("Measure nitrate in seawater samples.")
        merged = resolve_research_context(
            "Use stormwater instead.",
            prior_context=context_as_dict(prior),
        )
        values = [item.lower() for item in merged.sample_or_population.values]
        self.assertEqual(merged.sample_or_population.status, "known")
        self.assertTrue(any("stormwater" in item for item in values))
        self.assertFalse(any("seawater" in item for item in values))

    def test_explicit_sample_correction_from_water_to_seawater(self) -> None:
        prior = parse_research_context("Measure nitrate in water samples.")
        merged = resolve_research_context(
            "Use seawater instead.",
            prior_context=context_as_dict(prior),
        )
        values = [item.lower() for item in merged.sample_or_population.values]
        self.assertEqual(merged.sample_or_population.status, "known")
        self.assertTrue(any("seawater" in item for item in values))
        self.assertFalse(any(item == "water" or item == "water samples" for item in values))

    def test_follow_up_question_with_correction_words_does_not_overwrite_slots(self) -> None:
        prior = parse_research_context(
            "Measure nitrate concentration in seawater samples using voltammetry."
        )
        original_problem = list(prior.problem.values)
        for follow_up in (
            "Which papers should I read instead?",
            "What should I actually measure first?",
            "Can I replace the literature search with a dataset?",
        ):
            merged = resolve_research_context(
                follow_up,
                prior_context=context_as_dict(prior),
            )
            self.assertIn(original_problem[0], merged.problem.values, follow_up)
            self.assertNotEqual(merged.problem.values, [follow_up], follow_up)
            self.assertTrue(
                any("seawater" in item.lower() for item in merged.sample_or_population.values),
                follow_up,
            )

    def test_generic_water_does_not_block_a_later_specific_matrix(self) -> None:
        prior = parse_research_context("Measure nitrate in water samples using voltammetry.")
        seawater = resolve_research_context(
            "The samples are seawater.",
            prior_context=context_as_dict(prior),
        )
        seawater_values = [item.lower() for item in seawater.sample_or_population.values]
        self.assertTrue(any("seawater" in item for item in seawater_values))
        self.assertFalse(any(item in {"water", "water samples"} for item in seawater_values))

        wastewater = resolve_research_context(
            "The samples are wastewater.",
            prior_context=context_as_dict(prior),
        )
        wastewater_values = [item.lower() for item in wastewater.sample_or_population.values]
        self.assertTrue(any("wastewater" in item for item in wastewater_values))
        self.assertFalse(any(item in {"water", "water samples"} for item in wastewater_values))

    def test_specific_matrix_is_not_replaced_by_later_generic_water(self) -> None:
        prior = parse_research_context("Measure nitrate in seawater samples.")
        merged = resolve_research_context(
            "The samples are water.",
            prior_context=context_as_dict(prior),
        )
        values = [item.lower() for item in merged.sample_or_population.values]
        self.assertTrue(any("seawater" in item for item in values))
        self.assertFalse(any(item in {"water", "water samples"} for item in values))

    def test_missing_history_does_not_erase_established_context(self) -> None:
        prior = parse_research_context("Measure nitrate in seawater samples.")
        merged = resolve_research_context(
            "Which papers should I read?",
            prior_context=context_as_dict(prior),
            history=[],
        )
        self.assertTrue(
            any("seawater" in item.lower() for item in merged.sample_or_population.values)
        )

    def test_follow_up_across_requests_keeps_prior_target(self) -> None:
        first = resolve_research_context(
            "Estimate nitrate concentration in agricultural water samples."
        )
        second = resolve_research_context(
            "What accuracy should I target?",
            idea="Estimate nitrate concentration in agricultural water samples.",
            prior_context=context_as_dict(first),
            history=[],
        )
        self.assertTrue(any("nitrate" in item.lower() for item in second.targets.values))

    def test_ambiguous_wording_stays_unknown_instead_of_guessing(self) -> None:
        context = parse_research_context(
            "I might study either classroom talk or playground movement, but I have not decided."
        )
        self.assertEqual(context.methods.status, "unknown")
        self.assertEqual(context.datasets.status, "unknown")
        self.assertEqual(context.metrics.status, "unknown")

    def test_interdisciplinary_ask_does_not_invent_lab_instruments(self) -> None:
        context = parse_research_context(
            "How do municipal heat alerts change overnight shelter use among older residents?"
        )
        self.assertEqual(context.instruments.status, "unknown")
        self.assertEqual(context.datasets.status, "unknown")
        self.assertNotEqual(context.problem.status, "unknown")

    def test_extracted_values_keep_explicit_provenance(self) -> None:
        context = parse_research_context(
            "The independent variable is tutoring hours. The dependent variable is exam score."
        )
        self.assertTrue(context.independent_variables.items)
        self.assertTrue(
            all(item.provenance == "explicit" for item in context.independent_variables.items)
        )
        self.assertNotEqual(context.independent_variables.status, "inferred")


if __name__ == "__main__":
    unittest.main()
