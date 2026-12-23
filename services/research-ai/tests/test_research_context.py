"""Universal research-context extraction across unfamiliar domains."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.research_context import (  # noqa: E402
    format_research_context_for_prompt,
    parse_research_context,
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


if __name__ == "__main__":
    unittest.main()
