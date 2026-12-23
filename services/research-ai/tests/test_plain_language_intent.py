"""Student-style requests across disciplines; no live provider calls."""

import unittest
from unittest.mock import patch

from app.academic_hooks import _search_queries, search_literature, last_retrieval_provenance

from app.provider import classify_student_asks
from app.research_intent import parse_research_intent, plan_search_queries
from app.research_context import parse_research_context


class PlainLanguageIntentTests(unittest.TestCase):
    def test_short_technical_terms_survive_retrieval_planning(self):
        for ask, terms in (
            ("Which papers should I read for AI in agriculture?", {"ai", "agriculture"}),
            ("I want to use VR in biology teaching", {"vr", "biology"}),
            ("is UV exposure related to skin damage?", {"uv", "skin"}),
            ("how to use rf for wireless communication", {"rf", "wireless"}),
        ):
            with self.subTest(ask=ask):
                intent = parse_research_intent(ask)
                self.assertTrue(terms.issubset(intent.search_terms), intent.search_terms)
                planned = " ".join(_search_queries(ask)).split()
                self.assertTrue(terms.issubset(planned), planned)

    def test_technical_symbol_is_matched_as_token_not_substring(self):
        for ask in ("using my phone to help farmers", "using a smartphone camera",
                    "classification of physical activities"):
            with self.subTest(ask=ask):
                self.assertNotIn("ph", parse_research_intent(ask).sensors_or_technologies)
        self.assertIn("ph", parse_research_intent("Measure water pH using my phone").sensors_or_technologies)
        self.assertIn("ph", parse_research_intent("Measure water PH with a sensor").search_terms)

    def test_student_data_question_requests_datasets(self):
        for ask in ("How do I get data for Telugu fake news detection?",
                    "Where do I find data about urban traffic?",
                    "Where can I download data on inflation?"):
            with self.subTest(ask=ask):
                self.assertIn("datasets", classify_student_asks(ask))
        self.assertNotIn("datasets", classify_student_asks("I collected data for traffic forecasting."))

    def test_deadline_and_zero_budget_are_constraints_not_search_topics(self):
        intent = parse_research_intent("i have only 3 weeks and no money can i do it",
                                       idea="Detect potholes from smartphone photos")
        self.assertEqual(intent.timeline, "3 weeks")
        self.assertEqual(intent.budget, "zero budget")
        self.assertIn("timeline", intent.requested_sections)
        self.assertNotIn("money", intent.search_terms)
        self.assertIn("potholes", intent.search_terms)
        self.assertEqual(parse_research_intent("Can I do this in three months?").timeline,
                         "three months")
        self.assertEqual(parse_research_intent("Only 5 days left", idea="next two weeks").timeline,
                         "5 days")
        self.assertIsNone(parse_research_intent("Measure plant growth for 3 weeks").timeline)
        no_topic = parse_research_intent("I have only 3 weeks and no money")
        self.assertEqual(plan_search_queries(no_topic), [])
        self.assertEqual(_search_queries("I have only 3 weeks and no money"), [])
        with patch("app.academic_hooks.literature_discovery_available", return_value=True), \
             patch("app.academic_hooks._safe_provider_search") as provider_search:
            self.assertEqual(search_literature("I have only 3 weeks and no money"), [])
        provider_search.assert_not_called()
        self.assertEqual(last_retrieval_provenance()["skipped_reason"], "topic_unspecified")

    def test_explicit_contrast_removes_only_rejected_topic(self):
        for ask, rejected, retained in (
            ("I want to study rainwater harvesting not soil moisture.", "soil", "rainwater"),
            ("Study economic inflation, not stock prediction.", "stock", "inflation"),
            ("Detect road cracks instead of crop disease.", "crop", "cracks"),
        ):
            with self.subTest(ask=ask):
                intent = parse_research_intent(ask)
                joined = " ".join(plan_search_queries(intent)).split()
                self.assertNotIn(rejected, joined)
                self.assertIn(retained, joined)
        both = parse_research_intent("I want to study not only AI but also ML for language detection.")
        self.assertIn("ai", both.search_terms)
        self.assertIn("ml", both.search_terms)

    def test_plain_language_constraints_survive_in_shared_research_context(self):
        c = parse_research_context("I have only 3 weeks and no money and no GPU",
                                   idea="Detect potholes from smartphone photos")
        self.assertIn("3 weeks", c.constraints.values)
        self.assertIn("zero budget", c.constraints.values)
        self.assertIn("no gpu", c.constraints.values)
        unknown = parse_research_context("What budget will I need?")
        self.assertNotIn("budget", unknown.constraints.values)

    def test_explicit_new_topic_outranks_old_project_title_and_history(self):
        i = parse_research_intent(
            "Actually I want to study rainwater harvesting not soil moisture",
            idea="Monitor soil moisture with a cheap probe under a budget of ₹1000",
            history=["Can I use a soil sensor?"],
        )
        combined = " ".join(plan_search_queries(i)).split()
        self.assertIn("rainwater", combined)
        self.assertNotIn("soil", combined)
        self.assertIn("1000", i.budget)
        # A method change alone should not erase the original scientific target.
        method = parse_research_intent("Can I use a camera instead of a probe?",
                                       idea="Measure water turbidity")
        self.assertIn("turbidity", method.search_terms)

    def test_finance_topic_is_not_removed_as_budget_noise(self):
        intent = parse_research_intent("Study money supply and inflation.")
        self.assertIn("money", intent.search_terms)
        self.assertIsNone(intent.budget)


if __name__ == "__main__":
    unittest.main()
