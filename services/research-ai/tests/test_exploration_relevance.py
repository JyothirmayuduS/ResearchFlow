"""Regression coverage for broad student prompts and retrieval evidence."""
import unittest
from unittest.mock import patch

from app.doi_verify import classify_relevance, filter_verified_papers
from app.provider import run_chat
from app.research_intent import parse_research_intent
from app.schemas import ChatRequest

STUDENT = ("I'm a final-year B.Tech student. I want to do something with AI and agriculture, "
           "but I don't know how to make it different from existing projects. Can you help me?")


class ExplorationTests(unittest.TestCase):
    def test_unspecified_direction_has_no_evidence_claim(self):
        for ask in (STUDENT, "I want to do something in renewable energy. Can you help?",
                    "I want to do something with VR in education."):
            with self.subTest(ask=ask):
                self.assertTrue(parse_research_intent(ask, idea=ask).exploratory)
        for ask in ("I want to do something with AI to predict crop disease from leaf photos.",
                    "Which papers should I read for AI in agriculture?",
                    "Give me project ideas for detecting concrete cracks using a camera"):
            self.assertFalse(parse_research_intent(ask).exploratory, ask)

    def test_student_language_not_paper_relevance(self):
        intent = parse_research_intent(STUDENT)
        titles = [
            "The Awareness about Different Scholarship Schemes among the Students of Assam Agricultural University",
            "How engineering and technology sectors are derailed by legislations: a case study of Pakistan",
            "Networking and Resource Sharing of the Agricultural College Libraries in Maharashtra",
            "Solar-Powered Pumping for Alleviating Energy Poverty",
        ]
        papers = [{"title": title, "doi": f"10.1000/test-{i}"} for i, title in enumerate(titles)]
        self.assertEqual(filter_verified_papers(papers, intent), [])
        self.assertNotEqual(classify_relevance({"title": "Artificial intelligence in agricultural yield prediction"}, intent),
                            "irrelevant")

    def test_broad_chat_does_not_call_external_search(self):
        import os
        request = ChatRequest(raw_idea=STUDENT, user_message=STUDENT)
        payload = {"output": {"reply": "Explore crop health and irrigation prediction."}}
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "off"}, clear=False), \
             patch("app.provider._literature_block_for_user") as lookup, \
             patch("app.provider._llm_json", return_value=payload) as llm:
            response = run_chat(request)
        lookup.assert_not_called()
        prompt = llm.call_args.args[1]
        self.assertIn("No paper titles, citations or claims of confirmed novelty", prompt)
        self.assertIn("2–4 feasible candidate tasks", prompt)
        self.assertIn("Explore crop health", response.output["reply"])

    def test_student_resource_list_constrains_feasibility(self):
        ask = ("I have only my phone and laptop, no money and 4 weeks. I like crop diseases "
               "but I don't know where to get data or how to make the project different.")
        intent = parse_research_intent(ask, idea=STUDENT)
        self.assertEqual(intent.budget, "zero budget")
        self.assertEqual(intent.timeline, "4 weeks")
        self.assertIn("datasets", intent.requested_sections)
        self.assertIn("crop", intent.search_terms)
        self.assertNotIn("laptop", intent.search_terms)
        self.assertTrue(any("phone and laptop" in c for c in intent.technical_constraints))
        self.assertIsNone(parse_research_intent("Study plant growth for 4 weeks").timeline)

    def test_normal_research_turn_keeps_retrieval(self):
        import os
        request = ChatRequest(raw_idea=STUDENT, user_message="Which papers compare crop yield prediction using satellite images?")
        payload = {"output": {"reply": "Compare same-task studies."}}
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "off"}, clear=False), \
             patch("app.provider._literature_block_for_user", return_value=("Evidence", 0)) as lookup, \
             patch("app.provider._llm_json", return_value=payload):
            run_chat(request)
        lookup.assert_called_once()


if __name__ == "__main__":
    unittest.main()
