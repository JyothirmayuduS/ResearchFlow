"""100 cross-field conversational intent scenarios; no online calls or LLM claims."""
import unittest
from app.research_intent import parse_research_intent, plan_search_queries

# Different disciplines and technical concepts, not keyword rules in production.
TOPICS = [
    ("Detect potholes from road photographs", "potholes"),
    ("Study drought effects on wheat yield", "wheat"),
    ("Estimate stream nitrate concentration", "nitrate"),
    ("Study classroom reading comprehension", "comprehension"),
    ("Analyse urban housing affordability", "housing"),
    ("Predict hospital appointment attendance", "appointment"),
    ("Study battery thermal degradation", "battery"),
    ("Investigate coral reef biodiversity", "coral"),
    ("Analyse Telugu speech recognition", "telugu"),
    ("Study inflation and household consumption", "inflation"),
]

class CrossDisciplineBenchmark(unittest.TestCase):
    def test_100_turns(self):
        for idea, anchor in TOPICS:
            variants = [
                ("Where can I get data?", "datasets"),
                ("Which papers should I read?", "literature"),
                ("What baseline should I use?", "methods"),
                ("How do I evaluate this?", "evaluation"),
                ("What makes this unique?", "novelty"),
                ("How do I start?", "implement"),
                ("I have only 3 weeks and no money.", "timeline"),
                ("Explain this in simple language.", "explain"),
                ("Do I need permission?", "ethics"),
                ("Can you write an abstract?", "writing"),
            ]
            for ask, section in variants:
                with self.subTest(topic=idea, ask=ask):
                    intent = parse_research_intent(ask, idea=idea,
                        history=["Which papers and datasets are available?"])
                    self.assertIn(anchor, intent.search_terms)
                    self.assertIn(section, intent.requested_sections)
                    if section not in {"literature", "datasets"}:
                        self.assertNotIn("literature", intent.requested_sections)
                        self.assertNotIn("datasets", intent.requested_sections)
                    if section == "timeline":
                        self.assertEqual(intent.timeline, "3 weeks")
                        self.assertEqual(intent.budget, "zero budget")

    def test_latest_constraint_wins(self):
        intent = parse_research_intent("Actually my budget is ₹2000 and I have 4 weeks.",
            idea="Detect potholes. My budget is ₹1000 and I have 2 weeks.",
            history=["I have no money and only 3 weeks."])
        self.assertIn("2000", intent.budget)
        self.assertEqual(intent.timeline, "4 weeks")
        prior = parse_research_intent("Which baseline should I use?",
            idea="Study battery thermal degradation. My budget is ₹1000.",
            history=["I have no money and only 3 weeks.", "I have a laptop and phone.", "I can spend ₹500."])
        self.assertIn("500", prior.budget)
        self.assertEqual(prior.timeline, "3 weeks")
        self.assertTrue(any("laptop and phone" in c for c in prior.technical_constraints))
        self.assertNotIn("laptop", prior.search_terms)

    def test_scientific_threshold_is_not_a_budget(self):
        for ask in ["Keep error under 5 mg/L", "Measure latency below 10 ms", "Keep temperature under 40 C"]:
            with self.subTest(ask=ask):
                self.assertIsNone(parse_research_intent(ask).budget)

    def test_topic_change_persists_across_followup(self):
        intent = parse_research_intent("Which papers should I read?",
            idea="Detect crop diseases", history=["I want to change my research topic to urban traffic forecasting."])
        self.assertIn("traffic", intent.search_terms)
        self.assertNotIn("crop", intent.search_terms)
        self.assertNotIn("crop", " ".join(plan_search_queries(intent)).split())
        methods = parse_research_intent("Can I switch to MobileNet?",
            idea="Detect crop diseases")
        self.assertIn("crop", methods.search_terms)

    def test_chat_passes_latest_scope_to_retrieval_and_model(self):
        import os
        from unittest.mock import patch
        from app.schemas import ChatRequest
        from app.provider import run_chat
        request = ChatRequest(raw_idea="Detect crop diseases. My budget is ₹1000.",
            user_message="I want to change my research topic to urban traffic forecasting. My budget is ₹2000 and I have 4 weeks.")
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "off"}, clear=False), \
             patch("app.provider._literature_block_for_user", return_value=("Retrieved literature: none", 0)) as lookup, \
             patch("app.provider._llm_json", return_value={"output": {"reply": "Use a public traffic dataset."}}) as llm:
            run_chat(request)
        intent = lookup.call_args.kwargs["resolved_intent"]
        self.assertIn("traffic", intent.search_terms)
        self.assertNotIn("crop", intent.search_terms)
        prompt = llm.call_args.args[1]
        self.assertIn("Budget: my budget is ₹2000".replace("my ", ""), prompt)
        self.assertIn("Timeline: 4 weeks", prompt)
        self.assertIn("CURRENT RESEARCH SCOPE", prompt)

    def test_wide_verified_evidence_table_is_not_corrupted(self):
        from app.provider import _normalize_student_markdown
        from app.render import render_literature_table
        text = render_literature_table([{"title":"Example study", "doi":"10.1000/test", "year":2026,
            "abstract":"A CNN achieved accuracy of 97%."}])
        self.assertIn("| --- |", text)
        actual = _normalize_student_markdown(text)
        self.assertEqual(actual, text)
        self.assertEqual(_normalize_student_markdown(actual), text)

    def test_combined_paper_and_data_question(self):
        ask = "I still have just my laptop and phone. What papers and data should I use?"
        intent = parse_research_intent(ask, idea="Predict urban traffic congestion")
        self.assertIn("datasets", intent.requested_sections)
        self.assertIn("literature", intent.requested_sections)
        self.assertIn("traffic", intent.search_terms)
        self.assertNotIn("laptop", intent.search_terms)
        self.assertTrue(any("laptop and phone" in c for c in intent.technical_constraints))

    def test_resource_only_has_no_search_terms(self):
        for ask in ("I have a laptop and phone.", "I have no GPU and no funding.",
                    "I can spend ₹500 and have four weeks."):
            with self.subTest(ask=ask):
                self.assertEqual(plan_search_queries(parse_research_intent(ask)), [])

if __name__ == "__main__":
    unittest.main()
