"""P0 Conversation Intelligence — full-history memory, ordinal accuracy, multi-list
resolution, ambiguity handling, and loss-aware recovery tests.

Strictly offline/deterministic (zero paid APIs, zero external network calls).
Covers arbitrary research and non-research domains.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.conversation_memory import (  # noqa: E402
    build_conversation_memory,
    format_conversation_memory_for_prompt,
    resolve_references,
)
from app.provider import run_chat  # noqa: E402
from app.schemas import ChatMessage, ChatRequest  # noqa: E402


class ConversationMemoryTests(unittest.TestCase):
    def test_document_order_preserved_across_mixed_markdown(self) -> None:
        """Ordinals must match exact screen appearance order, never regex-group order."""
        text = (
            "Here are four options:\n\n"
            "### Option A: Paleoclimate Isotope Modeling\n"
            "Details about speleothems.\n\n"
            "| 2. Ceramic Fuel Cell Diagnostics | Impedance spectra |\n"
            "| 3. Urban Tree Canopy Thermal Mapping | Satellite LST |\n\n"
            "4. **Supply Chain Cold-Room Routing** — energy-aware scheduling.\n"
        )
        history = [{"role": "assistant", "content": text}]
        mem = build_conversation_memory(history, "Tell me about the first one")
        self.assertEqual(len(mem.candidate_lists), 1)
        items = mem.candidate_lists[0].items
        self.assertEqual(len(items), 4)
        self.assertIn("Paleoclimate", items[0].label)
        self.assertEqual(items[0].ordinal, 1)
        self.assertIn("Ceramic Fuel Cell", items[1].label)
        self.assertEqual(items[1].ordinal, 2)
        self.assertIn("Urban Tree Canopy", items[2].label)
        self.assertEqual(items[2].ordinal, 3)
        self.assertIn("Supply Chain", items[3].label)
        self.assertEqual(items[3].ordinal, 4)

        res_first = resolve_references("Tell me more about the first one", mem)
        self.assertTrue(res_first.resolved)
        self.assertIn("Paleoclimate", res_first.resolved_entities[0].label)

        res_last = resolve_references("Expand on the last one", mem)
        self.assertTrue(res_last.resolved)
        self.assertIn("Supply Chain", res_last.resolved_entities[0].label)

    def test_long_conversation_recovers_candidate_list_and_constraints_past_12_turns(self) -> None:
        """Original list and budget/timeline older than [-12:] must NEVER vanish."""
        original_list = (
            "Here are 5 project options:\n\n"
            "1. **Maritime Bioacoustics** — whale call clustering.\n"
            "2. **Medieval Manuscript Paleography** — ink dating.\n"
            "3. **Microgrid Load Scheduling** — solar storage dispatch.\n"
            "4. **Library Book Reservation Forecasting** — non-research operations.\n"
            "5. **Transit Delay Root-Cause Analysis** — bus GPS logs.\n"
        )
        messages: list[dict[str, str]] = [
            {"role": "user", "content": "Give me 5 options. My budget is ₹1,500 and timeline is 8 weeks."},
            {"role": "assistant", "content": original_list},
        ]
        # Add 14 filler turns so turns 0 and 1 fall outside the [-12:] recent window.
        for i in range(7):
            messages.append({"role": "user", "content": f"Unrelated follow-up note {i}"})
            messages.append({"role": "assistant", "content": f"Acknowledged note {i}."})

        self.assertEqual(len(messages), 16)
        mem = build_conversation_memory(
            messages,
            "From the original list, compare the second one and the fifth one",
            recent_window=12,
        )
        self.assertEqual(mem.dropped_turn_count, 4)
        self.assertIn("1,500", mem.retained_budget or "")
        self.assertEqual(mem.retained_timeline, "8 weeks")
        self.assertTrue(mem.relevant_older_turns)

        res = resolve_references(
            "From the original list, compare the second one and the fifth one",
            mem,
        )
        self.assertTrue(res.resolved)
        labels = [e.label for e in res.resolved_entities]
        self.assertEqual(len(labels), 2)
        self.assertIn("Medieval Manuscript", labels[0])
        self.assertIn("Transit Delay", labels[1])

        block = format_conversation_memory_for_prompt(mem, res)
        self.assertIn("Medieval Manuscript", block)
        self.assertIn("Transit Delay", block)
        self.assertIn("1,500", block)
        self.assertIn("8 weeks", block)

    def test_multiple_lists_count_match_and_latest_constraint_wins(self) -> None:
        messages = [
            {"role": "user", "content": "My budget is $100 and timeline is 4 weeks."},
            {
                "role": "assistant",
                "content": (
                    "1. **Bakery Inventory Optimization**\n"
                    "2. **Apartment Electricity Submetering**\n"
                    "3. **Bike-Share Rebalancing**\n"
                ),
            },
            {"role": "user", "content": "Actually my budget is $50 and I have 6 weeks."},
            {
                "role": "assistant",
                "content": (
                    "1. **Solar Cooker Efficiency**\n"
                    "2. **Compost Temperature Monitoring**\n"
                ),
            },
        ]
        mem = build_conversation_memory(messages, "Shortlist from the 3 original ideas")
        self.assertEqual(len(mem.candidate_lists), 2)
        self.assertIn("50", mem.retained_budget or "")
        self.assertEqual(mem.retained_timeline, "6 weeks")

        res = resolve_references("Shortlist from the 3 original ideas", mem)
        self.assertTrue(res.resolved)
        self.assertEqual(len(res.resolved_entities), 3)
        self.assertIn("Bakery Inventory", res.resolved_entities[0].label)

    def test_semantic_reference_and_ambiguous_tie_clarification(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": (
                    "1. **Urban Noise Complaint Clustering**\n"
                    "2. **Urban Heat Island Roof Albedo**\n"
                ),
            }
        ]
        mem = build_conversation_memory(messages, "Refine the roof albedo idea")
        res = resolve_references("Refine the roof albedo idea", mem)
        self.assertTrue(res.resolved)
        self.assertIn("Roof Albedo", res.resolved_entities[0].label)

        # Equal lexical tie between two distinct items asks clarification instead of guessing.
        res_amb = resolve_references("Refine the urban idea", mem)
        self.assertFalse(res_amb.resolved)
        self.assertTrue(res_amb.ambiguous)
        self.assertIsNotNone(res_amb.clarification_question)

    def test_full_history_memory_reaches_live_provider_prompt(self) -> None:
        messages = [
            ChatMessage(role="user", content="Suggest 3 options. Budget ₹2,000, 10 weeks."),
            ChatMessage(
                role="assistant",
                content=(
                    "1. **Glacier Mass Balance SAR**\n"
                    "2. **River Salmon Acoustic Counting**\n"
                    "3. **Bus Route Fatigue Analysis**\n"
                ),
            ),
        ]
        for i in range(7):
            messages.append(ChatMessage(role="user", content=f"Side question {i}"))
            messages.append(ChatMessage(role="assistant", content=f"Side answer {i}"))

        captured_prompts: list[str] = []

        def fake_routed(tier, sys_p, usr_p, schema_h, exclude_providers=None, timeout_cap=None):
            captured_prompts.append(usr_p)
            return (
                {
                    "status": "ok",
                    "output": {
                        "reply": (
                            "Focusing on option 1 (Glacier Mass Balance SAR) from your original list, "
                            "keeping your ₹2,000 budget and 10-week timeline in mind."
                        )
                    },
                },
                "groq",
                "openai/gpt-oss-20b",
            )

        req = ChatRequest(
            raw_idea="Research project ideas",
            messages=messages,
            user_message="Refine the first one from the original list",
        )
        with patch.dict(
            os.environ,
            {
                "AI_MODE": "live",
                "UNIVERSAL_INTELLIGENCE_MODE": "on",
                "GROQ_API_KEY": "gsk_test",
                "GEMINI_API_KEY": "",
                "OPENROUTER_API_KEY": "",
                "HF_TOKEN": "",
            },
            clear=False,
        ), patch("app.provider._call_routed_json", side_effect=fake_routed):
            out = run_chat(req)

        self.assertTrue(captured_prompts)
        prompt = captured_prompts[0]
        self.assertIn("RESOLVED REFERENCE", prompt)
        self.assertIn("Glacier Mass Balance SAR", prompt)
        self.assertIn("2,000", prompt)
        self.assertIn("10 weeks", prompt)
        self.assertIn("Glacier Mass Balance SAR", out.output["reply"])


if __name__ == "__main__":
    unittest.main()
