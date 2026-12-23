"""Stage 5.4 tests — GFM table fix, semantic context grounding, selection lock,
universal technical compatibility, dataset-to-task fit, and feasibility checks.

All tests run offline/deterministic (zero paid APIs, zero external network calls).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adaptive_prompts import build_adaptive_prompts  # noqa: E402
from app.provider import _normalize_student_markdown  # noqa: E402
from app.response_verifier import run_deterministic_checks  # noqa: E402
from app.retrieval_intelligence import EvidencePackage  # noqa: E402
from app.semantic_planner import build_deterministic_plan  # noqa: E402
from app.technical_reasoning import run_technical_reasoning_checks  # noqa: E402


class MarkdownTableFixTests(unittest.TestCase):
    def test_trailing_space_on_row_1_does_not_split_gfm_table(self) -> None:
        raw = (
            "Here are four directions:\n"
            "| Direction | Hypothesis | Metric |\n"
            "| --- | --- | --- | \n"
            "| 1. Autonomous Systems | Attention mask under occlusion | Trajectory smoothness | \n"
            "| 2. Medical Informatics | Cost-sensitive focal loss | PR-AUC | \n"
            "| 3. Software Engineering | Type-checker feedback loss | Pass rate | \n"
            "| 4. Smart Infrastructure | ST-GNN weather reweighting | Peak RMSE |\n"
        )
        norm = _normalize_student_markdown(raw)
        lines = norm.strip().splitlines()
        # Blank line allowed before table header, ZERO blank lines inside rows.
        table_lines = [line for line in lines if line.startswith("|")]
        self.assertEqual(len(table_lines), 6)
        # Verify rows 1..4 are contiguous with no blank line between any pair.
        start = lines.index(table_lines[0])
        self.assertEqual(lines[start : start + 6], table_lines)
        # Idempotent.
        self.assertEqual(_normalize_student_markdown(norm), norm)


class SemanticContextGroundingTests(unittest.TestCase):
    PRIOR_IDEAS = (
        "Here are 4 distinct candidate directions:\n\n"
        "### 1. Autonomous Systems — Occlusion-Robust PPO\n"
        "Temporal attention mask under dropped sensor frames. " + ("detail " * 90) + "\n\n"
        "### 2. Genomics — Long-Read Variant Polishing\n"
        "Error-aware transformer polishing on noisy reads. " + ("detail " * 90) + "\n\n"
        "### 3. Distributed Systems — Tail-Latency Autoscaling\n"
        "Queue-aware reinforcement controller for microservice bursts.\n\n"
        "### 4. Materials Science — Perovskite Stability Prediction\n"
        "Physics-guided features for moisture degradation."
    )

    def test_shortlist_and_refine_lock_prior_candidate_entities(self) -> None:
        history = [
            {"role": "user", "content": "Give me 4 research ideas."},
            {"role": "assistant", "content": self.PRIOR_IDEAS},
        ]
        shortlist = build_deterministic_plan(
            "Shortlist the best two from these options for a 6-week laptop project",
            history=history,
        )
        cs = shortlist.understanding.conversation_state
        self.assertEqual(cs.conversation_operation, "shortlist")
        self.assertTrue(cs.selection_lock)
        self.assertGreaterEqual(len(cs.referenced_entities), 3)

        refine = build_deterministic_plan(
            "Go deeper on option 3 and explain its feasibility",
            history=history,
        )
        rcs = refine.understanding.conversation_state
        self.assertEqual(rcs.conversation_operation, "refine")
        self.assertTrue(rcs.selection_lock)
        self.assertEqual(len(rcs.referenced_entities), 1)
        self.assertIn("Tail-Latency", rcs.referenced_entities[0])

    def test_recent_assistant_history_not_truncated_before_option_4(self) -> None:
        history = [
            {"role": "user", "content": "Give me 4 research ideas."},
            {"role": "assistant", "content": self.PRIOR_IDEAS},
        ]
        plan = build_deterministic_plan(
            "Compare option 2 and option 4",
            history=history,
        )
        _, usr = build_adaptive_prompts(
            plan=plan,
            evidence=EvidencePackage(),
            user_message="Compare option 2 and option 4",
            history=history,
        )
        self.assertIn("CONTEXT GROUNDING LOCK", usr)
        self.assertIn("Perovskite Stability Prediction", usr)

    def test_verifier_flags_dropped_selection_lock(self) -> None:
        history = [
            {"role": "user", "content": "Give me 4 research ideas."},
            {"role": "assistant", "content": self.PRIOR_IDEAS},
        ]
        plan = build_deterministic_plan(
            "Compare option 3 and option 4",
            history=history,
        )
        bad_reply = (
            "Instead, here are two brand new ideas: chatbot sentiment analysis "
            "and movie recommendation with collaborative filtering."
        )
        report = run_deterministic_checks(bad_reply, plan, EvidencePackage())
        self.assertFalse(report.passed)
        self.assertFalse(report.deterministic_checks["context_selection_retained"])
        self.assertIn("selection_lock_dropped", {i.code for i in report.issues})

        good_reply = (
            "Comparing Option 3 (Distributed Systems — Tail-Latency Autoscaling) "
            "and Option 4 (Materials Science — Perovskite Stability Prediction): "
            "Option 3 is easier to simulate locally on a laptop."
        )
        good_report = run_deterministic_checks(good_reply, plan, EvidencePackage())
        self.assertTrue(good_report.deterministic_checks["context_selection_retained"])


class TechnicalReasoningChecksTests(unittest.TestCase):
    def test_catches_export_deployment_overclaim(self) -> None:
        bad = "Exporting the model to ONNX guarantees deployment on the target platform."
        issues, checks = run_technical_reasoning_checks(bad)
        self.assertFalse(checks["deployment_compatibility_realism"])
        self.assertIn("deployment_compatibility_overclaim", {i["code"] for i in issues})

        good = (
            "Exporting to ONNX is a starting point, but you must verify operator support, "
            "quantization accuracy loss, RAM footprint, and latency on the target runtime."
        )
        _issues_g, checks_g = run_technical_reasoning_checks(good)
        self.assertTrue(checks_g["deployment_compatibility_realism"])

    def test_catches_unqualified_cost_and_timeline_guarantees(self) -> None:
        bad = "This hardware costs exactly $45 and is guaranteed to finish in 14 days."
        issues, checks = run_technical_reasoning_checks(bad)
        self.assertFalse(checks["cost_timeline_uncertainty"])
        self.assertIn("unqualified_cost_or_timeline_claim", {i["code"] for i in issues})

        good = "Estimated cost is approximately $45 (excluding shipping), and timeline is roughly 2–3 weeks depending on data access."
        _issues_g, checks_g = run_technical_reasoning_checks(good)
        self.assertTrue(checks_g["cost_timeline_uncertainty"])

    def test_catches_combination_novelty_fallacy(self) -> None:
        bad = "Combining XGBoost with SHAP makes it novel and proves uniqueness."
        issues, checks = run_technical_reasoning_checks(bad)
        self.assertFalse(checks["novelty_not_mere_combination"])
        self.assertIn("combination_novelty_fallacy", {i["code"] for i in issues})

    def test_prompt_injects_technical_guidance_only_when_relevant(self) -> None:
        greet_plan = build_deterministic_plan("Hey there!")
        _, greet_usr = build_adaptive_prompts(
            plan=greet_plan,
            evidence=EvidencePackage(),
            user_message="Hey there!",
        )
        self.assertNotIn("TECHNICAL COMPATIBILITY CHECK", greet_usr)
        self.assertNotIn("DATASET-TO-TASK COMPATIBILITY", greet_usr)

        impl_plan = build_deterministic_plan(
            "Give me a realistic implementation plan and free datasets for acoustic whale detection in 4 weeks with no GPU",
            raw_idea="Acoustic whale detection",
        )
        _, impl_usr = build_adaptive_prompts(
            plan=impl_plan,
            evidence=EvidencePackage(),
            user_message="Give me a realistic implementation plan and free datasets for acoustic whale detection in 4 weeks with no GPU",
        )
        self.assertIn("TECHNICAL COMPATIBILITY CHECK", impl_usr)
        self.assertIn("DATASET-TO-TASK COMPATIBILITY", impl_usr)
        self.assertIn("FEASIBILITY & CONTRIBUTION HONESTY", impl_usr)


if __name__ == "__main__":
    unittest.main()
