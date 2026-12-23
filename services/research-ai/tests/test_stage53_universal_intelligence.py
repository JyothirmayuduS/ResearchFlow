"""Stage 5.3 Universal Research Intelligence — comprehensive regression & generalization tests.

Tests are strictly offline/deterministic (no live provider keys or external network calls).
Covers:
- Exact reported failure prompt reproduction & fix verification (fixture + simulated live).
- Universal semantic planner across unseen disciplines, multilingual, typos, informal, multi-intent.
- Dynamic minimum-sufficient execution planning (no forced retrieval/templates/debate).
- Universal retrieval intelligence & adversarial keyword-overlap rejection.
- Capability-aware free-provider router, circuit breakers, latency EMA, half-open recovery.
- Independent response verifier (deterministic + model critic + bounded repair + sanitization).
- Conversation continuity, corrections, topic changes, and stale-context isolation.
- Feature flag modes: on / shadow / off instant rollback.
- Held-out semantic perturbations and paraphrases.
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

from fastapi.testclient import TestClient  # noqa: E402

from app.adaptive_prompts import build_adaptive_prompts  # noqa: E402
from app.main import app  # noqa: E402
from app.provider import run_chat  # noqa: E402
from app.provider_router import ProviderRouter, get_router  # noqa: E402
from app.response_verifier import (  # noqa: E402
    run_deterministic_checks,
    sanitize_reply_deterministic,
    verify_and_repair,
)
from app.retrieval_intelligence import (  # noqa: E402
    EvidencePackage,
    build_scientific_queries,
    evaluate_document_relevance,
    filter_and_package_evidence,
    format_evidence_for_prompt,
)
from app.schemas import ChatMessage, ChatRequest  # noqa: E402
from app.semantic_planner import (  # noqa: E402
    build_deterministic_plan,
    detect_language,
    plan_request,
    universal_intelligence_mode,
)

REPORTED_PROMPT = (
    "hi give me best paper ideas for my btech final year so that i can improve "
    "the existing ones with better accurcy and all"
)

UNRELATED_LITERATURE_POOL = [
    {
        "title": "Virtual reality medical simulation training for surgical residents",
        "doi": "10.1000/medsim-2024",
        "year": 2024,
        "abstract": "We recruited 200 medical students to improve existing simulation training outcomes and achieve better performance.",
        "source": "openalex",
        "authors": ["A. Doctor"],
    },
    {
        "title": "Wildlife population monitoring using camera traps",
        "doi": "10.1000/wildlife-2023",
        "year": 2023,
        "abstract": "Best practices to improve existing wildlife tracking accuracy over the final year of fieldwork.",
        "source": "openalex",
        "authors": ["B. Ecologist"],
    },
    {
        "title": "Anxiety trends among final year dental students",
        "doi": "10.1000/dental-2022",
        "year": 2022,
        "abstract": "Survey of final year dental students examining ways to better support academic performance and all outcomes.",
        "source": "crossref",
        "authors": ["C. Dentist"],
    },
    {
        "title": "Peer tutoring improves math accuracy in school students",
        "doi": "10.1000/school-2021",
        "year": 2021,
        "abstract": "School students show better results when compared with existing ones across the final year.",
        "source": "openalex",
        "authors": ["D. Teacher"],
    },
    {
        "title": "Deep learning for stock market return forecasting",
        "doi": "10.1000/stock-2025",
        "year": 2025,
        "abstract": "We improve existing ones with better accuracy across all benchmark years.",
        "source": "arxiv",
        "authors": ["E. Quant"],
    },
]


class ReportedFailureRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        get_router().reset()

    def test_reported_prompt_plan_never_invents_domain_or_triggers_retrieval(self) -> None:
        plan = build_deterministic_plan(REPORTED_PROMPT, raw_idea=REPORTED_PROMPT)
        u = plan.understanding
        self.assertFalse(u.domain_specified)
        self.assertIsNone(u.research_domain)
        self.assertIsNone(u.scientific_topic)
        self.assertFalse(plan.run_literature_retrieval)
        self.assertEqual(plan.retrieval_queries, [])
        self.assertFalse(plan.include_literature_table)
        self.assertFalse(plan.include_dataset_sources)
        self.assertFalse(plan.include_experiment_protocol)
        self.assertTrue(plan.generate_candidate_ideas)
        self.assertEqual(plan.response_mode, "exploratory_ideas")
        self.assertFalse(plan.use_multi_draft)
        self.assertTrue(u.clarification_needed)
        # Ensure filler/typo words never leak into scientific concepts.
        for noise in ("best", "final", "year", "improve", "ones", "better", "accurcy", "all", "hi"):
            self.assertNotIn(noise, [c.lower() for c in u.scientific_concepts])

    def test_reported_prompt_rejects_entire_unrelated_pool(self) -> None:
        plan = build_deterministic_plan(REPORTED_PROMPT, raw_idea=REPORTED_PROMPT)
        pkg = filter_and_package_evidence(UNRELATED_LITERATURE_POOL, plan)
        self.assertFalse(pkg.retrieval_executed)
        self.assertEqual(pkg.papers, [])
        self.assertEqual(pkg.allowed_dois, [])

    def test_reported_prompt_fixture_end_to_end(self) -> None:
        req = ChatRequest(raw_idea=REPORTED_PROMPT, user_message=REPORTED_PROMPT)
        with patch.dict(os.environ, {"AI_MODE": "fixture", "UNIVERSAL_INTELLIGENCE_MODE": "on"}, clear=False):
            with patch("app.academic_hooks.search_literature_candidates") as ext_search:
                out = run_chat(req)
        ext_search.assert_not_called()
        reply = out.output["reply"]
        low = reply.lower()
        self.assertNotIn("medical simulation", low)
        self.assertNotIn("200 medical students", low)
        self.assertNotIn("wildlife", low)
        self.assertNotIn("dental", low)
        self.assertNotIn("stock market", low)
        self.assertNotIn("verified literature", low)
        self.assertEqual(out.evidence_refs, [])
        # Offers multiple diverse directions + narrowing questions.
        self.assertIn("### 1.", reply)
        self.assertIn("### 2.", reply)
        self.assertIn("### 3.", reply)
        self.assertIn("### 4.", reply)
        self.assertIn("?", reply)

    def test_reported_prompt_legacy_search_literature_also_skips_filler(self) -> None:
        from app.academic_hooks import last_retrieval_provenance, search_literature

        with patch("app.academic_hooks.literature_discovery_available", return_value=True), \
             patch("app.academic_hooks._safe_provider_search") as mock_search:
            res = search_literature(REPORTED_PROMPT)
        mock_search.assert_not_called()
        self.assertEqual(res, [])
        self.assertEqual(last_retrieval_provenance().get("skipped_reason"), "topic_unspecified")

    def test_simulated_rogue_live_generator_is_caught_and_repaired(self) -> None:
        """If a live model hallucinates medical simulation + 200 students + fake DOIs, verifier repairs it."""
        rogue_reply = (
            "## Medical Simulation Research Plan\n\n"
            "You will achieve 98% accuracy by recruiting 200 medical students.\n\n"
            "## Verified literature\n\n"
            "| Paper | DOI |\n| --- | --- |\n"
            "| Virtual reality medical simulation | 10.1000/medsim-2024 |\n\n"
            "The abstract does not report RMSE which proves a novel research gap."
        )
        repaired_reply = (
            "You haven't picked a domain yet, so here are 3 promising candidate directions "
            "(not verified novelty claims):\n\n"
            "### 1. Software Engineering — Flaky Test Prediction\n"
            "Compare a rerun-rate baseline against a lightweight classifier using PR-AUC.\n\n"
            "### 2. Energy Time Series — Short-Term Load Forecasting\n"
            "Compare seasonal naive against regularized regression using MAE/RMSE.\n\n"
            "### 3. Document Processing — Table Extraction Error Checking\n"
            "Evaluate field-level F1 on held-out public PDFs.\n\n"
            "Which field interests you most and what time/compute limits do you have?"
        )
        call_log: list[str] = []

        def fake_routed(tier, sys_p, usr_p, schema_h, exclude_providers=None, timeout_cap=None):
            call_log.append(f"{tier}:{sys_p[:24]}")
            if "semantic understanding" in sys_p.lower():
                return (
                    {
                        "user_goal": "Explore diverse BTech final-year research ideas",
                        "language": "en",
                        "domain_specified": False,
                        "research_domain": None,
                        "scientific_topic": None,
                        "scientific_concepts": [],
                        "run_literature_retrieval": False,
                        "retrieval_queries": [],
                        "generate_candidate_ideas": True,
                        "target_idea_count": 3,
                        "response_mode": "exploratory_ideas",
                        "complexity": "moderate",
                        "ambiguity_level": "high",
                        "clarification_needed": True,
                        "clarification_questions": ["Which field interests you?"],
                    },
                    "groq",
                    "openai/gpt-oss-20b",
                )
            if "response editor" in sys_p.lower():
                return ({"status": "ok", "output": {"reply": repaired_reply}}, "gemini", "gemini-3.5-flash-lite")
            if "independent scientific response auditor" in sys_p.lower():
                return (
                    {
                        "answers_actual_request": False,
                        "domain_fidelity_ok": False,
                        "scientific_integrity_ok": False,
                        "evidence_grounding_ok": False,
                        "feasibility_ok": False,
                        "structure_appropriate": False,
                        "issues": [
                            {
                                "code": "domain_hijack",
                                "severity": "critical",
                                "message": "Silently picked medical simulation and invented 200-student cohort.",
                                "repair_hint": "Offer diverse candidate directions without choosing a domain.",
                            }
                        ],
                    },
                    "gemini",
                    "gemini-3.5-flash-lite",
                )
            return ({"status": "ok", "output": {"reply": rogue_reply}}, "groq", "openai/gpt-oss-20b")

        req = ChatRequest(raw_idea=REPORTED_PROMPT, user_message=REPORTED_PROMPT)
        with patch.dict(
            os.environ,
            {
                "AI_MODE": "live",
                "UNIVERSAL_INTELLIGENCE_MODE": "on",
                "GROQ_API_KEY": "gsk_test",
                "GEMINI_API_KEY": "gem_test",
            },
            clear=False,
        ), patch("app.provider._call_routed_json", side_effect=fake_routed), patch(
            "app.academic_hooks.search_literature_candidates"
        ) as ext_search:
            out = run_chat(req)

        ext_search.assert_not_called()
        final = out.output["reply"]
        self.assertNotIn("10.1000/medsim-2024", final)
        self.assertNotIn("200 medical students", final.lower())
        self.assertNotIn("98% accuracy", final.lower())
        self.assertIn("### 1.", final)
        self.assertIn("### 2.", final)
        self.assertIn("### 3.", final)
        self.assertTrue(any("Automatically refined" in w or "automatically refined" in w for w in out.warnings))


class UniversalSemanticPlanningTests(unittest.TestCase):
    def test_paraphrases_and_typos_of_unspecified_idea_requests(self) -> None:
        prompts = [
            REPORTED_PROMPT,
            "pls suggest good final yr projct ideas to beat existng accuracy",
            "bro need best b.tech capstone reasearch topics with high acuracy",
            "help me pick some strong paper ideas for undergrad thesis",
            "idk what topic to choose for my semester project, any ideas?",
            "give me 5 unique ideas for my final year engineering project",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                plan = build_deterministic_plan(prompt, raw_idea=prompt)
                self.assertFalse(plan.understanding.domain_specified, prompt)
                self.assertFalse(plan.run_literature_retrieval, prompt)
                self.assertEqual(plan.retrieval_queries, [], prompt)
                self.assertTrue(plan.generate_candidate_ideas, prompt)

    def test_pure_greetings_use_minimal_fast_plan(self) -> None:
        for greet in ("hi", "hello!", "hey there", "good morning", "thanks!", "ok"):
            with self.subTest(greet=greet):
                plan = build_deterministic_plan(greet)
                self.assertEqual(plan.response_mode, "conversational")
                self.assertFalse(plan.run_literature_retrieval)
                self.assertEqual(plan.model_tier, "fast")
                self.assertFalse(plan.use_multi_draft)
                self.assertFalse(plan.use_independent_verifier)

    def test_unseen_disciplines_retrieve_clean_scientific_queries(self) -> None:
        cases = [
            ("Which papers compare quantum error correction using surface codes?", ["quantum", "surface"]),
            ("Find prior literature on medieval manuscript paleography handwriting dating", ["paleography", "manuscript"]),
            ("Review recent studies on ferroelectric ceramics piezoelectric fatigue", ["ferroelectric", "ceramics"]),
            ("Compare cold-chain pharmaceutical logistics spoilage prediction studies", ["cold-chain", "spoilage"]),
            ("Which papers analyze maritime bioacoustics whale vocalization detection?", ["bioacoustics", "whale"]),
            ("Literature on microplastic Raman spectroscopy polymer identification", ["microplastic", "spectroscopy"]),
        ]
        for prompt, expected_tokens in cases:
            with self.subTest(prompt=prompt):
                plan = build_deterministic_plan(prompt, raw_idea=prompt)
                self.assertTrue(plan.understanding.domain_specified)
                self.assertTrue(plan.run_literature_retrieval)
                joined = " ".join(build_scientific_queries(plan)).lower()
                for tok in expected_tokens:
                    self.assertIn(tok, joined)
                # No greeting/meta filler in queries.
                for filler in ("which", "papers", "recent", "studies", "compare", "find"):
                    self.assertNotIn(filler, joined.split())

    def test_multilingual_detection_and_exploratory_handling(self) -> None:
        self.assertEqual(detect_language("मेरा बीटेक फाइनल ईयर पेपर आइडिया बताओ"), "hi")
        self.assertEqual(detect_language("నాకు బీటెక్ ఫైనల్ ఇయర్ పేపర్ ఐడియాలు ఇవ్వండి"), "te")
        self.assertEqual(detect_language("hola dame mejores ideas para mi proyecto final"), "es")
        self.assertEqual(detect_language("bonjour je veux améliorer un projet de recherche"), "fr")
        for msg in (
            "मेरा बीटेक फाइनल ईयर पेपर आइडिया बताओ",
            "నాకు బీటెక్ ఫైనల్ ఇయర్ పేపర్ ఐడియాలు ఇవ్వండి",
            "hola dame mejores ideas para mi proyecto final",
        ):
            with self.subTest(msg=msg):
                plan = build_deterministic_plan(msg, raw_idea=msg)
                self.assertFalse(plan.understanding.domain_specified)
                self.assertFalse(plan.run_literature_retrieval)

    def test_code_and_writing_do_not_force_literature_retrieval(self) -> None:
        code_plan = build_deterministic_plan(
            "Debug this Python PyTorch traceback in my DataLoader loop",
            raw_idea="Satellite segmentation",
        )
        self.assertIn("code_assistance", code_plan.capabilities)
        self.assertFalse(code_plan.run_literature_retrieval)

        write_plan = build_deterministic_plan(
            "Write an abstract for my urban heat island analysis",
            raw_idea="Urban heat island mitigation using roof albedo",
        )
        self.assertIn("writing_assistance", write_plan.capabilities)
        self.assertFalse(write_plan.run_literature_retrieval)

    def test_multi_intent_request_captures_all_objectives(self) -> None:
        msg = (
            "For sign-language gesture recognition with a laptop only and 3 weeks, "
            "compare prior papers, suggest free datasets, recommend a baseline, "
            "and give a weekly timeline."
        )
        plan = build_deterministic_plan(msg, raw_idea=msg)
        self.assertTrue(plan.understanding.domain_specified)
        self.assertTrue(plan.run_literature_retrieval)
        self.assertTrue(plan.include_literature_table)
        self.assertTrue(plan.include_dataset_sources)
        self.assertTrue(plan.include_timeline)
        self.assertEqual(plan.understanding.timeline, "3 weeks")
        self.assertGreaterEqual(len(plan.understanding.multi_intent_goals), 3)

    def test_topic_change_discards_stale_context_keeps_constraints(self) -> None:
        history = [
            {"role": "user", "content": "I want to study medieval manuscript paleography. My budget is ₹1500."},
            {"role": "assistant", "content": "Paleography involves handwriting analysis."},
        ]
        msg = "Forget that, switch my research topic to renewable microgrid load scheduling. I have 4 weeks."
        plan = build_deterministic_plan(
            msg,
            raw_idea="Medieval manuscript paleography",
            history=history,
        )
        self.assertTrue(plan.understanding.conversation_state.is_topic_change)
        self.assertTrue(plan.understanding.conversation_state.stale_context_discarded)
        concepts_low = " ".join(plan.understanding.scientific_concepts).lower()
        self.assertIn("microgrid", concepts_low)
        self.assertNotIn("manuscript", concepts_low)
        self.assertNotIn("paleography", concepts_low)
        self.assertEqual(plan.understanding.timeline, "4 weeks")
        self.assertIn("1500", plan.understanding.budget or "")
        # Adaptive prompt should NOT leak stale history after topic shift.
        _, usr = build_adaptive_prompts(
            plan=plan,
            evidence=EvidencePackage(retrieval_executed=False),
            user_message=msg,
            raw_idea="Medieval manuscript paleography",
            history=history,
        )
        self.assertNotIn("Paleography involves", usr)

    def test_llm_planner_guardrails_block_filler_and_unspecified_retrieval(self) -> None:
        def sloppy_llm(sys_p, usr_p, schema_h):
            return {
                "user_goal": "ideas",
                "domain_specified": False,
                "scientific_concepts": ["better accuracy", "final year", "improve"],
                "run_literature_retrieval": True,
                "retrieval_queries": ["best paper ideas better accuracy"],
                "response_mode": "evidence_grounded",
                "include_literature_table": True,
            }

        plan = plan_request(
            user_message=REPORTED_PROMPT,
            raw_idea=REPORTED_PROMPT,
            llm_call=sloppy_llm,
        )
        self.assertFalse(plan.understanding.domain_specified)
        self.assertFalse(plan.run_literature_retrieval)
        self.assertEqual(plan.retrieval_queries, [])
        self.assertFalse(plan.include_literature_table)
        self.assertNotEqual(plan.response_mode, "evidence_grounded")


class UniversalRetrievalIntelligenceTests(unittest.TestCase):
    def test_adversarial_keyword_overlap_rejected(self) -> None:
        stock_market = {
            "title": "Predicting stock market volatility with transformers",
            "doi": "10.1000/finance-stock",
            "abstract": "Daily stock returns and trading volume forecasting.",
            "year": 2025,
            "source": "arxiv",
        }
        fish_stock = {
            "title": "Acoustic biomass estimation for coastal fish stock assessment",
            "doi": "10.1000/marine-fish",
            "abstract": "Estimating fish stock abundance and sustainable yield in coastal fisheries.",
            "year": 2024,
            "source": "openalex",
        }
        s_bad, t_bad, _, _ = evaluate_document_relevance(
            stock_market,
            scientific_concepts=["fish", "stock", "assessment"],
            scientific_topic="coastal fish stock assessment",
        )
        s_good, t_good, _, _ = evaluate_document_relevance(
            fish_stock,
            scientific_concepts=["fish", "stock", "assessment"],
            scientific_topic="coastal fish stock assessment",
        )
        self.assertEqual(t_bad, "irrelevant")
        self.assertIn(t_good, ("direct", "methodological"))
        self.assertGreater(s_good, s_bad)

    def test_valid_doi_never_forces_irrelevant_paper_into_pool(self) -> None:
        plan = build_deterministic_plan(
            "Compare papers on quantum error correction surface codes",
            raw_idea="Quantum error correction surface codes",
        )
        pool = [
            {
                "title": "Surface texture grading in roasted coffee beans",
                "doi": "10.1038/s41586-fake-valid-format",
                "year": 2025,
                "cited_by_count": 900,
                "abstract": "Roast surface color analysis using cameras.",
                "source": "openalex",
            },
            {
                "title": "Fault-tolerant quantum error correction with rotated surface codes",
                "doi": "10.1103/physrevx.fake-qec",
                "year": 2025,
                "abstract": "Decoding thresholds for surface code quantum error correction under circuit noise.",
                "source": "arxiv",
            },
        ]
        pkg = filter_and_package_evidence(pool, plan)
        self.assertEqual(pkg.allowed_dois, ["10.1103/physrevx.fake-qec"])
        self.assertEqual(pkg.rejected_count, 1)

    def test_missing_abstract_metrics_marked_verify_full_text_not_gap(self) -> None:
        plan = build_deterministic_plan(
            "Which papers study urban heat island roof albedo cooling?",
            raw_idea="Urban heat island roof albedo",
        )
        pool = [
            {
                "title": "Cool roof albedo mitigation of urban heat island intensity",
                "doi": "10.1000/uhi-2024",
                "year": 2024,
                "abstract": "We examine cool roof albedo interventions across three Mediterranean cities.",
                "source": "openalex",
            }
        ]
        pkg = filter_and_package_evidence(pool, plan)
        self.assertEqual(len(pkg.papers), 1)
        self.assertEqual(pkg.papers[0].extracted_results, [])
        self.assertIn("do NOT infer a research gap", pkg.papers[0].missing_metrics_note)
        formatted = format_evidence_for_prompt(pkg)
        self.assertIn("verify full text", formatted.lower())

    def test_excluded_concept_in_title_rejected(self) -> None:
        score, rel_type, _, reason = evaluate_document_relevance(
            {
                "title": "Soil moisture prediction using satellite data",
                "doi": "10.1000/soil",
                "abstract": "Water balance and soil moisture estimation.",
            },
            scientific_concepts=["drinking", "water", "turbidity"],
            excluded_concepts=["soil"],
        )
        self.assertEqual(rel_type, "irrelevant")
        self.assertTrue(reason)
        self.assertLess(score, 0.35)


class ProviderRouterCircuitBreakerTests(unittest.TestCase):
    def test_model_unavailable_isolates_only_dead_model(self) -> None:
        now = [100.0]
        router = ProviderRouter(clock=lambda: now[0])
        router.record_failure("groq", "dead-model", "model_unavailable")
        self.assertFalse(router.is_model_available("groq", "dead-model"))
        self.assertTrue(router.is_model_available("groq", "openai/gpt-oss-20b"))
        self.assertEqual(
            router.filter_healthy_models("groq", ["dead-model", "openai/gpt-oss-20b"]),
            ["openai/gpt-oss-20b"],
        )
        # After cooldown elapses, model becomes eligible again (half-open probe).
        now[0] += 1900.0
        self.assertTrue(router.is_model_available("groq", "dead-model"))

    def test_auth_and_quota_open_entire_provider(self) -> None:
        now = [100.0]
        router = ProviderRouter(clock=lambda: now[0])
        router.record_failure("huggingface", "Qwen/Qwen2.5-7B-Instruct", "quota")
        self.assertFalse(router.is_provider_available("huggingface"))
        self.assertEqual(router.filter_healthy_models("huggingface", ["Qwen/Qwen2.5-7B-Instruct", "other"]), [])
        ranked = router.rank_providers(
            ["huggingface", "groq"],
            lambda p: ["m1", "m2"],
            tier="balanced",
        )
        self.assertEqual(ranked, ["groq"])

    def test_transient_failures_open_after_threshold_and_latency_routes_fast(self) -> None:
        now = [100.0]
        router = ProviderRouter(clock=lambda: now[0])
        router.record_failure("gemini", "gemini-3.5-flash-lite", "timeout")
        # Single transient failure does not yet open the circuit.
        self.assertTrue(router.is_model_available("gemini", "gemini-3.5-flash-lite"))
        router.record_failure("gemini", "gemini-3.5-flash-lite", "timeout")
        # Second consecutive failure opens circuit.
        self.assertFalse(router.is_model_available("gemini", "gemini-3.5-flash-lite"))
        # Latency EMA prefers faster healthy provider on fast tier.
        router.record_success("openrouter", "or-fast", latency_ms=900.0)
        router.record_success("groq", "groq-slow", latency_ms=11000.0)
        ranked = router.rank_providers(
            ["groq", "openrouter"],
            lambda p: ["groq-slow"] if p == "groq" else ["or-fast"],
            tier="fast",
        )
        self.assertEqual(ranked[0], "openrouter")

    def test_client_cancelled_never_trips_circuit(self) -> None:
        router = ProviderRouter(clock=lambda: 100.0)
        for _ in range(5):
            router.record_failure("groq", "openai/gpt-oss-20b", "client_cancelled")
        self.assertTrue(router.is_model_available("groq", "openai/gpt-oss-20b"))


class ResponseVerifierTests(unittest.TestCase):
    def test_catches_all_critical_hallucinations(self) -> None:
        plan = build_deterministic_plan(REPORTED_PROMPT, raw_idea=REPORTED_PROMPT)
        pkg = EvidencePackage(retrieval_executed=False)
        bad = (
            "## Verified literature\n| Paper | DOI |\n| --- | --- |\n"
            "| Fake | 10.9999/fake-doi |\n\n"
            "You will achieve 97% accuracy by recruiting 200 medical students.\n"
            "The abstract does not report RMSE which proves a novel gap.\n"
            "[[researchflow-verified-facts]]"
        )
        report = run_deterministic_checks(bad, plan, pkg)
        codes = {i.code for i in report.issues}
        self.assertFalse(report.passed)
        self.assertEqual(report.severity, "critical")
        self.assertIn("unverified_doi", codes)
        self.assertIn("fabricated_participant_count", codes)
        self.assertIn("unsupported_accuracy_promise", codes)
        self.assertIn("missing_metric_gap_fabrication", codes)
        self.assertIn("internal_meta_leak", codes)
        self.assertIn("forced_unwanted_structure", codes)

    def test_sanitization_removes_unverified_doi_and_forced_sections(self) -> None:
        plan = build_deterministic_plan(REPORTED_PROMPT, raw_idea=REPORTED_PROMPT)
        pkg = EvidencePackage(retrieval_executed=False, allowed_dois=[])
        bad = (
            "Here are 3 directions:\n\n### 1. Idea A\nTest A.\n\n### 2. Idea B\nTest B.\n\n"
            "### 3. Idea C\nTest C.\n\n"
            "## Verified literature\n| P | DOI |\n| --- | --- |\n| X | 10.1234/bad |\n\n"
            "## Citations\n- X https://doi.org/10.1234/bad"
        )
        cleaned, changed = sanitize_reply_deterministic(bad, plan, pkg)
        self.assertTrue(changed)
        self.assertNotIn("10.1234/bad", cleaned)
        self.assertNotIn("## Verified literature", cleaned)
        self.assertNotIn("## Citations", cleaned)
        self.assertIn("### 1. Idea A", cleaned)

    def test_bounded_repair_stops_after_one_pass(self) -> None:
        plan = build_deterministic_plan(REPORTED_PROMPT, raw_idea=REPORTED_PROMPT)
        pkg = EvidencePackage(retrieval_executed=False)
        repair_calls = [0]

        def repair_fn(sys_p, usr_p, schema_h):
            repair_calls[0] += 1
            return "Still short stub"

        _, report = verify_and_repair(
            reply="tiny",
            user_message=REPORTED_PROMPT,
            plan=plan,
            evidence=pkg,
            repair_llm_call=repair_fn,
        )
        self.assertEqual(repair_calls[0], 1)
        self.assertFalse(report.passed)


class FeatureFlagAndHealthTests(unittest.TestCase):
    def test_feature_flag_modes_and_health_snapshot(self) -> None:
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "off"}, clear=False):
            self.assertEqual(universal_intelligence_mode(), "off")
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "shadow"}, clear=False):
            self.assertEqual(universal_intelligence_mode(), "shadow")
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "on"}, clear=False):
            self.assertEqual(universal_intelligence_mode(), "on")
        client = TestClient(app)
        res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("universal_intelligence_mode", body)
        self.assertIn("provider_router", body)
        self.assertNotIn("api_key", str(body).lower())

    def test_shadow_mode_runs_legacy_path_with_telemetry(self) -> None:
        req = ChatRequest(raw_idea="Detect potholes", user_message="Which datasets should I use?")
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "shadow"}, clear=False), \
             patch("app.provider._run_legacy_chat") as legacy:
            run_chat(req)
        legacy.assert_called_once()

    def test_off_mode_instant_rollback_to_legacy(self) -> None:
        req = ChatRequest(raw_idea="Detect potholes", user_message="Which datasets should I use?")
        with patch.dict(os.environ, {"UNIVERSAL_INTELLIGENCE_MODE": "off"}, clear=False), \
             patch("app.provider._run_legacy_chat") as legacy:
            run_chat(req)
        legacy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
