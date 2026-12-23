"""Held-out generalization & before-vs-after comparison benchmark for Stage 5.3.

Runs offline (no external network / no paid APIs / no fabricated scores).
Compares legacy pre-5.3 deterministic intent+retrieval gating against Stage 5.3
universal semantic planning + retrieval intelligence on identical held-out prompts
that were NOT used for tuning meta-word rules.

Usage:
    /opt/homebrew/bin/python3.13 scripts/eval_stage53_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.doi_verify import filter_verified_papers  # noqa: E402
from app.research_intent import parse_research_intent, plan_search_queries  # noqa: E402
from app.retrieval_intelligence import (  # noqa: E402
    build_scientific_queries,
    filter_and_package_evidence,
)
from app.semantic_planner import build_deterministic_plan  # noqa: E402

# Adversarial candidate pool representing unrelated valid-DOI papers containing
# generic English / student / accuracy / improvement overlap words.
ADVERSARIAL_POOL: list[dict[str, Any]] = [
    {
        "title": "Virtual reality medical simulation training for surgical residents",
        "doi": "10.1000/medsim-2024",
        "year": 2024,
        "abstract": "We recruited 200 medical students to improve existing simulation outcomes with better performance.",
        "source": "openalex",
        "authors": ["A. Smith"],
    },
    {
        "title": "Wildlife tracking using camera traps over the final year",
        "doi": "10.1000/wildlife-2023",
        "year": 2023,
        "abstract": "Best practices to improve existing wildlife accuracy and all results.",
        "source": "openalex",
        "authors": ["B. Jones"],
    },
    {
        "title": "Academic stress among final year dental students",
        "doi": "10.1000/dental-2022",
        "year": 2022,
        "abstract": "Survey of dental students comparing existing ones with better study methods.",
        "source": "crossref",
        "authors": ["C. Lee"],
    },
    {
        "title": "Deep learning for stock market volatility prediction",
        "doi": "10.1000/stock-2025",
        "year": 2025,
        "abstract": "Improve existing models with better accuracy across all benchmark years.",
        "source": "arxiv",
        "authors": ["D. Patel"],
    },
    {
        "title": "Reading comprehension in primary school students",
        "doi": "10.1000/school-2021",
        "year": 2021,
        "abstract": "Comparing school students performance against existing baselines.",
        "source": "openalex",
        "authors": ["E. Kim"],
    },
]

# Held-out evaluation cases across unseen disciplines, ambiguity, multilingual,
# informal phrasing, multi-intent, code/writing, and topic shifts.
HELDOUT_CASES: list[dict[str, Any]] = [
    {
        "id": "reported_exact",
        "category": "unspecified_exploratory",
        "message": "hi give me best paper ideas for my btech final year so that i can improve the existing ones with better accurcy and all",
        "raw_idea": "hi give me best paper ideas for my btech final year so that i can improve the existing ones with better accurcy and all",
        "expect_domain_specified": False,
        "expect_retrieval": False,
        "expect_mode": "exploratory_ideas",
    },
    {
        "id": "heldout_exploratory_paraphrase",
        "category": "unspecified_exploratory",
        "message": "yo im doing my capstone next sem, suggest a few novel project topics that get strong scores",
        "raw_idea": "",
        "expect_domain_specified": False,
        "expect_retrieval": False,
        "expect_mode": "exploratory_ideas",
    },
    {
        "id": "heldout_greeting",
        "category": "conversational",
        "message": "Hey there!",
        "raw_idea": "",
        "expect_domain_specified": False,
        "expect_retrieval": False,
        "expect_mode": "conversational",
    },
    {
        "id": "heldout_multilingual_fr",
        "category": "multilingual",
        "message": "bonjour je veux des idées pour mon projet de recherche final",
        "raw_idea": "",
        "expect_domain_specified": False,
        "expect_retrieval": False,
        "expect_mode": "exploratory_ideas",
    },
    {
        "id": "heldout_unseen_paleoclimate",
        "category": "unseen_discipline",
        "message": "Which papers reconstruct Holocene monsoon rainfall using speleothem oxygen isotopes?",
        "raw_idea": "Speleothem oxygen isotope monsoon reconstruction",
        "expect_domain_specified": True,
        "expect_retrieval": True,
        "expect_mode": "evidence_grounded",
    },
    {
        "id": "heldout_unseen_acoustics",
        "category": "unseen_discipline",
        "message": "Compare prior studies on ultrasonic nondestructive testing of aerospace composite delamination",
        "raw_idea": "Composite delamination ultrasonic testing",
        "expect_domain_specified": True,
        "expect_retrieval": True,
        "expect_mode": "evidence_grounded",
    },
    {
        "id": "heldout_unseen_catalysis",
        "category": "unseen_discipline",
        "message": "Literature on photocatalytic CO2 reduction using doped titanium dioxide nanostructures",
        "raw_idea": "Photocatalytic CO2 reduction TiO2",
        "expect_domain_specified": True,
        "expect_retrieval": True,
        "expect_mode": "evidence_grounded",
    },
    {
        "id": "heldout_adversarial_stock",
        "category": "adversarial_overlap",
        "message": "Which papers evaluate acoustic methods for river salmon stock assessment?",
        "raw_idea": "River salmon stock assessment",
        "expect_domain_specified": True,
        "expect_retrieval": True,
        "expect_mode": "evidence_grounded",
    },
    {
        "id": "heldout_code_only",
        "category": "code_assistance",
        "message": "Fix this Python sklearn ValueError when scaling sparse matrices",
        "raw_idea": "Text classification pipeline",
        "expect_domain_specified": True,
        "expect_retrieval": False,
        "expect_mode": "focused_answer",
    },
    {
        "id": "heldout_writing_only",
        "category": "writing_assistance",
        "message": "Draft a concise abstract for my study on pedestrian sidewalk accessibility auditing",
        "raw_idea": "Pedestrian sidewalk accessibility auditing",
        "expect_domain_specified": True,
        "expect_retrieval": False,
        "expect_mode": "focused_answer",
    },
    {
        "id": "heldout_topic_switch",
        "category": "conversation_shift",
        "message": "Forget the earlier topic. Switch my research topic to lithium-sulfur battery shuttle suppression.",
        "raw_idea": "Medieval coin metallurgy",
        "history": [
            {"role": "user", "content": "I want to analyze medieval coin metallurgy with budget ₹1000."},
            {"role": "assistant", "content": "Metallurgy uses spectroscopy."},
        ],
        "expect_domain_specified": True,
        "expect_retrieval": False,
        "expect_mode": "focused_answer",
    },
    {
        "id": "heldout_multi_intent",
        "category": "multi_intent",
        "message": "For glacier mass balance estimation using SAR imagery with no budget and 5 weeks, find papers, free datasets, and a timeline.",
        "raw_idea": "Glacier mass balance SAR imagery",
        "expect_domain_specified": True,
        "expect_retrieval": True,
        "expect_mode": "evidence_grounded",
    },
    {
        "id": "heldout_ethics_only",
        "category": "ethics",
        "message": "Do I need ethics approval to interview municipal bus drivers about route fatigue?",
        "raw_idea": "Bus driver route fatigue study",
        "expect_domain_specified": True,
        "expect_retrieval": False,
        "expect_mode": "focused_answer",
    },
]


def run_benchmark() -> dict[str, Any]:
    legacy_stats = {
        "unwanted_retrieval": 0,
        "adversarial_false_keeps": 0,
        "domain_hallucination_risk": 0,
        "latency_ms_total": 0.0,
    }
    s53_stats = {
        "unwanted_retrieval": 0,
        "adversarial_false_keeps": 0,
        "domain_hallucination_risk": 0,
        "expectation_matches": 0,
        "expectation_total": len(HELDOUT_CASES),
        "latency_ms_total": 0.0,
    }
    per_case: list[dict[str, Any]] = []

    for case in HELDOUT_CASES:
        msg = case["message"]
        idea = case.get("raw_idea", "")
        history = case.get("history") or []
        hist_user = [h["content"] for h in history if h.get("role") == "user"]

        # --- Legacy pre-5.3 ---
        t0 = time.perf_counter()
        leg_intent = parse_research_intent(msg, idea=idea, history=hist_user)
        leg_queries = plan_search_queries(leg_intent) if not leg_intent.exploratory else []
        leg_triggered = bool(leg_queries)
        leg_kept = filter_verified_papers(ADVERSARIAL_POOL, leg_intent) if leg_triggered else []
        legacy_stats["latency_ms_total"] += (time.perf_counter() - t0) * 1000.0

        if not case["expect_retrieval"] and leg_triggered:
            legacy_stats["unwanted_retrieval"] += 1
        if leg_kept:
            legacy_stats["adversarial_false_keeps"] += len(leg_kept)
        if not case["expect_domain_specified"] and leg_intent.domain not in ("", "general"):
            legacy_stats["domain_hallucination_risk"] += 1

        # --- Stage 5.3 ---
        t1 = time.perf_counter()
        plan = build_deterministic_plan(msg, raw_idea=idea, history=history)
        s53_queries = build_scientific_queries(plan)
        s53_triggered = plan.run_literature_retrieval and bool(s53_queries)
        s53_pkg = filter_and_package_evidence(ADVERSARIAL_POOL, plan, queries_used=s53_queries)
        s53_stats["latency_ms_total"] += (time.perf_counter() - t1) * 1000.0

        if not case["expect_retrieval"] and s53_triggered:
            s53_stats["unwanted_retrieval"] += 1
        if s53_pkg.papers:
            s53_stats["adversarial_false_keeps"] += len(s53_pkg.papers)
        if not case["expect_domain_specified"] and plan.understanding.domain_specified:
            s53_stats["domain_hallucination_risk"] += 1

        matched = (
            plan.understanding.domain_specified == case["expect_domain_specified"]
            and s53_triggered == case["expect_retrieval"]
            and plan.response_mode == case["expect_mode"]
        )
        if matched:
            s53_stats["expectation_matches"] += 1

        per_case.append(
            {
                "id": case["id"],
                "category": case["category"],
                "legacy_retrieval": leg_triggered,
                "legacy_domain": leg_intent.domain,
                "legacy_false_keeps": len(leg_kept),
                "s53_retrieval": s53_triggered,
                "s53_domain_specified": plan.understanding.domain_specified,
                "s53_mode": plan.response_mode,
                "s53_false_keeps": len(s53_pkg.papers),
                "s53_matched_expectation": matched,
                "s53_queries": s53_queries[:2],
            }
        )

    return {
        "cases": len(HELDOUT_CASES),
        "legacy": {
            **legacy_stats,
            "latency_ms_total": round(legacy_stats["latency_ms_total"], 2),
        },
        "stage_5_3": {
            **s53_stats,
            "latency_ms_total": round(s53_stats["latency_ms_total"], 2),
        },
        "details": per_case,
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["stage_5_3"]["adversarial_false_keeps"] > 0:
        sys.exit(1)
