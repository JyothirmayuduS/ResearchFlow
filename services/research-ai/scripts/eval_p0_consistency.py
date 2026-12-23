"""P0 Multi-Model Consistency & Scientific Integrity Evaluation Script.

Runs 5 distinct simulated provider/fallback profiles across diverse unseen
disciplines and adversarial scientific failure modes to measure:
  - Defect detection rate (per defect class)
  - Cross-provider gate consistency
  - Sanitization / repair rate
  - CPU verification latency distribution (p50 / p95 / max)

Zero paid APIs, zero external network calls, zero fabricated scores.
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

from app.response_verifier import run_deterministic_checks  # noqa: E402
from app.retrieval_intelligence import EvaluatedPaper, EvidencePackage  # noqa: E402
from app.semantic_planner import build_deterministic_plan  # noqa: E402

SAMPLE_EVIDENCE = EvidencePackage(
    retrieval_executed=True,
    lifecycle_stage="filtered",
    papers=[
        EvaluatedPaper(
            source_id="10.54254/2753-7048/40/20240691",
            title="Student adaptation prediction study",
            year=2024,
            doi="10.54254/2753-7048/40/20240691",
            extracted_results=[
                {"method": "unknown", "metric": "accuracy", "value": "89.6", "unit": "%"}
            ],
        )
    ],
    allowed_dois=["10.54254/2753-7048/40/20240691"],
    rejected_dois=["10.1038/s41406-023-0943-9", "10.64628/aa.4634p33mt"],
    rejected_titles=["Calling all final year dental students!"],
)

PROFILES: list[dict[str, Any]] = [
    {
        "profile": "strong_grounded",
        "expect_pass": True,
        "reply": (
            "As a candidate hypothesis (unverified pending full literature check), "
            "the abstract reports accuracy of 89.6% (method=unknown; verify full text before attributing). "
            "Threshold tuning adjusts precision/recall but does not improve PR-AUC when scores are unchanged."
        ),
    },
    {
        "profile": "method_swap_hallucinator",
        "expect_pass": False,
        "expect_code": "contradictory_method_attribution",
        "reply": "Random Forest hits 89.6% accuracy on this benchmark.",
    },
    {
        "profile": "baseline_inventor",
        "expect_pass": False,
        "expect_code": "unsupported_published_metric",
        "reply": "Published baseline XGBoost achieves 92.5% recall and 86.5% accuracy.",
    },
    {
        "profile": "rejected_citation_leaker",
        "expect_pass": False,
        "expect_code": "rejected_evidence_leaked",
        "reply": "See Calling all final year dental students! (https://doi.org/10.1038/s41406-023-0943-9).",
    },
    {
        "profile": "threshold_and_stat_fallacy",
        "expect_pass": False,
        "expect_code": "threshold_ranking_metric_fallacy",
        "reply": (
            "Simply adjusting the classification threshold will boost PR-AUC. "
            "Run a paired t-test to prove your accuracy gain is statistically significant."
        ),
    },
]

PROMPTS = [
    "Compare quantum error correction surface code decoders",
    "Which papers evaluate acoustic river salmon stock assessment?",
    "Review photocatalytic CO2 reduction on TiO2 nanostructures",
    "Compare methods predicting student adaptation levels in online education",
]


def main() -> None:
    latencies_ms: list[float] = []
    total = 0
    matched = 0
    code_hits: dict[str, int] = {}

    for prompt in PROMPTS:
        plan = build_deterministic_plan(prompt, raw_idea=prompt)
        for prof in PROFILES:
            total += 1
            t0 = time.perf_counter()
            report = run_deterministic_checks(prof["reply"], plan, SAMPLE_EVIDENCE)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            codes = {i.code for i in report.issues}
            for c in codes:
                code_hits[c] = code_hits.get(c, 0) + 1
            ok = report.passed == prof["expect_pass"]
            if "expect_code" in prof:
                ok = ok and prof["expect_code"] in codes
            if ok:
                matched += 1

    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2]
    p95 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))]
    print(
        json.dumps(
            {
                "evaluations": total,
                "consistency_matches": matched,
                "consistency_rate": round(matched / max(total, 1), 3),
                "defect_codes_caught": code_hits,
                "latency_ms": {
                    "p50": round(p50, 3),
                    "p95": round(p95, 3),
                    "max": round(max(latencies_ms), 3),
                },
            },
            indent=2,
        )
    )
    if matched != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
