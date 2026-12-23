"""Universal technical compatibility, dataset-to-task fit, and feasibility intelligence.

Domain-free structured contracts and deterministic checks covering:
- Mutual compatibility across algorithms, libraries, frameworks, hardware,
  datasets, execution environments, and deployment targets.
- Dataset-to-task compatibility (target variables, input modalities,
  measurement conditions, reference labels, licensing, deployment gap).
- Realistic feasibility evaluation (skills, budget, hardware, compute,
  timeline, data access, hidden dependencies, estimated costs/timelines).

Never relies on closed domain lists or hardcoded technology pairings.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

CompatibilityStatus = Literal[
    "natively_supported",
    "requires_customization",
    "experimental_unverified",
    "unsupported",
    "infeasible",
]


class CompatibilityItem(BaseModel):
    component_a: str
    component_b: str
    status: CompatibilityStatus
    rationale: str
    verification_needed: str = ""
    fallback_alternative: str = ""


class DatasetTaskCompatibility(BaseModel):
    dataset_name: str
    target_match: str = "unverified"
    modality_match: str = "unverified"
    measurement_condition_match: str = "unverified"
    label_reference_match: str = "unverified"
    accessibility_and_license: str = "unverified"
    deployment_gap: str = "unverified"
    overall_status: CompatibilityStatus = "experimental_unverified"
    limitations: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)


class FeasibilityAssessment(BaseModel):
    skills_fit: str = "unverified"
    budget_fit: str = "unverified"
    hardware_and_compute_fit: str = "unverified"
    timeline_fit: str = "unverified"
    data_access_fit: str = "unverified"
    hidden_dependencies: list[str] = Field(default_factory=list)
    estimated_cost_note: str = "estimate only — verify current local pricing"
    estimated_timeline_note: str = "estimate only — depends on data availability and blockers"
    overall_feasibility: Literal["feasible", "feasible_with_risks", "infeasible", "unknown"] = "unknown"


# --- Deterministic technical reasoning overclaim checks (zero extra LLM calls) ---

# 1. Assuming exporting a model automatically guarantees target deployment.
_EXPORT_DEPLOYMENT_OVERCLAIM_RE = re.compile(
    r"\b(?:export(?:ing)?\s+(?:the\s+model\s+|it\s+)?to\s+[A-Za-z0-9._+/ -]{2,30}\s+"
    r"(?:guarantees?|automatically\s+enables?|ensures?\s+seamless|works?\s+out\s+of\s+the\s+box\s+(?:on|for))\s+deploy(?:ment|ing)?)"
    r"|\b(?:deploy(?:s|ing)?\s+seamlessly\s+(?:on|to)\s+any\s+(?:device|hardware|platform|microcontroller))\b",
    re.I,
)
_COMPAT_CAVEAT_RE = re.compile(
    r"\b(?:operator\s+support|quantiz|memory|ram|flash|latency|verify|check\s+compatibility|unsupported|may\s+require\s+custom|requires\s+customization)\b",
    re.I,
)

# 2. Presenting estimated costs or completion timelines as guaranteed facts.
_COST_TIMELINE_GUARANTEE_RE = re.compile(
    r"\b(?:guaranteed?\s+to\s+(?:finish|complete|build|deploy)\s+in\s+\d+\s+(?:days?|weeks?|months?))"
    r"|\b(?:costs?\s+exactly\s+(?:\$|₹|€|£|rs\.?|usd|inr)\s*\d)",
    re.I,
)
_ESTIMATE_CAVEAT_RE = re.compile(r"\b(?:estimate|approximate|approx\.?|roughly|typically|depends\s+on|excluding\s+shipping)\b", re.I)

# 3. Treating technology combination alone as verified novelty.
_TECH_COMBO_NOVELTY_RE = re.compile(
    r"\b(?:combining\s+[A-Za-z0-9+._-]{2,24}\s+(?:and|with|\+)\s+[A-Za-z0-9+._-]{2,24}\s+"
    r"(?:makes\s+(?:it|this)\s+novel|is\s+(?:inherently\s+)?novel|guarantees?\s+novelty|proves?\s+uniqueness))\b",
    re.I,
)


def run_technical_reasoning_checks(reply: str) -> tuple[list[dict[str, str]], dict[str, bool]]:
    """Domain-free checks for deployment overclaims, cost/time guarantees, and combo novelty."""
    text = reply or ""
    issues: list[dict[str, str]] = []
    checks: dict[str, bool] = {}

    # 1. Export != guaranteed deployment.
    hit_deploy = False
    for m in _EXPORT_DEPLOYMENT_OVERCLAIM_RE.finditer(text):
        window = text[max(0, m.start() - 60) : min(len(text), m.end() + 140)]
        if not _COMPAT_CAVEAT_RE.search(window):
            hit_deploy = True
            break
    checks["deployment_compatibility_realism"] = not hit_deploy
    if hit_deploy:
        issues.append(
            {
                "code": "deployment_compatibility_overclaim",
                "severity": "major",
                "message": "Reply implies exporting or deploying a model works seamlessly without verifying target runtime/operator/resource compatibility.",
                "repair_hint": (
                    "Distinguish natively supported, requires customization, experimental/unverified, "
                    "unsupported, and infeasible compatibility. Check runtime operator support, memory, and latency."
                ),
            }
        )

    # 2. Cost/timeline estimates presented as guaranteed facts.
    hit_cost_time = False
    for m in _COST_TIMELINE_GUARANTEE_RE.finditer(text):
        window = text[max(0, m.start() - 40) : min(len(text), m.end() + 100)]
        if not _ESTIMATE_CAVEAT_RE.search(window):
            hit_cost_time = True
            break
    checks["cost_timeline_uncertainty"] = not hit_cost_time
    if hit_cost_time:
        issues.append(
            {
                "code": "unqualified_cost_or_timeline_claim",
                "severity": "minor",
                "message": "Reply states an exact cost or guaranteed completion timeline as fact rather than an estimate.",
                "repair_hint": "Label all cost and timeline figures explicitly as estimates subject to local pricing, data access, and blockers.",
            }
        )

    # 3. Technology combination alone claimed as novelty.
    hit_combo = bool(_TECH_COMBO_NOVELTY_RE.search(text))
    checks["novelty_not_mere_combination"] = not hit_combo
    if hit_combo:
        issues.append(
            {
                "code": "combination_novelty_fallacy",
                "severity": "major",
                "message": "Reply treats merely combining two technologies as proof of research novelty.",
                "repair_hint": (
                    "Distinguish existing technique, proposed combination, testable research hypothesis, "
                    "and verified research contribution (requires literature evidence)."
                ),
            }
        )

    return issues, checks


def technical_reasoning_prompt_guidance(
    *,
    needs_compatibility: bool,
    needs_dataset_fit: bool,
    needs_feasibility: bool,
) -> str:
    """Return compact, domain-free reasoning rules only when relevant to the turn."""
    parts: list[str] = []
    if needs_compatibility:
        parts.append(
            "TECHNICAL COMPATIBILITY CHECK (universal — verify, do not assume):\n"
            "- Evaluate mutual compatibility across algorithms, libraries/frameworks, hardware, "
            "execution environments, and deployment targets.\n"
            "- Explicitly classify each critical dependency as: natively supported | requires customization | "
            "experimental/unverified | unsupported | infeasible.\n"
            "- Never assume exporting a model guarantees deployment, or that one library supports an "
            "algorithm/operator merely because similar algorithms are supported."
        )
    if needs_dataset_fit:
        parts.append(
            "DATASET-TO-TASK COMPATIBILITY:\n"
            "- A dataset in the same broad domain is NOT automatically suitable.\n"
            "- Check alignment on: target variable, input modality, measurement/collection conditions, "
            "reference labels, access/licensing, and real-world deployment gap. "
            "Explicitly flag mismatches and suggest alternatives or caveats."
        )
    if needs_feasibility:
        parts.append(
            "FEASIBILITY & CONTRIBUTION HONESTY:\n"
            "- Weigh skills, budget, hardware/compute, timeline, data access, hidden dependencies, "
            "and validation effort.\n"
            "- Label ALL cost and timeline figures as *estimates*, never guaranteed facts.\n"
            "- Distinguish: (1) existing technique, (2) proposed combination, (3) testable research "
            "hypothesis, and (4) verified research contribution."
        )
    return "\n\n".join(parts)
