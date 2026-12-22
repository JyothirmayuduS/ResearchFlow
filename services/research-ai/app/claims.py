"""Scientific claim safeguards and research-gap framing (not novelty proof)."""

from __future__ import annotations

from typing import Any

from .doi_verify import classify_relevance
from .evidence import PaperEvidence, extract_paper_evidence
from .novelty import analyze_novelty_overlaps, render_novelty_overlaps
from .research_intent import ResearchIntent


WATER_SAFEGUARDS = (
    "## Scientific claim safeguards (water quality)\n"
    "- pH and turbidity alone do **not** establish biological or chemical contamination; "
    "treat them as physicochemical signals unless a pathogen or chemical assay is cited.\n"
    "- Distinguish **physicochemical anomaly detection** from **pathogen detection**.\n"
    "- Public tabular potability CSVs (e.g. Kaggle Water Potability) are not the same as "
    "temporal hostel-tank sensor logs with biofouling drift.\n"
    "- Calibration claims need a **reference measurement** (benchtop kit / certified probe). "
    "Do not invent one.\n"
    "- Coaching targets (F1, FAR, MAE) are **coaching**, not published standards, unless a "
    "paper states them.\n"
    "- Abstract-only numbers stay labeled abstract-only; never present them as full-text verified.\n"
    "- Do not treat MAE/R² for Water Quality Index (WQI) prediction as turbidity NTU sensor error."
)


def render_gap_validation(papers: list[dict[str, Any]], intent: ResearchIntent) -> str:
    """Separate direct / methodological / background prior work. Gaps are candidates only."""
    buckets: dict[str, list[str]] = {
        "direct": [],
        "methodological": [],
        "background": [],
        "irrelevant": [],
    }
    for paper in papers[:8]:
        if paper.get("topic_relevant") is False:
            continue
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        label = str(paper.get("relevance_class") or evidence.relevance_class or "")
        if label not in buckets:
            label = classify_relevance(paper, intent)
        title = str(paper.get("title") or "Untitled")[:90]
        doi = str(paper.get("doi") or "n/a")
        did = []
        if evidence.methods:
            did.append("methods: " + ", ".join(evidence.methods[:4]))
        if evidence.datasets:
            did.append("datasets: " + ", ".join(evidence.datasets[:2]))
        if evidence.results:
            sample = evidence.results[0]
            unit = f" {sample.unit}" if sample.unit else ""
            target = f" on {sample.prediction_target}" if sample.prediction_target else ""
            did.append(f"reported {sample.metric}={sample.value}{unit}{target} ({sample.method})")
        what = "; ".join(did) if did else "abstract does not state a numeric result — verify full text"
        buckets.setdefault(label, []).append(f"- {title} (DOI {doi}): {what}")

    lines = [
        "## Prior-work relation (candidate gaps only)",
        "These groupings are for comparison. They are **not** a confirmed novelty claim.",
    ]
    for key, heading in (
        ("direct", "Directly related"),
        ("methodological", "Methodologically related"),
        ("background", "Background literature"),
    ):
        rows = buckets.get(key) or []
        lines.append(f"### {heading}")
        if rows:
            lines.extend(rows)
        else:
            lines.append("- None classified in this retrieved pool.")
    lines.append(
        "Any proposed research gap must name which papers above support the comparison "
        "and what those papers actually measured. Do not present a gap as proven novelty."
    )
    overlaps = analyze_novelty_overlaps(papers, intent)
    overlap_block = render_novelty_overlaps(overlaps)
    if overlap_block:
        lines.append("")
        lines.append(overlap_block)
    return "\n".join(lines)


def water_intent(intent: ResearchIntent) -> bool:
    blob = " ".join(
        intent.search_terms
        + intent.sensors_or_technologies
        + [intent.problem_statement or "", intent.domain or ""]
    ).lower()
    return any(
        token in blob
        for token in ("water", "turbidity", "ph", "potability", "hostel", "drinking")
    )
