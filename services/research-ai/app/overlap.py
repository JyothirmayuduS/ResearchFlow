"""Compare a candidate claim with retrieved paper content.

Novelty stays unverified unless the retrieved set is sufficient and no overlap
class explains the claim. A retrieval miss is not evidence of novelty.
"""

from __future__ import annotations

import re
from typing import Any

from .datasets import escape_retrieved_markdown

_LABELS = (
    "direct_overlap",
    "partial_overlap",
    "methodological_similarity",
    "counter_evidence",
    "candidate_gap",
    "unverified",
)


def _tokens(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "during", "using",
        "into", "than", "then", "were", "was", "are", "a", "an", "of", "to", "in",
        "on", "by", "or", "as", "is", "be",
    }
    return {word for word in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if word not in stop}


def _paper_blob(paper: dict[str, Any]) -> str:
    return f"{paper.get('title') or ''} {paper.get('abstract') or ''}"


def classify_literature_overlap(claim: str, papers: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Label one claim against retrieved titles and abstracts."""
    papers = [paper for paper in (papers or []) if _paper_blob(paper).strip()]
    claim_tokens = _tokens(claim)
    if not claim_tokens or not papers:
        return {
            "label": "unverified",
            "novelty_verified": False,
            "evidence": [],
            "reason": "No retrieved title or abstract was available to check the claim.",
        }

    scored: list[tuple[float, dict[str, Any], set[str]]] = []
    for paper in papers:
        blob_tokens = _tokens(_paper_blob(paper))
        if not blob_tokens:
            continue
        overlap = claim_tokens & blob_tokens
        score = len(overlap) / max(len(claim_tokens), 1)
        scored.append((score, paper, overlap))
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_paper, best_overlap = scored[0]
    checked = scored[:3]
    claim_low = claim.lower()
    blob_low = _paper_blob(best_paper).lower()

    negated_claim = bool(re.search(r"\b(?:fails?|does not|cannot|inaccurate)\b", blob_low))
    positive_claim = bool(re.search(r"\b(?:accurate|remains accurate|works)\b", claim_low))
    method_words = {"filter", "filtering", "adaptive"}
    method_overlap = best_overlap & method_words

    if positive_claim and negated_claim and best_score >= 0.25:
        label = "counter_evidence"
        reason = (
            "A retrieved title or abstract appears to report a different outcome. "
            "This preliminary reading is not a verified contradiction."
        )
    elif best_score >= 0.72:
        label = "direct_overlap"
        reason = (
            "A retrieved title or abstract appears to restate this claim. "
            "This preliminary similarity is not a verified overlap."
        )
    elif best_score >= 0.4:
        label = "partial_overlap"
        reason = (
            "A retrieved title or abstract shares part of this claim. "
            "This preliminary similarity is not a confirmed task match."
        )
    elif method_overlap and best_score < 0.4:
        label = "methodological_similarity"
        reason = (
            "A retrieved title or abstract uses related method words on a different task. "
            "This preliminary similarity is not methodological equivalence."
        )
    elif best_score < 0.4:
        label = "candidate_gap"
        reason = (
            "Retrieved titles and abstracts do not state this claim. "
            "That is not evidence that the idea is new."
        )
    else:
        label = "partial_overlap"
        reason = (
            "Retrieved titles and abstracts share part of the claim. "
            "This preliminary similarity is not a verified overlap."
        )

    return {
        "label": label,
        "novelty_verified": False,
        "evidence": [
            {
                "title": paper.get("title"),
                "doi": paper.get("doi") or paper.get("id"),
                "overlap": sorted(overlap),
                "score": round(score, 3),
            }
            for score, paper, overlap in checked
        ],
        "reason": reason,
    }


def render_overlap_section(claim: str, papers: list[dict[str, Any]] | None) -> str:
    result = classify_literature_overlap(claim, papers)
    label = result["label"].replace("_", " ")
    lines = [
        "## Literature overlap",
        "Titles and abstracts support only a preliminary similarity assessment.",
        f"Overlap class: {label}.",
        result["reason"],
        "Novelty remains unverified. A candidate gap is not evidence that the idea is new.",
    ]
    for item in result["evidence"]:
        title = escape_retrieved_markdown(item.get("title") or "Untitled")
        doi = escape_retrieved_markdown(item.get("doi") or "no DOI")
        lines.append(f"- Checked against: {title} ({doi})")
    return "\n".join(lines)
