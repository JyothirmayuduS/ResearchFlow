"""Relevance ranking. Completeness is a separate field and only a tie-break."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from .evidence import PaperEvidence, evidence_completeness, extract_paper_evidence
from .research_intent import ResearchIntent


class RankingWeights(BaseModel):
    problem: float = 3.0
    methods: float = 1.2
    datasets: float = 1.0
    research_questions: float = 1.0
    evidence_quality: float = 0.4
    recency: float = 0.6
    citations: float = 0.3


DEFAULT_WEIGHTS = RankingWeights()


def _fold(text: str) -> str:
    """Normalize spelling so the same interference is one token."""
    low = (text or "").lower()
    low = low.replace("artefacts", "artifacts").replace("artefact", "artifact")
    low = low.replace("photoplethysmography", "ppg").replace("photoplethysmographic", "ppg")
    return low


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{3,}", _fold(text))}


def _interference_coverage(blob: str, intent: ResearchIntent) -> float:
    """Reward papers that address the interference named in the question."""
    asked = _fold(
        " ".join(intent.search_terms + intent.research_questions + [intent.problem_statement or ""])
    )
    if "artifact" not in asked and "motion" not in asked:
        return 0.0
    found = _fold(blob)
    if "motion" in found and "artifact" in found:
        return 1.0
    if "motion" in found or "artifact" in found:
        return 0.35
    return 0.0


def _overlap(needles: set[str], haystack: set[str]) -> float:
    if not needles or not haystack:
        return 0.0
    hit = len(needles & haystack)
    return hit / max(len(needles), 1)


def _modality_penalty(blob: str, intent: ResearchIntent) -> float:
    """Hard cross-topic penalties so rank_papers does not discard them."""
    low = blob.lower()
    terms = " ".join(intent.search_terms + intent.sensors_or_technologies).lower()
    penalty = 0.0
    soil_ask = any(k in terms for k in ("soil", "vwc", "gravimetric", "capacitive"))
    air_ask = any(k in terms for k in ("pm2.5", "pm10", "air quality", "plantower"))
    water_ask = any(k in terms for k in ("water", "turbidity", "ph", "dissolved"))
    ppg_ask = any(k in terms for k in ("ppg", "heart rate", "heart-rate"))
    if not soil_ask and ("soil moisture" in low or "soil water content" in low):
        penalty += 4.0
    if not air_ask and ("pm2.5" in low or "air quality" in low):
        penalty += 4.0
    if water_ask and ("circumpolar" in low or "arctic health" in low):
        penalty += 5.0
    if ppg_ask and not any(k in low for k in ("ppg", "photoplethysm", "heart rate", "wearable")):
        penalty += 3.0
    return penalty


def score_paper(
    paper: dict[str, Any],
    intent: ResearchIntent,
    evidence: PaperEvidence | None = None,
    weights: RankingWeights | None = None,
) -> dict[str, float]:
    weights = weights or DEFAULT_WEIGHTS
    evidence = evidence or extract_paper_evidence(paper)
    blob = f"{paper.get('title') or ''} {paper.get('abstract') or ''}"
    hay = _tokens(blob)
    problem = _overlap(_tokens(" ".join(intent.search_terms)), hay)
    method_needles = _tokens(" ".join(intent.methods_named + intent.sensors_or_technologies))
    methods = _overlap(method_needles, hay) if method_needles else 0.0
    dataset_needles = _tokens(" ".join(intent.dataset_requirements) + " dataset")
    datasets = _overlap(dataset_needles, hay)
    questions = _overlap(_tokens(" ".join(intent.research_questions)), hay)
    # Abstract presence only — do not boost by extracted metric count.
    quality = 1.0 if paper.get("abstract") else 0.2
    try:
        year = int(paper.get("year") or 0)
    except (TypeError, ValueError):
        year = 0
    recency = 0.0
    if year:
        recency = max(0.0, min(1.0, (year - 2010) / 16))
    try:
        cited = float(paper.get("cited_by") or paper.get("cited_by_count") or 0)
    except (TypeError, ValueError):
        cited = 0.0
    citations = min(1.0, cited / 200.0)
    title_hay = _tokens(str(paper.get("title") or ""))
    title_overlap = _overlap(_tokens(" ".join(intent.search_terms)), title_hay)
    question_overlap = _overlap(_tokens(" ".join(intent.research_questions)), title_hay | hay)
    relevance = (
        weights.problem * problem
        + weights.methods * methods
        + weights.datasets * datasets
        + weights.research_questions * max(questions, question_overlap)
        + weights.evidence_quality * quality
        + weights.recency * recency
        + weights.citations * citations
        + 1.4 * title_overlap
        + 1.3 * _interference_coverage(blob, intent)
        - _modality_penalty(blob, intent)
    )
    from .doi_verify import classify_relevance

    label = classify_relevance(paper, intent)
    if label != "direct":
        relevance -= 1.6
    from .doi_verify import _target_mismatch

    if _target_mismatch(paper, intent):
        relevance -= 2.4
    return {
        "relevance": round(relevance, 4),
        "evidence_completeness": round(evidence_completeness(evidence), 4),
        "recency": round(recency, 4),
    }


def rank_papers(
    papers: list[dict[str, Any]],
    intent: ResearchIntent,
    weights: RankingWeights | None = None,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for paper in papers:
        item = dict(paper)
        evidence = extract_paper_evidence(item)
        scores = score_paper(item, intent, evidence, weights)
        item["relevance"] = scores["relevance"]
        item["evidence_completeness"] = scores["evidence_completeness"]
        item["_evidence"] = evidence
        item["_metrics"] = evidence.results
        scored.append(item)
    scored.sort(
        key=lambda row: (
            -float(row.get("relevance") or 0),
            -float(row.get("evidence_completeness") or 0),
            -int(row.get("year") or 0),
        )
    )
    return scored
