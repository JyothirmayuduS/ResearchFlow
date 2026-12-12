"""Topic and DOI gates for retrieved papers. Never pad with off-topic hits."""

from __future__ import annotations

import re
from typing import Any

from .research_intent import ResearchIntent


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


def problem_needles(intent: ResearchIntent) -> set[str]:
    return _tokens(
        " ".join(
            intent.search_terms
            + intent.sensors_or_technologies
            + intent.methods_named
            + [intent.problem_statement or ""]
        )
    )


def topic_overlap(paper: dict[str, Any], intent: ResearchIntent) -> int:
    blob = _tokens(f"{paper.get('title') or ''} {paper.get('abstract') or ''}")
    needles = problem_needles(intent)
    if not needles or not blob:
        return 0
    return len(needles & blob)


def paper_passes_topic_gate(
    paper: dict[str, Any],
    intent: ResearchIntent,
    *,
    min_hits: int = 2,
) -> bool:
    """Require title/abstract overlap with the student's problem terms."""
    hits = topic_overlap(paper, intent)
    if hits >= min_hits:
        return True
    # Single strong sensor/modality hit is enough when the pool names that sensor.
    sensors = _tokens(" ".join(intent.sensors_or_technologies))
    blob = _tokens(f"{paper.get('title') or ''} {paper.get('abstract') or ''}")
    if sensors and (sensors & blob):
        return True
    return False


def has_stable_source_id(paper: dict[str, Any]) -> bool:
    doi = str(paper.get("doi") or "").strip()
    if doi and re.match(r"^10\.\d{4,9}/\S+", doi):
        return True
    source = str(paper.get("source_id") or paper.get("id") or paper.get("openalex_id") or "").strip()
    return bool(source)


def verify_paper(paper: dict[str, Any], intent: ResearchIntent) -> dict[str, Any]:
    """Attach verification fields. Preserve abstract and provider identifiers."""
    item = dict(paper)
    doi = str(item.get("doi") or "").strip()
    doi_ok = bool(doi and re.match(r"^10\.\d{4,9}/\S+", doi))
    relevant = paper_passes_topic_gate(item, intent)
    source_ok = has_stable_source_id(item)
    item["doi_verified"] = doi_ok
    item["topic_relevant"] = relevant
    item["source_id"] = doi or str(item.get("id") or item.get("title") or "")
    item["provider"] = str(item.get("source") or item.get("provider") or "")
    item["verification_status"] = (
        "verified"
        if doi_ok and relevant
        else "topic_rejected"
        if not relevant
        else "doi_missing"
        if not source_ok
        else "partial"
    )
    return item


def filter_verified_papers(
    papers: list[dict[str, Any]],
    intent: ResearchIntent,
) -> list[dict[str, Any]]:
    """Drop off-topic and sourceless hits. Do not pad to three."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for paper in papers:
        item = verify_paper(paper, intent)
        if not item.get("topic_relevant"):
            continue
        if not has_stable_source_id(item):
            continue
        key = (str(item.get("doi") or "").lower() or str(item.get("title") or "").lower())
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return kept
