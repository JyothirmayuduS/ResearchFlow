"""Deterministic factual rendering after model revision."""

from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Any

from .claims import WATER_SAFEGUARDS, render_gap_validation, water_intent
from .datasets import (
    VERIFIED_PORTALS,
    WRIST_PPG_RECORDS,
    is_ppg_dataset_intent,
    render_verified_datasets,
    scrub_dataset_urls,
)
from .evidence import PaperEvidence, extract_paper_evidence, format_result_bullet
from .novelty import (
    analyze_novelty_overlaps,
    scrub_overlapping_novelty_claims,
)
from .research_intent import ResearchIntent, parse_research_intent

_TURN: ContextVar[dict[str, Any] | None] = ContextVar("researchflow_turn", default=None)

# Internal delimiters only — never leave these in student-visible output.
FACT_START = "[[researchflow-verified-facts]]"
FACT_END = "[[/researchflow-verified-facts]]"
# Legacy HTML comments from v14 that may still appear in revised prose.
_LEGACY_FACT_START = "<!-- researchflow-verified-facts -->"
_LEGACY_FACT_END = "<!-- /researchflow-verified-facts -->"

DATASET_URLS = tuple((entry.name, entry.url) for entry in VERIFIED_PORTALS)


def reset_turn() -> None:
    """Clear request-local retrieval state so retries cannot bleed topic."""
    _TURN.set(None)


def remember_intent(intent: ResearchIntent | None) -> None:
    current = dict(_TURN.get() or {})
    current["intent"] = intent
    current.setdefault("papers", [])
    _TURN.set(current)


def remember_papers(papers: list[dict[str, Any]] | None, query: str = "") -> None:
    current = dict(_TURN.get() or {})
    if current.get("intent") is None and query:
        current["intent"] = parse_research_intent(query)
    current["papers"] = list(papers or [])
    _TURN.set(current)


def current_turn() -> dict[str, Any] | None:
    return _TURN.get()


def _cell(value: str) -> str:
    return re.sub(r"[|\n]+", " ", value or "").strip()


def render_literature_table(papers: list[dict[str, Any]]) -> str:
    rows = [
        "| Paper | DOI | Year | Method | Metric | Value | Target | Dataset | Evidence | Quote |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    added = 0
    for paper in papers[:8]:
        if paper.get("topic_relevant") is False:
            continue
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        title = _cell(str(paper.get("title") or "Untitled"))[:80]
        doi = _cell(str(paper.get("doi") or "n/a"))
        year = _cell(str(paper.get("year") or ""))
        if evidence.results:
            for item in evidence.results[:4]:
                unit = f" {item.unit}" if item.unit else ""
                rows.append(
                    "| "
                    + " | ".join(
                        (
                            title,
                            doi,
                            year,
                            _cell(item.method or "unknown"),
                            _cell(item.metric),
                            _cell(f"{item.value}{unit}"),
                            _cell(item.prediction_target or "not stated"),
                            _cell(item.dataset or "not stated"),
                            _cell(f"{item.evidence_location}/{item.verification_status}"),
                            _cell(item.quote)[:90],
                        )
                    )
                    + " |"
                )
                added += 1
        else:
            method = _cell(", ".join(evidence.methods) or "unknown")
            rows.append(
                "| "
                + " | ".join(
                    (
                        title,
                        doi,
                        year,
                        method,
                        "n/a",
                        "verify full text",
                        "not stated",
                        "not stated",
                        "abstract/incomplete",
                        _cell(str(paper.get("abstract") or ""))[:90],
                    )
                )
                + " |"
            )
            added += 1
    if not added:
        return ""
    return (
        "## Verified literature (abstract-extracted; do not relabel metrics)\n\n"
        + "\n".join(rows)
    )


def render_citations(papers: list[dict[str, Any]]) -> str:
    lines = ["## Citations"]
    for paper in papers[:8]:
        if paper.get("topic_relevant") is False:
            continue
        title = _cell(str(paper.get("title") or "Untitled"))
        doi = str(paper.get("doi") or "").strip()
        year = str(paper.get("year") or "")
        if doi:
            lines.append(f"- {title} ({year}). https://doi.org/{doi}")
        else:
            lines.append(f"- {title} ({year})")
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def render_dataset_urls(intent: ResearchIntent) -> str:
    return render_verified_datasets(intent)


def render_timeline(intent: ResearchIntent) -> str:
    span = intent.timeline or "the requested period"
    return "\n".join(
        [
            "## Requested timeline",
            f"Plan the work across {span}.",
            "- First: fix the research question, inclusion criteria, and measurement protocol.",
            "- Next: collect or download the matching public data and record missing values.",
            "- Then: fit a simple baseline and one stronger model, and report the same metrics for both.",
            "- Last: compare against the retrieved papers and write what failed as well as what worked.",
        ]
    )


def render_evaluation(papers: list[dict[str, Any]]) -> str:
    lines = ["## Evaluation from retrieved abstracts"]
    any_row = False
    for paper in papers[:8]:
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        for item in evidence.results[:4]:
            lines.append(format_result_bullet(item))
            any_row = True
    if not any_row:
        lines.append(
            "- No abstract-stated numeric result was extracted. Verify the full text before quoting a number."
        )
    lines.append(
        "- Do not change metric names, values, units, or methods above. "
        "If a field is missing, say so — never infer NTU, pathogen status, or full-text verification."
    )
    return "\n".join(lines)


def build_fact_block(intent: ResearchIntent, papers: list[dict[str, Any]]) -> str:
    sections = set(intent.requested_sections)
    parts: list[str] = []
    relevant = [p for p in papers if p.get("topic_relevant") is not False]
    if relevant and sections.intersection(
        {"literature", "methods", "evaluation", "implement", "paper", "compare", "novelty"}
    ):
        table = render_literature_table(relevant)
        if table:
            parts.append(table)
        cites = render_citations(relevant)
        if cites:
            parts.append(cites)
        parts.append(render_gap_validation(relevant, intent))
    if relevant and "evaluation" in sections:
        parts.append(render_evaluation(relevant))
    if water_intent(intent) and sections.intersection(
        {"literature", "methods", "evaluation", "implement", "paper", "hardware"}
    ):
        parts.append(WATER_SAFEGUARDS)
    if "datasets" in sections:
        parts.append(render_dataset_urls(intent))
    if "timeline" in sections:
        parts.append(render_timeline(intent))
    if not parts:
        return ""
    body = "\n\n".join(parts)
    return f"{FACT_START}\n{body}\n{FACT_END}"


def _strip_fact_block(reply: str) -> str:
    """Remove an entire verified-fact block (markers and body)."""
    text = reply or ""
    for start, end in (
        (FACT_START, FACT_END),
        (_LEGACY_FACT_START, _LEGACY_FACT_END),
    ):
        text = re.sub(
            re.escape(start) + r".*?" + re.escape(end),
            "",
            text,
            flags=re.S,
        )
    text = re.sub(r"\[\[/?researchflow-verified-facts\]\]", "", text)
    text = re.sub(r"<!--\s*/?researchflow-verified-facts\s*-->", "", text)
    return text.strip()


def strip_fact_markers(reply: str) -> str:
    """Keep verified body text; remove only internal marker delimiters."""
    text = reply or ""
    for start, end in (
        (FACT_START, FACT_END),
        (_LEGACY_FACT_START, _LEGACY_FACT_END),
    ):
        text = re.sub(
            re.escape(start) + r"\s*(.*?)\s*" + re.escape(end),
            r"\1",
            text,
            flags=re.S,
        )
    text = re.sub(r"\[\[/?researchflow-verified-facts\]\]", "", text)
    text = re.sub(r"<!--\s*/?researchflow-verified-facts\s*-->", "", text)
    return text.strip()


def _facts_preserved(reply: str, papers: list[dict[str, Any]], intent: ResearchIntent) -> bool:
    text = reply or ""
    has_marker = FACT_START in text or _LEGACY_FACT_START in text
    if not has_marker:
        # Also accept unmarked verified sections when key fields are present.
        block = text
    else:
        if FACT_START in text:
            block = text.split(FACT_START, 1)[-1]
        else:
            block = text.split(_LEGACY_FACT_START, 1)[-1]
    for paper in papers[:8]:
        if paper.get("topic_relevant") is False:
            continue
        doi = str(paper.get("doi") or "").strip()
        if doi and doi not in block:
            return False
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        for item in evidence.results[:4]:
            if item.value not in block:
                return False
            if item.metric not in block:
                return False
            if item.method not in block:
                return False
    if "datasets" in intent.requested_sections:
        if is_ppg_dataset_intent(intent):
            needed = [r.url for r in WRIST_PPG_RECORDS if r.url][:2]
            for url in needed:
                if url not in block:
                    return False
        else:
            for entry in VERIFIED_PORTALS[:4]:
                if entry.url not in block:
                    return False
    if "timeline" in intent.requested_sections and "Requested timeline" not in block:
        return False
    return has_marker


def scrub_unsafe_evidence_claims(reply: str, papers: list[dict[str, Any]]) -> str:
    """Remove invented units / full-text claims that contradict abstract evidence."""
    text = reply or ""
    for paper in papers:
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        for item in evidence.results:
            if item.metric in {"MAE", "RMSE", "nRMSE", "R2"} and item.prediction_target:
                if "WQI" in item.prediction_target or "index" in item.prediction_target.lower():
                    text = re.sub(
                        rf"\b{re.escape(item.value)}\s*NTU\b",
                        f"{item.value} on {item.prediction_target} (unit not stated as NTU in abstract)",
                        text,
                        flags=re.I,
                    )
            if item.verification_status == "abstract_only":
                text = re.sub(
                    r"\bfull[- ]text verified\b",
                    "abstract-only (verify full text)",
                    text,
                    flags=re.I,
                )
    text = re.sub(
        r"\bnovelty is confirmed\b",
        "candidate gap only (not confirmed novelty)",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"(?<!\bnot )(?<!\bnot a )\bconfirmed novelty\b(?!\s+claim)",
        "candidate gap only (not confirmed novelty)",
        text,
        flags=re.I,
    )
    return text


def apply_deterministic_facts(
    reply: str,
    intent: ResearchIntent | None,
    papers: list[dict[str, Any]] | None,
) -> str:
    """Keep model coaching prose and restore verified facts when they changed."""
    text = reply or ""
    if intent is None:
        return strip_fact_markers(scrub_dataset_urls(text))
    papers = papers or []
    overlaps = analyze_novelty_overlaps(papers, intent, proposed_claim=text)
    text = scrub_overlapping_novelty_claims(text, overlaps)
    block = build_fact_block(intent, papers)
    if not block:
        cleaned = scrub_dataset_urls(strip_fact_markers(text), intent)
        return cleaned
    if _facts_preserved(text, papers, intent):
        return scrub_dataset_urls(
            scrub_unsafe_evidence_claims(strip_fact_markers(text), papers),
            intent,
        )
    prose = scrub_dataset_urls(
        scrub_unsafe_evidence_claims(_strip_fact_block(text), papers),
        intent,
    )
    merged = (prose + "\n\n" + block).strip()
    return strip_fact_markers(merged)
