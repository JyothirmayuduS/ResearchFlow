"""Deterministic factual rendering after model revision."""

from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Any

from .evidence import PaperEvidence, extract_paper_evidence
from .research_intent import ResearchIntent, parse_research_intent

_TURN: ContextVar[dict[str, Any] | None] = ContextVar("researchflow_turn", default=None)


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

FACT_START = "<!-- researchflow-verified-facts -->"
FACT_END = "<!-- /researchflow-verified-facts -->"

DATASET_URLS = (
    ("Kaggle", "https://www.kaggle.com/datasets"),
    ("UCI Machine Learning Repository", "https://archive.ics.uci.edu"),
    ("Figshare", "https://figshare.com"),
    ("Zenodo", "https://zenodo.org"),
    ("IEEE DataPort", "https://ieee-dataport.org"),
    ("Papers with Code", "https://paperswithcode.com/datasets"),
)


def _cell(value: str) -> str:
    return re.sub(r"[|\n]+", " ", value or "").strip()


def render_literature_table(papers: list[dict[str, Any]]) -> str:
    rows = [
        "| Paper | DOI | Year | Method | Metric | Value | Quote |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    added = 0
    for paper in papers[:8]:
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
                            _cell(item.quote)[:90],
                        )
                    )
                    + " |"
                )
                added += 1
        else:
            method = _cell(", ".join(evidence.methods) or "unknown")
            rows.append(
                f"| {title} | {doi} | {year} | {method} | n/a | verify full text | {_cell(str(paper.get('abstract') or ''))[:90]} |"
            )
            added += 1
    if not added:
        return ""
    return "## Verified literature\n\n" + "\n".join(rows)


def render_citations(papers: list[dict[str, Any]]) -> str:
    lines = ["## Citations"]
    for paper in papers[:8]:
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
    lines = [
        "## Dataset sources",
        "Search these portals with the problem terms, and cite the exact record you use.",
    ]
    terms = " ".join(intent.search_terms[:6]) or intent.problem_statement[:80]
    lines.append(f"Suggested search terms: {terms}")
    for name, url in DATASET_URLS:
        lines.append(f"- {name}: {url}")
    return "\n".join(lines)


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
        for item in evidence.results[:3]:
            unit = f" {item.unit}" if item.unit else ""
            lines.append(
                f"- {item.metric} = {item.value}{unit}; method: {item.method}; source: {item.source_id}"
            )
            any_row = True
    if not any_row:
        lines.append("- No abstract-stated numeric result was extracted. Verify the full text before quoting a number.")
    return "\n".join(lines)


def build_fact_block(intent: ResearchIntent, papers: list[dict[str, Any]]) -> str:
    sections = set(intent.requested_sections)
    parts: list[str] = []
    if papers and sections.intersection({"literature", "methods", "evaluation", "implement", "paper", "compare"}):
        table = render_literature_table(papers)
        if table:
            parts.append(table)
        cites = render_citations(papers)
        if cites:
            parts.append(cites)
    if papers and "evaluation" in sections:
        parts.append(render_evaluation(papers))
    if "datasets" in sections:
        parts.append(render_dataset_urls(intent))
    if "timeline" in sections:
        parts.append(render_timeline(intent))
    if not parts:
        return ""
    body = "\n\n".join(parts)
    return f"{FACT_START}\n{body}\n{FACT_END}"


def _strip_fact_block(reply: str) -> str:
    return re.sub(
        re.escape(FACT_START) + r".*?" + re.escape(FACT_END),
        "",
        reply or "",
        flags=re.S,
    ).strip()


def _facts_preserved(reply: str, papers: list[dict[str, Any]], intent: ResearchIntent) -> bool:
    if FACT_START not in (reply or ""):
        return False
    block = reply.split(FACT_START, 1)[-1]
    for paper in papers[:8]:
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
        for _name, url in DATASET_URLS:
            if url not in block:
                return False
    if "timeline" in intent.requested_sections and "Requested timeline" not in block:
        return False
    return True


def apply_deterministic_facts(
    reply: str,
    intent: ResearchIntent | None,
    papers: list[dict[str, Any]] | None,
) -> str:
    """Keep model coaching prose and restore verified facts when they changed."""
    text = reply or ""
    if intent is None:
        return text
    papers = papers or []
    block = build_fact_block(intent, papers)
    if not block:
        return text
    if _facts_preserved(text, papers, intent):
        return text
    prose = _strip_fact_block(text)
    return (prose + "\n\n" + block).strip()
