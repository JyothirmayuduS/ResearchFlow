"""Deterministic factual rendering after model revision."""

from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Any

from .datasets import (
    VERIFIED_PORTALS,
    render_verified_datasets,
    scrub_dataset_urls,
)
from .evidence import PaperEvidence, extract_paper_evidence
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
        "| Paper | DOI | Year | Method | Metric | Value | Quote |",
        "| --- | --- | --- | --- | --- | --- | --- |",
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
        for item in evidence.results[:3]:
            unit = f" {item.unit}" if item.unit else ""
            lines.append(
                f"- {item.metric} = {item.value}{unit}; method: {item.method}; source: {item.source_id}"
            )
            any_row = True
    if not any_row:
        lines.append(
            "- No abstract-stated numeric result was extracted. Verify the full text before quoting a number."
        )
    return "\n".join(lines)


def build_fact_block(intent: ResearchIntent, papers: list[dict[str, Any]]) -> str:
    sections = set(intent.requested_sections)
    parts: list[str] = []
    relevant = [p for p in papers if p.get("topic_relevant") is not False]
    if relevant and sections.intersection(
        {"literature", "methods", "evaluation", "implement", "paper", "compare"}
    ):
        table = render_literature_table(relevant)
        if table:
            parts.append(table)
        cites = render_citations(relevant)
        if cites:
            parts.append(cites)
    if relevant and "evaluation" in sections:
        parts.append(render_evaluation(relevant))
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
        for entry in VERIFIED_PORTALS[:4]:
            if entry.url not in block:
                return False
    if "timeline" in intent.requested_sections and "Requested timeline" not in block:
        return False
    return has_marker


def _asks_for_human_collection(intent: ResearchIntent) -> bool:
    joined = " ".join(intent.dataset_requirements).lower()
    return "student-collected" in joined


def _forbids_unverified_novelty(intent: ResearchIntent) -> bool:
    blob = f"{intent.problem_statement} {intent.user_intent}".lower()
    return "unverified novelty" in blob or "without claiming unverified" in blob


def _reconcile_source_years(text: str, papers: list[dict[str, Any]]) -> str:
    """Citation years come from the retrieved record, not from a guessed year."""
    lines = []
    for line in (text or "").splitlines():
        updated = line
        for paper in papers:
            doi = str(paper.get("doi") or "").strip()
            year = str(paper.get("year") or "").strip()
            if not doi or not year or doi not in updated:
                continue
            protected = updated.replace(doi, "@@DOI@@")
            protected = re.sub(r"\((?:19|20)\d{2}\)", f"({year})", protected)
            protected = re.sub(r"\|\s*(?:19|20)\d{2}\s*\|", f"| {year} |", protected)
            updated = protected.replace("@@DOI@@", doi)
        lines.append(updated)
    return "\n".join(lines)


def _student_report_present(text: str) -> bool:
    return any(
        marker in (text or "")
        for marker in ("## Closely Related", "## Research Problem", "## Methods Comparison")
    )


def _drop_second_literature_dump(text: str) -> str:
    """A finished student report must not be followed by a second evidence dump."""
    if not _student_report_present(text):
        return text
    cleaned = re.sub(
        r"(?ms)^## (?:Verified literature|Citations|Evaluation from retrieved abstracts)\n.*?(?=^## |\Z)",
        "",
        text or "",
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _enforce_report_contract(
    text: str,
    intent: ResearchIntent,
    papers: list[dict[str, Any]],
) -> str:
    """Correct reply defects the saved PPG failure showed, without inventing evidence."""
    out = _reconcile_source_years(text, papers)
    out = _drop_second_literature_dump(out)
    if _forbids_unverified_novelty(intent):
        out = re.sub(
            r"(?im)^(?:###\s*Contribution Statement\s*\n+)?We propose .+$",
            "Any candidate gap stays unverified until it is checked against the retrieved papers.",
            out,
        )
        if "unverified" not in out.lower():
            out = out.rstrip() + "\n\nNovelty remains unverified until overlap with retrieved papers is checked."
    if not _asks_for_human_collection(intent):
        out = re.sub(
            r"(?im)^.*\bRecord at least \d+ subjects\b.*$",
            "Start with public recordings. Do not require new human collection unless the student asked for it and ethics review allows it.",
            out,
        )
    if (
        intent.research_questions
        and "research question" not in out.lower()
        and out.count("## ") >= 2
    ):
        out = f"Research question: {intent.research_questions[0]}\n\n{out}"
    return out.strip()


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
    block = build_fact_block(intent, papers)
    if not block:
        cleaned = scrub_dataset_urls(strip_fact_markers(text), intent)
        return _enforce_report_contract(cleaned, intent, papers)
    if _facts_preserved(text, papers, intent):
        return _enforce_report_contract(
            scrub_dataset_urls(strip_fact_markers(text), intent),
            intent,
            papers,
        )
    prose = scrub_dataset_urls(_strip_fact_block(text), intent)
    reply_has_table = bool(re.search(r"(?m)^\|.+\|$", text)) or FACT_START in text or _LEGACY_FACT_START in text
    if not reply_has_table or _student_report_present(prose):
        # Keep one student-facing report. Do not append a second literature dump
        # onto ordinary coaching prose or onto a report that already has its own table.
        extras: list[str] = []
        if "datasets" in intent.requested_sections and "Dataset sources" not in prose:
            extras.append(render_dataset_urls(intent))
        if "timeline" in intent.requested_sections and "Requested timeline" not in prose:
            extras.append(render_timeline(intent))
        merged = (prose + ("\n\n" + "\n\n".join(extras) if extras else "")).strip()
        return _enforce_report_contract(strip_fact_markers(merged), intent, papers)
    merged = (prose + "\n\n" + block).strip()
    return _enforce_report_contract(strip_fact_markers(merged), intent, papers)
