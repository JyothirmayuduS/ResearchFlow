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


def remember_papers(
    papers: list[dict[str, Any]] | None,
    query: str = "",
    *,
    rejected_dois: list[str] | None = None,
    allowed_dois: list[str] | None = None,
) -> None:
    current = dict(_TURN.get() or {})
    if current.get("intent") is None and query:
        current["intent"] = parse_research_intent(query)
    current["papers"] = list(papers or [])
    if rejected_dois is not None:
        current["rejected_dois"] = {
            _norm_doi_for_gate(d) for d in rejected_dois if str(d or "").strip()
        }
    if allowed_dois is not None:
        current["allowed_dois"] = {
            _norm_doi_for_gate(d) for d in allowed_dois if str(d or "").strip()
        }
    _TURN.set(current)


def _norm_doi_for_gate(doi: str | None) -> str:
    raw = str(doi or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw, flags=re.I)
    return raw.strip().rstrip("/").lower()


def _is_paper_accepted(
    paper: dict[str, Any],
    *,
    rejected_dois: set[str] | None = None,
    allowed_dois: set[str] | None = None,
) -> bool:
    """Fail-closed evidence lifecycle gate for rendering.

    Rejected, irrelevant, or non-allowlisted papers must NEVER reappear in
    Verified literature, Citations, or Evaluation sections.
    """
    if not isinstance(paper, dict):
        return False
    if paper.get("topic_relevant") is False:
        return False
    if str(paper.get("evidence_status") or "").lower() == "rejected":
        return False
    if str(paper.get("verification_status") or "").lower() in (
        "topic_rejected",
        "rejected",
        "source_missing",
    ):
        return False
    if str(paper.get("relevance_type") or "").lower() == "irrelevant":
        return False
    if str(paper.get("relevance_class") or "").lower() == "irrelevant":
        return False
    doi = _norm_doi_for_gate(paper.get("doi"))
    if doi and rejected_dois and doi in rejected_dois:
        return False
    # If an explicit allowed_dois allowlist was recorded for this turn, enforce it.
    if allowed_dois is not None and doi and doi not in allowed_dois:
        return False
    return True


def current_turn() -> dict[str, Any] | None:
    return _TURN.get()


def _cell(value: str) -> str:
    return re.sub(r"[|\n]+", " ", value or "").strip()


def render_literature_table(
    papers: list[dict[str, Any]],
    *,
    rejected_dois: set[str] | None = None,
    allowed_dois: set[str] | None = None,
) -> str:
    strict = any(p.get("publication_status") == "catalog_confirmed_published" for p in papers)
    rows = [
        "| Paper | DOI | Year | Method | Metric | Value | Quote |" + (" Relevance | Evidence |" if strict else ""),
        "| --- | --- | --- | --- | --- | --- | --- |" + (" --- | --- |" if strict else ""),
    ]
    added = 0
    for paper in papers[:8]:
        if not _is_paper_accepted(paper, rejected_dois=rejected_dois, allowed_dois=allowed_dois):
            continue
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        title = _cell(str(paper.get("title") or "Untitled"))[:80]
        doi = _cell(str(paper.get("doi") or "n/a"))
        year = _cell(str(paper.get("year") or ""))
        suffix = (
            f" {_cell(str(paper.get('relevance_type') or paper.get('relevance_class') or 'unknown'))} | {_cell(str(paper.get('evidence_status') or 'unconfirmed'))} |"
            if strict else ""
        )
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
                    + " |" + suffix
                )
                added += 1
        else:
            method = _cell(", ".join(evidence.methods) or "unknown")
            rows.append(
                f"| {title} | {doi} | {year} | {method} | n/a | verify full text | {_cell(str(paper.get('abstract') or ''))[:90]} |{suffix}"
            )
            added += 1
    if not added:
        return ""
    heading = (
        "## Catalog-confirmed published literature\n\n"
        "Titles and DOI metadata are catalog-reported. Abstract-level results are excerpt-derived, not independently resolved or full-text verified; source status may change.\n\n"
        if strict else "## Verified literature\n\n"
    )
    return heading + "\n".join(rows)


def render_citations(
    papers: list[dict[str, Any]],
    *,
    rejected_dois: set[str] | None = None,
    allowed_dois: set[str] | None = None,
) -> str:
    lines = ["## Citations"]
    for paper in papers[:8]:
        if not _is_paper_accepted(paper, rejected_dois=rejected_dois, allowed_dois=allowed_dois):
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


def build_fact_block(
    intent: ResearchIntent,
    papers: list[dict[str, Any]],
    *,
    rejected_dois: set[str] | None = None,
    allowed_dois: set[str] | None = None,
) -> str:
    sections = set(intent.requested_sections)
    parts: list[str] = []
    turn = _TURN.get() or {}
    eff_rejected = rejected_dois if rejected_dois is not None else turn.get("rejected_dois")
    eff_allowed = allowed_dois if allowed_dois is not None else turn.get("allowed_dois")
    relevant = [
        p
        for p in papers
        if _is_paper_accepted(p, rejected_dois=eff_rejected, allowed_dois=eff_allowed)
    ]
    if relevant and sections.intersection(
        {"literature", "methods", "evaluation", "implement", "paper", "compare"}
    ):
        table = render_literature_table(
            relevant, rejected_dois=eff_rejected, allowed_dois=eff_allowed
        )
        if table:
            parts.append(table)
        cites = render_citations(
            relevant, rejected_dois=eff_rejected, allowed_dois=eff_allowed
        )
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


def apply_deterministic_facts(
    reply: str,
    intent: ResearchIntent | None,
    papers: list[dict[str, Any]] | None,
    *,
    rejected_dois: set[str] | None = None,
    allowed_dois: set[str] | None = None,
) -> str:
    """Keep model coaching prose and restore verified facts when they changed.

    Strictly enforces the accepted/rejected evidence lifecycle allowlist so
    rejected papers can never reappear in rendered literature or citations.
    """
    text = reply or ""
    if intent is None:
        return strip_fact_markers(scrub_dataset_urls(text))
    turn = _TURN.get() or {}
    eff_rejected = rejected_dois if rejected_dois is not None else turn.get("rejected_dois")
    eff_allowed = allowed_dois if allowed_dois is not None else turn.get("allowed_dois")
    papers = [
        p
        for p in (papers or [])
        if _is_paper_accepted(p, rejected_dois=eff_rejected, allowed_dois=eff_allowed)
    ]
    block = build_fact_block(
        intent, papers, rejected_dois=eff_rejected, allowed_dois=eff_allowed
    )
    if not block:
        cleaned = scrub_dataset_urls(strip_fact_markers(text), intent)
        return cleaned
    if _facts_preserved(text, papers, intent):
        return scrub_dataset_urls(strip_fact_markers(text), intent)
    prose = _strip_fact_block(text)
    # The final validator can run after an intermediate draft has already been
    # normalized. Remove exact generated sections before reattaching them.
    # User/model-authored sections with different content are preserved.
    generated_body = strip_fact_markers(block)
    for section in generated_body.split("\n\n"):
        if section.strip():
            prose = prose.replace(section.strip(), "")
    if "datasets" in intent.requested_sections:
        prose = prose.replace(render_dataset_urls(intent), "")
    if "timeline" in intent.requested_sections:
        prose = prose.replace(render_timeline(intent), "")
    prose = scrub_dataset_urls(prose, intent, ensure_portals=False).strip()
    merged = (prose + "\n\n" + block).strip()
    return strip_fact_markers(merged)
