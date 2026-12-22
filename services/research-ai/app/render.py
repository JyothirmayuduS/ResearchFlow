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
from .overlap import render_overlap_section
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


def publishable_papers(
    papers: list[dict[str, Any]],
    intent: ResearchIntent | None = None,
) -> list[dict[str, Any]]:
    """Verified tables may contain only papers that match the scientific ask."""
    from .doi_verify import classify_relevance

    kept: list[dict[str, Any]] = []
    for paper in papers:
        if paper.get("topic_relevant") is False:
            continue
        label = paper.get("relevance_class")
        if intent is not None:
            label = classify_relevance(paper, intent)
            from .doi_verify import _target_mismatch

            if _target_mismatch(paper, intent):
                continue
        elif not label:
            label = "direct" if paper.get("topic_relevant") else "irrelevant"
        if label != "direct":
            continue
        kept.append(paper)
    return kept


def render_retrieval_limitation() -> str:
    return "\n".join(
        [
            "## Literature retrieval limitation",
            "Directly relevant literature was not retrieved for this question.",
            "Unrelated papers are not listed as verified literature or citations.",
            "Novelty remains unverified until relevant prior work is retrieved and examined.",
        ]
    )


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
                rows.append(
                    "| "
                    + " | ".join(
                        (
                            title,
                            doi,
                            year,
                            _cell(item.method or "unknown"),
                            _cell(item.metric),
                            _cell(_published_value(item)),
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
    relevant = publishable_papers(papers, intent)
    literature_asked = bool(
        sections.intersection({"literature", "methods", "evaluation", "implement", "paper", "compare"})
    )
    if relevant and literature_asked:
        table = render_literature_table(relevant)
        if table:
            parts.append(table)
        cites = render_citations(relevant)
        if cites:
            parts.append(cites)
    elif literature_asked:
        parts.append(render_retrieval_limitation())
    if relevant and "evaluation" in sections:
        parts.append(render_evaluation(relevant))
    elif "evaluation" in sections:
        parts.append(render_evaluation([]))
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
    return (
        "unverified novelty" in blob
        or "without claiming unverified" in blob
        or ("novel" in blob and ("do not declare" in blob or "not declare" in blob))
    )


def _paper_keys(paper: dict[str, Any]) -> list[str]:
    keys = []
    doi = str(paper.get("doi") or "").strip()
    if doi:
        keys.append(doi)
        keys.append(doi.replace("arxiv:", ""))
    for field in ("arxiv_id", "id", "url", "title"):
        value = str(paper.get(field) or "").strip()
        if value:
            keys.append(value)
    return [key for key in keys if len(key) >= 6]


def _rewrite_years(line: str, year: str, keys: list[str]) -> str:
    protected = line
    held: list[tuple[str, str]] = []
    for index, key in enumerate(keys):
        if key and key in protected:
            token = f"@@KEY{index}@@"
            protected = protected.replace(key, token)
            held.append((token, key))
    protected = re.sub(r"\((?:19|20)\d{2}\)", f"({year})", protected)
    protected = re.sub(r"\|\s*(?:19|20)\d{2}\s*\|", f"| {year} |", protected)
    for token, key in held:
        protected = protected.replace(token, key)
    return protected


def _reconcile_source_years(text: str, papers: list[dict[str, Any]]) -> str:
    """Citation years come from the retrieved record, including a DOI on the next line."""
    lines = (text or "").splitlines()
    out: list[str] = []
    for index, line in enumerate(lines):
        updated = line
        nxt = lines[index + 1] if index + 1 < len(lines) else ""
        for paper in papers:
            year = str(paper.get("year") or "").strip()
            if not year:
                continue
            keys = _paper_keys(paper)
            title = str(paper.get("title") or "")
            on_line = any(key in line for key in keys) or (len(title) >= 12 and title[:24] in line)
            doi_follows = any(key in nxt for key in keys)
            if on_line or (doi_follows and len(title) >= 12 and title[:24] in line):
                updated = _rewrite_years(updated, year, keys)
        out.append(updated)
    return "\n".join(out)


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


def _citation_year(paper: dict[str, Any]) -> str:
    """Show the retrieved year, and the DOI registry year when they differ."""
    retrieved = str(paper.get("year") or "").strip()
    resolved = paper.get("resolved_year")
    if (
        paper.get("doi_resolution") == "metadata_mismatch"
        and resolved not in (None, "")
        and str(resolved) != retrieved
    ):
        shown = retrieved or "not stated"
        return f"{shown} (DOI registry {resolved})"
    return retrieved or "not stated"


def _source_label(paper: dict[str, Any]) -> str:
    doi = str(paper.get("doi") or "").strip()
    if doi and not doi.lower().startswith("arxiv:"):
        return doi
    for field in ("arxiv_id", "id", "doi", "url"):
        value = str(paper.get(field) or "").strip()
        if not value:
            continue
        arxiv = re.search(r"(\d{4}\.\d{4,5})", value)
        if arxiv and ("arxiv" in value.lower() or not doi):
            return f"arXiv:{arxiv.group(1)}"
        return value
    return "source not in retrieved records"


def _match_paper(line: str, papers: list[dict[str, Any]]) -> dict[str, Any] | None:
    low = line.lower()
    for paper in papers:
        if any(key and key.lower() in low for key in _paper_keys(paper)):
            return paper
        title = str(paper.get("title") or "")
        if len(title) >= 16 and title[:24].lower() in low:
            return paper
    return None


def _filled(value: str, fallback: str = "not stated") -> str:
    cleaned = _cell(value)
    return cleaned or fallback


def _published_value(item: Any) -> str:
    value = item.value + (f" {item.unit}" if item.unit else "")
    extras = []
    if item.condition:
        extras.append(item.condition)
    if item.protocol and item.protocol not in value and item.protocol not in " ".join(extras):
        extras.append(item.protocol)
    if item.dataset and item.dataset.lower() not in value.lower():
        extras.append(item.dataset)
    if extras:
        value = f"{value} ({'; '.join(extras)})"
    return value


def _literature_rows(paper: dict[str, Any]) -> list[str]:
    evidence = extract_paper_evidence(paper)
    usable = [item for item in evidence.results if item.value]
    title = _filled(str(paper.get("title") or "Untitled"))
    source = _filled(_source_label(paper))
    year = _filled(_citation_year(paper))
    if not usable:
        method = _filled(", ".join(evidence.methods[:2]))
        return [f"| {title} | {source} | {year} | {method} | not stated | not stated |"]
    rows = []
    for item in usable[:4]:
        method = item.method if item.method and item.method.lower() != "unknown" else "not stated"
        rows.append(
            "| "
            + " | ".join(
                (
                    title,
                    source,
                    year,
                    _filled(method),
                    _filled(item.metric),
                    _filled(_published_value(item)),
                )
            )
            + " |"
        )
    return rows


def _source_passage_supports(papers: list[dict[str, Any]], phrase: str) -> bool:
    needle = phrase.lower()
    for paper in papers:
        blob = f"{paper.get('title') or ''} {paper.get('abstract') or ''}".lower()
        if needle in blob:
            return True
    return False


def _human_measurement_topic(intent: ResearchIntent) -> bool:
    blob = f"{intent.problem_statement} {' '.join(intent.search_terms)} {' '.join(intent.sensors_or_technologies)}".lower()
    return any(
        token in blob
        for token in ("ppg", "heart", "wearable", "patient", "participant", "subject", "clinical", "walking")
    )


def _continuation_row(row: str) -> bool:
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    first = (cells[0] if cells else "").lower()
    return first.startswith("method=") or first in {"unknown", "not stated"}


def _repair_report_tables(
    text: str,
    papers: list[dict[str, Any]],
    intent: ResearchIntent | None = None,
) -> str:
    """Rebuild broken student tables into contiguous rows with a stable source id."""
    lines = (text or "").splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.startswith("|"):
            cleaned = re.sub(r"(\d+(?:\.\d+)?)to(\d+(?:\.\d+)?)", r"\1 to \2", line)
            cleaned = re.sub(r"n/a \(arXiv:([^)]+)\)", r"arXiv:\1", cleaned)
            out.append(cleaned.rstrip())
            if cleaned.rstrip().endswith("||"):
                out[-1] = cleaned.rstrip()[:-1]
            index += 1
            continue
        block = []
        while index < len(lines):
            current = lines[index]
            if current.startswith("|"):
                block.append(current)
                index += 1
                continue
            if (
                not current.strip()
                and index + 1 < len(lines)
                and lines[index + 1].startswith("|")
            ):
                index += 1
                continue
            break
        if len(block) < 2:
            out.extend(block)
            continue
        header = block[0]
        if "Paper" in header and ("DOI" in header or "Metric" in header or "Source" in header):
            out.append("| Paper | Source | Year | Method | Metric | Value |")
            out.append("| --- | --- | --- | --- | --- | --- |")
            seen: set[str] = set()
            for row in block[1:]:
                if "---" in row or _continuation_row(row):
                    continue
                paper = _match_paper(row, papers)
                if paper is None and papers:
                    # A model row is not evidence when the paper was not retrieved.
                    continue
                if paper is None:
                    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
                    title = _filled(cells[0] if cells else "", "Untitled")
                    source = cells[1] if len(cells) > 1 else ""
                    source = re.sub(r"n/a \((arXiv:[^)]+)\)", r"\1", source)
                    source = _filled(source, "source not in retrieved records")
                    year_match = re.search(r"\((?:19|20)\d{2}\)", title)
                    year = year_match.group(0).strip("()") if year_match else "not stated"
                    metric_cell = next(
                        (cell for cell in cells if re.search(r"\b(?:MAE|RMSE|accuracy)\b", cell, re.I)),
                        "not stated",
                    )
                    metric_cell = re.sub(r"(\d+(?:\.\d+)?)to(\d+(?:\.\d+)?)", r"\1 to \2", metric_cell)
                    metric_name = "MAE" if "MAE" in metric_cell.upper() else "RMSE" if "RMSE" in metric_cell.upper() else "not stated"
                    value = metric_cell if metric_cell != "not stated" else "not stated"
                    method_cell = next(
                        (
                            cell
                            for cell in cells[2:]
                            if cell and not cell.lower().startswith("method=") and "MAE" not in cell and "RMSE" not in cell
                        ),
                        "not stated",
                    )
                    key = title.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(
                        "| "
                        + " | ".join(
                            (
                                _filled(title),
                                source,
                                year,
                                _filled("not stated" if method_cell.startswith("(") else method_cell),
                                metric_name,
                                _filled(value),
                            )
                        )
                        + " |"
                    )
                    continue
                marker = str(paper.get("doi") or paper.get("id") or paper.get("title") or "")
                if marker in seen:
                    continue
                seen.add(marker)
                out.extend(_literature_rows(paper))
            # Production rendering receives the ranked pool. Keep those papers
            # in the student table even when the model cited only a subset.
            from .doi_verify import classify_relevance

            for paper in papers:
                marker = str(paper.get("doi") or paper.get("id") or paper.get("title") or "")
                if not marker or marker in seen:
                    continue
                if intent is not None and classify_relevance(paper, intent) != "direct":
                    continue
                seen.add(marker)
                out.extend(_literature_rows(paper))
            continue
        header = block[0].rstrip()
        while header.endswith("||"):
            header = header[:-1]
        cols = max(header.count("|") - 1, 1)
        out.append(header)
        out.append("| " + " | ".join(["---"] * cols) + " |")
        for row in block[1:]:
            if "---" in row:
                continue
            row = row.rstrip()
            while row.endswith("||"):
                row = row[:-1]
            out.append(row)
    return "\n".join(out)


def _enforce_report_contract(
    text: str,
    intent: ResearchIntent,
    papers: list[dict[str, Any]],
) -> str:
    """Correct reply defects the saved PPG failure showed, without inventing evidence."""
    out = _reconcile_source_years(text, papers)
    out = _drop_second_literature_dump(out)
    out = _repair_report_tables(out, papers, intent)
    if papers and not _source_passage_supports(papers, "completely fails"):
        out = re.sub(
            r"Completely fails",
            "Preliminary literature suggests it degrades",
            out,
            flags=re.I,
        )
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
            r"(?im)^(\s*\d+\.\s+).*\bRecord at least \d+ subjects\b.*$",
            r"\1**Protocol Execution:** Start with public recordings. Do not require new human collection unless the student asked for it and ethics review and participant consent allow it.",
            out,
        )
        out = re.sub(
            r"(?im)^(?!\s*\d+\.).*\bRecord at least \d+ subjects\b.*$",
            "Start with public recordings. Do not require new human collection unless the student asked for it and ethics review and participant consent allow it.",
            out,
        )
        out = re.sub(
            r"(?i)you must still collect your own recordings[^.]*\.",
            "Public recordings are enough to start. New human collection is not required unless the student asked for it and ethics review allows it.",
            out,
        )
        out = re.sub(
            r"(?i)\bLog synchronized[^.]*\bcontrolled trials\b\.?",
            "Evaluate first on public recordings.",
            out,
        )
    if _human_measurement_topic(intent) and "consent" not in out.lower():
        out = out.rstrip() + (
            "\n\nIf any new human measurement is later required, ethics review and informed consent are required first."
        )
    if _forbids_unverified_novelty(intent):
        out = re.sub(r"(?im)^\*What is not novel:\*", "*Already common practice:*", out)
    if (
        intent.research_questions
        and "research question" not in out.lower()
        and out.count("## ") >= 2
    ):
        out = f"Research question: {intent.research_questions[0]}\n\n{out}"
    if intent.search_terms:
        from .research_intent import scientific_query_core

        terms = scientific_query_core(intent) or " ".join(intent.search_terms[:6])
        out = re.sub(r"(?im)^Suggested search terms:.*$", f"Suggested search terms: {terms}", out)
    if (
        {"literature", "methods", "evaluation", "paper"} & set(intent.requested_sections)
        and not publishable_papers(papers, intent)
        and "Literature retrieval limitation" not in out
    ):
        out = out.rstrip() + "\n\n" + render_retrieval_limitation()
    out = _separate_proposed_targets(out, papers)
    out = _reconcile_experimental_ranges(out)
    out = _label_methodology_support(out, papers, intent)
    direct = []
    from .doi_verify import classify_relevance

    direct = [paper for paper in papers if classify_relevance(paper, intent) == "direct"]
    if (papers or "novelty" in intent.requested_sections or "literature" in intent.requested_sections) and (
        "## Literature overlap" not in out and (out.count("## ") >= 2 or not direct)
    ):
        claim = (
            intent.research_questions[0]
            if intent.research_questions
            else intent.problem_statement
        )
        if direct:
            out = out.rstrip() + "\n\n" + render_overlap_section(claim, direct)
        else:
            out = out.rstrip() + "\n\n" + render_overlap_section(claim, [])
            if "novelty remains unverified" not in out.lower():
                out += "\n\nNovelty remains unverified because relevant prior work was not retrieved and examined."
    elif not direct and "novelty remains unverified" not in out.lower() and (
        "novel" in out.lower() or "novelty" in intent.requested_sections
    ):
        out = out.rstrip() + (
            "\n\nNovelty remains unverified because relevant prior work was not retrieved and examined."
        )
    if not direct:
        out = re.sub(
            r"(?im)^(?:###\s*)?Novelty Sentence\s*\n+.*$",
            "Novelty remains unverified because relevant prior work was not retrieved and examined.",
            out,
        )
    out = re.sub(
        r"(?i)\b(?:the|this|my)\s+idea\s+is\s+novel\b\.?",
        "Novelty remains unverified.",
        out,
    )
    if ("novelty" in intent.requested_sections or "novel" in out.lower()) and (
        "novelty remains unverified" not in out.lower()
    ):
        out = out.rstrip() + (
            "\n\nNovelty remains unverified until overlap with retrieved papers is checked."
        )
    return out.strip()


def _extracted_numbers(papers: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for paper in papers:
        evidence = paper.get("_evidence") or extract_paper_evidence(paper)
        for item in evidence.results:
            if item.value:
                found.add(str(item.value))
    return found


def _separate_proposed_targets(text: str, papers: list[dict[str, Any]]) -> str:
    """A suggested RMSE, MAE, or performance band is a proposal unless a paper stated it."""
    published = _extracted_numbers(papers)
    lines = []
    for line in (text or "").splitlines():
        metric = re.search(r"\b(RMSE|MAE)\b", line, re.I)
        threshold = re.search(r"(?:≤|>=|<=|<|>)\s*\d+(?:\.\d+)?", line)
        band = re.search(r"\b(?:weak|acceptable|strong)\b", line, re.I) and metric
        if (metric and threshold) or band:
            numbers = re.findall(r"\d+(?:\.\d+)?", line)
            supported = bool(numbers) and all(number in published for number in numbers)
            if not supported and "proposed" not in line.lower():
                line = (
                    f"{line.rstrip()} "
                    "(Proposed experimental target, not a published result. "
                    "Assumption: no retrieved abstract stated this threshold. "
                    "Justification: use it only as a coaching target until a cited source supports it.)"
                )
        lines.append(line)
    return "\n".join(lines)


def _reconcile_experimental_ranges(text: str) -> str:
    """Conflicting numeric ranges stay visible, but the range is marked unverified."""
    ranges = re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:to|-|–)\s*(\d+(?:\.\d+)?)\s*([A-Za-zµμ/%]+(?:/[A-Za-z]+)?)",
        text or "",
    )
    uppers: dict[str, set[str]] = {}
    for _low, high, unit in ranges:
        uppers.setdefault(unit.lower(), set()).add(high)
    for match in re.finditer(
        r"((?:\d+(?:\.\d+)?\s*,\s*)+(?:and\s+)?\d+(?:\.\d+)?)\s*([A-Za-zµμ/%]+(?:/[A-Za-z]+)?)",
        text or "",
    ):
        values = re.findall(r"\d+(?:\.\d+)?", match.group(1))
        if len(values) >= 3:
            uppers.setdefault(match.group(2).lower(), set()).add(max(values, key=float))
    conflict = any(len(values) > 1 for values in uppers.values())
    if conflict and "experimental range is unverified" not in (text or "").lower():
        return (
            (text or "").rstrip()
            + "\n\nExperimental range is unverified and unresolved because the reply states conflicting ranges or units."
        )
    return text


def _label_methodology_support(
    text: str,
    papers: list[dict[str, Any]],
    intent: ResearchIntent,
) -> str:
    if "methods" not in intent.requested_sections and "implement" not in intent.requested_sections:
        return text
    if "literature-supported" in (text or "").lower() and "proposed adaptation" in (text or "").lower():
        return text
    direct_papers = []
    from .doi_verify import classify_relevance

    for paper in papers:
        if classify_relevance(paper, intent) == "direct":
            direct_papers.append(paper)
    sources = "; ".join(
        f"{paper.get('title') or 'Untitled'} ({paper.get('doi') or paper.get('id') or 'no DOI'})"
        for paper in direct_papers[:4]
    )
    note = (
        "## Methodology support\n"
        "Literature-supported steps are only those stated in retrieved direct papers"
        + (f": {sources}. " if sources else ". ")
        + "Other calibration, validation, and acquisition steps are proposed adaptations, "
        "assumptions, or recommendations and still need justification."
    )
    if not direct_papers:
        note = (
            "## Methodology support\n"
            "No retrieved direct paper supports a methodology step. "
            "The calibration, validation, and acquisition advice below is a proposed adaptation, "
            "assumption, or recommendation, not a literature-supported method."
        )
    if "## Methodology support" in (text or ""):
        return text
    return (text or "").rstrip() + "\n\n" + note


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
