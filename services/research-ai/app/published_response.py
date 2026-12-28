"""Bounded final-response checks for live catalog-published evidence.

These checks detect identifiable citation and metric-binding mistakes, not semantic
entailment for arbitrary text. A rejected generated draft must not become a
source-free assertion merely by deleting its DOI.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any
from urllib.parse import unquote

from .evidence import extract_results
from .publication_integrity import doi_value, title_key
from .retrieval_intelligence import EvidencePackage, EvaluatedPaper

_DOI_RAW = re.compile(r"(?<!\w)10\.\d{4,9}/[^\s<>\"'`]+", re.I)
_DOI_URL = re.compile(r"(?:https?://)?(?:dx\.)?doi\.org/[^\s<>\"'`]+", re.I)
_CITATION_AUTHOR = re.compile(
    r"\b([\w'’\-]+)\s+et\s+al\.?\s*,?\s*\(?((?:19|20)\d{2})\)?"
    r"|\(([A-Z][\w'’\-]+)\s*,\s*((?:19|20)\d{2})\)", re.I
)
_ATTRIBUTED = re.compile(
    r"\b(?:papers?|stud(?:y|ies)|literature|researchers?|authors?|published\s+(?:results?|work|evidence)|previous\s+work)"
    r"\b[^.!?]{0,100}\b(?:reports?|reported|show(?:s|ed|n)?|found|finds?|"
    r"demonstrat\w*|achiev\w*|observ\w*|concluded?|suggest(?:s|ed)?)\b",
    re.I,
)
_METRIC_RESULT = re.compile(
    r"\b(?:accuracy|n?rmse|mae|mape|precision|recall|f1(?:-score)?|r2)\b"
    r"\s*(?:\([^)]{0,25}\)\s*)?(?:of\s+|was\s+|is\s+|=\s*|:\s*|at\s+)?[~≈]?[+-]?\d"
    r"|\b\d+(?:\.\d+)?\s*(?:%\s*)?(?:accuracy|n?rmse|mae|mape|precision|recall|f1(?:-score)?)\b",
    re.I,
)


def _trim_reference(raw: str) -> str:
    out = raw.rstrip(".,;:!*_]|}")
    while out.endswith(")") and out.count(")") > out.count("("):
        out = out[:-1]
    return out


def citation_dois(text: str) -> set[str]:
    """Find literal or URL-encoded DOI forms, including balanced parentheses."""
    found = set()
    for hit in _DOI_URL.finditer(text):
        value = unquote(re.sub(r"^.*?doi\.org/", "", hit.group(), flags=re.I))
        cleaned = doi_value(_trim_reference(value))
        if cleaned:
            found.add(cleaned)
        else:
            # A malformed DOI URL is never accepted as a source.
            found.add("[malformed DOI URL]")
    for hit in _DOI_RAW.finditer(text):
        cleaned = doi_value(_trim_reference(unquote(hit.group())))
        if cleaned:
            found.add(cleaned)
    return found


def _sources_on_line(line: str, evidence: EvidencePackage) -> list[EvaluatedPaper]:
    ds = citation_dois(line)
    normalized = title_key(line)
    return [
        p for p in evidence.papers
        if (p.doi and p.doi in ds)
        or (p.url and p.url in line)
        or (len(title_key(p.title)) >= 20 and title_key(p.title) in normalized)
    ]


def _norm_value(value: Any) -> str:
    raw = str(value or "").strip()
    try:
        return str(Decimal(raw).normalize()) if raw else ""
    except InvalidOperation:
        return " ".join(raw.casefold().split())


def _norm_unit(value: Any) -> str:
    unit = " ".join(str(value or "").lower().split())
    return "%" if unit in ("percent", "%") else unit


def _metric_supported(result: Any, source: EvaluatedPaper) -> bool:
    for evidence in source.extracted_results:
        if str(evidence.get("metric") or "").casefold() != result.metric.casefold():
            continue
        if _norm_value(evidence.get("value")) != _norm_value(result.value):
            continue
        if _norm_unit(evidence.get("unit")) != _norm_unit(result.unit):
            continue
        if result.method != "unknown" and title_key(evidence.get("method")) != title_key(result.method):
            continue
        # Catch explicit conflicting scope attributes extracted on both sides.
        conflict = any(
            getattr(result, key, "unknown") not in ("", "unknown")
            and evidence.get(key) not in ("", "unknown", None)
            and title_key(getattr(result, key)) != title_key(evidence.get(key))
            for key in ("dataset", "protocol", "condition")
        )
        if conflict:
            continue
        return True
    return False


def publication_attribution_issues(text: str, evidence: EvidencePackage) -> list[str]:
    """Return conservative issue codes for identifiable source/claim mismatches."""
    if not evidence.published_only:
        return []
    errors: set[str] = set()
    allowed = {p.doi for p in evidence.papers if p.doi}
    ds = citation_dois(text)
    if ds - allowed:
        errors.add("unknown_or_malformed_doi")
    if ds & set(evidence.rejected_dois):
        errors.add("rejected_source_reappeared")
    normalized_text = title_key(text)
    if any(len(title_key(t)) >= 25 and title_key(t) in normalized_text for t in evidence.rejected_titles):
        errors.add("rejected_source_reappeared")
    source_table = False
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            source_table = False
        if line.lstrip().startswith("|") and re.search(r"\b(?:paper|source|citation|doi|reference)\b", line, re.I) and re.search(r"\b(?:metric|result|method|accuracy|rmse|mae|findings)\b",line,re.I):
            source_table = True
            continue
        if not line.strip():
            source_table = False
        sources = _sources_on_line(line, evidence)
        ds = citation_dois(line)
        # Explicit known title and a different DOI on the same line cannot be
        # attributed safely. Separate multi-paper references into own rows.
        if ds and any(p.doi not in ds for p in sources if p.doi):
            errors.add("source_title_identifier_mismatch")
        attr = bool(_ATTRIBUTED.search(line))
        # Author-year citation without an eligible source on this line is unsafe.
        for cite in _CITATION_AUTHOR.finditer(line):
            surname, year = (cite.group(1), cite.group(2)) if cite.group(1) else (cite.group(3), cite.group(4))
            matching = [
                p for p in sources if p.year == int(year) and any(
                    title_key(surname) in title_key(author).split()
                    for author in p.authors
                )
            ]
            if not matching:
                errors.add("unconfirmed_author_year")
            attr = True
        if attr and not sources:
            errors.add("attributed_claim_without_source")
        if source_table and line.lstrip().startswith("|") and not sources and re.search(r"\d",line):
            errors.add("paper_table_row_without_source")
        if attr and sources and all(p.evidence_status != "abstract_level" for p in sources):
            errors.add("claim_from_metadata_only")
        if not sources:
            continue
        # Strip citation links so digits inside identifiers are never a result.
        claim = _DOI_URL.sub("", _DOI_RAW.sub("", line)).replace("|"," ")
        if not _METRIC_RESULT.search(claim):
            continue
        results = extract_results(claim)
        if len(sources) != 1:
            errors.add("multiple_sources_for_quantitative_claim")
        elif not results or any(not _metric_supported(r, sources[0]) for r in results):
            errors.add("source_metric_not_supported")
    return sorted(errors)


def safe_catalog_reply(evidence: EvidencePackage) -> str:
    """Deterministic, non-claim-bearing fallback when source validation fails."""
    lines = [
        "I could not verify the generated literature claims, so I have withheld that draft rather than present unsupported findings."
    ]
    if not evidence.papers:
        lines.append("No relevant published records could be confirmed in this retrieval. Search again using the research topic, and check the publisher's record and full text before drawing conclusions.")
        return "\n\n".join(lines)
    lines.append("Catalog records available for inspection (publication metadata only; findings and full text not independently verified):")
    for paper in evidence.papers:
        # Render as plain text plus a canonical HTTPS catalog/DOI link. Do not
        # include abstract prose, generated findings, control characters or markup.
        title = re.sub(r"[<>\[\]`*|]", "", " ".join(paper.title.split()))[:220]
        year = str(paper.year or "year unknown")
        url = f"https://doi.org/{paper.doi}" if paper.doi else str(paper.url or "")
        lines.append(f"- {title} ({year}) — {url}")
    lines.append("Check the source records for exact methods, results, limitations, current retraction status and any reuse restrictions.")
    return "\n".join(lines)
