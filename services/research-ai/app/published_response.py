"""Bounded final-response checks for live catalog-published evidence.

These checks detect identifiable citation and metric-binding mistakes, not semantic
entailment for arbitrary text. A rejected generated draft must not become a
source-free assertion merely by deleting its DOI.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
import html
from typing import Any
from urllib.parse import unquote

from .evidence import extract_paper_evidence, extract_results
from .publication_integrity import doi_value, title_key
from .retrieval_intelligence import EvidencePackage, EvaluatedPaper

_DOI_RAW = re.compile(r"(?<!\w)10\.\d{4,9}/[^\s<>\"'`|]+", re.I)
_DOI_URL = re.compile(r"(?:https?://)?(?:dx\.)?doi\.org/[^\s<>\"'`|]+", re.I)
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
# A reported-finding heading explicitly requests factual source attribution.
# It remains a claim boundary even if the model never supplied a citation.
# Proposed experimental targets are not claims about an existing study.
_REPORTED_HEADING = re.compile(
    r"^\s*(?:[-*+]\s+|#{1,6}\s+|\d+[.)]\s+)?\*{0,2}"
    r"(?:(?:published|reported|actual|verified|established|documented|prior(?:\s+research)?)"
    r"\s+(?:findings?|results?|evidence|observations?|methods?)\b(?:\s+or\s+(?:findings?|methods?|results?)\b)?"
    r"|(?:selected|referenced|assumed)\s+(?:prior\s+)?(?:study|paper)|prior\s+(?:study|paper))\s*\*{0,2}\s*:?\s*\*{0,2}",
    re.I,
)
_SOURCE_DECLARATION = re.compile(
    r"^\s*(?:[-*+]\s+|#{1,6}\s+)?(?:\*{0,2})?"
    r"(?:from|drawing\s+on|according\s+to|based\s+on|as\s+shown\s+in)\s+"
    r"(?:the\s+)?(?:(?:published|scientific|peer[- ]reviewed|prior|existing|previous)\s+)?"
    r"(?:literature|studies|research|work|papers|publications)\b", re.I
)
_EVIDENCE_UNAVAILABLE = re.compile(
    r"^\s*(?:no\s+(?:verified|confirmed|relevant|published|source-backed)\b|none\b|"
    r"(?:I\s+)?(?:cannot|could\s+not|can.t|was\s+unable\s+to)\s+(?:verify|confirm|find)|"
    r"not\s+(?:verified|confirmed|available|established|reported)|"
    r"(?:the\s+)?(?:evidence|abstract|excerpt|source)\s+(?:is\s+unavailable|does\s+not\s+(?:report|state|specify)))", re.I,
)

_METRIC_RESULT = re.compile(
    r"\b(?:accuracy|n?rmse|mae|mape|precision|recall|f1(?:[- ]score)?|r(?:2|²|\^2))\b"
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
    unit = " ".join(str(value or "").split())
    return "%" if unit.casefold() in ("percent", "percentage", "%") else unit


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
            and title_key(getattr(result, key)) != title_key(evidence.get(key))
            for key in ("dataset", "protocol", "condition")
        )
        if conflict:
            continue
        return True
    return False


_METADATA_WORDS = set("""
    doi url link source citation reference paper title author authors year venue journal
    catalog record published publication metadata only verified confirm confirmed
    inspect review read see consult publisher original full text excerpt abstract
    unavailable unknown unreported reported not available n a status current
    bibliographic details check independently resolved license rights retraction
    direct background methodological relevance et al
""".split())
_METRIC_NAMES = {
    "accuracy": "accuracy", "classification accuracy": "accuracy",
    "rmse": "RMSE", "nrmse": "nRMSE", "mae": "MAE", "mape": "MAPE",
    "precision": "precision", "recall": "recall", "f1": "F1", "f1 score": "F1",
    "f1-score": "F1", "r2": "R2", "r²": "R2", "r^2": "R2",
    "root mean square error": "RMSE", "mean absolute error": "MAE",
}
_NUMBER_TOKEN = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?![\w.])")
_MISSING = {
    "", "n a", "na", "unknown", "not known", "not reported", "not available",
    "not stated", "not applicable", "verify full text", "verify the full text",
    "metadata only", "no metric extracted", "no result reported",
    "not reported in abstract", "not reported in the abstract",
    "not verifiable from abstract", "not verifiable from the abstract",
}


def _plain(value: str) -> str:
    """Normalize harmless Markdown escaping for comparison; never render it."""
    return " ".join(html.unescape(value).replace("\\", "").split())


def _bibliographic_residual(text: str, source: EvaluatedPaper) -> str:
    """Remove only catalog metadata and citation wrappers, retaining any claim."""
    value = _plain(text)
    value = _DOI_URL.sub("", _DOI_RAW.sub("", value))
    if source.url:
        value = value.replace(source.url, "")
    fields = [source.title, source.title[:80], source.venue or "",
              *source.authors, str(source.year or "")]
    if re.search(r"\bet\s+al\b", value, re.I):
        fields += [a.split()[-1] for a in source.authors if a.split()]
    for field in sorted({x for x in fields if x}, key=len, reverse=True):
        if len(field) <= 4 and not field.isdigit():
            continue
        value = re.sub(r"(?<!\w)" + re.escape(_plain(field)) + r"(?!\w)", " ", value, flags=re.I)
    # Remove a list ordinal, not any number within a substantive assertion.
    value = re.sub(r"^\s*\d+\s*[.)]\s*", "", value)
    return value


def _bibliographic_only(text: str, source: EvaluatedPaper) -> bool:
    residual = title_key(_bibliographic_residual(text, source))
    return not residual or set(residual.split()) <= _METADATA_WORDS


def _source_title_matches(cell: str, source: EvaluatedPaper) -> bool:
    wanted = title_key(source.title)
    short = title_key(source.title[:80])
    normalized = title_key(_plain(cell))
    return normalized in {wanted, short} or (
        bool(wanted and wanted in normalized) and _bibliographic_only(cell, source)
    )


def _exact_excerpt(cell: str, source: EvaluatedPaper) -> bool:
    # A nontrivial fragment must be literally present in the retained, permitted
    # abstract after only whitespace normalization. No unbound paraphrase.
    quoted = _plain(cell).strip(" \"'“”‘’*")
    return bool(len(quoted) >= 5 and source.abstract and quoted in _plain(source.abstract))


def _missing(cell: str) -> bool:
    return title_key(cell) in _MISSING


def _parse_metric_header(header: str) -> tuple[str, str]:
    """Metric and explicit unit from a dedicated table header, if recognized."""
    value = _plain(header).strip("*").strip()
    match = re.match(r"^(.+?)\s*\(([^()]*)\)\s*$", value)
    label, unit = (match.group(1), match.group(2)) if match else (value, "")
    if label.endswith("%"):
        label, unit = label[:-1].strip(), "%"
    return _METRIC_NAMES.get(label.strip().casefold(), ""), unit.strip()


def _table_cells(line: str) -> list[str]:
    raw = line.strip()
    if "|" not in raw or raw.count("|") < 2:
        return []
    raw = raw[1:] if raw.startswith("|") else raw
    raw = raw[:-1] if raw.endswith("|") else raw
    return [x.strip() for x in re.split(r"(?<!\\)\|", raw)]


def _table_header(cells: list[str]) -> bool:
    headers = {title_key(c) for c in cells}
    source_headers = {"paper", "paper title", "study", "study title", "title", "doi", "reference", "source", "citation"}
    # Only bibliographic/literature tables, not generic source-code/data tables.
    return bool(headers & source_headers) and (
        bool(headers & {"paper","paper title","study title","doi","citation","reference"})
        or bool(headers & {"metric","result","method","findings","year","authors","venue"})
        or any(_parse_metric_header(c)[0] for c in cells)
    )


def _metric_cell_supported(metric: str, val: str, unit: str, method: str, source: EvaluatedPaper) -> bool:
    if _missing(val):
        return True
    if not metric:
        return False
    value = _plain(val).strip("*").strip()
    if unit and re.fullmatch(r"[~≈]?[+-]?\d+(?:\.\d+)?", value):
        value = value + " " + unit
    label = (method + " achieved ") if not _missing(method) else ""
    results = extract_results(f"{label}{metric} = {value}")
    if not results or any(not _metric_supported(r, source) for r in results):
        return False
    numbers = {_norm_value(m.group()) for r in results for m in _NUMBER_TOKEN.finditer(str(r.value))}
    return not ({_norm_value(m.group()) for m in _NUMBER_TOKEN.finditer(value)} - numbers)


def _source_table_issues(cells: list[str], header: list[str], sources: list[EvaluatedPaper]) -> set[str]:
    if cells and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
        return set()
    if len(cells) != len(header):
        return {"malformed_paper_table_row"}
    if not sources:
        return {"paper_table_row_without_source"}
    if len(sources) != 1:
        return {"multiple_sources_in_paper_row"}
    source = sources[0]
    row = [(title_key(h), h, c) for h,c in zip(header,cells)]
    errors: set[str] = set()
    method = next((c for k,_,c in row if k in {"method", "model", "algorithm"}), "")
    separate_metric = next((c for k,_,c in row if k == "metric"), "")
    for key, raw_header, cell in row:
        if key in {"paper", "paper title", "paper year", "study", "study title", "study year", "title", "title year"}:
            if not _source_title_matches(cell, source):
                errors.add("source_title_identifier_mismatch")
        elif key in {"doi", "identifier"}:
            if source.doi and citation_dois(cell) != {source.doi}:
                errors.add("source_title_identifier_mismatch")
            elif not source.doi and not (_missing(cell) or cell == source.url):
                errors.add("source_title_identifier_mismatch")
        elif key in {"source", "citation", "reference", "url", "link", "year", "author", "authors", "venue", "journal"}:
            if not (_missing(cell) or _bibliographic_only(cell, source)):
                errors.add("source_metadata_mismatch")
        elif key in {"relevance", "relevance type"}:
            if title_key(cell) not in {title_key(source.relevance_type), "unknown", "n a"}:
                errors.add("source_metadata_mismatch")
        elif key in {"evidence", "evidence status", "publication", "publication status", "license", "license status", "retraction", "retraction status"}:
            values = {title_key(getattr(source, k, "")) for k in ("evidence_status","publication_status","license_status","retraction_status")}
            if title_key(cell) not in values and not _missing(cell):
                errors.add("source_metadata_mismatch")
        elif source.evidence_status != "abstract_level":
            # No method/metric/claim/gap allowed for a metadata-only paper.
            if not _missing(cell):
                errors.add("claim_from_metadata_only")
        elif key in {"method", "model", "algorithm"}:
            if not _missing(cell):
                methods = [title_key(x) for x in source.extracted_methods]
                methods += [title_key(x.get("method")) for x in source.extracted_results if x.get("method")]
                parts = [title_key(x) for x in re.split(r"[,;]",cell) if title_key(x)]
                if not parts or any(x not in methods for x in parts):
                    errors.add("source_method_not_supported")
        elif key == "metric":
            if not _missing(cell) and not _parse_metric_header(cell)[0]:
                errors.add("source_metric_not_supported")
        elif key in {"value","result","result value","metric value"} and separate_metric:
            metric, unit = _parse_metric_header(separate_metric)
            if not _metric_cell_supported(metric, cell, unit, method, source):
                errors.add("source_metric_not_supported")
        else:
            metric, unit = _parse_metric_header(raw_header)
            if metric:
                if not _metric_cell_supported(metric, cell, unit, method, source):
                    errors.add("source_metric_not_supported")
            elif not (_missing(cell) or _exact_excerpt(cell, source)):
                errors.add("unbound_source_claim")
    return errors


def _narrative_source_issues(line: str, source: EvaluatedPaper) -> set[str]:
    if _bibliographic_only(line, source):
        return set()
    if source.evidence_status != "abstract_level":
        return {"claim_from_metadata_only"}
    claim = _bibliographic_residual(line, source).strip(" -*:;()[]")
    if _exact_excerpt(claim, source):
        return set()
    if not _METRIC_RESULT.search(claim):
        return {"unbound_source_claim"}
    results = extract_results(claim)
    if not results or any(not _metric_supported(r, source) for r in results):
        return {"source_metric_not_supported"}
    # Narrative inventory can recognize a named model even when its metric
    # grammar does not bind the producer (e.g. "SVM accuracy = 92.1%").
    # Do not let an unbound producer claim borrow another model's same number.
    named = {title_key(m) for m in extract_paper_evidence({"abstract": claim, "title": "", "doi": ""}).methods}
    if named:
        expected_methods = {
            title_key(r.get("method"))
            for r in source.extracted_results
            if any(str(r.get("metric") or "").casefold() == x.metric.casefold()
                   and _norm_value(r.get("value")) == _norm_value(x.value)
                   and _norm_unit(r.get("unit")) == _norm_unit(x.unit) for x in results)
        }
        if not named <= expected_methods:
            return {"source_method_not_supported"}
    # A separate semicolon- or sentence-delimited assertion is not supported
    # by attaching it to a legitimate numeric result.
    for part in re.split(r";|(?<=[.!?])\s+", claim):
        part = part.strip(" -:;()[]")
        if part and not (_METRIC_RESULT.search(part) or _exact_excerpt(part, source) or _bibliographic_only(part, source)):
            return {"unbound_source_claim"}
    # Every remaining numeric literal must belong to a recognized supported
    # metric tuple, not another unverified claim appended to a valid metric.
    supported_numbers = {
        _norm_value(m.group())
        for r in results
        for m in _NUMBER_TOKEN.finditer(str(r.value))
    }
    # Counts of the user's explicitly discussed candidate directions are
    # conversational framing, not a paper result. Do not treat arbitrary
    # sample counts, claims about a study or other numeric prose as exempt.
    quantitative_claim = re.sub(
        r"\b(?:from|among)\s+(?:your|these)\s+\d+\s+(?:directions|ideas|options|candidates)\b",
        "", claim, flags=re.I,
    )
    if {_norm_value(m.group()) for m in _NUMBER_TOKEN.finditer(quantitative_claim)} - supported_numbers:
        return {"unbound_source_number"}
    return set()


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
    table_header: list[str] = []
    reported_section = False
    for line in text.splitlines():
        cells = _table_cells(line)
        if line.lstrip().startswith("#"):
            table_header = []
            reported_section = bool(_REPORTED_HEADING.match(line))
        elif re.match(r"^\s*\*\*(?:proposed|candidate|hypothesis|next step|experiment|validation|baseline)\b", line, re.I):
            reported_section = False
        if not line.strip():
            continue
        if cells and not table_header and _table_header(cells):
            table_header = cells
            continue
        sources = _sources_on_line(line, evidence)
        ds = citation_dois(line)
        if ds and any(p.doi not in ds for p in sources if p.doi):
            errors.add("source_title_identifier_mismatch")
        if cells and table_header:
            errors.update(_source_table_issues(cells, table_header, sources))
            continue
        elif not cells:
            table_header = []
        heading = _REPORTED_HEADING.match(line)
        claim = line[heading.end():].strip(" -*:") if heading else ""
        section_claim = line.strip(" -*:") if reported_section and not heading else ""
        attr = bool(_ATTRIBUTED.search(line) or _SOURCE_DECLARATION.search(line)) or bool(heading and claim and not _EVIDENCE_UNAVAILABLE.match(claim))
        attr = attr or bool(section_claim and not _EVIDENCE_UNAVAILABLE.match(section_claim))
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
        if not sources:
            continue
        if len(sources) != 1:
            errors.add("multiple_sources_for_claim")
            continue
        errors.update(_narrative_source_issues(line, sources[0]))
    return sorted(errors)


def safe_catalog_reply(evidence: EvidencePackage) -> str:
    """Deterministic, non-claim-bearing fallback when source validation fails."""
    lines = [
        "I could not verify the generated literature claims, so I have withheld that draft rather than present unsupported findings."
    ]
    if not evidence.papers:
        if evidence.retrieval_executed:
            lines.append("No relevant published records could be confirmed in this retrieval. Search again using the research topic, and check the publisher's record and full text before drawing conclusions.")
        else:
            lines.append("No verified published source was available for this turn. No literature finding is established; provide a source excerpt or request a literature search before drawing conclusions.")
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
