"""Topic and DOI gates for retrieved papers. Never pad with off-topic hits."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Literal

from .research_intent import ResearchIntent

RelevanceClass = Literal["direct", "methodological", "background", "irrelevant"]


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


def normalize_doi(doi: str | None) -> str:
    """Strip URL prefixes so the same work dedupes across providers."""
    raw = str(doi or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw, flags=re.I)
    return raw.strip().rstrip("/").lower()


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
    """Require title/abstract overlap with the student's problem terms.

    Does not require the exact words "hostel" or "water tank". Sensor/tech
    overlap alone is enough when the student named those sensors.
    """
    hits = topic_overlap(paper, intent)
    if hits >= min_hits:
        return True
    # Single strong sensor/modality hit is enough when the pool names that sensor.
    sensors = _tokens(" ".join(intent.sensors_or_technologies))
    blob = _tokens(f"{paper.get('title') or ''} {paper.get('abstract') or ''}")
    if sensors and (sensors & blob):
        return True
    return False


# Site phrases only. Bare "ear" is omitted so it cannot match inside "heart".
_SITE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wrist", re.compile(r"\bwrist(?:[- ]worn)?\b")),
    ("in-ear", re.compile(r"\bin[- ]ear\b|\bear[- ]?canal\b|\bearlobe\b")),
    ("finger", re.compile(r"\bfinger(?:[- ]worn)?\b")),
    ("chest", re.compile(r"\bchest\b")),
    ("forehead", re.compile(r"\bforehead\b")),
    ("ankle", re.compile(r"\bankle\b")),
    ("arm", re.compile(r"\b(?:upper[- ]?)arm\b")),
)


def _sites(text: str) -> set[str]:
    low = (text or "").lower()
    return {name for name, pattern in _SITE_PATTERNS if pattern.search(low)}


def _placement_mismatch(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    """A paper whose title names a different measurement site is not direct."""
    wanted = _sites(
        " ".join(
            [
                intent.problem_statement or "",
                " ".join(intent.search_terms),
                " ".join(intent.sensors_or_technologies),
            ]
        )
    )
    if not wanted:
        return False
    # Use the title. An abstract aside about another site is not the paper's site.
    found = _sites(str(paper.get("title") or ""))
    if not found:
        return False
    return wanted.isdisjoint(found)


_TARGET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("heart_rate", re.compile(r"heart[- ]rate|\bhr\b")),
    ("blood_pressure", re.compile(r"blood[- ]pressure")),
    ("respiration", re.compile(r"respiratory(?:[- ]rate)?|respiration|breathing")),
    ("spo2", re.compile(r"\bspo2\b|oxygen saturation")),
    ("temperature", re.compile(r"\btemperature\b")),
    ("soil_moisture", re.compile(r"soil moisture|soil water")),
    ("turbidity", re.compile(r"\bturbidity\b")),
    ("ph", re.compile(r"\bph\b")),
)


_TARGET_STOP = frozenset(
    """
    the a an of and or for from with using during in on to by a low cost cheap
    wearable wrist finger chest system method approach model sensor sensors probe
    device data signal recordings recording accuracy estimation measurement
    detection classification prediction monitoring analysis paper study
    ppg ecg imu camera reflectance concentration mapping
    rate error errors
    """.split()
)


def _remember_target(found: set[str], phrase: str) -> None:
    cleaned = re.sub(r"\s+", " ", (phrase or "").strip().lower())
    cleaned = re.split(r"\b(?:from|with|using|during|for|in|on|rather|against|via|and)\b", cleaned)[0]
    cleaned = re.sub(r"^(?:the|a|an|low-cost|cheap|wearable|wrist)\s+", "", cleaned).strip()
    if not cleaned:
        return
    for name, pattern in _TARGET_PATTERNS:
        if pattern.search(cleaned):
            found.add(name)
            return
    words = [word for word in re.findall(r"[a-z0-9\-]{3,}", cleaned) if word not in _TARGET_STOP]
    if not words:
        return
    found.add(words[-1])
    if len(words) >= 2:
        found.add(" ".join(words[-2:]))


def research_targets(text: str) -> set[str]:
    """Measurement targets named in the student's wording or a paper title.

    Known phrases are normalized. Unfamiliar targets stay as the words the
    source used. A contrasted alternative is not treated as the asked target.
    """
    low = (text or "").lower()
    found: set[str] = set()
    contrast = [
        match.span()
        for match in re.finditer(r"\b(?:rather than|instead of|as opposed to)\b[^,.?;]*", low)
    ]

    def contrasted(position: int) -> bool:
        return any(start <= position < end for start, end in contrast)

    for name, pattern in _TARGET_PATTERNS:
        for match in pattern.finditer(low):
            if not contrasted(match.start()):
                found.add(name)
    verb = (
        r"(?:estimate|estimation of|predict|prediction of|measure|measurement of|"
        r"detect|detection of|classify|classification of|monitor|quantify)"
    )
    for match in re.finditer(
        rf"\b{verb}\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,3}})",
        low,
    ):
        if not contrasted(match.start(1)):
            _remember_target(found, match.group(1))
    for match in re.finditer(
        r"\b([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){0,2})\s+"
        r"(?:estimation|prediction|measurement|detection|classification|concentration)\b",
        low,
    ):
        if not contrasted(match.start(1)):
            _remember_target(found, match.group(1))
    return found


def _targets(text: str) -> set[str]:
    return research_targets(text)


def _target_mismatch(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    """A paper whose title names a different measurement target is not direct."""
    intent_text = f"{intent.problem_statement} {intent.domain} {' '.join(intent.search_terms)}".lower()
    wanted = research_targets(intent_text)
    # A bare sensor name is not a measurement target. Do not assume heart rate.
    if not wanted:
        return False
    # Use the title. An abstract aside about another target is not the paper's target.
    found = research_targets(str(paper.get("title") or ""))
    if not found:
        return False
    return wanted.isdisjoint(found)


def classify_relevance(paper: dict[str, Any], intent: ResearchIntent) -> RelevanceClass:
    """Label how closely a paper matches the student's measurement question."""
    blob = _tokens(f"{paper.get('title') or ''} {paper.get('abstract') or ''}")
    problem = _tokens(" ".join(intent.search_terms + [intent.problem_statement or ""]))
    methods = _tokens(" ".join(intent.methods_named + intent.sensors_or_technologies))
    # Exclude ultra-generic tokens so "sensor" alone is not "direct".
    generic = {"sensor", "sensors", "probe", "system", "based", "using", "data", "study"}
    problem_core = problem - generic
    method_core = methods - generic
    problem_hits = len(problem_core & blob)
    method_hits = len(method_core & blob)
    if not paper_passes_topic_gate(paper, intent):
        return "irrelevant"
    if _placement_mismatch(paper, intent) or _target_mismatch(paper, intent):
        return "methodological" if method_hits or problem_hits else "background"
    intent_text = f"{intent.problem_statement} {' '.join(intent.search_terms)}"
    wanted = research_targets(intent_text)
    found = research_targets(str(paper.get("title") or ""))
    if wanted and found and not wanted.isdisjoint(found) and problem_hits >= 1:
        return "direct"
    if problem_hits >= 2 and method_hits >= 1:
        return "direct"
    if method_hits >= 1 or problem_hits >= 2:
        return "methodological"
    if problem_hits >= 1 or method_hits >= 1:
        return "background"
    return "irrelevant"


def has_stable_source_id(paper: dict[str, Any]) -> bool:
    """DOI is preferred but not mandatory when a stable URL or provider id exists."""
    doi = normalize_doi(str(paper.get("doi") or ""))
    if doi and re.match(r"^10\.\d{4,9}/\S+", doi):
        return True
    source = str(
        paper.get("source_id")
        or paper.get("id")
        or paper.get("openalex_id")
        or paper.get("arxiv_id")
        or ""
    ).strip()
    if source:
        return True
    url = str(paper.get("url") or "").strip()
    return bool(re.match(r"^https?://\S+", url, flags=re.I))


def has_usable_publication_metadata(paper: dict[str, Any]) -> bool:
    """Non-DOI keep path: title + authors + venue/source + stable URL/id."""
    title = str(paper.get("title") or "").strip()
    if not title:
        return False
    authors = paper.get("authors") or []
    if isinstance(authors, str):
        authors = [authors] if authors.strip() else []
    if not authors:
        return False
    venue = str(paper.get("venue") or paper.get("source") or paper.get("provider") or "").strip()
    if not venue and not has_stable_source_id(paper):
        return False
    return has_stable_source_id(paper)


_DOI_CACHE: dict[str, dict[str, Any] | None] = {}


def resolve_doi(doi: str) -> dict[str, Any] | None:
    """Resolve a DOI against Crossref. A failed lookup stays unresolved."""
    key = normalize_doi(doi)
    if not key or not re.match(r"^10\.\d{4,9}/\S+", key):
        return None
    if key in _DOI_CACHE:
        return _DOI_CACHE[key]
    request = urllib.request.Request(
        f"https://api.crossref.org/works/{key}",
        headers={"User-Agent": "ResearchFlow/1.0 (mailto:researchflow@local)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=4) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        # A timeout is not a permanent miss. Leave the DOI unresolved and retry later.
        return None
    message = payload.get("message") or {}
    title = ""
    titles = message.get("title") or []
    if titles:
        title = str(titles[0])
    year = None
    issued = ((message.get("issued") or {}).get("date-parts") or [[]])[0]
    if issued:
        year = issued[0]
    record = {"doi": key, "title": title, "year": year}
    _DOI_CACHE[key] = record
    return record


def _titles_agree(left: str, right: str) -> bool:
    def tokens(text: str) -> set[str]:
        return {word for word in re.findall(r"[a-z0-9]{4,}", (text or "").lower())}

    a, b = tokens(left), tokens(right)
    if not a or not b:
        return False
    return len(a & b) >= min(3, len(a), len(b))


def verify_paper(
    paper: dict[str, Any],
    intent: ResearchIntent,
    *,
    resolved_record: dict[str, Any] | None = None,
    resolve: bool = False,
) -> dict[str, Any]:
    """Attach verification fields. Preserve abstract and provider identifiers."""
    item = dict(paper)
    doi = normalize_doi(str(item.get("doi") or ""))
    if doi:
        item["doi"] = doi
    doi_ok = bool(doi and re.match(r"^10\.\d{4,9}/\S+", doi))
    relevant = paper_passes_topic_gate(item, intent)
    source_ok = has_stable_source_id(item) or has_usable_publication_metadata(item)
    item["doi_verified"] = doi_ok
    item["topic_relevant"] = relevant
    item["relevance_class"] = classify_relevance(item, intent)
    record = resolved_record
    if record is None and resolve and doi_ok:
        record = resolve_doi(doi)
    if not doi_ok:
        item["doi_resolution"] = "unresolved"
    elif record:
        title_ok = _titles_agree(str(item.get("title") or ""), str(record.get("title") or ""))
        try:
            year_ok = int(item.get("year") or 0) == int(record.get("year") or 0)
        except (TypeError, ValueError):
            year_ok = False
        if title_ok and year_ok:
            item["doi_resolution"] = "resolved"
            item["resolved_year"] = record.get("year")
            item["resolved_title"] = record.get("title")
        else:
            item["doi_resolution"] = "metadata_mismatch"
            item["resolved_year"] = record.get("year")
            item["resolved_title"] = record.get("title")
    elif item.get("title") and item.get("year"):
        item["doi_resolution"] = "metadata_matched"
    else:
        item["doi_resolution"] = "unresolved"
    item["source_id"] = doi or str(
        item.get("id") or item.get("openalex_id") or item.get("url") or item.get("title") or ""
    )
    item["provider"] = str(item.get("source") or item.get("provider") or "")
    abstract_ok = bool(str(item.get("abstract") or "").strip())
    item["verification_status"] = (
        "topic_rejected"
        if not relevant
        else "abstract_available"
        if doi_ok and abstract_ok
        else "doi_syntax_ok"
        if doi_ok
        else "doi_missing"
        if not source_ok
        else "partial"
    )
    if not relevant:
        item["rejection_reason"] = (
            f"topic_gate: overlap={topic_overlap(item, intent)} "
            f"(need ≥2 problem tokens or a sensor hit); class={item['relevance_class']}"
        )
    elif not source_ok:
        item["rejection_reason"] = "source_missing: no DOI, provider id, or stable URL"
    else:
        item.pop("rejection_reason", None)
    return item


def filter_verified_papers(
    papers: list[dict[str, Any]],
    intent: ResearchIntent,
) -> list[dict[str, Any]]:
    """Drop off-topic and sourceless hits. Do not pad to three."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for paper in papers:
        prior_resolution = paper.get("doi_resolution")
        prior_year = paper.get("resolved_year")
        prior_title = paper.get("resolved_title")
        item = verify_paper(paper, intent)
        if prior_resolution in {"resolved", "metadata_mismatch"}:
            item["doi_resolution"] = prior_resolution
            if prior_year is not None:
                item["resolved_year"] = prior_year
            if prior_title:
                item["resolved_title"] = prior_title
        if not item.get("topic_relevant"):
            continue
        if not (has_stable_source_id(item) or has_usable_publication_metadata(item)):
            continue
        doi_key = normalize_doi(str(item.get("doi") or ""))
        title_key = re.sub(r"[^a-z0-9]+", " ", str(item.get("title") or "").lower()).strip()
        keys = {part for part in (f"doi:{doi_key}" if doi_key else "", f"title:{title_key}" if title_key else "") if part}
        if not keys or keys & seen:
            continue
        seen.update(keys)
        kept.append(item)
    return kept


def explain_topic_rejection(paper: dict[str, Any], intent: ResearchIntent) -> str:
    return (
        f"topic_gate: overlap={topic_overlap(paper, intent)} "
        f"class={classify_relevance(paper, intent)}"
    )
