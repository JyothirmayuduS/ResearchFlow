"""Verified dataset portal allowlist. Invented paths are not labeled available."""

from __future__ import annotations

import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from pydantic import BaseModel

from .research_intent import ResearchIntent, scientific_query_core


class DatasetEntry(BaseModel):
    name: str
    url: str
    publisher: str
    verification_status: str = "verified_portal"


VERIFIED_PORTALS: tuple[DatasetEntry, ...] = (
    DatasetEntry(
        name="Kaggle",
        url="https://www.kaggle.com/datasets",
        publisher="Kaggle",
        verification_status="verified_portal",
    ),
    DatasetEntry(
        name="UCI Machine Learning Repository",
        url="https://archive.ics.uci.edu",
        publisher="University of California, Irvine",
        verification_status="verified_portal",
    ),
    DatasetEntry(
        name="Figshare",
        url="https://figshare.com",
        publisher="Figshare",
        verification_status="verified_portal",
    ),
    DatasetEntry(
        name="Zenodo",
        url="https://zenodo.org",
        publisher="CERN / OpenAIRE",
        verification_status="verified_portal",
    ),
    DatasetEntry(
        name="IEEE DataPort",
        url="https://ieee-dataport.org",
        publisher="IEEE",
        verification_status="verified_portal",
    ),
    DatasetEntry(
        name="Papers with Code",
        url="https://paperswithcode.com/datasets",
        publisher="Papers with Code",
        verification_status="verified_portal",
    ),
    DatasetEntry(
        name="OpenML",
        url="https://www.openml.org",
        publisher="OpenML",
        verification_status="verified_portal",
    ),
)

# Known broken paths the model invents for general water asks.
_BROKEN_DATASET_URLS = (
    "https://archive.ics.uci.edu/ml/datasets/Water+Quality",
    "http://archive.ics.uci.edu/ml/datasets/Water+Quality",
    "https://archive.ics.uci.edu/ml/datasets/water+quality",
)

_ALLOWLIST_HOSTS = frozenset(
    {
        "www.kaggle.com",
        "archive.ics.uci.edu",
        "figshare.com",
        "zenodo.org",
        "ieee-dataport.org",
        "paperswithcode.com",
        "www.openml.org",
        "openml.org",
        "ismn.earth",
        "data.mendeley.com",
        "openaq.org",
        "www.airnow.gov",
        "www.epa.gov",
        "www2.purpleair.com",
        "physionet.org",
    }
)


def verified_dataset_entries() -> list[DatasetEntry]:
    return list(VERIFIED_PORTALS)


def is_allowlisted_dataset_url(url: str) -> bool:
    low = (url or "").strip().lower()
    if not low.startswith("http"):
        return False
    if any(broken.lower() == low.rstrip("/") for broken in _BROKEN_DATASET_URLS):
        return False
    # Exact portal roots and known pack URLs are allowed; invented UCI dataset paths are not.
    if "/ml/datasets/" in low and "archive.ics.uci.edu" in low:
        return False
    match = re.match(r"https?://([^/]+)", low)
    if not match:
        return False
    return match.group(1) in _ALLOWLIST_HOSTS


_RECORD_FETCHER: Callable[[str], list[dict[str, Any]]] | None = None
_RECORD_CACHE: dict[str, list[dict[str, Any]]] = {}


def set_dataset_record_fetcher(
    fetcher: Callable[[str], list[dict[str, Any]]] | None,
) -> None:
    """Test hook. Production uses the public record APIs."""
    global _RECORD_FETCHER
    _RECORD_FETCHER = fetcher
    _RECORD_CACHE.clear()


def _http_json(url: str, timeout: float = 4.0) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ResearchFlow/1.0", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        json.JSONDecodeError,
        ValueError,
        OSError,
    ):
        return None
    return payload if isinstance(payload, dict) else None


def _record_matches(intent: ResearchIntent, title: str, description: str) -> bool:
    """A verified record must mention the asked measurement target when one exists."""
    from .doi_verify import intent_targets, paper_mentions_target

    blob = f"{title} {description}".lower()
    targets = intent_targets(intent)
    if targets:
        # A passing mention in a long description is not a verified record of that target.
        if not paper_mentions_target({"title": title, "abstract": ""}, targets):
            return False
        from .doi_verify import _measurement_context_terms

        context = _measurement_context_terms(intent)
        if not context:
            return True
        blob = f"{title} {description}".lower()
        from .doi_verify import _SETUP_TERMS, _term_in_blob

        setup = [term for term in context if term in _SETUP_TERMS]
        # A named measurement setup is required. The sample alone is not enough:
        # a peatland water-chemistry table is not a hyperspectral imaging record.
        if setup:
            return any(_term_in_blob(term, blob) for term in setup)
        return any(term in blob for term in context)
    core = scientific_query_core(intent).lower().split()
    needles = [
        term
        for term in core[:6]
        if len(term) >= 4 and term not in {"machine", "learning", "computer", "vision", "smartphone"}
    ]
    if not needles:
        needles = [term for term in intent.search_terms[:6] if len(term) >= 4]
    if not needles:
        return False
    hits = sum(1 for term in needles if term in blob)
    return hits >= 2


def _zenodo_records(query: str) -> list[dict[str, Any]]:
    # Ask for more than the display cap. Publications are common Zenodo hits and
    # are dropped later, so a short page can hide the matching dataset.
    params = urllib.parse.urlencode({"q": query, "size": "15", "sort": "bestmatch"})
    payload = _http_json(f"https://zenodo.org/api/records?{params}")
    hits = ((payload or {}).get("hits") or {}).get("hits") or []
    records: list[dict[str, Any]] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        links = hit.get("links") if isinstance(hit.get("links"), dict) else {}
        url = str(links.get("self_html") or links.get("html") or "").strip()
        title = str(meta.get("title") or "").strip()
        if not title or not url.startswith("http"):
            continue
        resource = meta.get("resource_type") if isinstance(meta.get("resource_type"), dict) else {}
        kind = str(resource.get("type") or "").strip().lower()
        # Zenodo also hosts papers and software. Those are not dataset records.
        if kind and kind != "dataset":
            continue
        description = html.unescape(re.sub(r"<[^>]+>", " ", str(meta.get("description") or "")))
        keywords = meta.get("keywords") or []
        license_info = meta.get("license")
        if isinstance(license_info, dict):
            license_id = str(license_info.get("id") or "").strip()
        else:
            license_id = str(license_info or "").strip()
        doi = str(hit.get("doi") or meta.get("doi") or "").strip()
        records.append(
            {
                "name": title,
                "url": url,
                "publisher": "Zenodo",
                "identifier": str(hit.get("id") or doi or url),
                "doi": doi,
                "license": license_id,
                "description": description[:400],
                "labels": ", ".join(str(item) for item in keywords[:6]),
                "verification_status": "verified_record",
            }
        )
    return records


def _live_dataset_lookup_enabled() -> bool:
    flag = os.getenv("DATASET_RECORD_LOOKUP", "").strip().lower()
    if flag in {"0", "off", "false", "no"}:
        return False
    if flag in {"1", "on", "true", "yes"}:
        return True
    # Unit tests must stay offline unless a fixture fetcher is installed.
    return "unittest" not in sys.modules


def lookup_dataset_records(intent: ResearchIntent) -> list[dict[str, Any]]:
    """Return record-level matches. Portal roots are never treated as records."""
    query = scientific_query_core(intent) or " ".join(intent.search_terms[:6])
    if not query:
        return []
    if query in _RECORD_CACHE:
        return list(_RECORD_CACHE[query])
    if _RECORD_FETCHER is not None:
        found = list(_RECORD_FETCHER(query) or [])
    elif _live_dataset_lookup_enabled():
        found = _zenodo_records(query)
    else:
        found = []
    verified = [
        record
        for record in found
        if record.get("url")
        and record.get("name")
        and _record_matches(intent, str(record.get("name") or ""), str(record.get("description") or ""))
    ]
    _RECORD_CACHE[query] = verified
    return list(verified)


def render_verified_datasets(intent: ResearchIntent) -> str:
    terms = scientific_query_core(intent) or " ".join(intent.search_terms[:6]) or intent.problem_statement[:80]
    records = lookup_dataset_records(intent)
    lines = [
        "## Dataset sources",
        "Portal roots are search entry points. They are not verified dataset records.",
        f"Suggested search terms: {terms}",
    ]
    if records:
        lines.append("Verified dataset records:")
        for record in records[:5]:
            labels = record.get("labels") or "variables not stated in the record"
            identifier = record.get("identifier") or record.get("doi") or "identifier not stated in the record"
            license_id = record.get("license") or "license not stated in the record"
            evidence = record.get("description") or "relevance evidence not stated in the record"
            lines.append(
                f"- {record.get('name')}: {record.get('url')} "
                f"[status=verified_record; identifier: {identifier}; "
                f"license: {license_id}; variables: {labels}; "
                f"relevance: {str(evidence)[:180]}]"
            )
    else:
        lines.append("No suitable verified dataset record was found.")
    lines.append("Search entry points:")
    for entry in VERIFIED_PORTALS:
        lines.append(
            f"- {entry.name} ({entry.publisher}): {entry.url} "
            f"[status={entry.verification_status}]"
        )
    return "\n".join(lines)


_PORTAL_ROOTS = frozenset(
    {
        "https://www.kaggle.com/datasets",
        "https://archive.ics.uci.edu",
        "https://figshare.com",
        "https://zenodo.org",
        "https://ieee-dataport.org",
        "https://paperswithcode.com/datasets",
        "https://www.openml.org",
        "https://openml.org",
        "https://physionet.org",
    }
)


def _is_unverified_record(url: str) -> bool:
    host = re.match(r"https?://([^/]+)", (url or "").lower())
    if not host or host.group(1) not in _ALLOWLIST_HOSTS:
        return False
    return url.rstrip("/").lower() not in _PORTAL_ROOTS


def _label_unverified_records(text: str) -> str:
    """A record URL stays visible, but it is not a verified record until opened."""

    def label_markdown(match: re.Match[str]) -> str:
        url = match.group(1)
        if not _is_unverified_record(url):
            return match.group(0)
        tail = text[match.end() : match.end() + 32].lower()
        if "unverified record mention" in tail:
            return match.group(0)
        # Keep the destination intact. The status sits after the link.
        return f"]({url}) (unverified record mention)"

    labelled = re.sub(r"\]\((https?://[^)\s]+)\)", label_markdown, text)

    def replace(match: re.Match[str]) -> str:
        url = match.group(0).rstrip(".,;")
        trailing = match.group(0)[len(url) :]
        if match.start() >= 2 and labelled[match.start() - 2 : match.start()] == "](":
            return match.group(0)
        if not _is_unverified_record(url):
            return match.group(0)
        if "unverified record mention" in labelled[match.end() : match.end() + 40].lower():
            return match.group(0)
        return f"{url} (unverified record mention){trailing}"

    return re.sub(r"https?://[^\s)|]+", replace, labelled)


def scrub_dataset_urls(reply: str, intent: ResearchIntent | None = None) -> str:
    """Remove broken or invented dataset URLs from coaching prose."""
    text = reply or ""
    for broken in _BROKEN_DATASET_URLS:
        text = text.replace(broken, "https://archive.ics.uci.edu")
    # Drop unverified UCI ml/datasets paths.
    text = re.sub(
        r"https?://archive\.ics\.uci\.edu/ml/datasets/[^\s)|]+",
        "https://archive.ics.uci.edu",
        text,
        flags=re.I,
    )
    text = _label_unverified_records(text)
    if intent is not None and "datasets" in intent.requested_sections:
        # Ensure verified portals remain available after scrubbing.
        if "https://archive.ics.uci.edu" not in text:
            text = text.rstrip() + "\n\n" + render_verified_datasets(intent)
    return text


def dataset_pack_entries() -> list[dict[str, Any]]:
    return [entry.model_dump() for entry in VERIFIED_PORTALS]
