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

from .research_intent import ResearchIntent, focused_search_query, scientific_query_core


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


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>])")
_RECORD_PATH = re.compile(r"^/(?:records|record)/[^/]+/?$")


def escape_untrusted_markdown(value: object) -> str:
    """Render external metadata as inert text. Markdown and HTML stay literal."""
    text = html.unescape(str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def escape_retrieved_markdown(value: object) -> str:
    """Keep scholarly titles readable while neutralizing links, images, and HTML."""
    text = html.unescape(str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\`\[\]()!])", r"\\\1", text)


def validated_dataset_record_url(url: str) -> str | None:
    """Accept a record URL only when the existing dataset-host allowlist accepts it.

    A Zenodo hit is not trusted merely because the URL starts with http. The
    portal root is a search entry point, not a record.
    """
    raw = (url or "").strip()
    if not raw.lower().startswith("https://"):
        return None
    if not is_allowlisted_dataset_url(raw):
        return None
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return None
    if host != "zenodo.org":
        return None
    if not _RECORD_PATH.match(parsed.path or ""):
        return None
    return f"https://zenodo.org{parsed.path.rstrip('/')}"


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


def _plain_metadata(value: object) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _record_matches(
    intent: ResearchIntent,
    title: str,
    description: str,
    labels: str = "",
) -> bool:
    """Match a record from its metadata. The title does not have to repeat the target."""
    from .doi_verify import intent_targets, paper_mentions_target

    title_text = _plain_metadata(title)
    description_text = _plain_metadata(description)
    label_text = _plain_metadata(labels)
    blob = f"{title_text} {description_text} {label_text}".lower()
    targets = intent_targets(intent)
    if targets:
        # Discovery can use the name. Verification needs the target in metadata
        # or documentation, not a guess from a dataset nickname.
        if not (description_text or label_text):
            return False
        if not paper_mentions_target(
            {"title": title_text, "abstract": f"{description_text} {label_text}"},
            targets,
        ):
            return False
        from .doi_verify import (
            _asked_method_families,
            _measurement_context_terms,
            _method_families_in,
            _paper_matches_asked_method,
        )

        if not _paper_matches_asked_method(
            {"title": title_text, "abstract": f"{description_text} {label_text}"},
            intent,
        ):
            asked = _asked_method_families(intent)
            found = _method_families_in(blob)
            if asked and (not found or asked.isdisjoint(found)):
                return False
        context = _measurement_context_terms(intent)
        if not context:
            return True
        from .doi_verify import _SETUP_TERMS, _term_in_blob

        setup = [term for term in context if term in _SETUP_TERMS]
        imaging = [
            term
            for term in setup
            if term
            in {
                "smartphone",
                "smartphone-based",
                "camera",
                "cameras",
                "photographs",
                "photography",
                "reflectance",
                "hyperspectral",
                "imagery",
                "imaging",
                "uav",
                "drone",
                "rgb",
                "ppg",
            }
        ]
        # A named imaging or sensing setup is required. A lab colorimetric assay
        # is not a smartphone imaging record, and the sample alone is not enough.
        if imaging:
            # Generic "image" wording is not enough for a named UAV or
            # hyperspectral record. Camera and photograph asks may still match images.
            return any(_term_in_blob(term, blob) for term in imaging)
        if setup:
            return any(_term_in_blob(term, blob) for term in setup)
        return any(_term_in_blob(term, blob) or term in blob for term in context)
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


def _zenodo_records(query: str) -> list[dict[str, Any]] | None:
    """Return retrieved Zenodo hits. None means the lookup failed and must not be cached."""
    # Ask for more than the display cap. Publications are common Zenodo hits and
    # are dropped later, so a short page can hide the matching dataset.
    params = urllib.parse.urlencode({"q": query, "size": "15", "sort": "bestmatch"})
    payload = _http_json(f"https://zenodo.org/api/records?{params}")
    if payload is None:
        return None
    hits = (payload.get("hits") or {}).get("hits") or []
    records: list[dict[str, Any]] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        links = hit.get("links") if isinstance(hit.get("links"), dict) else {}
        url = validated_dataset_record_url(str(links.get("self_html") or links.get("html") or ""))
        title = str(meta.get("title") or "").strip()
        if not title or not url:
            continue
        resource = meta.get("resource_type") if isinstance(meta.get("resource_type"), dict) else {}
        kind = str(resource.get("type") or "").strip().lower()
        # Zenodo also hosts papers and software. Those are not dataset records.
        if kind != "dataset":
            continue
        description = _plain_metadata(meta.get("description") or "")
        keywords = meta.get("keywords") or []
        if not isinstance(keywords, list):
            keywords = [keywords]
        license_info = meta.get("license")
        if isinstance(license_info, dict):
            license_id = str(license_info.get("id") or "").strip()
        else:
            license_id = str(license_info or "").strip()
        creators = meta.get("creators") or []
        authors: list[str] = []
        if isinstance(creators, list):
            for creator in creators[:8]:
                if isinstance(creator, dict) and creator.get("name"):
                    authors.append(str(creator.get("name")))
                elif isinstance(creator, str) and creator.strip():
                    authors.append(creator.strip())
        doi = str(hit.get("doi") or meta.get("doi") or "").strip()
        records.append(
            {
                "name": title,
                "url": url,
                "publisher": "Zenodo",
                "identifier": str(hit.get("id") or doi or url),
                "doi": doi,
                "license": license_id,
                "authors": ", ".join(authors),
                "description": description,
                "description_full": description,
                "labels": ", ".join(str(item) for item in keywords[:6]),
                "resource_type": kind,
                "verification_status": "retrieved",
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


def _checked_record(intent: ResearchIntent, record: dict[str, Any]) -> dict[str, Any] | None:
    """Promote a retrieved record only after URL and metadata checks pass."""
    url = validated_dataset_record_url(str(record.get("url") or ""))
    name = str(record.get("name") or "").strip()
    if not url or not name:
        return None
    kind = str(record.get("resource_type") or "").strip().lower()
    if kind and kind != "dataset":
        return None
    description = _plain_metadata(record.get("description_full") or record.get("description") or "")
    labels = _plain_metadata(record.get("labels") or record.get("keywords") or "")
    if not _record_matches(intent, name, description, labels):
        return None
    checked = dict(record)
    checked["url"] = url
    checked["name"] = _plain_metadata(name)
    checked["description"] = description
    checked["labels"] = labels
    checked["url_validated"] = True
    checked["metadata_checked"] = True
    # Verification here means the allowlisted record URL and the metadata checks
    # passed. The record page was not independently opened.
    checked["verification_status"] = "verified_record"
    return checked


def lookup_dataset_records(intent: ResearchIntent) -> list[dict[str, Any]]:
    """Return record-level matches. Portal roots are never treated as records."""
    queries: list[str] = []
    for candidate in (
        focused_search_query(intent),
        scientific_query_core(intent),
        " ".join(intent.search_terms[:6]),
    ):
        key = re.sub(r"\s+", " ", candidate or "").strip()
        if key and key not in queries:
            queries.append(key)
    if not queries:
        return []
    cache_key = " || ".join(queries)
    if cache_key in _RECORD_CACHE:
        return list(_RECORD_CACHE[cache_key])
    failed = False
    found: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def _absorb(rows: list[dict[str, Any]]) -> None:
        for record in rows:
            if not isinstance(record, dict):
                continue
            url = str(record.get("url") or "")
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            found.append(record)

    if _RECORD_FETCHER is not None:
        try:
            _absorb(list(_RECORD_FETCHER(queries[0]) or []))
        except Exception:
            failed = True
    elif _live_dataset_lookup_enabled():
        any_success = False
        for index, query in enumerate(queries[:2]):
            fetched = _zenodo_records(query)
            if fetched is None:
                # A failed first lookup is not "no dataset". Do not hide it
                # behind a later query in the same call.
                if index == 0:
                    failed = True
                    break
                continue
            any_success = True
            _absorb(fetched)
            if any(_checked_record(intent, record) for record in found):
                break
        if not failed:
            failed = not any_success
    verified = []
    for record in found:
        checked = _checked_record(intent, record)
        if checked is not None:
            verified.append(checked)
    # A timeout or HTTP error is not "no dataset". Do not cache that failure.
    if not failed:
        _RECORD_CACHE[cache_key] = verified
    return list(verified)


def render_verified_datasets(intent: ResearchIntent) -> str:
    terms = (
        focused_search_query(intent)
        or scientific_query_core(intent)
        or " ".join(intent.search_terms[:6])
        or intent.problem_statement[:80]
    )
    records = lookup_dataset_records(intent)
    lines = [
        "## Dataset sources",
        "Portal roots are search entry points. They are not verified dataset records.",
        f"Suggested search terms: {terms}",
    ]
    verified = [
        record
        for record in records
        if record.get("verification_status") == "verified_record"
        and record.get("url_validated")
        and record.get("metadata_checked")
        and validated_dataset_record_url(str(record.get("url") or ""))
    ]
    if verified:
        lines.append("Verified dataset records:")
        for record in verified[:5]:
            labels = escape_untrusted_markdown(record.get("labels") or "variables not stated in the record")
            identifier = escape_untrusted_markdown(
                record.get("identifier") or record.get("doi") or "identifier not stated in the record"
            )
            license_id = escape_untrusted_markdown(
                record.get("license") or "license not stated in the record"
            )
            evidence = escape_untrusted_markdown(
                str(record.get("description") or "relevance evidence not stated in the record")[:180]
            )
            authors = escape_untrusted_markdown(record.get("authors") or "authors not stated in the record")
            name = escape_untrusted_markdown(record.get("name") or "untitled record")
            url = validated_dataset_record_url(str(record.get("url") or "")) or ""
            lines.append(
                f"- {name}: {url} "
                f"[status=verified_record; identifier: {identifier}; "
                f"license: {license_id}; authors: {authors}; variables: {labels}; "
                f"relevance: {evidence}]"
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
