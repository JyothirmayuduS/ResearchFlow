"""Verified dataset portal allowlist. Invented paths are not labeled available."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from .research_intent import ResearchIntent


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


def render_verified_datasets(intent: ResearchIntent) -> str:
    terms = " ".join(intent.search_terms[:6]) or intent.problem_statement[:80]
    lines = [
        "## Dataset sources",
        "These portal roots are verified search entry points.",
        "A named dataset is a verified record only after its own page is opened and cited.",
        "Dataset names mentioned in retrieved papers stay paper mentions until that check.",
        f"Suggested search terms: {terms}",
    ]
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
