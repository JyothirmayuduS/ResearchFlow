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
        "Search these verified portals with the problem terms. Portal roots are verified; "
        "specific dataset records are not claimed until you open and cite them.",
        "",
        f"Suggested search: `{terms}`",
        "",
        "| Portal | Publisher | URL |",
        "| --- | --- | --- |",
    ]
    for entry in VERIFIED_PORTALS:
        lines.append(
            f"| [{entry.name}]({entry.url}) | {entry.publisher} | [{entry.url}]({entry.url}) |"
        )
    return "\n".join(lines)


def scrub_dataset_urls(reply: str, intent: ResearchIntent | None = None, *, ensure_portals: bool = True) -> str:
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
    if ensure_portals and intent is not None and "datasets" in intent.requested_sections:
        # Ensure verified portals remain available after scrubbing.
        if "https://archive.ics.uci.edu" not in text:
            text = text.rstrip() + "\n\n" + render_verified_datasets(intent)
    return text


def dataset_pack_entries() -> list[dict[str, Any]]:
    return [entry.model_dump() for entry in VERIFIED_PORTALS]
