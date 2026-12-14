"""Verified dataset portals and modality-specific dataset records."""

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


class DatasetRecord(BaseModel):
    """A concrete dataset record (not a portal root)."""

    name: str
    url: str
    publisher: str
    wrist_ppg: str
    accelerometer: str
    ecg_or_reference: str
    sampling_hz: str
    participants: str
    walk_jog_coverage: str
    license_or_access: str
    verification_status: str = "verified_record"
    notes: str = ""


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

# Curated wrist-PPG records. Fields are limited to publicly documented facts;
# unknown fields stay explicit rather than invented.
WRIST_PPG_RECORDS: tuple[DatasetRecord, ...] = (
    DatasetRecord(
        name="PhysioNet Wrist PPG During Exercise",
        url="https://physionet.org/content/wrist/",
        publisher="PhysioNet",
        wrist_ppg="yes (wrist PPG during exercise)",
        accelerometer="check record page (motion context varies by recording)",
        ecg_or_reference="yes (chest-strap ECG reference on the public record)",
        sampling_hz="see PhysioNet record documentation",
        participants="see PhysioNet record documentation",
        walk_jog_coverage="treadmill walking and jogging/running trials",
        license_or_access="PhysioNet credentialed/open access per record terms; download from physionet.org/content/wrist/",
        notes="Closest public match for a walk/jog wrist-PPG study.",
    ),
    DatasetRecord(
        name="PPG-DaLiA",
        url="https://archive.ics.uci.edu/dataset/495/ppg+dalia",
        publisher="UCI Machine Learning Repository",
        wrist_ppg="yes (wrist PPG)",
        accelerometer="yes (accelerometer with PPG)",
        ecg_or_reference="yes (chest ECG reference)",
        sampling_hz="see UCI / original paper documentation",
        participants="15 subjects (public dataset documentation)",
        walk_jog_coverage="daily activities including walking and sports; not a clean walk/jog-only protocol",
        license_or_access="UCI repository terms; download via archive.ics.uci.edu/dataset/495/ppg+dalia",
        notes="Strong for leave-one-subject-out / daily-living generalization; report activity labels carefully.",
    ),
    DatasetRecord(
        name="IEEE Signal Processing Cup 2015 wrist PPG",
        url="",
        publisher="IEEE Signal Processing Cup 2015 organizers / associated releases",
        wrist_ppg="yes (wrist PPG used by TROIKA/JOSS benchmarks)",
        accelerometer="yes in the classical SPC 2015 multimodal setup",
        ecg_or_reference="ECG/reference heart rate provided in the challenge setup",
        sampling_hz="see original SPC 2015 release notes",
        participants="small subject set (challenge release; often cited ~12–23 depending on subset)",
        walk_jog_coverage="high-motion running / exercise trials (classical HR-from-PPG benchmark)",
        license_or_access=(
            "Search the original IEEE Signal Processing Cup 2015 release from the challenge "
            "organizers; do not invent an IEEE DataPort path. Cite the release you actually download."
        ),
        notes="No single canonical DataPort URL is asserted here — verify the release before citing a link.",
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

_FRAMING_TERM_STOP = frozenset(
    """
    quick context final year undergrad undergraduate ece advisor said hello hey hi
    please coach mentor help student project research paper write panic thin idea
    """.split()
)


def verified_dataset_entries() -> list[DatasetEntry]:
    return list(VERIFIED_PORTALS)


def is_ppg_dataset_intent(intent: ResearchIntent) -> bool:
    blob = " ".join(
        intent.search_terms
        + intent.sensors_or_technologies
        + [intent.problem_statement or "", intent.domain or ""]
    ).lower()
    return any(
        token in blob
        for token in (
            "ppg",
            "photoplethysm",
            "heart rate",
            "heart-rate",
            "wearable hr",
            "wrist",
        )
    )


def clean_dataset_search_terms(intent: ResearchIntent) -> str:
    kept: list[str] = []
    for term in intent.search_terms:
        key = term.lower().strip(".-")
        parts = re.split(r"[-_/]+", key)
        if any(part in _FRAMING_TERM_STOP for part in parts if part):
            continue
        if key in _FRAMING_TERM_STOP:
            continue
        kept.append(term)
        if len(kept) >= 6:
            break
    if kept:
        return " ".join(kept)
    sensors = " ".join(intent.sensors_or_technologies[:4]).strip()
    return sensors or "wrist PPG heart rate"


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


def render_wrist_ppg_records(intent: ResearchIntent) -> str:
    terms = clean_dataset_search_terms(intent)
    lines = [
        "## Dataset sources (wrist PPG records)",
        "These are concrete dataset records for wrist PPG heart-rate work — not generic portal roots.",
        f"Problem terms used for matching: {terms}",
        "",
        "| Dataset | Wrist PPG | Accelerometer | ECG/reference | Sampling | Participants | Walk/jog | Access |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in WRIST_PPG_RECORDS:
        url = entry.url or "(search original SPC 2015 release; no invented DataPort path)"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{entry.name} ({url})",
                    entry.wrist_ppg,
                    entry.accelerometer,
                    entry.ecg_or_reference,
                    entry.sampling_hz,
                    entry.participants,
                    entry.walk_jog_coverage,
                    entry.license_or_access,
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        "Distinguish datasets that contain the necessary wrist PPG + reference signals "
        "from generic repositories that are only topically related. Still collect a small "
        "pilot on your own sensor against a chest reference; report walk and jog separately."
    )
    for entry in WRIST_PPG_RECORDS:
        if entry.notes:
            lines.append(f"- {entry.name}: {entry.notes}")
    return "\n".join(lines)


def render_verified_datasets(intent: ResearchIntent) -> str:
    if is_ppg_dataset_intent(intent):
        return render_wrist_ppg_records(intent)
    terms = clean_dataset_search_terms(intent)
    lines = [
        "## Dataset sources",
        "Search these verified portals with the problem terms. Portal roots are verified;",
        "specific dataset records are not claimed until you open and cite them.",
        f"Suggested search terms: {terms}",
    ]
    for entry in VERIFIED_PORTALS:
        lines.append(
            f"- {entry.name} ({entry.publisher}): {entry.url} "
            f"[status={entry.verification_status}]"
        )
    return "\n".join(lines)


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
    if intent is not None and "datasets" in intent.requested_sections:
        # Ensure verified sources remain available after scrubbing.
        if is_ppg_dataset_intent(intent):
            if "physionet.org/content/wrist" not in text.lower() and "ppg+dalia" not in text.lower():
                text = text.rstrip() + "\n\n" + render_verified_datasets(intent)
        elif "https://archive.ics.uci.edu" not in text:
            text = text.rstrip() + "\n\n" + render_verified_datasets(intent)
    return text


def dataset_pack_entries() -> list[dict[str, Any]]:
    return [entry.model_dump() for entry in VERIFIED_PORTALS]


def wrist_ppg_record_entries() -> list[dict[str, Any]]:
    return [entry.model_dump() for entry in WRIST_PPG_RECORDS]
