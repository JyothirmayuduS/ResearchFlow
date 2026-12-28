"""Conservative catalog-level publication and evidence permission checks.

Only provider-normalized records with positive publication metadata are accepted
on the live route. A DOI-shaped string, venue name, OA flag, or preprint cross-link
is not publication proof. Catalog assertions are not independent DOI resolution,
a guarantee of peer review, or a guarantee that no retraction exists.
"""
from __future__ import annotations

from datetime import date
import hashlib
import re
import unicodedata
from typing import Any
from urllib.parse import unquote, urlparse

from .doi_verify import normalize_doi

# Only explicit, permissive published-version licenses qualify abstract text.
# This is a conservative live use gate, not a training-rights certification.
_LICENSES = {
    "cc-by": "cc-by", "cc by": "cc-by", "cc-by-4.0": "cc-by",
    "cc by 4.0": "cc-by", "cc0": "cc0", "cc0-1.0": "cc0",
    "cc by 3.0": "cc-by", "cc-by-3.0": "cc-by",
}
_DOI = re.compile(r"10\.\d{4,9}/[^\s<>\x00-\x1f\x7f\"']+", re.I)
_NONPAPER_TITLE = re.compile(
    r"^(?:(?:retraction(?: notice)?|withdrawal(?: notice)?|corrigendum|erratum|expression of concern|"
    r"editorial notice|table of contents|cover image|front matter)\b|correction\s*[:：])", re.I
)
_NEGATIVE_UPDATE = re.compile(
    r"\b(?:retract\w*|withdraw\w*|expression of concern|removal|removed)\b", re.I
)
# PubMed indexes many types that are not articles. Require an explicit article
# type as well as positive journal metadata, and reject negative notices.
_MED_ARTICLE_TYPES = {
    "journal article", "review", "systematic review", "meta-analysis",
    "clinical trial", "randomized controlled trial", "observational study",
    "comparative study", "evaluation study", "validation study", "case reports",
    "research article",
}
_MED_NEGATIVE = re.compile(
    r"preprint|retract|withdraw|expression of concern|erratum|corrected and republished|"
    r"published erratum|editorial|comment|letter|news|meeting abstract", re.I
)


def title_key(value: Any) -> str:
    """Case/Unicode/punctuation-normalized title identity (not fuzzy entailment)."""
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(value or "")).casefold()))


def doi_value(value: Any) -> str:
    doi = normalize_doi(str(value or ""))
    return doi if _DOI.fullmatch(doi) else ""


def accepted_license(raw: Any) -> str:
    s = str(raw or "").strip().lower().rstrip("/")
    if s in _LICENSES:
        return _LICENSES[s]
    # Exact Creative Commons host and license path; never infer from 'open access'.
    try:
        u = urlparse(s)
    except ValueError:
        return ""
    if u.scheme in ("http", "https") and u.netloc == "creativecommons.org" and not u.query and not u.fragment:
        if re.fullmatch(r"/licenses/by/(?:2\.0|2\.5|3\.0|4\.0)", u.path):
            return "cc-by"
        if u.path == "/publicdomain/zero/1.0":
            return "cc0"
    return ""


def crossref_publication(record: dict[str, Any]) -> dict[str, Any]:
    blocked = any(
        _NEGATIVE_UPDATE.search(str(x.get("type") or "").replace("-", " "))
        for name in ("update-to", "updated-by")
        for x in (record.get(name) or [])
        if isinstance(x, dict)
    )
    relations = record.get("relation")
    if isinstance(relations, dict):
        blocked = blocked or any(_NEGATIVE_UPDATE.search(str(k).replace("-", " ")) for k in relations)
    license_names: set[str] = set()
    # Require explicit published (version-of-record) applicability and start date
    # not in the future. A TDM-only or accepted manuscript license is not enough.
    for entry in record.get("license") or []:
        if not isinstance(entry, dict) or entry.get("content-version") != "vor":
            continue
        start_record = entry.get("start")
        if not isinstance(start_record, dict):
            # Unknown/malformed declaration never grants abstract use.
            license_names.add("")
            continue
        parts = (start_record.get("date-parts") or [[]])
        try:
            start = date(*[int(x) for x in parts[0]])
        except (ValueError, TypeError, IndexError, KeyError):
            license_names.add("")
            continue
        if start <= date.today():
            license_names.add(accepted_license(entry.get("URL")))
    # If mixed/restrictive declarations disagree, keep metadata only.
    license_ok = next(iter(license_names)) if len(license_names) == 1 and "" not in license_names else ""
    dates = record.get("published") or record.get("published-print") or record.get("published-online")
    try:
        parts = dates["date-parts"][0]
        published_date = date(int(parts[0]), int(parts[1]) if len(parts) > 1 else 1, int(parts[2]) if len(parts) > 2 else 1)
        date_confirmed = published_date <= date.today()
    except (ValueError, TypeError, KeyError, IndexError):
        date_confirmed = False
    return {
        "publication_kind": str(record.get("type") or "").lower(),
        "published_version": bool(date_confirmed and record.get("type") in ("journal-article", "proceedings-article")),
        "publication_blocked": blocked,
        "retraction_status": "known_or_flagged" if blocked else "unknown",
        "abstract_license": license_ok,
    }


def openalex_publication(record: dict[str, Any]) -> dict[str, Any]:
    loc = record.get("primary_location") or {}
    loc = loc if isinstance(loc, dict) else {}
    source = loc.get("source") or {}
    source = source if isinstance(source, dict) else {}
    kind = record.get("type")
    top_raw = record.get("doi")
    top = doi_value(top_raw)
    loc_dois = []
    # API versions provide different location ID forms. Require agreement across
    # every explicit location DOI when the work has a DOI; do not attach a
    # preprint work DOI to a different published-version record's license.
    if loc.get("doi"):
        loc_dois.append(doi_value(loc["doi"]))
    native = str(loc.get("id") or "")
    if native.lower().startswith("doi:"):
        loc_dois.append(doi_value(unquote(native[4:])))
    landing = str(loc.get("landing_page_url") or "")
    if re.match(r"^https?://(?:dx\.)?doi\.org/", landing, re.I):
        loc_dois.append(doi_value(unquote(landing)))
    identity_conflict = bool(
        (top_raw and not top)
        or (loc_dois and (not all(loc_dois) or len(set(loc_dois)) != 1))
        or (top and loc_dois and any(d != top for d in loc_dois))
        # Missing location identity does not positively bind the work DOI.
        or (top and not loc_dois)
    )
    published = (
        kind in ("article", "review", "conference-paper", "proceedings-article")
        and source.get("type") in ("journal", "conference", "book series")
        and loc.get("version") == "publishedVersion"
        and not identity_conflict
    )
    blocked = (record.get("is_retracted") is True or record.get("is_pulled") is True
               or source.get("is_suspected_hijacked") is True)
    return {
        "publication_kind": str(kind or ""),
        "published_version": published,
        "publication_conflict": identity_conflict,
        "publication_blocked": blocked,
        "retraction_status": "known_or_flagged" if blocked else "no_catalog_flag" if record.get("is_retracted") is False else "unknown",
        "abstract_license": accepted_license(loc.get("license")) if published else "",
    }


def medical_publication(
    publication_types: list[str], *, source: str, record_id: str, journal: str,
    license_name: Any = None, blocked: bool = False,
) -> dict[str, Any]:
    types = {str(x).strip().casefold() for x in publication_types if str(x).strip()}
    negative = any(_MED_NEGATIVE.search(x) for x in types)
    source = str(source or "").upper()
    record_id = str(record_id or "").strip()
    known_id = (source == "MED" and bool(re.fullmatch(r"\d+", record_id))) or (
        source == "PMC" and bool(re.fullmatch(r"PMC\d+", record_id, re.I))
    )
    published = bool(known_id and journal and types & _MED_ARTICLE_TYPES and not negative)
    return {
        "publication_kind": ", ".join(sorted(types)),
        "published_version": published,
        "publication_blocked": blocked or any(_NEGATIVE_UPDATE.search(x) for x in types),
        "retraction_status": "known_or_flagged" if blocked or any(_NEGATIVE_UPDATE.search(x) for x in types) else "unknown",
        "abstract_license": accepted_license(license_name) if published else "",
        "catalog_id": record_id if known_id else "",
        "catalog_namespace": source if known_id else "",
    }


def publication_rejection(paper: dict[str, Any]) -> str:
    """Stable reason code for an unconfirmed/non-research source; empty if eligible."""
    if paper.get("publication_conflict"):
        return "conflicting_catalog_identity"
    if paper.get("is_retracted") is True or paper.get("publication_blocked") is True:
        return "retracted_or_editorially_flagged"
    if str(paper.get("source") or "") not in {"crossref", "openalex", "europepmc", "pubmed"}:
        return "provider_not_publication_authority"
    if paper.get("published_version") is not True:
        return "publication_version_unconfirmed"
    title_raw = paper.get("title")
    title = title_raw.strip() if isinstance(title_raw,str) else ""
    if not title or _NONPAPER_TITLE.search(title):
        return "nonresearch_record"
    venue, authors = paper.get("venue"), paper.get("authors")
    if (not isinstance(venue, str) or not venue.strip() or not isinstance(authors, list)
        or not authors or any(not isinstance(a, str) or not a.strip() for a in authors)):
        return "publication_metadata_incomplete"
    year = paper.get("year")
    if isinstance(year, bool) or not isinstance(year, int) or year < 1 or year > date.today().year:
        return "publication_date_unconfirmed"
    # Either a valid DOI reported by the catalog, or a provider-specific
    # stable identifier. Never accept an arbitrary web URL as publication ID.
    if doi_value(paper.get("doi")):
        return ""
    ns = str(paper.get("catalog_namespace") or "")
    rid = str(paper.get("catalog_id") or "")
    if str(paper.get("source")) in {"europepmc", "pubmed"} and (
        (ns == "MED" and re.fullmatch(r"\d+", rid)) or (ns == "PMC" and re.fullmatch(r"PMC\d+", rid, re.I))
    ):
        return ""
    if str(paper.get("source")) == "openalex" and re.fullmatch(r"https://openalex\.org/W\d+", str(paper.get("openalex_id") or "")):
        return ""
    return "publication_identity_unconfirmed"


def publishable_record(paper: dict[str, Any]) -> dict[str, Any]:
    """Return an eligible, own-record-bound copy; unknown text rights => metadata only."""
    if publication_rejection(paper):
        raise ValueError("source is not a confirmed published paper")
    row = dict(paper)
    row["doi"] = doi_value(row.get("doi")) or None
    if row["doi"]:
        row["url"] = f"https://doi.org/{row['doi']}"
    elif row.get("catalog_namespace") == "MED":
        row["url"] = f"https://pubmed.ncbi.nlm.nih.gov/{row['catalog_id']}/"
    elif row.get("catalog_namespace") == "PMC":
        row["url"] = f"https://europepmc.org/articles/{row['catalog_id']}"
    else:
        row["url"] = row["openalex_id"]
    license_ok = accepted_license(row.get("abstract_license"))
    # Never derive a license or actual abstract from another provider by DOI
    # alone; the same paper may have variants, and rights differ by version.
    abstract = str(row.get("abstract") or "").strip() if license_ok else ""
    row["abstract"] = abstract[:1500]
    row["abstract_license"] = license_ok
    row["abstract_sha256"] = hashlib.sha256(row["abstract"].encode("utf-8")).hexdigest() if row["abstract"] else ""
    row["publication_status"] = "catalog_confirmed_published"
    row["license_status"] = "explicit_permissive_catalog_license" if license_ok else "unknown_or_restricted"
    row["evidence_status"] = "abstract_level" if row["abstract"] else "metadata_only"
    # An exact string in a catalog is not a DOI resolver check.
    row["doi_verified"] = False
    row["doi_metadata_reported"] = bool(row["doi"])
    row.pop("_evidence", None)  # always re-extract from the retained own-record abstract
    return row


def combine_catalog_records(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Merge duplicates without moving abstracts, rights, or results across records."""
    a, b = dict(first), dict(second)
    a_good, b_good = not publication_rejection(a), not publication_rejection(b)
    # Prefer a positively attested record, then an evidence-bearing one. Keep the
    # whole record, not individual fields from unrelated catalog/preprint copies.
    quality = lambda row: (
        not publication_rejection(row),
        bool(accepted_license(row.get("abstract_license")) and row.get("abstract")),
        str(row.get("source")) == "crossref",
    )
    winner = b if quality(b) > quality(a) else a
    if a.get("is_retracted") is True or b.get("is_retracted") is True:
        winner["is_retracted"] = True
    if a.get("publication_blocked") is True or b.get("publication_blocked") is True:
        # A negative editorial status is not lost when a positively attested
        # record would otherwise win. Preprints themselves are not retractions.
        winner["publication_blocked"] = True
    if a.get("publication_conflict") or b.get("publication_conflict") or (
        a_good and b_good and doi_value(a.get("doi")) and doi_value(a.get("doi")) == doi_value(b.get("doi"))
        and title_key(a.get("title")) != title_key(b.get("title"))
    ):
        winner["publication_conflict"] = True
    return winner
