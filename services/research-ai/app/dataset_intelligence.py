"""Live, free-API dataset record retrieval and honest metadata packaging.

Queries zero-key public dataset APIs when the ExecutionPlan genuinely requests
datasets for a specified scientific topic:
  - Zenodo Datasets API (https://zenodo.org/api/records/?type=dataset)
  - Hugging Face Datasets Hub API (https://huggingface.co/api/datasets)
  - OpenML API (https://www.openml.org/api/v1/json/data/list)

Strict integrity guarantees:
  - Never fabricates dataset URLs, row counts, features, tasks, or licenses.
  - Missing fields stay explicitly marked as "not specified in API metadata".
  - Never runs when domain is unspecified or datasets are not needed.
  - Filters candidates for substantive topic relevance before returning.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from pydantic import BaseModel, Field

from .retrieval_intelligence import evaluate_document_relevance
from .semantic_planner import ExecutionPlan, is_meta_or_discourse_token
from .doi_verify import normalize_doi

USER_AGENT = "ResearchFlow-DatasetIntelligence/1.0"


class DatasetRecord(BaseModel):
    name: str
    source: str
    url: str
    doi: str | None = None
    description: str = ""
    characteristics: dict[str, Any] = Field(default_factory=dict)
    license: str = "not specified in API metadata"
    task_suitability: str = "verify task schema on record page before use"
    limitations: list[str] = Field(default_factory=list)
    relevance_score: float = 0.0
    verification_status: str = "api_metadata_only"


class DatasetPackage(BaseModel):
    retrieval_executed: bool = False
    queries_used: list[str] = Field(default_factory=list)
    records: list[DatasetRecord] = Field(default_factory=list)
    rejected_count: int = 0
    provider_failures: list[str] = Field(default_factory=list)
    note: str = ""


def _http_get_json(url: str, *, timeout: float = 6.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        raw = resp.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Dataset catalog response exceeded size budget")
        return json.loads(raw.decode("utf-8", errors="replace"))


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_zenodo_datasets(data: Any) -> list[dict[str, Any]]:
    hits = ((data or {}).get("hits") or {}).get("hits") if isinstance(data, dict) else None
    out: list[dict[str, Any]] = []
    for item in hits or []:
        if not isinstance(item, dict):
            continue
        meta = item.get("metadata") or {}
        title = str(meta.get("title") or "").strip()
        if not title:
            continue
        links = item.get("links") or {}
        url = str(links.get("self_html") or links.get("html") or "").strip()
        doi = str(item.get("doi") or meta.get("doi") or "").strip() or None
        if not url and doi:
            url = f"https://doi.org/{doi}"
        if not url.startswith("http"):
            continue
        lic = meta.get("license")
        license_id = "not specified in API metadata"
        if isinstance(lic, dict) and lic.get("id"):
            license_id = str(lic["id"]).strip()
        elif isinstance(lic, str) and lic.strip():
            license_id = lic.strip()
        desc = _strip_html(str(meta.get("description") or ""))[:500]
        files = item.get("files") or []
        chars: dict[str, Any] = {}
        if isinstance(files, list) and files:
            chars["file_count"] = len(files)
            total_bytes = sum(int(f.get("size") or 0) for f in files if isinstance(f, dict))
            if total_bytes > 0:
                chars["total_size_mb"] = round(total_bytes / (1024 * 1024), 2)
        if meta.get("publication_date"):
            chars["publication_date"] = str(meta["publication_date"])
        access = str(meta.get("access_right") or "").strip()
        if access:
            chars["access_right"] = access
        out.append(
            {
                "name": title,
                "source": "zenodo",
                "url": url,
                "doi": doi,
                "description": desc,
                "characteristics": chars,
                "license": license_id,
                "limitations": [
                    "API metadata only — inspect file schema, missing values, and label quality on Zenodo before running experiments.",
                    *(["Restricted access reported — check access terms."] if access and access.lower() != "open" else []),
                ],
            }
        )
    return out


def _parse_hf_datasets(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        ds_id = str(item.get("id") or "").strip()
        if not ds_id:
            continue
        url = f"https://huggingface.co/datasets/{ds_id}"
        tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
        license_val = "not specified in API metadata"
        tasks: list[str] = []
        for t in tags:
            if t.startswith("license:"):
                license_val = t.split(":", 1)[1].strip() or license_val
            elif t.startswith("task_categories:"):
                tasks.append(t.split(":", 1)[1].strip())
        desc = _strip_html(str(item.get("description") or ""))[:500]
        chars: dict[str, Any] = {}
        if item.get("downloads") is not None:
            chars["downloads"] = int(item.get("downloads") or 0)
        if item.get("likes") is not None:
            chars["likes"] = int(item.get("likes") or 0)
        if item.get("gated"):
            chars["gated"] = True
        task_note = (
            f"tagged tasks: {', '.join(tasks[:4])}"
            if tasks
            else "verify task schema on dataset card before use"
        )
        out.append(
            {
                "name": ds_id,
                "source": "huggingface",
                "url": url,
                "doi": None,
                "description": desc,
                "characteristics": chars,
                "license": license_val,
                "task_suitability": task_note,
                "limitations": [
                    "API metadata only — review the Hugging Face dataset card for split leakage, bias, and exact licensing terms.",
                    *(["Dataset is gated — account approval may be required."] if item.get("gated") else []),
                ],
            }
        )
    return out


def _parse_openml_datasets(data: Any) -> list[dict[str, Any]]:
    datasets = ((data or {}).get("data") or {}).get("dataset") if isinstance(data, dict) else None
    if not isinstance(datasets, list):
        return []
    out: list[dict[str, Any]] = []
    for item in datasets:
        if not isinstance(item, dict):
            continue
        did = item.get("did")
        name = str(item.get("name") or "").strip()
        if not did or not name:
            continue
        url = f"https://www.openml.org/d/{did}"
        chars: dict[str, Any] = {}
        if item.get("format"):
            chars["format"] = str(item["format"])
        for q in item.get("quality") or []:
            if isinstance(q, dict) and q.get("name") in (
                "NumberOfInstances",
                "NumberOfFeatures",
                "NumberOfClasses",
                "NumberOfMissingValues",
            ):
                try:
                    chars[q["name"]] = int(float(q["value"]))
                except (TypeError, ValueError):
                    pass
        out.append(
            {
                "name": name,
                "source": "openml",
                "url": url,
                "doi": None,
                "description": f"OpenML tabular/benchmark record (id={did}, status={item.get('status') or 'unknown'}).",
                "characteristics": chars,
                "license": "not specified in API metadata",
                "task_suitability": "verify target column and split definition on OpenML page before use",
                "limitations": [
                    "OpenML list metadata omits license and provenance details — verify original citation and licensing on the record page."
                ],
            }
        )
    return out


def retrieve_dataset_records(
    plan: ExecutionPlan,
    *,
    max_records: int = 5,
    budget_sec: float = 6.0,
    fetch_json: Callable[[str], Any] | None = None,
) -> DatasetPackage:
    """Retrieve real, topic-verified dataset records from free public APIs."""
    if not plan.include_dataset_sources or not plan.understanding.domain_specified:
        return DatasetPackage(
            retrieval_executed=False,
            note="Dataset record retrieval skipped (not requested or domain unspecified).",
        )

    u = plan.understanding
    concepts = [c for c in u.scientific_concepts if c.strip() and not is_meta_or_discourse_token(c)][:6]
    if not concepts:
        return DatasetPackage(
            retrieval_executed=False,
            note="Dataset record retrieval skipped (no substantive scientific concepts).",
        )

    query = " ".join(concepts[:6]).strip()
    getter = fetch_json
    t0 = time.monotonic()
    candidates: list[dict[str, Any]] = []
    failures: list[str] = []

    sources = [
        (
            "zenodo",
            f"https://zenodo.org/api/records/?type=dataset&size=6&q={urllib.parse.quote(query)}",
            _parse_zenodo_datasets,
        ),
        (
            "huggingface",
            f"https://huggingface.co/api/datasets?search={urllib.parse.quote(query)}&limit=6&sort=downloads&direction=-1",
            _parse_hf_datasets,
        ),
        (
            "openml",
            f"https://www.openml.org/api/v1/json/data/list/data_name/{urllib.parse.quote(concepts[0])}/limit/5",
            _parse_openml_datasets,
        ),
    ]

    for source_name, url, parser in sources:
        if (time.monotonic() - t0) >= budget_sec:
            failures.append(f"{source_name}:budget_exhausted")
            continue
        try:
            remaining = budget_sec - (time.monotonic()-t0)
            if remaining <= 0:
                failures.append(f"{source_name}:budget_exhausted")
                continue
            payload = getter(url) if getter else _http_get_json(url, timeout=min(4.5, remaining))
            candidates.extend(parser(payload))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
            failures.append(f"{source_name}:{type(exc).__name__}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{source_name}:{type(exc).__name__}")

    kept: list[DatasetRecord] = []
    seen_urls: set[str] = set()
    seen_dois: set[str] = set()
    rejected = 0
    for c in candidates:
        url = str(c.get("url") or "").strip()
        doi = normalize_doi(c.get("doi"))
        if not _valid_record_url(url, str(c.get("source") or "")):
            rejected += 1
            continue
        if url in seen_urls or (doi and doi in seen_dois):
            continue
        score, rel_type, _matched, _reason = evaluate_document_relevance(
            {"title": c.get("name", ""), "abstract": c.get("description", "")},
            scientific_concepts=u.scientific_concepts,
            scientific_topic=u.scientific_topic or "",
            excluded_concepts=u.excluded_concepts,
        )
        if rel_type == "irrelevant":
            rejected += 1
            continue
        seen_urls.add(url)
        if doi:
            seen_dois.add(doi)
        kept.append(
            DatasetRecord(
                name=str(c["name"]),
                source=str(c["source"]),
                url=url,
                doi=c.get("doi"),
                description=str(c.get("description") or ""),
                characteristics=dict(c.get("characteristics") or {}),
                license=str(c.get("license") or "not specified in API metadata"),
                task_suitability=str(
                    c.get("task_suitability") or "verify task schema on record page before use"
                ),
                limitations=list(c.get("limitations") or []),
                relevance_score=score,
            )
        )

    kept.sort(key=lambda r: -r.relevance_score)
    kept = kept[:max_records]
    note = (
        f"Retrieved {len(kept)} topic-screened dataset catalog record(s) from public APIs (rejected {rejected} off-topic record(s))."
        if kept
        else "No relevant dataset catalog record passed the screen. Do NOT fabricate dataset URLs, sizes, or licenses."
    )
    return DatasetPackage(
        retrieval_executed=True,
        queries_used=[query],
        records=kept,
        rejected_count=rejected,
        provider_failures=failures,
        note=note,
    )


def format_datasets_for_prompt(pkg: DatasetPackage) -> str:
    """Format verified dataset records honestly for prompt grounding."""
    if not pkg.retrieval_executed:
        return ""
    if not pkg.records:
        return (
            "DATASET CATALOG RECORDS: None confirmed via public APIs for this exact query. "
            "Do NOT invent dataset URLs, row counts, benchmark scores, or licenses. "
            "State clearly what data properties the user needs and how to verify a candidate dataset."
        )
    lines = [
        f"DATASET CATALOG RECORDS ({len(pkg.records)} metadata-only record(s); not file/license verified; do NOT fabricate missing fields):",
    ]
    for idx, r in enumerate(pkg.records, 1):
        char_str = (
            ", ".join(f"{k}={v}" for k, v in r.characteristics.items())
            if r.characteristics
            else "not specified in API metadata"
        )
        lines.append(f"{idx}. **{r.name}** [{r.source}] — {r.url}")
        lines.append(f"   License: {r.license} | Characteristics: {char_str}")
        lines.append(f"   Task suitability: {r.task_suitability}")
        if r.description:
            lines.append(f"   Summary: {r.description[:260]}")
        if r.limitations:
            lines.append(f"   Limitations: {r.limitations[0]}")
    return "\n".join(lines)


# Catalog records are distinct from portal roots and from downloaded,
# rights-reviewed training artifacts. Never trust arbitrary provider URLs.
_RECORD_PATTERNS = {
    "zenodo": ("zenodo.org", r"/records?/\d+/?"),
    "huggingface": ("huggingface.co", r"/datasets/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?/?"),
    "openml": ("www.openml.org", r"/d/\d+/?"),
}
_DATASET_LINK_HOSTS = {"zenodo.org", "huggingface.co", "www.openml.org",
                       "openml.org", "www.kaggle.com", "kaggle.com", "archive.ics.uci.edu",
                       "figshare.com", "ieee-dataport.org", "physionet.org"}


def _valid_record_url(url: str, source: str) -> bool:
    try:
        u = urllib.parse.urlsplit(url)
        pattern = _RECORD_PATTERNS.get(source)
        return bool(pattern and u.scheme == "https" and u.netloc == pattern[0]
                    and not u.query and not u.fragment and re.fullmatch(pattern[1], u.path))
    except ValueError:
        return False


def scrub_unconfirmed_dataset_links(reply: str, pkg: DatasetPackage) -> tuple[str, int]:
    """Allow exact returned catalog links or known portal roots, not host-wide paths."""
    from .datasets import VERIFIED_PORTALS
    allowed = {r.url.rstrip("/") for r in pkg.records if _valid_record_url(r.url, r.source)}
    allowed.update(p.url.rstrip("/") for p in VERIFIED_PORTALS)
    removed = 0
    def replace(match):
        nonlocal removed
        value = match.group().rstrip(".,;")
        try:
            u = urllib.parse.urlsplit(value)
        except ValueError:
            return match.group()
        if u.hostname in _DATASET_LINK_HOSTS and value.rstrip("/") not in allowed:
            removed += 1
            return "[unconfirmed dataset link omitted]" + match.group()[len(value):]
        return match.group()
    return re.sub(r"https?://[^\s<>\])|\x60]+", replace, reply), removed


def render_catalog_records(pkg: DatasetPackage) -> str:
    """Render only provider-returned metadata, never promote catalog records to rights-cleared data."""
    if not pkg.retrieval_executed:
        return ""
    if not pkg.records:
        detail = "Some catalog requests failed or exhausted their time budget." if pkg.provider_failures else "No relevant record passed the topic screen."
        return "## Dataset catalog results\nNo matching dataset record was confirmed. " + detail + " Verify availability, schema and license before use."
    lines = ["## Dataset catalog results", "These are topic-screened metadata records, not downloaded or license-verified datasets."]
    for r in pkg.records:
        if not _valid_record_url(r.url, r.source):
            continue
        # Render arbitrary provider text as plain, bounded labels rather than treating it as instructions.
        name = re.sub(r"[\r\n\[\]<>`]", " ", r.name)[:160]
        license_label = re.sub(r"[\r\n\[\]<>`]", " ", r.license)[:100]
        lines.append(f"- {name} — {r.url} (catalog license: {license_label}; verify on record page).")
    return "\n".join(lines)
