"""Stage 5.5.1 C.1: bounded acquisition and quarantine, never training.

Catalog records are not evidence. Full article rights and identity are checked
separately. Dataset files are explicitly staged by an operator, not scraped.
All exports are unapproved until independent source and curriculum review.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote, urlsplit
import xml.etree.ElementTree as ET

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from training.reviewed_curriculum import Source, canonical, sha, norm, read_json, _fingerprints

MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 50_000
MAX_RECORDS = 250
ALLOWED_HOSTS = {"api.openalex.org", "api.crossref.org",
                 "www.ebi.ac.uk", "zenodo.org", "archive.ics.uci.edu", "www.kaggle.com"}
LICENSES = {
    "cc0": "CC0", "cc0-1.0": "CC0",
    "cc-by-4.0": "CC-BY", "cc-by-3.0": "CC-BY",
    "https://creativecommons.org/publicdomain/zero/1.0": "CC0",
    "https://creativecommons.org/licenses/by/4.0": "CC-BY",
    "https://creativecommons.org/licenses/by/3.0": "CC-BY",
}
CHECKS = {"source_identity_and_version", "rights_and_attribution",
          "privacy_and_sensitive_data", "evidence_or_calculation",
          "source_family_and_split", "semantic_and_prior_training_overlap"}
DOI = re.compile(r"10\.\d{4,9}/[^\s?#]+", re.I)
PMCID = re.compile(r"PMC[0-9]+")
REF = re.compile(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def doi_key(value):
    value = str(value or "").strip().lower().removeprefix("https://doi.org/")
    require(bool(DOI.fullmatch(value)), "Invalid DOI")
    return value


def rights(value):
    key = str(value or "").strip().lower().rstrip("/")
    if key.startswith("http://creativecommons.org/"):
        key = "https://" + key[7:]
    require(key in LICENSES, "Missing, ambiguous or unsupported reuse license")
    return LICENSES[key]


class Fetcher:
    """No redirects, no arbitrary URL retrieval, finite request and byte budget."""
    def __init__(self, *, client=None, max_requests=20, delay=1.0):
        require(1 <= max_requests <= 100, "Request budget must be 1–100")
        self.client = client or httpx.Client(timeout=20, follow_redirects=False,
                                             trust_env=False)
        self.max_requests = max_requests
        self.delay = max(0, delay)
        self.requests = 0
        self.receipts = []

    def get(self, url, params=None):
        p = urlsplit(url)
        require(p.scheme == "https" and p.netloc in ALLOWED_HOSTS
                and not p.query and not p.fragment, "Unapproved acquisition endpoint")
        require(self.requests < self.max_requests, "Request budget exhausted")
        if self.requests:
            time.sleep(self.delay)
        self.requests += 1
        # No retry on quota, redirect or error; restart only after checking quota.
        with self.client.stream("GET", url, params=params, follow_redirects=False,
                                headers={"Accept": "application/json, application/xml",
                                         "User-Agent": "ResearchFlow-research-acquisition/1.0"}) as response:
            require(response.status_code == 200,
                    f"Acquisition stopped: HTTP {response.status_code} from {p.netloc}")
            chunks, length = [], 0
            for chunk in response.iter_bytes():
                length += len(chunk)
                require(length <= MAX_BYTES, "Response exceeds byte cap")
                chunks.append(chunk)
        data = b"".join(chunks)
        # URL query (including credentials) never written to receipts.
        self.receipts.append({"endpoint": url, "sha256": sha(data),
                              "bytes": length, "accessed_on": date.today().isoformat()})
        return data

    def json(self, url, params=None):
        return json.loads(self.get(url, params))


def discover(fetch, query, limit=10, api_key=None):
    require(1 <= limit <= 50 and 1 <= len(query.strip()) <= 200, "Invalid search/limit")
    params = {"search": query, "filter": "is_oa:true,is_retracted:false",
              "per-page": limit, "select": "id,doi,display_name,publication_year,is_retracted,open_access"}
    if api_key:
        params["api_key"] = api_key
    records = []
    for work in fetch.json("https://api.openalex.org/works", params).get("results", [])[:limit]:
        if not work.get("doi") or work.get("is_retracted") is not False:
            continue
        try:
            doi = doi_key(work["doi"])
        except ValueError:
            continue
        records.append({"doi": doi, "title": work.get("display_name"),
                        "year": work.get("publication_year"), "openalex_id": work.get("id"),
                        "status": "discovery_only"})
    return records


def paper_metadata(fetch, doi, api_key=None):
    doi = doi_key(doi)
    oa = fetch.json("https://api.openalex.org/works/https://doi.org/" + quote(doi, safe="/"),
                    {"api_key": api_key} if api_key else None)
    cr = fetch.json("https://api.crossref.org/works/" + quote(doi, safe="/"))["message"]
    require(doi_key(oa.get("doi")) == doi == doi_key(cr.get("DOI")), "DOI mismatch")
    require(oa.get("is_retracted") is False and not cr.get("update-to") and not cr.get("updated-by"),
            "Retraction/update or unknown retraction status; manual investigation required")
    require(oa.get("open_access", {}).get("is_oa") is True, "Not flagged open access")
    return oa, cr


def article_license(license_element):
    """Accept one unambiguous article-level CC license URL, including nested JATS links.

    OA flags or the bare phrase "Creative Commons" are never sufficient.
    Keep the existing narrow CC0/CC-BY allowlist; reject conflicting terms.
    """
    xlink = "{http://www.w3.org/1999/xlink}href"
    candidates = []
    direct = license_element.get(xlink)
    if direct:
        candidates.append(direct.strip())
    for node in license_element.iter():
        if node is license_element:
            continue
        href = node.get(xlink)
        if href and ("creativecommons.org" in href.casefold()
                     or node.tag in {"license-ref", "license_ref"}):
            candidates.append(href.strip())
    text = " ".join(" ".join(license_element.itertext()).split())
    # A publisher may give the exact license URI as visible text, not an href.
    # Scope to this license element only; never inspect article body or references.
    candidates.extend(re.findall(r"https?://creativecommons\.org/[^\s<>\x22\x27()\[\]{},;]+",
                                 text, flags=re.I))
    urls = set()
    for value in candidates:
        # A trailing period can be sentence punctuation in visible license text.
        value = value.rstrip(".").lower().rstrip("/")
        if value.startswith("http://creativecommons.org/"):
            value = "https://" + value[7:]
        require(value.startswith("https://creativecommons.org/") and value in LICENSES,
                "Missing, ambiguous or unsupported article reuse license URL")
        urls.add(value)
    require(len(urls) == 1, "Missing or conflicting article reuse license URLs")
    # The metadata can itself contradict an otherwise valid URL.
    terms = text + " " + " ".join(str(v) for v in license_element.attrib.values())
    require(not re.search(r"(?i)\b(?:CC[- ]?BY[- ](?:NC|ND|SA)(?:[- ]|\b)|"
                          r"non[- ]?commercial|no[- ]?derivatives|share[- ]?alike|all rights reserved)\b",
                          terms), "Conflicting or restrictive article license terms")
    url = next(iter(urls))
    return url, rights(url)


def parse_article(raw, doi, pmcid):
    """Validate article-level identity and explicit license without fetching."""
    # Reject non-UTF-8 XML before inspecting declarations (including UTF-16 bypasses).
    raw.decode("utf-8-sig", errors="strict")
    require(b"\x00" not in raw, "Unsupported XML encoding")
    # Some JATS documents carry an external DTD declaration. Remove only a
    # simple external reference; never load a DTD or permit internal entities.
    safe_xml = re.sub(br'<!DOCTYPE\s+article\s+(?:SYSTEM\s+"[^"<>]*"|PUBLIC\s+"[^"<>]*"\s+"[^"<>]*")\s*>',
                      b"", raw, count=1, flags=re.I)
    require(not re.search(br"<!\s*(?:DOCTYPE|ENTITY)", safe_xml, re.I), "Untrusted XML declarations")
    root = ET.fromstring(safe_xml)
    # JATS article-meta only, never a cited paper or nested figure license.
    meta = root.find("./front/article-meta")
    require(meta is not None, "Missing JATS article metadata")
    ids = {x.get("pub-id-type"): (x.text or "").strip() for x in meta.findall("article-id")}
    require(doi_key(ids.get("doi")) == doi and
            str(ids.get("pmc", ids.get("pmcid", ""))).removeprefix("PMC") == pmcid[3:],
            "JATS article identity mismatch")
    licenses = meta.findall("./permissions/license")
    require(len(licenses) == 1, "Missing or multiple article licenses")
    license_url, license_kind = article_license(licenses[0])
    return root, license_url, license_kind


def select_article_passages(root, *, limit=8):
    """Select review leads across the body, not just its opening paragraphs.

    Exact normalized paragraph text remains the evidence. Section metadata is
    navigation context only, not a verified claim or a metric attribution.
    """
    require(1 <= limit <= 8, "Invalid passage limit")
    body = root.find("./body")
    if body is None:
        return []
    parents = {child: parent for parent in body.iter() for child in parent}
    metric_re = re.compile(
        r"(?i)\b(?:accuracy|precision|recall|f1(?:-score)?|auc|mae|rmse|mse|r2)\b[^.;\n]{0,35}?\d+(?:\.\d+)?(?:\s*%)?"
    )
    candidates = []
    for i, p in enumerate(body.findall(".//p")):
        ancestors = []
        cursor = parents.get(p)
        while cursor is not None and cursor is not body:
            ancestors.append(cursor)
            cursor = parents.get(cursor)
        # Do not take figure/table captions or nested quoted paragraphs as
        # continuous body prose; they require separately scoped extraction.
        excluded = {"fig", "table-wrap", "table", "caption", "boxed-text", "disp-quote"}
        if (any(a.tag in excluded | {"p"} for a in ancestors)
                or any(a.tag in excluded | {"p"} for a in p.iter() if a is not p)):
            continue
        passage = " ".join("".join(p.itertext()).split())
        if not 40 <= len(passage) <= 1400:
            continue
        sections = [a for a in reversed(ancestors) if a.tag == "sec"]
        headings = [" ".join("".join(t.itertext()).split())
                    for a in sections if (t := a.find("title")) is not None]
        section_labels = " ".join([a.get("sec-type", "") for a in sections] + headings).casefold()
        if re.search(r"\b(?:result|results|finding|findings|evaluation)\b", section_labels):
            kind = "results"
        elif re.search(r"\b(?:method|methods|methodology|materials|experimental|protocol)\b", section_labels):
            kind = "methods"
        elif re.search(r"\b(?:discussion|limitation|limitations|conclusion|conclusions)\b", section_labels):
            kind = "discussion"
        elif re.search(r"\b(?:introduction|background)\b", section_labels):
            kind = "background"
        else:
            kind = "other"
        mentions = [m.group(0) for m in metric_re.finditer(passage)][:8]
        candidates.append({"paragraph_index": i, "section_path": headings,
                           "section_kind": kind, "text": passage,
                           "numeric_metric_leads": mentions})
    chosen = {}
    seen_text = set()
    def add(row):
        if len(chosen) < limit and row["paragraph_index"] not in chosen and row["text"] not in seen_text:
            chosen[row["paragraph_index"]] = row
            seen_text.add(row["text"])
    # First ensure each available research section is represented.
    for kind in ("methods", "results", "discussion", "background", "other"):
        group = [r for r in candidates if r["section_kind"] == kind]
        if group:
            add(next((r for r in group if r["numeric_metric_leads"]), group[0])
                if kind == "results" else group[0])
    # Round-robin remaining substantive sections; a long methods section
    # must not crowd out additional results or limitations. Fall back to other
    # sections without assuming a fixed article structure.
    for kinds in (("results", "methods", "discussion"), ("other", "background")):
        groups = {kind: [r for r in candidates if r["section_kind"] == kind
                         and r["paragraph_index"] not in chosen] for kind in kinds}
        for i in range(max((len(g) for g in groups.values()), default=0)):
            for kind in kinds:
                if i < len(groups[kind]):
                    add(groups[kind][i])
                if len(chosen) >= limit:
                    break
            if len(chosen) >= limit:
                break
    return [chosen[i] for i in sorted(chosen)]


def paper_record(fetch, doi, pmcid, *, split, family, curator, api_key=None):
    """Use explicit PMC identity and JATS article license, not OA status as rights."""
    require(bool(PMCID.fullmatch(pmcid)), "Expected PMCID")
    doi = doi_key(doi)
    oa, cr = paper_metadata(fetch, doi, api_key)
    raw = fetch.get("https://www.ebi.ac.uk/europepmc/webservices/rest/" + pmcid + "/fullTextXML")
    root, license_url, license_kind = parse_article(raw, doi, pmcid)
    authors = [" ".join(str(a.get(k, "")).strip() for k in ("given", "family")).strip()
               for a in cr.get("author", [])]
    authors = [a for a in authors if a]
    title = (cr.get("title") or [""])[0]
    year = oa.get("publication_year")
    # Balanced, exact paragraph candidates only; never infer metric bindings.
    passages = select_article_passages(root)
    require(bool(passages) and bool(authors) and isinstance(year, int) and len(title) >= 10,
            "Insufficient paper metadata or body")
    content = "\n".join(p["text"] for p in passages)
    return proposal(split, family, curator, "paper", ["doi:"+doi, "pmc:"+pmcid.lower()],
        {"provider": "Europe PMC", "article_xml_sha256": sha(raw), "openalex_id": oa.get("id"),
         "doi": doi, "pmcid": pmcid, "license_url": license_url, "passages": passages,
         "passage_selection": "section_balanced_v1",
         "retraction_screen": "OpenAlex and Crossref only; not proof of absence"},
        Source(id="acq-"+sha(doi.encode())[:20], group=family, kind="external_fact", title=title,
               attribution="; ".join(authors), locator="https://doi.org/"+doi,
               accessed_on=date.today().isoformat(), rights=license_kind,
               rights_basis=f"JATS article license: {license_url}; independent review required",
               content=content, content_sha256=sha(content.encode()),
               paper={"title":title,"doi":doi,"authors":authors,"year":year,"metrics":[]}))


def dataset_metadata(fetch, provider, identifier, local_metadata=None):
    """Read versioned catalog metadata. Kaggle uses official CLI metadata export."""
    files = []
    supplemental_rights = None
    if provider == "kaggle":
        require(bool(REF.fullmatch(identifier)) and isinstance(local_metadata, dict), "Kaggle owner/slug and metadata required")
        m = local_metadata
        require(m.get("id") == identifier, "Kaggle metadata identity mismatch")
        licenses = m.get("licenses", [])
        require(len(licenses) == 1, "Kaggle license missing/ambiguous")
        license_id = licenses[0].get("name")
        locator = "https://www.kaggle.com/datasets/"+identifier
        title = m.get("title")
        creator = identifier.split("/")[0]
        aliases = ["kaggle:"+identifier.lower()]
    elif provider == "uci":
        require(identifier.isdecimal(), "UCI numeric dataset ID required")
        payload = fetch.json("https://archive.ics.uci.edu/api/dataset", {"id":identifier})
        m = payload["data"]
        require(str(m.get("uci_id")) == identifier, "UCI identity mismatch")
        # UCI metadata may expose a license object or name; fail closed if absent.
        lic = m.get("license")
        license_id = lic.get("url") if isinstance(lic, dict) else lic
        if not license_id and local_metadata is not None:
            # Some UCI API records omit the item-specific license. A curator may
            # supply a saved official record-page excerpt; reviewer must recheck it.
            proof = local_metadata
            u = urlsplit(proof.get("source_url",""))
            require(proof.get("uci_id")==identifier and u.scheme=="https"
                    and u.netloc=="archive.ics.uci.edu"
                    and re.fullmatch(r"/dataset/"+identifier+r"(?:/[^/]+)?/?",u.path)
                    and len(proof.get("excerpt","").strip())>=20
                    and proof.get("license_url","") in proof["excerpt"],
                    "Missing item-specific UCI rights evidence")
            license_id = proof["license_url"]
            supplemental_rights = {"type":"curator_supplied_page_excerpt_unverified",**proof}
        locator = "https://archive.ics.uci.edu/dataset/"+identifier
        title = m.get("name")
        creator = "UCI Machine Learning Repository; " + str(m.get("creators") or "")
        aliases = ["uci:"+identifier]
        if m.get("doi"):
            aliases.append("doi:"+doi_key(m["doi"]))
    elif provider == "zenodo":
        require(identifier.isdecimal(), "Zenodo numeric record ID required")
        payload = fetch.json("https://zenodo.org/api/records/"+identifier)
        require(str(payload.get("id")) == identifier and payload.get("metadata", {}).get("access_right") == "open",
                "Zenodo identity mismatch or non-open record")
        m = payload["metadata"]
        files = payload.get("files", [])
        require(m.get("resource_type", {}).get("type") == "dataset", "Zenodo record is not a dataset")
        license_id = (m.get("license") or {}).get("id")
        locator = "https://zenodo.org/records/"+identifier
        title = m.get("title")
        creator = "; ".join(c.get("name","") for c in m.get("creators",[]))
        aliases = ["zenodo:"+identifier]
        if payload.get("conceptrecid"):
            aliases.append("zenodo-concept:"+str(payload["conceptrecid"]))
        if m.get("doi"):
            aliases.append("doi:"+doi_key(m["doi"]))
        if payload.get("conceptdoi"):
            aliases.append("doi:"+doi_key(payload["conceptdoi"]))
    else:
        raise ValueError("Unknown dataset provider")
    require(isinstance(title,str) and len(title)>=3 and len(creator)>=3, "Missing dataset attribution")
    return {"provider": provider, "identifier": identifier, "title": title, "creator":creator,
            "locator":locator, "license":rights(license_id), "license_evidence":license_id,
            "metadata_sha256":sha(canonical(m)), "aliases":aliases,
            "supplemental_rights": supplemental_rights,
            "published_files": [{"key": f.get("key"), "checksum": f.get("checksum"),
                                 "size": f.get("size")} for f in files]}


def compute_csv(raw, columns):
    """Exact decimal arithmetic on explicit numeric columns; no rows exported."""
    require(0 < len(raw) <= MAX_BYTES and 1 <= len(columns) <= 8 and
            len(set(columns)) == len(columns), "CSV size or selected column limit")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    headers = next(reader, [])
    require(len(headers)==len(set(headers)) and 1 <= len(headers) <= 200
            and all(c in headers for c in columns), "Missing or duplicate CSV columns")
    require(all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_ -]{0,59}", c) for c in columns), "Invalid numeric column name")
    # Narrow screening, not a PII detector. Human screening of the entire file remains mandatory.
    require(not any(re.search(r"(?i)\b(?:email|phone|address|patient|passport|aadhaar|ssn|name|identifier|birth)\b",
                              h.replace("_"," ").replace("-"," ")) for h in headers),
            "Potential sensitive identifier column; exclude dataset")
    indexes = [headers.index(c) for c in columns]
    values = [[] for _ in columns]
    row_hashes = set()
    count = 0
    for row in reader:
        count += 1
        require(count <= MAX_ROWS and len(row)==len(headers), "CSV row limit or ragged row")
        # Schema/row-order independent on same headings. Private local audit only.
        row_hashes.add(sha(canonical(sorted(zip(headers, (v.strip() for v in row))))))
        for index, vals in zip(indexes, values):
            cell = row[index].strip()
            if not cell:
                continue
            require(bool(re.fullmatch(r"[+-]?(?:\d{1,15}(?:\.\d{0,12})?|\.\d{1,12})",cell)),
                    "Non-finite, nonnumeric or excessive precision cell")
            vals.append(Decimal(cell))
    require(count >= 10, "At least 10 rows required")
    metrics = {}
    with localcontext() as ctx:
        ctx.prec = 60
        for col, vals in zip(columns, values):
            require(len(vals)>=10, "At least 10 numeric observations required per column")
            vals.sort()
            n = len(vals)
            median = (vals[(n-1)//2]+vals[n//2])/2
            # Sum, count and exact rational mean are reproducible. Do not imply population estimates.
            metrics[col] = {"nonmissing":n,"missing":count-n,"sum":str(sum(vals)),
                            "mean_numerator":str(sum(vals)), "mean_denominator":n,
                            "median":str(median)}
    return {"rows":count,"columns":metrics,"algorithm":"decimal-csv-v1",
            "dataset_scope":"staged CSV only; no population or causal inference"}, sorted(row_hashes)


def dataset_record(metadata, raw, columns, *, version, family, split, curator,
                   public_non_sensitive, file_name):
    require(public_non_sensitive is True, "Explicit public, non-sensitive data screening required")
    require(isinstance(version,str) and bool(version.strip()) and
            bool(re.fullmatch(r"[A-Za-z0-9_. -]+\.csv",file_name)), "Version and simple CSV filename required")
    # Zenodo metadata can bind exact staged bytes to the versioned record.
    if metadata["provider"] == "zenodo":
        import hashlib
        matches = [f for f in metadata["published_files"] if f["key"] == file_name]
        require(len(matches)==1 and matches[0]["size"]==len(raw), "Zenodo file name/size not in record")
        checksum = matches[0]["checksum"] or ""
        # MD5 is the published transport checksum, not our provenance hash.
        require(checksum == "md5:"+hashlib.md5(raw,usedforsecurity=False).hexdigest(),
                "Zenodo published file checksum mismatch")
    stats, row_hashes = compute_csv(raw, columns)
    content = json.dumps(stats, ensure_ascii=False, sort_keys=True)
    artifact = sha(raw)
    source = Source(id="acq-"+sha((metadata["locator"]+version+artifact).encode())[:20],
                    group=family, kind="external_fact",title=metadata["title"],
                    attribution=metadata["creator"],locator=metadata["locator"],
                    accessed_on=date.today().isoformat(),rights=metadata["license"],
                    rights_basis=f"Catalog license {metadata['license_evidence']}; file/version and rights require independent review",
                    content=content,content_sha256=sha(content.encode()))
    evidence = {**metadata,"artifact_sha256":artifact,"version":version,"file_name":file_name,
                "privacy_declaration":"operator declares public non-sensitive; not independently verified",
                "statistics":stats,"row_hashes":row_hashes}
    return proposal(split,family,curator,"dataset",metadata["aliases"]+["artifact:"+artifact],evidence,source)


def proposal(split, family, curator, kind, aliases, provenance, source):
    require(split in {"train","eval"} and len(family.strip())>=3 and len(curator.strip())>=3,
            "Explicit split, dataset/study family and curator required")
    return {"schema":1,"split":split,"family":family,"curator":curator,"kind":kind,
            "aliases":sorted(set(aliases)), "provenance":provenance,
            "source":source.model_dump(), "status":"quarantined"}


def digest(record):
    return sha(canonical(record))


def audit(records):
    """Audit entire registry, including previous batches; no auto split or approval."""
    require(len(records)<=MAX_RECORDS, "Registry cap reached; do not shard without global leakage audit")
    problems = []
    for i, a in enumerate(records):
        sa = Source.model_validate(a["source"])
        require(norm(sa.group)==norm(a["family"]) and a["aliases"] and
                len(norm(a["curator"]))>=3, "Source registration identity mismatch")
        if a.get("schema") != 1 or a.get("status") != "quarantined" or a["split"] not in {"train","eval"}:
            raise ValueError("Invalid acquisition proposal")
        for b in records[:i]:
            sb = Source.model_validate(b["source"])
            cross = a["split"] != b["split"]
            overlap = set(a["aliases"]) & set(b["aliases"])
            same_content = norm(sa.content)==norm(sb.content)
            af,bf = _fingerprints(sa.content),_fingerprints(sb.content)
            near = bool(af and bf) and len(af&bf)/len(af|bf)>=.82
            ar,br = (set(r["provenance"].get("row_hashes",[])) for r in (a,b))
            shared_rows = len(ar&br)
            if (overlap or sa.id==sb.id or same_content or near or
                (cross and (norm(a["family"])==norm(b["family"]) or
                            shared_rows > 0))):
                problems.append({"left":sa.id,"right":sb.id,"cross_split":cross,
                                 "alias_overlap":sorted(overlap),"same_content":same_content,
                                 "near_content":near,"shared_distinct_rows":shared_rows,
                                 "same_family":norm(a["family"])==norm(b["family"])})
    return problems


def review_queue(records):
    return [{"source_id":r["source"]["id"],"source_sha256":digest(r),"split":r["split"],
             "reviewer":"","reviewer_kind":"","verdict":"pending","reviewed_on":"",
             "checklist":dict.fromkeys(sorted(CHECKS),False),"notes":""} for r in records]


def is_projection(record):
    """Detect a projected dataset even if the acquisition-mode marker was removed."""
    p = record["provenance"]
    return (p.get("acquisition_mode") == "official_projection_pending_review"
            or p.get("provider") == "official numeric projection"
            or record["source"]["id"].startswith("official-")
            or any(k in p for k in ("projection_file", "projection_sha256"))
            or any(alias.startswith("projection:") for alias in record["aliases"]))


def verify_projections(records, directory):
    """Recompute retained projection evidence; never certify original raw bytes or rights."""
    selected = [r for r in records if is_projection(r)]
    if not selected:
        return []
    require(directory is not None, "Numeric projection directory required")
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), "Projection directory invalid")
    checked, files = [], set()
    for record in selected:
        p = record["provenance"]
        source = Source.model_validate(record["source"])
        family = record["family"]
        require(record["kind"] == "dataset" and
                p.get("acquisition_mode") == "official_projection_pending_review" and
                p.get("provider") == "official numeric projection" and
                source.kind == "external_fact" and source.paper is None,
                "Invalid official projection record")
        filename = p.get("projection_file")
        require(bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,79}", family)) and
                filename == family + ".csv" and filename not in files,
                "Unsafe or duplicate projection filename")
        files.add(filename)
        path = directory / filename
        require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= MAX_BYTES,
                "Missing or invalid numeric projection file")
        raw = path.read_bytes()
        projection_sha = sha(raw)
        artifact = p.get("artifact_sha256", "")
        version, scope = p.get("version"), p.get("scope_note")
        require(isinstance(artifact, str) and re.fullmatch(r"[0-9a-f]{64}", artifact) and
                type(p.get("raw_bytes")) is int and 0 < p["raw_bytes"] <= MAX_BYTES and
                isinstance(version, str) and bool(version.strip()) and
                isinstance(scope, str) and bool(scope.strip()) and
                projection_sha == p.get("projection_sha256") and
                {"artifact:" + artifact, "projection:" + projection_sha} <= set(record["aliases"]) and
                source.id == "official-" + sha((source.locator + version + artifact).encode())[:24],
                "Projection or artifact provenance mismatch")
        receipts = p.get("sources")
        require(isinstance(receipts, list) and bool(receipts) and all(
            isinstance(r, dict) and isinstance(r.get("endpoint"), str) and
            urlsplit(r["endpoint"]).scheme == "https" and
            bool(urlsplit(r["endpoint"]).hostname) and
            not urlsplit(r["endpoint"]).username and not urlsplit(r["endpoint"]).password and
            not urlsplit(r["endpoint"]).query and not urlsplit(r["endpoint"]).fragment and
            isinstance(r.get("sha256"), str) and bool(re.fullmatch(r"[0-9a-f]{64}", r["sha256"])) and
            type(r.get("bytes")) is int and 0 < r["bytes"] <= MAX_BYTES
            for r in receipts) and any(r["sha256"] == artifact and r["bytes"] == p["raw_bytes"]
            for r in receipts), "Raw artifact fetch receipt mismatch")
        for receipt in receipts:
            date.fromisoformat(receipt["accessed_on"])
        declared = p.get("statistics")
        require(isinstance(declared, dict) and isinstance(declared.get("columns"), dict),
                "Projection statistics missing")
        # Every retained column is numeric, even when omitted from published statistics.
        headers = next(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True), [])
        compute_csv(raw, headers)
        stats, hashes = compute_csv(raw, list(declared["columns"]))
        require(canonical(stats) == canonical(declared) and hashes == p.get("row_hashes") and
                p.get("row_hash_scope") == "numeric projection only; not original rows" and
                canonical(json.loads(source.content)) == canonical(
                    {"statistics": stats, "units_and_scope": scope, "source_version": version}),
                "Projection statistics, row hashes or source content mismatch")
        checked.append({"source_id": source.id, "source_sha256": digest(record),
                        "projection_file": filename, "projection_sha256": projection_sha,
                        "rows": stats["rows"]})
    require({entry.name for entry in directory.iterdir()} == files,
            "Unexpected or missing files in projection directory")
    return checked


def verify_pending_package(registry, queue, directory):
    """Verify a quarantined registry and exact pending queue, without granting approval."""
    records = registry["records"]
    require(registry.get("candidate_training_eligible") is False and
            registry.get("release_eligible") is False and not audit(records) and
            registry.get("conflicts") == [], "Registry eligibility or conflict mismatch")
    expected = review_queue(records)
    require(canonical(expected) == canonical(queue) == canonical(registry.get("review_queue")),
            "Pending review queue missing, changed, or mismatched")
    checked = verify_projections(records, directory)
    return {"registry_sha256": sha(canonical(registry)), "records": len(records),
            "pending_reviews": len(expected), "projections": checked,
            "human_approved_reviews": 0, "candidate_training_eligible": False,
            "release_eligible": False, "original_raw_bytes_reverified": False,
            "review_identity_verified": False}


def handoff(records, reviews, *, projection_dir=None):
    """Only independently attested, hash-bound sources; no case or training export."""
    require(not audit(records), "Duplicate or split conflict in acquisition registry")
    require(not any(r["provenance"].get("acquisition_mode") == "bundled_dataset_development_only"
                    for r in records), "Development-only bundled data cannot enter source handoff")
    verify_projections(records, projection_dir)
    by_id = {r["source_id"]:r for r in reviews}
    require(len(by_id)==len(reviews) and set(by_id)=={r["source"]["id"] for r in records},
            "Missing, duplicate or orphan source reviews")
    curators = {norm(r["curator"]) for r in records}
    output = {"train":[],"eval":[]}
    for record in records:
        review = by_id[record["source"]["id"]]
        require(review.get("source_sha256")==digest(record) and review.get("reviewer_kind")=="human"
                and len(norm(review.get("reviewer","")))>=3 and norm(review["reviewer"]) not in curators
                and review.get("verdict")=="approved" and set(review.get("checklist",{}))==CHECKS
                and all(v is True for v in review["checklist"].values()) and len(review.get("notes","").strip())>=15,
                "Independent source review missing, stale or incomplete")
        date.fromisoformat(review["reviewed_on"])
        # Bind full acquisition & review audit to existing Source rights basis.
        source = Source.model_validate(record["source"])
        source = Source.model_validate({**source.model_dump(),"rights_basis":source.rights_basis +
            f"; acquisition SHA256 {digest(record)}; source review SHA256 {sha(canonical(review))}"})
        output[record["split"]].append(source.model_dump())
    return output


def write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(canonical(payload)+b"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    p=cmd.add_parser("discover"); p.add_argument("query"); p.add_argument("--limit",type=int,default=10)
    for name in ("paper","dataset"):
        p2=cmd.add_parser(name)
        p2.add_argument("--split",choices=["train","eval"],required=True)
        p2.add_argument("--family",required=True); p2.add_argument("--curator",required=True)
        p2.add_argument("--registry",type=Path,help="Entire previous local registry")
        if name=="paper":
            p2.add_argument("--doi",required=True); p2.add_argument("--pmcid",required=True)
        else:
            p2.add_argument("--provider",choices=["kaggle","uci","zenodo"],required=True)
            p2.add_argument("--id",required=True); p2.add_argument("--metadata",type=Path,help="Kaggle CLI metadata or UCI item-license excerpt")
            p2.add_argument("--csv",type=Path,required=True); p2.add_argument("--columns",nargs="+",required=True)
            p2.add_argument("--version",required=True); p2.add_argument("--public-non-sensitive",action="store_true")
    p=cmd.add_parser("handoff"); p.add_argument("--registry",type=Path,required=True); p.add_argument("--reviews",type=Path,required=True)
    p.add_argument("--projection-dir", type=Path)
    p=cmd.add_parser("verify-pending"); p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--reviews", type=Path, required=True); p.add_argument("--projection-dir", type=Path, required=True)
    for sub in cmd.choices.values():
        sub.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    fetch=Fetcher()
    key=os.getenv("OPENALEX_API_KEY")
    if args.command=="discover":
        result={"records":discover(fetch,args.query,args.limit,key),"receipts":fetch.receipts}
    elif args.command=="verify-pending":
        result=verify_pending_package(read_json(args.registry),read_json(args.reviews),args.projection_dir)
    elif args.command=="handoff":
        registry=read_json(args.registry)["records"]
        result={"sources_by_split":handoff(registry,read_json(args.reviews),projection_dir=args.projection_dir),
                "candidate_training_eligible":False,"review_identity_verified":False}
    else:
        if args.command=="paper":
            record=paper_record(fetch,args.doi,args.pmcid,split=args.split,family=args.family,curator=args.curator,api_key=key)
        else:
            require(args.public_non_sensitive, "Screen for privacy before importing any CSV")
            require(args.csv.is_file() and not args.csv.is_symlink() and args.csv.stat().st_size<=MAX_BYTES,
                    "CSV must be a bounded regular local file")
            if args.metadata:
                require(args.metadata.is_file() and not args.metadata.is_symlink() and args.metadata.stat().st_size<=MAX_BYTES,
                        "Metadata must be a bounded regular local JSON file")
            metadata=dataset_metadata(fetch,args.provider,args.id,read_json(args.metadata) if args.metadata else None)
            record=dataset_record(metadata,args.csv.read_bytes(),args.columns,version=args.version,
                family=args.family,split=args.split,curator=args.curator,
                public_non_sensitive=args.public_non_sensitive,file_name=args.csv.name)
        record["provenance"]["fetch_receipts"]=fetch.receipts
        records=read_json(args.registry)["records"] if args.registry else []
        records=records+[record]
        conflicts=audit(records)
        result={"records":records,"conflicts":conflicts,"review_queue":review_queue(records),
                "candidate_training_eligible":False,"release_eligible":False}
    write_new(args.out,result)
    print(json.dumps({"output":str(args.out),"candidate_training_eligible":False,
                      "records":len(result.get("records",[])),"conflicts":len(result.get("conflicts",[]))},indent=2))


if __name__=="__main__":
    main()
