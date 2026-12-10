"""
Literature retrieval for Idea Analyst (OpenAlex primary; Semantic Scholar optional).

Free-only path: rank soil-moisture/calibration hits, extract RMSE/R² from abstracts,
and inject a fixed free dataset pack — no paid API keys required.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


USER_AGENT = os.getenv(
    "OPENALEX_USER_AGENT",
    "ResearchFlow-IdeaAnalyst/1.0 (mailto:researchflow-dev@localhost)",
)
OPENALEX_BASE = "https://api.openalex.org"
S2_BASE = "https://api.semanticscholar.org/graph/v1"

# Topic keywords for ranking (soil / capacitive / calibration > generic IoT surveys).
_TOPIC_POS = (
    "soil moisture",
    "soil water",
    "volumetric water",
    "vwc",
    "capacitive",
    "gravimetric",
    "calibration",
    "permittivity",
    "dielectric",
    "fdr",
    "tdr",
    "irrigation",
)
_TOPIC_NEG = (
    "yolo",
    "disease detection",
    "localization",
    "tracking",
    "routing protocol",
    "federated learning survey",
    "connectivity for iot",
    "research topic",
)

# Free dataset pointers (no API key). Injected when paper/implement / soil sensing is in scope.
FREE_DATASET_PACK = (
    "Free datasets / sources (verify access terms; prefer as pretraining or context — "
    "your own gravimetric labels are still required for a calibration paper):\n"
    "1. ISMN — International Soil Moisture Network — https://ismn.earth/ — in-situ stations.\n"
    "2. Mendeley Data — search 'soil moisture IoT' / 'edge irrigation LSTM' "
    "(example collection used in edge-ag papers: https://data.mendeley.com/datasets/tp7jzsyjc7).\n"
    "3. SoMo.ml / global modelled soil moisture products — useful for forecasting pretraining, "
    "not capacitive ADC ground truth.\n"
    "4. NASA SMAP / ERA5-Land / NASA POWER — coarse satellite/reanalysis drivers (features, "
    "not probe ground truth).\n"
    "5. Collect your own: ≥3 soil types, wet–dry cycles, oven-dry gravimetric VWC labels, "
    "temperature/salinity sweeps — reviewers expect this for low-cost probe papers.\n"
)


def literature_discovery_available() -> bool:
    """OpenAlex needs no key; always available unless LITERATURE_RETRIEVAL=off."""
    raw = os.getenv("LITERATURE_RETRIEVAL", "on").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _http_get_json(url: str, *, headers: dict[str, str] | None = None) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            **(headers or {}),
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _reconstruct_abstract(inverted: dict[str, Any] | None) -> str:
    if not isinstance(inverted, dict) or not inverted:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        if not isinstance(idxs, list):
            continue
        for i in idxs:
            try:
                pairs.append((int(i), str(word)))
            except (TypeError, ValueError):
                continue
    pairs.sort(key=lambda t: t[0])
    text = " ".join(w for _, w in pairs)
    return re.sub(r"\s+", " ", text).strip()[:1200]


def _clean_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "").strip())
    for noise in (
        "Research idea:",
        "If I want to implement this or write a research paper:",
        "Question:",
    ):
        q = q.replace(noise, " ")
    q = re.sub(r"\s+", " ", q).strip()
    return q[:220]


def extract_abstract_metrics(abstract: str) -> list[str]:
    """
    Pull grounded accuracy figures from an abstract snippet (no LLM).
    Only return strings that literally appear (normalized) in the abstract.
    """
    if not abstract or not abstract.strip():
        return []
    text = re.sub(r"\s+", " ", abstract)
    found: list[str] = []
    patterns = [
        r"(?:RMSE|RMSEP|root[- ]mean[- ]square(?:d)? error)\s*(?:of|[=:]|was|were)?\s*"
        r"[≈~]?\s*(\d+(?:\.\d+)?)\s*(?:–|-|to)\s*(\d+(?:\.\d+)?)\s*"
        r"(%|percent|percentage points?|m³/m³|m3/m3|cm³/cm³|cm3/cm3|v/v)?",
        r"(?:RMSE|RMSEP|root[- ]mean[- ]square(?:d)? error)\s*(?:of|[=:]|was|were)?\s*"
        r"[≈~]?\s*(\d+(?:\.\d+)?)\s*"
        r"(%|percent|percentage points?|m³/m³|m3/m3|cm³/cm³|cm3/cm3|v/v)?",
        r"(?:R\s*²|R2|R\^2|coefficient of determination)\s*(?:of|[=:]|was|were)?\s*"
        r"[≈~]?\s*(\d+(?:\.\d+)?)",
        r"(?:MAE|mean absolute error)\s*(?:of|[=:]|was|were)?\s*"
        r"[≈~]?\s*(\d+(?:\.\d+)?)\s*(%|percent|m³/m³|cm³/cm³)?",
        r"(?:MAPE)\s*(?:of|[=:]|was|were|below|under)?\s*[≈~]?\s*(\d+(?:\.\d+)?)\s*%?",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            snippet = m.group(0).strip()
            snippet = re.sub(r"\s+", " ", snippet)
            if len(snippet) > 8 and snippet not in found:
                found.append(snippet[:120])
            if len(found) >= 6:
                return found
    return found


def _topic_relevance(paper: dict[str, Any]) -> float:
    blob = " ".join(
        [
            str(paper.get("title") or ""),
            str(paper.get("abstract") or ""),
            str(paper.get("venue") or ""),
        ]
    ).lower()
    score = 0.0
    for k in _TOPIC_POS:
        if k in blob:
            score += 2.0
    for k in _TOPIC_NEG:
        if k in blob:
            score -= 3.0
    metrics = paper.get("extracted_metrics") or []
    if metrics:
        score += 4.0 + min(len(metrics), 3)
    # Prefer soil-moisture capacitive calibration phrasing.
    if "capacitive" in blob and ("soil" in blob or "moisture" in blob):
        score += 3.0
    if "calibration" in blob and ("soil" in blob or "moisture" in blob):
        score += 2.5
    cites = paper.get("cited_by_count")
    try:
        score += min(float(cites or 0) / 200.0, 1.5)
    except (TypeError, ValueError):
        pass
    return score


def _enrich_paper(paper: dict[str, Any]) -> dict[str, Any]:
    out = dict(paper)
    abs_ = str(out.get("abstract") or "")
    out["extracted_metrics"] = extract_abstract_metrics(abs_)
    out["relevance"] = _topic_relevance(out)
    return out


def _openalex_search(query: str, *, limit: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "search": query,
            "per_page": str(max(limit, 8)),
            "sort": "relevance_score:desc",
            "select": "id,doi,title,publication_year,authorships,primary_location,cited_by_count,abstract_inverted_index",
        }
    )
    data = _http_get_json(f"{OPENALEX_BASE}/works?{params}")
    out: list[dict[str, Any]] = []
    for r in data.get("results") or []:
        if not isinstance(r, dict):
            continue
        authors = []
        for a in (r.get("authorships") or [])[:6]:
            if isinstance(a, dict) and isinstance(a.get("author"), dict):
                name = a["author"].get("display_name")
                if name:
                    authors.append(str(name))
        venue = None
        loc = r.get("primary_location") or {}
        if isinstance(loc, dict):
            src = loc.get("source") or {}
            if isinstance(src, dict):
                venue = src.get("display_name")
            venue = venue or loc.get("landing_page_url")
        doi = r.get("doi")
        if isinstance(doi, str) and doi.startswith("https://doi.org/"):
            doi = doi.replace("https://doi.org/", "")
        out.append(
            _enrich_paper(
                {
                    "source": "openalex",
                    "title": r.get("title"),
                    "year": r.get("publication_year"),
                    "doi": doi,
                    "url": (
                        f"https://doi.org/{doi}"
                        if doi
                        else (loc.get("landing_page_url") if isinstance(loc, dict) else None)
                    ),
                    "authors": authors,
                    "venue": venue,
                    "cited_by_count": r.get("cited_by_count"),
                    "abstract": _reconstruct_abstract(r.get("abstract_inverted_index")),
                }
            )
        )
    return out


def _semanticscholar_search(query: str, *, limit: int) -> list[dict[str, Any]]:
    key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    headers = {"x-api-key": key} if key else {}
    params = urllib.parse.urlencode(
        {
            "query": query,
            "limit": str(limit),
            "fields": "title,year,authors,externalIds,url,abstract,citationCount,venue",
        }
    )
    data = _http_get_json(f"{S2_BASE}/paper/search?{params}", headers=headers)
    out: list[dict[str, Any]] = []
    for r in data.get("data") or []:
        if not isinstance(r, dict):
            continue
        ext = r.get("externalIds") or {}
        doi = ext.get("DOI") if isinstance(ext, dict) else None
        authors = []
        for a in (r.get("authors") or [])[:6]:
            if isinstance(a, dict) and a.get("name"):
                authors.append(str(a["name"]))
        out.append(
            _enrich_paper(
                {
                    "source": "semanticscholar",
                    "title": r.get("title"),
                    "year": r.get("year"),
                    "doi": doi,
                    "url": r.get("url") or (f"https://doi.org/{doi}" if doi else None),
                    "authors": authors,
                    "venue": r.get("venue"),
                    "cited_by_count": r.get("citationCount"),
                    "abstract": (r.get("abstract") or "")[:1200],
                }
            )
        )
    return out


def _soil_sensing_ask(query: str) -> bool:
    low = (query or "").lower()
    return any(
        k in low
        for k in (
            "soil moisture",
            "capacitive",
            "vwc",
            "gravimetric",
            "write a research paper",
            "previous papers",
            "implement this",
            "lora",
            "irrigation",
        )
    )


def _search_queries(query: str) -> list[str]:
    q = _clean_query(query)
    queries = [q]
    if _soil_sensing_ask(q):
        queries.extend(
            [
                "capacitive soil moisture sensor calibration RMSE gravimetric",
                "low-cost soil water content sensor field calibration RMSE",
                "soil moisture capacitive probe temperature salinity compensation accuracy",
            ]
        )
    # Deduplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for item in queries:
        key = item.lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _merge_papers(
    primary: list[dict[str, Any]],
    extra: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    seen = {(p.get("doi") or p.get("title") or "").lower() for p in primary}
    out = list(primary)
    for p in extra:
        key = (p.get("doi") or p.get("title") or "").lower()
        if key and key not in seen:
            out.append(p)
            seen.add(key)
        if len(out) >= limit * 3:  # keep pool for ranking
            break
    return out


def _rank_and_trim(papers: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    ranked = sorted(
        papers,
        key=lambda p: (
            float(p.get("relevance") or 0.0),
            len(p.get("extracted_metrics") or []),
            float(p.get("cited_by_count") or 0),
        ),
        reverse=True,
    )
    # Soft-drop strongly negative off-topic hits when we have enough on-topic ones.
    on_topic = [p for p in ranked if float(p.get("relevance") or 0) >= 2.0]
    if len(on_topic) >= max(3, limit // 2):
        ranked = on_topic + [p for p in ranked if p not in on_topic]
    return ranked[:limit]


def search_literature(
    query: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return normalized, ranked paper dicts (may be empty on network/API failure)."""
    if not literature_discovery_available():
        return []
    q = _clean_query(query)
    if len(q) < 8:
        return []
    n = limit or int(os.getenv("LITERATURE_RETRIEVAL_LIMIT", "6") or "6")
    n = max(1, min(n, 10))
    papers: list[dict[str, Any]] = []
    queries = _search_queries(q)

    def _one(search_q: str) -> list[dict[str, Any]]:
        try:
            return _openalex_search(search_q, limit=n)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            json.JSONDecodeError,
            ValueError,
        ):
            return []

    with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
        futs = [pool.submit(_one, sq) for sq in queries]
        for fut in as_completed(futs):
            papers = _merge_papers(papers, fut.result(), limit=n)

    if len(papers) < max(2, n // 2):
        try:
            papers = _merge_papers(papers, _semanticscholar_search(q, limit=n), limit=n)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            json.JSONDecodeError,
            ValueError,
        ):
            pass

    # Re-enrich in case S2 path skipped metrics.
    papers = [_enrich_paper(p) for p in papers]
    return _rank_and_trim(papers, limit=n)


def should_include_dataset_pack(query: str) -> bool:
    return _soil_sensing_ask(query) or any(
        k in (query or "").lower()
        for k in ("dataset", "datasets", "implement", "research paper", "literature")
    )


def prefetch_literature_context(
    *,
    query: str,
    domain: str | None = None,
) -> dict[str, Any]:
    """
    Prefetch real papers for the reviser.
    Only titles/DOIs returned here may be cited in student replies.
    """
    if not literature_discovery_available():
        return {
            "available": False,
            "papers": [],
            "datasets": "",
            "note": "Literature retrieval disabled (LITERATURE_RETRIEVAL=off).",
        }
    q = query
    if domain:
        q = f"{domain} {query}"
    papers = search_literature(q)
    with_metrics = sum(1 for p in papers if p.get("extracted_metrics"))
    datasets = FREE_DATASET_PACK if should_include_dataset_pack(q) else ""
    return {
        "available": bool(papers),
        "query": _clean_query(q),
        "papers": papers,
        "papers_with_metrics": with_metrics,
        "datasets": datasets,
        "note": (
            "Cite ONLY papers from this list (by title/DOI). "
            "For accuracy numbers: use ONLY the 'Extracted metrics from abstract' lines "
            "(machine-extracted). If that line says (none), write "
            "'abstract does not report <metric> — verify full text' — never invent numbers "
            "onto a real DOI. Typical target ranges (e.g. ≤3% VWC RMSE) may be given as "
            "coaching judgment, clearly labeled separately from per-paper claims."
            if papers
            else "No papers retrieved; do not invent citations — use search-query guidance only."
        ),
    }


def format_literature_for_prompt(ctx: dict[str, Any]) -> str:
    papers = ctx.get("papers") if isinstance(ctx, dict) else None
    if not papers:
        block = (
            "Retrieved literature: (none). Do NOT invent paper titles, DOIs, or years. "
            "Give Google Scholar / IEEE / OpenAlex search queries instead."
        )
        datasets = (ctx or {}).get("datasets") if isinstance(ctx, dict) else ""
        if datasets:
            return f"{block}\n\n{datasets}"
        return block

    lines = [
        "Retrieved literature (cite ONLY these — do not invent others):",
        f"Query: {ctx.get('query') or ''}",
        f"Papers with abstract-extracted metrics: {ctx.get('papers_with_metrics', 0)}",
        "RULE: Per-paper accuracy numbers MUST come from 'Extracted metrics from abstract'. "
        "If (none), say 'abstract does not report <metric> — verify full text'. "
        "Do not invent RMSE/R²/model names onto a real DOI.",
    ]
    for i, p in enumerate(papers, 1):
        authors = ", ".join(p.get("authors") or [])[:160]
        abs_ = (p.get("abstract") or "").strip()
        metrics = p.get("extracted_metrics") or []
        metric_line = (
            "; ".join(metrics) if metrics else "(none) — verify full text for quantitative accuracy"
        )
        lines.append(
            f"{i}. {p.get('title')} ({p.get('year')}) — {authors} "
            f"— DOI: {p.get('doi') or 'n/a'} — venue: {p.get('venue') or 'n/a'} "
            f"— cited_by: {p.get('cited_by_count')} — relevance: {p.get('relevance')}"
        )
        lines.append(f"   Extracted metrics from abstract: {metric_line}")
        if abs_:
            lines.append(f"   Abstract snippet: {abs_[:700]}")
        else:
            lines.append(
                "   Abstract snippet: (none retrieved) — cite title/DOI only; "
                "say verify full text for any accuracy numbers."
            )
    lines.append(str(ctx.get("note") or ""))
    datasets = ctx.get("datasets") or ""
    if datasets:
        lines.append("")
        lines.append(str(datasets))
    return "\n".join(lines)
