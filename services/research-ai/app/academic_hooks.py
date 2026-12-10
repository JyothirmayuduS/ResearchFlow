"""
Literature retrieval for Idea Analyst (OpenAlex primary; Semantic Scholar optional).

Used by the debate reviser so student replies can cite real papers instead of
fabricating DOIs or dumping a fixed uniqueness template.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


USER_AGENT = os.getenv(
    "OPENALEX_USER_AGENT",
    "ResearchFlow-IdeaAnalyst/1.0 (mailto:researchflow-dev@localhost)",
)
OPENALEX_BASE = "https://api.openalex.org"
S2_BASE = "https://api.semanticscholar.org/graph/v1"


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
    return re.sub(r"\s+", " ", text).strip()[:800]


def _clean_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "").strip())
    # Drop boilerplate that hurts search recall.
    for noise in (
        "Research idea:",
        "If I want to implement this or write a research paper:",
        "Question:",
    ):
        q = q.replace(noise, " ")
    q = re.sub(r"\s+", " ", q).strip()
    return q[:220]


def _openalex_search(query: str, *, limit: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "search": query,
            "per_page": str(limit),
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
        for a in (r.get("authorships") or [])[:4]:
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
            {
                "source": "openalex",
                "title": r.get("title"),
                "year": r.get("publication_year"),
                "doi": doi,
                "url": f"https://doi.org/{doi}" if doi else (loc.get("landing_page_url") if isinstance(loc, dict) else None),
                "authors": authors,
                "venue": venue,
                "cited_by_count": r.get("cited_by_count"),
                "abstract": _reconstruct_abstract(r.get("abstract_inverted_index")),
            }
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
        for a in (r.get("authors") or [])[:4]:
            if isinstance(a, dict) and a.get("name"):
                authors.append(str(a["name"]))
        out.append(
            {
                "source": "semanticscholar",
                "title": r.get("title"),
                "year": r.get("year"),
                "doi": doi,
                "url": r.get("url") or (f"https://doi.org/{doi}" if doi else None),
                "authors": authors,
                "venue": r.get("venue"),
                "cited_by_count": r.get("citationCount"),
                "abstract": (r.get("abstract") or "")[:800],
            }
        )
    return out


def _focused_calibration_query(query: str) -> str | None:
    """When the ask is soil-moisture / paper-impl, add a calibration-focused search."""
    low = (query or "").lower()
    if not any(
        k in low
        for k in (
            "soil moisture",
            "capacitive",
            "vwc",
            "gravimetric",
            "write a research paper",
            "previous papers",
            "implement this",
        )
    ):
        return None
    return "low-cost capacitive soil moisture sensor calibration RMSE field gravimetric"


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
        if len(out) >= limit:
            break
    return out[:limit]


def search_literature(
    query: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return normalized paper dicts (may be empty on network/API failure)."""
    if not literature_discovery_available():
        return []
    q = _clean_query(query)
    if len(q) < 8:
        return []
    n = limit or int(os.getenv("LITERATURE_RETRIEVAL_LIMIT", "6") or "6")
    n = max(1, min(n, 10))
    papers: list[dict[str, Any]] = []
    try:
        papers = _openalex_search(q, limit=n)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError):
        papers = []
    focused = _focused_calibration_query(q)
    if focused:
        try:
            papers = _merge_papers(papers, _openalex_search(focused, limit=n), limit=n)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError):
            pass
    if len(papers) < max(2, n // 2):
        try:
            papers = _merge_papers(papers, _semanticscholar_search(q, limit=n), limit=n)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError):
            pass
    return papers[:n]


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
            "note": "Literature retrieval disabled (LITERATURE_RETRIEVAL=off).",
        }
    q = query
    if domain:
        q = f"{domain} {query}"
    papers = search_literature(q)
    return {
        "available": bool(papers),
        "query": _clean_query(q),
        "papers": papers,
        "note": (
            "Cite ONLY papers from this list (by title/DOI). "
            "Attribute RMSE/R²/MAE/methods ONLY if written in that paper's abstract "
            "snippet. If missing, say 'abstract does not report <metric> — verify full "
            "text' — never invent numbers onto a real DOI. Typical ranges may be given "
            "separately as coaching judgment, clearly labeled."
            if papers
            else "No papers retrieved; do not invent citations — use search-query guidance only."
        ),
    }


def format_literature_for_prompt(ctx: dict[str, Any]) -> str:
    papers = ctx.get("papers") if isinstance(ctx, dict) else None
    if not papers:
        return (
            "Retrieved literature: (none). Do NOT invent paper titles, DOIs, or years. "
            "Give Google Scholar / IEEE / OpenAlex search queries instead."
        )
    lines = [
        "Retrieved literature (cite ONLY these — do not invent others):",
        f"Query: {ctx.get('query') or ''}",
        "RULE: Numbers/methods per paper MUST appear in that paper's Abstract snippet. "
        "If absent, write 'abstract does not report <metric> — verify full text'. "
        "Do not invent RMSE/R²/model names onto a real DOI.",
    ]
    for i, p in enumerate(papers, 1):
        authors = ", ".join(p.get("authors") or [])[:120]
        abs_ = (p.get("abstract") or "").strip()
        lines.append(
            f"{i}. {p.get('title')} ({p.get('year')}) — {authors} "
            f"— DOI: {p.get('doi') or 'n/a'} — venue: {p.get('venue') or 'n/a'} "
            f"— cited_by: {p.get('cited_by_count')}"
        )
        if abs_:
            lines.append(f"   Abstract snippet: {abs_[:700]}")
        else:
            lines.append(
                "   Abstract snippet: (none retrieved) — cite title/DOI only; "
                "say verify full text for any accuracy numbers."
            )
    lines.append(str(ctx.get("note") or ""))
    return "\n".join(lines)
