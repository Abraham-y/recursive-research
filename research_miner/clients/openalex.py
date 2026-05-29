"""OpenAlex client: drop-in fallback for citations/search when S2 is down.

Returns the same normalized paper-dict shape the rest of the system expects.
"""

from __future__ import annotations

import os
from typing import Optional

from . import http
from .cache import Cache

BASE = "https://api.openalex.org"
# OpenAlex asks for a mailto for the "polite pool"; harmless if unset.
MAILTO = os.environ.get("MINER_MAILTO", "research@example.com")


def _normalize(work: dict) -> dict:
    inv = work.get("abstract_inverted_index")
    abstract = _deinvert(inv) if inv else None
    ext = work.get("ids", {})
    arxiv_id = None
    # OpenAlex sometimes carries an arXiv id in the locations.
    for loc in work.get("locations", []) or []:
        src = (loc or {}).get("source") or {}
        if src.get("type") == "repository" and "arxiv" in (src.get("display_name", "") or "").lower():
            landing = loc.get("landing_page_url", "") or ""
            if "/abs/" in landing:
                arxiv_id = landing.rsplit("/abs/", 1)[-1]
    return {
        "s2_id": None,
        "openalex_id": work.get("id"),
        "arxiv_id": arxiv_id,
        "doi": ext.get("doi"),
        "title": work.get("title") or work.get("display_name") or "",
        "abstract": abstract,
        "authors": [
            (a.get("author") or {}).get("display_name")
            for a in work.get("authorships", []) or []
        ],
        "published": work.get("publication_date"),
        "url": (work.get("primary_location") or {}).get("landing_page_url"),
        "citation_count": work.get("cited_by_count"),
    }


def _deinvert(inv: dict) -> str:
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


def get_citers(openalex_or_doi: str, cache: Cache, *, limit: int = 200) -> list[dict]:
    def _fetch() -> list[dict]:
        params = {
            "filter": f"cites:{openalex_or_doi}",
            "per-page": min(limit, 200),
            "mailto": MAILTO,
        }
        resp = http.get(f"{BASE}/works", params=params)
        return [_normalize(w) for w in resp.json().get("results", [])]

    return cache.get_or_fetch("openalex", f"citers:{openalex_or_doi}", _fetch)


def search(query: str, cache: Cache, *, limit: int = 25) -> list[dict]:
    def _fetch() -> list[dict]:
        params = {"search": query, "per-page": min(limit, 200), "mailto": MAILTO}
        resp = http.get(f"{BASE}/works", params=params)
        return [_normalize(w) for w in resp.json().get("results", [])]

    return cache.get_or_fetch("openalex", f"search:{limit}:{query}", _fetch)
