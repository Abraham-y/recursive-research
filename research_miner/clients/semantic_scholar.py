"""Semantic Scholar Graph API client: the backbone of verification (spec 6, 11).

Citations answer "who built on this paper" — the citation channel. Search
backs the semantic channel. OpenAlex is the fallback when S2 is unavailable.

Set S2_API_KEY for a higher rate limit (free key from semanticscholar.org).
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from . import http, openalex
from .cache import Cache

BASE = "https://api.semanticscholar.org/graph/v1"
PAPER_FIELDS = "paperId,externalIds,title,abstract,authors,year,publicationDate,url,citationCount"

# Introductory S2 limit is 1 request/second across endpoints. Proactively
# space requests so we stay within it rather than relying on 429 backoff
# (promised on the API key application).
MIN_INTERVAL = float(os.environ.get("S2_MIN_INTERVAL", "1.1"))
_lock = threading.Lock()
_last_call = 0.0

# Same singleton + hard-guard pattern as the arXiv client: no keepalive pool
# (so we never reuse a half-dead socket) and a 60s wall-clock ceiling per call.
_CLIENT = httpx.Client(
    limits=httpx.Limits(max_keepalive_connections=0),
    timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=5.0),
    follow_redirects=True,
    headers={"User-Agent": http.USER_AGENT},
)
_HARD_TIMEOUT = 60.0
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="s2-http")


def _throttle() -> None:
    global _last_call
    with _lock:
        wait = MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _raw_get(url: str, params: dict | None, headers: dict | None) -> httpx.Response:
    return _CLIENT.get(url, params=params, headers=headers)


@retry(
    retry=retry_if_exception_type((httpx.TransportError, http.RetryableStatus)),
    wait=wait_exponential_jitter(initial=1.0, max=10.0),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _get(url: str, *, params: dict | None = None, headers: dict | None = None):
    """Throttled GET with hard 60s wall-clock guard + tight retry budget (3/10s)."""
    _throttle()
    fut = _executor.submit(_raw_get, url, params, headers)
    try:
        resp = fut.result(timeout=_HARD_TIMEOUT)
    except FutureTimeout:
        fut.cancel()
        raise http.RetryableStatus(f"hard {int(_HARD_TIMEOUT)}s wall-clock exceeded on {url}")
    if resp.status_code == 429 or resp.status_code >= 500:
        raise http.RetryableStatus(f"{resp.status_code} from {url}")
    resp.raise_for_status()
    return resp


def _headers() -> dict:
    key = os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def _normalize(p: dict) -> dict:
    ext = p.get("externalIds") or {}
    return {
        "s2_id": p.get("paperId"),
        "arxiv_id": ext.get("ArXiv"),
        "doi": ext.get("DOI"),
        "title": p.get("title") or "",
        "abstract": p.get("abstract"),
        "authors": [a.get("name") for a in p.get("authors", []) or []],
        "published": p.get("publicationDate") or (str(p["year"]) if p.get("year") else None),
        "url": p.get("url"),
        "citation_count": p.get("citationCount"),
    }


def get_paper(paper_id: str, cache: Cache) -> Optional[dict]:
    """Look up by S2 id, 'arXiv:<id>', DOI, etc. Returns normalized dict."""

    def _fetch() -> dict:
        resp = _get(f"{BASE}/paper/{paper_id}", params={"fields": PAPER_FIELDS}, headers=_headers())
        return _normalize(resp.json())

    rec = cache.get_or_fetch("s2", f"paper:{paper_id}", _fetch)
    return rec or None


def get_citers(paper_id: str, cache: Cache, *, limit: int = 500) -> list[dict]:
    """Papers that cite `paper_id`. Falls back to OpenAlex on failure."""

    def _fetch() -> list[dict]:
        out: list[dict] = []
        offset = 0
        page = 100
        while len(out) < limit:
            resp = _get(
                f"{BASE}/paper/{paper_id}/citations",
                params={"fields": PAPER_FIELDS, "offset": offset, "limit": min(page, limit - len(out))},
                headers=_headers(),
            )
            data = resp.json().get("data", [])
            if not data:
                break
            out.extend(_normalize(d["citingPaper"]) for d in data if d.get("citingPaper"))
            offset += len(data)
            if len(data) < page:
                break
        return out

    try:
        return cache.get_or_fetch("s2", f"citers:{paper_id}", _fetch)
    except Exception:
        # OpenAlex fallback keyed on arXiv id or DOI if we can resolve one.
        paper = get_paper(paper_id, cache)
        ident = None
        if paper:
            ident = (f"arxiv:{paper['arxiv_id']}" if paper.get("arxiv_id")
                     else paper.get("doi"))
        return openalex.get_citers(ident, cache, limit=limit) if ident else []


def search(query: str, cache: Cache, *, limit: int = 25) -> list[dict]:
    """Relevance search over the S2 corpus. Falls back to OpenAlex."""

    def _fetch() -> list[dict]:
        resp = _get(
            f"{BASE}/paper/search",
            params={"query": query, "fields": PAPER_FIELDS, "limit": limit},
            headers=_headers(),
        )
        return [_normalize(p) for p in resp.json().get("data", [])]

    try:
        return cache.get_or_fetch("s2", f"search:{limit}:{query}", _fetch)
    except Exception:
        return openalex.search(query, cache, limit=limit)
