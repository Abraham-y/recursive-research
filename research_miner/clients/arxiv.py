"""arXiv client: metadata via the Atom API, body via the ar5iv HTML mirror.

All calls route through the cache. Full-text extraction into sections is an
extract-stage concern (Phase 2); here we fetch the raw body so it is cached.
"""

from __future__ import annotations

import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from . import http
from .cache import Cache

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
API = "http://export.arxiv.org/api/query"

# arXiv's unauthenticated guideline is ~3s between calls. Same lock pattern as
# the S2 client. Applies to every arxiv.org path the module touches (API + ar5iv).
MIN_INTERVAL = float(os.environ.get("ARXIV_MIN_INTERVAL", "3.0"))
_lock = threading.Lock()
_last_call = 0.0

# Singleton httpx client with keepalive POOL DISABLED — root-cause fix for the
# half-dead socket reuse that hung the validation run on a 10+ min ssl.read.
# Plus an explicit per-phase Timeout so no phase can stall silently.
_CLIENT = httpx.Client(
    limits=httpx.Limits(max_keepalive_connections=0),
    timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=5.0),
    follow_redirects=True,
    headers={"User-Agent": http.USER_AGENT},
)
# Defense in depth: even if httpx's internal timeouts fail to fire, the hard
# wall-clock guard below cancels any single GET that goes past 60s.
_HARD_TIMEOUT = 60.0
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="arxiv-http")


def _throttle() -> None:
    global _last_call
    with _lock:
        wait = MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _retry_after_seconds(resp: httpx.Response) -> Optional[float]:
    """Parse a Retry-After header. Returns seconds, or None if absent/invalid."""
    ra = resp.headers.get("Retry-After")
    if not ra:
        return None
    try:
        return float(ra)
    except (TypeError, ValueError):
        return None  # HTTP-date form: fall back to tenacity rather than parse


def _raw_get(url: str, params: dict | None, headers: dict | None) -> httpx.Response:
    return _CLIENT.get(url, params=params, headers=headers)


@retry(
    retry=retry_if_exception_type((httpx.TransportError, http.RetryableStatus)),
    wait=wait_exponential_jitter(initial=1.0, max=10.0),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _get(url: str, *, params: dict | None = None, headers: dict | None = None) -> httpx.Response:
    """Throttled GET for any arxiv.org path, honoring Retry-After on 429.

    Hard wall-clock guard: the call runs in a worker thread; if it does not
    return inside 60s we abandon the future and raise (tenacity retries).
    No keepalive on the underlying client, so we never reuse a half-dead socket.
    Retry budget tightened (3 attempts, max 10s backoff) so a flaky upstream
    fails fast — gather_candidates catches per-channel and proceeds.
    """
    _throttle()
    fut = _executor.submit(_raw_get, url, params, headers)
    try:
        resp = fut.result(timeout=_HARD_TIMEOUT)
    except FutureTimeout:
        fut.cancel()  # the worker may still finish in the background; we move on
        raise http.RetryableStatus(f"hard {int(_HARD_TIMEOUT)}s wall-clock exceeded on {url}")
    if resp.status_code == 429:
        ra = _retry_after_seconds(resp)
        if ra is not None:
            time.sleep(min(ra, 120.0))
        raise http.RetryableStatus(f"429 from {url}")
    if resp.status_code >= 500:
        raise http.RetryableStatus(f"{resp.status_code} from {url}")
    resp.raise_for_status()
    return resp


def normalize_arxiv_id(raw: str) -> str:
    """Strip a URL/version to a bare arXiv id, e.g. '2401.01234'."""
    s = raw.strip()
    s = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", s)
    s = re.sub(r"v\d+$", "", s)
    s = s.replace("arXiv:", "").replace(".pdf", "")
    return s


def _parse_entry(entry: ET.Element) -> dict:
    def text(tag: str) -> Optional[str]:
        el = entry.find(tag)
        return el.text.strip() if el is not None and el.text else None

    raw_id = text(f"{ATOM}id") or ""
    arxiv_id = normalize_arxiv_id(raw_id)
    authors = [
        a.findtext(f"{ATOM}name", "").strip()
        for a in entry.findall(f"{ATOM}author")
    ]
    return {
        "arxiv_id": arxiv_id,
        "title": (text(f"{ATOM}title") or "").replace("\n", " ").strip(),
        "abstract": (text(f"{ATOM}summary") or "").replace("\n", " ").strip(),
        "authors": [a for a in authors if a],
        "published": text(f"{ATOM}published"),
        "url": f"https://arxiv.org/abs/{arxiv_id}",
    }


def fetch_metadata(arxiv_id: str, cache: Cache) -> Optional[dict]:
    """Return normalized metadata for one arXiv id, or None if not found."""
    aid = normalize_arxiv_id(arxiv_id)

    def _fetch() -> dict:
        resp = _get(API, params={"id_list": aid, "max_results": 1})
        root = ET.fromstring(resp.text)
        entry = root.find(f"{ATOM}entry")
        if entry is None:
            return {}
        # arXiv returns an "error" entry with this title when the id is unknown.
        rec = _parse_entry(entry)
        if not rec.get("title") or rec["title"].lower().startswith("error"):
            return {}
        return rec

    rec = cache.get_or_fetch("arxiv", f"meta:{aid}", _fetch)
    return rec or None


def search(query: str, cache: Cache, *, max_results: int = 25) -> list[dict]:
    """Full-text-ish search over arXiv. Used by the semantic channel."""

    def _fetch() -> list[dict]:
        resp = _get(
            API,
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
            },
        )
        root = ET.fromstring(resp.text)
        return [_parse_entry(e) for e in root.findall(f"{ATOM}entry")]

    key = f"search:{max_results}:{query}"
    return cache.get_or_fetch("arxiv", key, _fetch)


def fetch_full_text(arxiv_id: str, cache: Cache) -> Optional[str]:
    """Fetch the HTML body from the ar5iv mirror. May be None on failure."""
    aid = normalize_arxiv_id(arxiv_id)

    def _fetch() -> dict:
        try:
            resp = _get(f"https://ar5iv.labs.arxiv.org/html/{aid}")
            return {"html": resp.text}
        except Exception:
            return {"html": None}

    rec = cache.get_or_fetch("arxiv", f"html:{aid}", _fetch)
    return rec.get("html")
