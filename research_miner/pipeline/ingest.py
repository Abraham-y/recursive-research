"""Ingest: resolve a paper id, fetch metadata, persist it (spec section 3).

Phase 1 scope: resolve + persist + fetch citers. Enqueueing onto the frontier
and full-text fetch arrive with the control loop (Phase 5) and extraction
(Phase 2). Metadata is merged from both sources: arXiv gives clean
title/abstract/authors, S2 adds the s2_id and citation_count.
"""

from __future__ import annotations

import re
from typing import Optional

from ..clients import arxiv, semantic_scholar as s2
from ..clients.cache import Cache
from .. import store

ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")


def _looks_like_arxiv(raw: str) -> bool:
    return bool(ARXIV_RE.match(arxiv.normalize_arxiv_id(raw))) or "arxiv.org" in raw


def resolve(raw_id: str, cache: Cache, *, conn=None, run_id: str | None = None) -> Optional[dict]:
    """Return a merged normalized paper dict for `raw_id`, or None.

    Both metadata sources are isolated: arXiv may be down (429 / read-timeout),
    in which case we log and fall back to S2-only metadata. S2 in turn falls
    back to arXiv-only. Only when *both* fail do we lose the seed.
    """
    if _looks_like_arxiv(raw_id):
        aid = arxiv.normalize_arxiv_id(raw_id)
        try:
            rec = arxiv.fetch_metadata(aid, cache) or {}
        except Exception as e:
            rec = {}
            msg = f"arxiv unavailable for metadata ({raw_id}): {type(e).__name__}; falling back to S2"
            print(f"[warn] {msg}")
            if conn is not None and run_id:
                store.add_run_note(conn, run_id, msg)
        try:
            s2_rec = s2.get_paper(f"arXiv:{aid}", cache) or {}
        except Exception:
            s2_rec = {}
        if not rec and not s2_rec:
            return None
        merged = {**s2_rec, **{k: v for k, v in rec.items() if v}}
        merged["arxiv_id"] = aid
        merged.setdefault("s2_id", s2_rec.get("s2_id"))
        merged.setdefault("citation_count", s2_rec.get("citation_count"))
        return merged
    # Otherwise treat as an S2 id / DOI / URL S2 understands.
    return s2.get_paper(raw_id, cache)


def ingest_paper(conn, cache: Cache, raw_id: str, run_id: str) -> Optional[str]:
    """Resolve and persist one paper. Returns its canonical id, or None."""
    rec = resolve(raw_id, cache, conn=conn, run_id=run_id)
    if not rec or not rec.get("title"):
        return None
    return store.upsert_paper(conn, rec, run_id)


def fetch_and_store_citers(
    conn, cache: Cache, paper_id: str, run_id: str, *, limit: int = 200
) -> list[str]:
    """Fetch papers citing `paper_id`, persist them, return their ids."""
    paper = store.get_paper(conn, paper_id)
    if not paper:
        return []
    query_id = f"arXiv:{paper['arxiv_id']}" if paper.get("arxiv_id") else paper.get("s2_id")
    if not query_id:
        return []
    citers = s2.get_citers(query_id, cache, limit=limit)
    out: list[str] = []
    for c in citers:
        cid = store.canonical_id(c)
        if cid and c.get("title"):
            out.append(store.upsert_paper(conn, c, run_id))
    return out
