"""Dedup: the memory that prevents loops (spec section 4, layer 4).

Before an idea is processed, check whether an equivalent one already exists in
this run by embedding similarity. Brute-force cosine over the run's ideas is
fine at this scale (hundreds, not millions). Without this the recursion
rediscovers the same idea through multiple citation paths and never terminates
cleanly.
"""

from __future__ import annotations

from typing import Optional

from .. import store
from ..clients.embeddings import Embedder, from_blob, to_blob, cosine


def find_duplicate_idea(
    conn, embedder: Embedder, idea_text: str, run_id: str, threshold: float
) -> tuple[Optional[str], bytes]:
    """Return (existing_idea_id or None, embedding_blob) for `idea_text`.

    The blob is returned so the caller can persist it without re-embedding.
    """
    vec = embedder.embed(idea_text)
    blob = to_blob(vec)
    best_id, best_sim = None, 0.0
    for existing_id, existing_blob in store.idea_embeddings(conn, run_id):
        sim = cosine(vec, from_blob(existing_blob))
        if sim > best_sim:
            best_id, best_sim = existing_id, sim
    return (best_id if best_sim >= threshold else None), blob
