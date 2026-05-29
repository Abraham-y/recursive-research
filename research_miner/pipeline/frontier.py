"""Frontier priority: which paper to expand next (spec section 5).

Best-first. A paper's priority blends citation count, recency, and semantic
relevance to the run's taste profile, so spend focuses on the lines you care
about. The topic vector is embedded once per run and passed in.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from ..clients.embeddings import Embedder, cosine

_THIS_YEAR = datetime.now(timezone.utc).year


def _recency(published: str | None) -> float:
    if not published:
        return 0.3
    try:
        year = int(str(published)[:4])
    except ValueError:
        return 0.3
    # 2015 -> 0, this year -> 1, clamped.
    return max(0.0, min(1.0, (year - 2015) / max(1, _THIS_YEAR - 2015)))


def _citation_score(count: int | None) -> float:
    if not count or count <= 0:
        return 0.0
    return min(1.0, math.log10(count + 1) / 4.0)  # ~10k citations -> 1.0


def score_paper(paper: dict, topic_vec: np.ndarray, embedder: Embedder) -> float:
    """Priority in [0, ~1]. Higher expands first."""
    text = f"{paper.get('title','')}. {paper.get('abstract') or ''}"
    topic_sim = cosine(topic_vec, embedder.embed(text)) if text.strip() else 0.0
    return (
        0.35 * _citation_score(paper.get("citation_count"))
        + 0.25 * _recency(paper.get("published"))
        + 0.40 * max(0.0, topic_sim)
    )
