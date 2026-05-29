"""Rank open/partial leaves and enforce diversity (spec sections 8, 10).

Score blends openness, source quality, topic match, provenance, and the taste
features (feasibility, atypicality, importance, disrupt, bitter-lesson risk).
Then a diversity guard forces cluster coverage in the top N so the report is
not three variations of one idea.
"""

from __future__ import annotations

import json

import numpy as np

from .clients.embeddings import Embedder, cosine, from_blob
from .config import Config
from .pipeline.frontier import _citation_score, _recency

_FEASIBILITY = {"single PhD 6mo": 1.0, "team 1yr": 0.7, "needs lab compute": 0.4, "infeasible": 0.0}
_BITTER = {"low": 0.0, "medium": 0.5, "high": 1.0}
_DISRUPT = {"disrupt": 1.0, "ambiguous": 0.5, "extend": 0.0}
_OPENNESS = {"open": 1.0, "partial": 0.5}


def _leaf_rows(conn, run_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT i.*, t.atypicality, t.atypicality_reason, t.feasibility,
                  t.bitter_lesson_risk, t.disrupt_or_extend, t.importance, t.diversity_cluster,
                  p.title AS source_title, p.citation_count AS source_citations,
                  p.published AS source_published
             FROM ideas i
             JOIN taste t ON t.idea_id = i.id
             JOIN papers p ON p.id = i.source_paper
            WHERE i.run_id = ? AND i.status IN ('open','partial')""",
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def score_leaf(leaf: dict, topic_vec: np.ndarray, embedder: Embedder, config: Config) -> float:
    w = config.weights
    openness = _OPENNESS.get(leaf["status"], 0.0)
    quality = 0.6 * _citation_score(leaf["source_citations"]) + 0.4 * _recency(leaf["source_published"])
    if leaf.get("embedding"):
        topic_sim = max(0.0, cosine(topic_vec, from_blob(leaf["embedding"])))
    else:
        topic_sim = max(0.0, cosine(topic_vec, embedder.embed(leaf["text"])))
    provenance = 1.0 if leaf["provenance"] == "stated" else 0.5
    feas = _FEASIBILITY.get(leaf["feasibility"], 0.4)
    atyp = leaf["atypicality"] or 0.0
    imp = leaf["importance"] or 0.0
    disrupt = _DISRUPT.get(leaf["disrupt_or_extend"], 0.5)
    bitter = _BITTER.get(leaf["bitter_lesson_risk"], 0.5)
    return (
        w.open * openness
        + w.quality * quality
        + w.match * topic_sim
        + w.provenance * provenance
        + w.feasibility * feas
        + w.atypicality * atyp
        + w.importance * imp
        + w.disrupt * disrupt
        - w.bitter * bitter
    )


def rank_leaves(conn, run_id: str, embedder: Embedder, config: Config) -> list[dict]:
    """All open/partial leaves with a score, sorted high to low."""
    topic_vec = embedder.embed(config.topic + " " + " ".join(config.seed_phrases))
    leaves = _leaf_rows(conn, run_id)
    for leaf in leaves:
        leaf["score"] = score_leaf(leaf, topic_vec, embedder, config)
    leaves.sort(key=lambda x: x["score"], reverse=True)
    return leaves


def apply_diversity_guard(leaves: list[dict], config: Config) -> list[dict]:
    """Greedily pick the top N, capping leaves per cluster (spec section 8)."""
    per_cluster: dict[str, int] = {}
    chosen, overflow = [], []
    for leaf in leaves:  # already score-sorted
        cluster = (leaf.get("diversity_cluster") or "uncategorized").lower()
        if per_cluster.get(cluster, 0) < config.max_leaves_per_cluster:
            chosen.append(leaf)
            per_cluster[cluster] = per_cluster.get(cluster, 0) + 1
        else:
            overflow.append(leaf)
        if len(chosen) >= config.report_top_n:
            return chosen
    # If clusters were too few to fill top_n, backfill from overflow by score.
    return (chosen + overflow)[: config.report_top_n]


def lineage(conn, idea: dict) -> list[dict]:
    """Walk seed -> ... -> this idea via frontier.parent_idea links."""
    chain: list[dict] = []
    paper_id = idea["source_paper"]
    seen = set()
    while paper_id and paper_id not in seen:
        seen.add(paper_id)
        paper = conn.execute("SELECT id, title FROM papers WHERE id=?", (paper_id,)).fetchone()
        fr = conn.execute("SELECT parent_idea FROM frontier WHERE id=?", (paper_id,)).fetchone()
        chain.append({"paper_id": paper_id, "title": paper["title"] if paper else "?"})
        if not fr or not fr["parent_idea"]:
            break
        parent = conn.execute("SELECT source_paper FROM ideas WHERE id=?", (fr["parent_idea"],)).fetchone()
        paper_id = parent["source_paper"] if parent else None
    return list(reversed(chain))
