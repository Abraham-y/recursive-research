"""Synthesis: combine two papers into a novel extension (spec section 8).

This operationalizes Uzzi et al.'s "atypical combinations predict impact" as a
*generation* step, not just a scoring one. For a focus paper we pick partner
papers from the accumulated corpus in two bands:

  - nearest neighbors  (high similarity)  -> incremental combinations
  - cross-cluster       (mid similarity)  -> atypical, structural-hole combos

Each synthesized idea is tagged provenance='synthesized', linked to both parent
papers with `extends` edges, then flows through the same dedup -> taste -> verify
pipeline as any other idea. The taste feasibility gate and verification are the
safety net for the model's novelty (the Si et al. less-feasible failure mode).
"""

from __future__ import annotations

import numpy as np

from .. import config as cfg_mod, prompts, store
from ..clients.cache import Cache
from ..clients.embeddings import Embedder, cosine
from ..clients.llm import LLM
from ..config import Config
from ..models import ExtractedIdea
from . import extract

SYNTH_SYSTEM = "You propose novel, concrete cross-paper research combinations and return only valid JSON."


def _select_partners(conn, embedder: Embedder, focus: dict, config: Config) -> list[dict]:
    """Pick nearest-neighbor and cross-cluster partner papers for the focus."""
    pool = store.papers_with_abstracts(conn, exclude_id=focus["id"])
    if not pool:
        return []
    focus_vec = embedder.embed(f"{focus['title']}. {focus.get('abstract') or ''}")
    vecs = embedder.embed_many([f"{p['title']}. {p['abstract']}" for p in pool])
    sims = [(p, cosine(focus_vec, v)) for p, v in zip(pool, vecs)]
    sims = [(p, s) for p, s in sims if s < config.synth_dup_ceiling]  # drop near-dupes
    sims.sort(key=lambda x: x[1], reverse=True)

    nearest = [p for p, s in sims if s >= config.synth_nearest_min][: config.synth_nearest_k]
    cross = [p for p, s in sims
             if config.synth_cross_low <= s <= config.synth_cross_high][: config.synth_crosscluster_k]

    partners, seen = [], set()
    for p in nearest + cross:
        if p["id"] not in seen:
            seen.add(p["id"])
            partners.append(p)
    return partners


def synthesize_ideas(
    conn, cache: Cache, llm: LLM, embedder: Embedder, focus_id: str, config: Config,
    *, depth: int, run_id: str,
) -> list[dict]:
    """Generate, persist, and return synthesized ideas for the focus paper."""
    focus = store.get_paper(conn, focus_id)
    if not focus or not focus.get("abstract"):
        return []
    partners = _select_partners(conn, embedder, focus, config)

    persisted: list[dict] = []
    for partner in partners:
        user = prompts.fill(
            "synthesize",
            a_title=focus["title"], a_abstract=(focus.get("abstract") or "")[:1500],
            b_title=partner["title"], b_abstract=(partner["abstract"] or "")[:1500],
            n=config.synth_ideas_per_pair,
        )
        try:
            ideas = llm.complete_json(cfg_mod.SMART_MODEL, SYNTH_SYSTEM, user,
                                      ExtractedIdea, as_list=True, max_tokens=1024)
        except Exception as e:
            print(f"[warn] synthesis failed ({focus_id} x {partner['id']}): {e}")
            continue
        for idea in ideas[: config.synth_ideas_per_pair]:
            iid, is_dup = extract._persist(conn, embedder, config, run_id,
                                           paper_id=focus_id, idea=idea,
                                           provenance="synthesized", depth=depth)
            if not is_dup:
                # Link both parent papers so lineage shows the combination.
                store.add_edge(conn, iid, focus_id, "extends", "synthesis parent A")
                store.add_edge(conn, iid, partner["id"], "extends", "synthesis parent B")
                persisted.append({"id": iid, "provenance": "synthesized", "text": idea.text})
    return persisted
