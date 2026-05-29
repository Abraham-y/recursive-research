"""Extraction: lift the authors' stated extensions, then optionally infer a few.

Two passes (spec section 7). The lift pass runs on the FAST model and pulls
extensions the authors state verbatim, with the source sentence. The infer
pass runs on the SMART model and proposes a capped number of extensions the
authors did not state. Every idea is tagged with its provenance.
"""

from __future__ import annotations

from .. import config as cfg_mod, prompts, store, textproc
from ..clients import arxiv
from ..clients.cache import Cache
from ..clients.embeddings import Embedder
from ..clients.llm import LLM
from ..config import Config
from ..models import ExtractedIdea
from . import dedup

LIFT_SYSTEM = "You extract structured research extensions from papers. Return only valid JSON."
INFER_SYSTEM = LIFT_SYSTEM


def _structured(idea: ExtractedIdea) -> dict:
    return {
        "mechanism": idea.mechanism,
        "proposed_change": idea.proposed_change,
        "expected_outcome": idea.expected_outcome,
        "why_open": idea.why_open,
    }


def _ensure_sections(conn, cache: Cache, paper: dict) -> str:
    """Return the Limitations/Future Work text, fetching+caching body if needed."""
    html = None
    if paper.get("arxiv_id"):
        html = arxiv.fetch_full_text(paper["arxiv_id"], cache)
    text = textproc.relevant_text(html, abstract=paper.get("abstract"))
    # Persist whatever body we have so the loop is resumable without refetch.
    if html and not paper.get("full_text"):
        store.set_full_text(conn, paper["id"], text)
    return text


def _persist(conn, embedder, config, run_id, *, paper_id, idea, provenance, depth) -> tuple[str, bool]:
    """Persist one idea with its embedding; link + skip if it's a duplicate.

    Returns (idea_id, is_duplicate). Duplicates are recorded with status
    'duplicate' and a duplicate_of edge, but not returned for processing.
    """
    blob, dup_id = None, None
    if embedder is not None:
        dup_id, blob = dedup.find_duplicate_idea(
            conn, embedder, idea.text, run_id, config.dup_idea_threshold
        )
    iid = store.insert_idea(
        conn,
        source_paper=paper_id,
        text=idea.text,
        structured=_structured(idea),
        provenance=provenance,
        source_quote=idea.source_quote if provenance == "stated" else None,
        depth=depth,
        run_id=run_id,
        embedding=blob,
    )
    if dup_id:
        store.set_idea_status(conn, iid, "duplicate")
        store.add_edge(conn, iid, dup_id, "duplicate_of", "embedding dedup")
        return iid, True
    return iid, False


def extract_ideas(
    conn,
    cache: Cache,
    llm: LLM,
    paper_id: str,
    config: Config,
    *,
    depth: int,
    run_id: str,
    embedder: Embedder | None = None,
) -> list[dict]:
    """Extract, tag, dedup, persist, and return the non-duplicate ideas."""
    paper = store.get_paper(conn, paper_id)
    if not paper:
        return []
    sections = _ensure_sections(conn, cache, paper)
    if not sections.strip():
        return []

    # --- lift pass (stated) ---
    lift_user = prompts.fill("lift", title=paper["title"], sections=sections)
    stated = llm.complete_json(
        cfg_mod.FAST_MODEL, LIFT_SYSTEM, lift_user, ExtractedIdea, as_list=True
    )

    persisted: list[dict] = []
    n_total = 0
    for idea in stated[: config.max_ideas_per_paper]:
        n_total += 1
        iid, is_dup = _persist(conn, embedder, config, run_id,
                               paper_id=paper_id, idea=idea, provenance="stated", depth=depth)
        if not is_dup:
            persisted.append({"id": iid, "provenance": "stated", "text": idea.text})

    # --- infer pass (inferred), optional and capped ---
    remaining = config.max_ideas_per_paper - n_total
    if config.infer_pass_enabled and remaining > 0:
        infer_user = prompts.fill(
            "infer",
            title=paper["title"],
            sections=sections,
            stated="\n".join(f"- {s['text']}" for s in persisted) or "(none)",
            max_inferred=min(config.max_inferred_ideas, remaining),
        )
        inferred = llm.complete_json(
            cfg_mod.SMART_MODEL, INFER_SYSTEM, infer_user, ExtractedIdea, as_list=True
        )
        for idea in inferred[: min(config.max_inferred_ideas, remaining)]:
            iid, is_dup = _persist(conn, embedder, config, run_id,
                                   paper_id=paper_id, idea=idea, provenance="inferred", depth=depth)
            if not is_dup:
                persisted.append({"id": iid, "provenance": "inferred", "text": idea.text})

    return persisted
