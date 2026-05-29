"""Taste: score each idea on meta-science features, and gate the junk (spec 8, 5).

Runs once per idea on the SMART model, before verification, so a cheap pass can
prune obviously-undoable ideas out of the expensive verification fan-out. The
static instruction block is the cached system prompt; only the idea varies.
"""

from __future__ import annotations

from .. import config as cfg_mod, prompts, store
from ..clients.cache import Cache
from ..clients.llm import LLM
from ..config import Config
from ..models import TasteJudgment

TASTE_SYSTEM = prompts.load("taste")  # static -> cached across all ideas


def _user_message(idea_text: str, source_title: str, source_abstract: str | None) -> str:
    return (
        f'EXTENSION (from "{source_title}"):\n{idea_text}\n\n'
        f"Source paper abstract: {source_abstract or '(unavailable)'}\n\n"
        "Return only JSON."
    )


def judge_taste(llm: LLM, idea_text: str, paper: dict) -> TasteJudgment:
    user = _user_message(idea_text, paper.get("title", ""), paper.get("abstract"))
    return llm.complete_json(
        cfg_mod.SMART_MODEL, TASTE_SYSTEM, user, TasteJudgment, max_tokens=512
    )


def below_taste_floor(t: TasteJudgment, config: Config) -> bool:
    """Conservative gate: drop only obvious junk (spec section 5)."""
    if config.drop_infeasible and t.feasibility == "infeasible":
        return True
    if t.importance < config.taste_floor_importance:
        return True
    return False


def score_paper_ideas(
    conn, cache: Cache, llm: LLM, paper_id: str, config: Config
) -> list[dict]:
    """Score every un-scored idea for a paper; apply the gate. Returns summaries."""
    paper = store.get_paper(conn, paper_id)
    out: list[dict] = []
    for idea in store.get_ideas(conn, paper_id):
        if store.get_taste(conn, idea["id"]):  # cached: never re-score
            t = TasteJudgment.model_validate(store.get_taste(conn, idea["id"]))
        else:
            t = judge_taste(llm, idea["text"], paper)
            store.persist_taste(conn, idea["id"], t, cfg_mod.SMART_MODEL)
        gated = below_taste_floor(t, config)
        if gated:
            store.set_idea_status(conn, idea["id"], "skipped_taste")
        out.append({"id": idea["id"], "text": idea["text"], "taste": t, "gated": gated})
    return out
