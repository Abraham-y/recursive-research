"""The async human review queue (spec section 9).

Non-blocking by design: the loop flags borderline verdicts as `needs_review`
and moves on. This module is how a human works that queue afterward, setting
`human_verdict`, which overrides `status` wherever present.
"""

from __future__ import annotations

from . import store
from .db import transaction


def pending(conn, run_id: str | None = None) -> list[dict]:
    """Ideas awaiting a human verdict, with their taste + source title."""
    q = """SELECT i.id, i.text, i.status, i.confidence, i.provenance, i.source_quote,
                  p.title AS source_title
             FROM ideas i JOIN papers p ON p.id = i.source_paper
            WHERE i.review_state = 'needs_review'"""
    params: tuple = ()
    if run_id:
        q += " AND i.run_id = ?"
        params = (run_id,)
    return [dict(r) for r in conn.execute(q, params).fetchall()]


def resolve(conn, idea_id: str, human_verdict: str) -> None:
    """Record a human verdict; it overrides the model status from here on."""
    if human_verdict not in ("open", "partial", "done"):
        raise ValueError("human_verdict must be open | partial | done")
    with transaction(conn):
        conn.execute(
            "UPDATE ideas SET human_verdict = ?, status = ?, review_state = 'reviewed' WHERE id = ?",
            (human_verdict, human_verdict, idea_id),
        )
