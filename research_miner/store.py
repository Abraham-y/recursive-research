"""Data-access layer: row reads/writes so pipeline modules stay thin.

Normalized paper dicts (from the clients) get mapped onto the `papers`
columns here. Canonical id prefers the arXiv id, else the S2 id (spec 4).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from .config import Config
from .db import transaction


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_id(rec: dict) -> Optional[str]:
    """Stable id for a paper: prefer arXiv, else S2, else DOI."""
    if rec.get("arxiv_id"):
        return f"arxiv:{rec['arxiv_id']}"
    if rec.get("s2_id"):
        return f"s2:{rec['s2_id']}"
    if rec.get("doi"):
        return f"doi:{rec['doi']}"
    return None


# --- runs ---------------------------------------------------------------

def start_run(conn, config: Config) -> str:
    run_id = uuid.uuid4().hex
    with transaction(conn):
        conn.execute(
            "INSERT INTO runs (id, config, started_at, status, tokens_used, dollars) "
            "VALUES (?, ?, ?, 'running', 0, 0)",
            (run_id, config.to_json(), _now()),
        )
    return run_id


def finish_run(conn, run_id: str, status: str = "done") -> None:
    with transaction(conn):
        conn.execute(
            "UPDATE runs SET finished_at = ?, status = ? WHERE id = ?",
            (_now(), status, run_id),
        )


def run_spend(conn, run_id: str) -> tuple[int, float]:
    row = conn.execute(
        "SELECT tokens_used, dollars FROM runs WHERE id = ?", (run_id,)
    ).fetchone()
    if row is None:
        return (0, 0.0)
    return (row["tokens_used"] or 0, row["dollars"] or 0.0)


# --- papers -------------------------------------------------------------

def upsert_paper(conn, rec: dict, run_id: str, *, embedding: bytes | None = None) -> str:
    """Insert/update a paper from a normalized client dict. Returns its id."""
    pid = canonical_id(rec)
    if pid is None:
        raise ValueError(f"paper has no usable id: {rec.get('title')!r}")
    with transaction(conn):
        conn.execute(
            """INSERT INTO papers
                 (id, arxiv_id, s2_id, title, abstract, authors, published, url,
                  full_text, citation_count, embedding, fetched_at, run_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                 arxiv_id=COALESCE(excluded.arxiv_id, papers.arxiv_id),
                 s2_id=COALESCE(excluded.s2_id, papers.s2_id),
                 abstract=COALESCE(excluded.abstract, papers.abstract),
                 citation_count=COALESCE(excluded.citation_count, papers.citation_count),
                 embedding=COALESCE(excluded.embedding, papers.embedding)
            """,
            (
                pid,
                rec.get("arxiv_id"),
                rec.get("s2_id"),
                rec.get("title", ""),
                rec.get("abstract"),
                json.dumps(rec.get("authors") or []),
                rec.get("published"),
                rec.get("url"),
                None,
                rec.get("citation_count"),
                embedding,
                _now(),
                run_id,
            ),
        )
    return pid


def set_full_text(conn, paper_id: str, text: str | None) -> None:
    with transaction(conn):
        conn.execute("UPDATE papers SET full_text = ? WHERE id = ?", (text, paper_id))


def get_paper(conn, paper_id: str) -> Optional[dict]:
    row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
    return dict(row) if row else None


def paper_exists(conn, paper_id: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM papers WHERE id = ?", (paper_id,)
    ).fetchone() is not None


def papers_with_abstracts(conn, exclude_id: str, limit: int = 400) -> list[dict]:
    """Pool of partner papers for synthesis: those with a usable abstract."""
    rows = conn.execute(
        """SELECT id, title, abstract FROM papers
            WHERE abstract IS NOT NULL AND length(abstract) > 80 AND id != ?
            ORDER BY citation_count DESC LIMIT ?""",
        (exclude_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# --- ideas --------------------------------------------------------------

def insert_idea(
    conn,
    *,
    source_paper: str,
    text: str,
    structured: dict,
    provenance: str,
    source_quote: Optional[str],
    depth: int,
    run_id: str,
    embedding: bytes | None = None,
) -> str:
    idea_id = uuid.uuid4().hex
    with transaction(conn):
        conn.execute(
            """INSERT INTO ideas
                 (id, source_paper, text, structured, provenance, source_quote,
                  embedding, status, confidence, depth, created_at, run_id)
               VALUES (?,?,?,?,?,?,?, 'pending', NULL, ?, ?, ?)""",
            (
                idea_id,
                source_paper,
                text,
                json.dumps(structured),
                provenance,
                source_quote,
                embedding,
                depth,
                _now(),
                run_id,
            ),
        )
    return idea_id


def get_ideas(conn, source_paper: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM ideas WHERE source_paper = ? ORDER BY provenance, created_at",
        (source_paper,),
    ).fetchall()
    return [dict(r) for r in rows]


def set_idea_status(conn, idea_id: str, status: str, confidence: float | None = None) -> None:
    with transaction(conn):
        conn.execute(
            "UPDATE ideas SET status = ?, confidence = ? WHERE id = ?",
            (status, confidence, idea_id),
        )


# --- taste --------------------------------------------------------------

def persist_taste(conn, idea_id: str, t, judge_model: str) -> None:
    with transaction(conn):
        conn.execute(
            """INSERT OR REPLACE INTO taste
                 (idea_id, atypicality, atypicality_reason, feasibility,
                  bitter_lesson_risk, disrupt_or_extend, importance,
                  diversity_cluster, judged_at, judge_model)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                idea_id,
                t.atypicality,
                t.atypicality_reason,
                t.feasibility,
                t.bitter_lesson_risk,
                t.disrupt_or_extend,
                t.importance,
                t.diversity_cluster,
                _now(),
                judge_model,
            ),
        )


def get_taste(conn, idea_id: str) -> Optional[dict]:
    row = conn.execute("SELECT * FROM taste WHERE idea_id = ?", (idea_id,)).fetchone()
    return dict(row) if row else None


# --- candidates & verdicts ---------------------------------------------

def persist_candidate(conn, idea_id: str, c) -> None:
    with transaction(conn):
        conn.execute(
            """INSERT OR REPLACE INTO candidates
                 (idea_id, paper_id, source, relevance, verdict, confidence, reason, judged_by)
               VALUES (?,?,?,?,?,?,?,?)""",
            (idea_id, c.paper_id, c.source, c.relevance, c.verdict, c.confidence, c.reason, c.judged_by),
        )


def get_candidates(conn, idea_id: str) -> list[dict]:
    rows = conn.execute(
        """SELECT c.*, p.title AS title
             FROM candidates c LEFT JOIN papers p ON p.id = c.paper_id
            WHERE c.idea_id = ? ORDER BY c.relevance DESC""",
        (idea_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def set_review_state(conn, idea_id: str, state: str) -> None:
    with transaction(conn):
        conn.execute("UPDATE ideas SET review_state = ? WHERE id = ?", (state, idea_id))


def add_edge(conn, src: str, dst: str, type_: str, evidence: str | None = None) -> None:
    with transaction(conn):
        conn.execute(
            "INSERT OR IGNORE INTO edges (src, dst, type, evidence, created_at) "
            "VALUES (?,?,?,?,?)",
            (src, dst, type_, evidence, _now()),
        )


# --- idea embeddings & dedup -------------------------------------------

def set_idea_embedding(conn, idea_id: str, blob: bytes) -> None:
    with transaction(conn):
        conn.execute("UPDATE ideas SET embedding = ? WHERE id = ?", (blob, idea_id))


def idea_embeddings(conn, run_id: str) -> list[tuple[str, bytes]]:
    """(idea_id, embedding) for ideas in this run that have one. For dedup."""
    rows = conn.execute(
        "SELECT id, embedding FROM ideas WHERE run_id = ? AND embedding IS NOT NULL",
        (run_id,),
    ).fetchall()
    return [(r["id"], r["embedding"]) for r in rows]


# --- frontier (working memory, spec section 4 layer 2) -----------------

def enqueue(conn, node_id: str, *, depth: int, priority: float, parent_idea: str | None, run_id: str) -> bool:
    """Add a paper to the frontier. Idempotent: one row per paper (id=node_id).

    Returns True if newly enqueued, False if it was already present (visited).
    """
    with transaction(conn):
        cur = conn.execute(
            """INSERT OR IGNORE INTO frontier
                 (id, node_type, node_id, depth, priority, state, parent_idea, created_at, updated_at)
               VALUES (?, 'paper', ?, ?, ?, 'pending', ?, ?, ?)""",
            (node_id, node_id, depth, priority, parent_idea, _now(), _now()),
        )
    return cur.rowcount > 0


def is_enqueued(conn, node_id: str) -> bool:
    """Visited set: a paper that has ever been put on the frontier."""
    return conn.execute("SELECT 1 FROM frontier WHERE id = ?", (node_id,)).fetchone() is not None


def pop_highest_pending(conn) -> Optional[dict]:
    """Pop the highest-priority pending paper. Atomic across worker threads:
    the SELECT and the UPDATE happen under the write lock, and the UPDATE
    is guarded by `state='pending'` so a race-loser returns None."""
    with transaction(conn):
        row = conn.execute(
            "SELECT * FROM frontier WHERE state = 'pending' "
            "ORDER BY priority DESC, depth ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        cur = conn.execute(
            "UPDATE frontier SET state='active', updated_at=? "
            "WHERE id=? AND state='pending'",
            (_now(), row["id"]),
        )
        if cur.rowcount == 0:
            return None  # someone else grabbed it between SELECT and UPDATE
    return dict(row)


def mark_frontier(conn, frontier_id: str, state: str) -> None:
    with transaction(conn):
        conn.execute("UPDATE frontier SET state=?, updated_at=? WHERE id=?", (state, _now(), frontier_id))


def count_expanded(conn, run_id: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM frontier WHERE state='done'"
    ).fetchone()[0]


def run_started_at(conn, run_id: str) -> Optional[str]:
    row = conn.execute("SELECT started_at FROM runs WHERE id=?", (run_id,)).fetchone()
    return row["started_at"] if row else None


def reset_active(conn) -> int:
    """Return stuck 'active' frontier items to 'pending' (for resume)."""
    with transaction(conn):
        cur = conn.execute("UPDATE frontier SET state='pending' WHERE state='active'")
    return cur.rowcount


def set_run_status(conn, run_id: str, status: str) -> None:
    with transaction(conn):
        conn.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))


def add_run_note(conn, run_id: str, note: str) -> None:
    """Append a one-line note to runs.notes (for failed seeds, etc.)."""
    with transaction(conn):
        conn.execute(
            "UPDATE runs SET notes = COALESCE(notes, '') || ? || char(10) WHERE id = ?",
            (f"[{_now()}] {note}", run_id),
        )
