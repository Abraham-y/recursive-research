"""SQLite schema, connection, and sqlite-vec setup (spec section 4).

One file holds the whole knowledge graph, frontier, cache, taste, candidate
sets, and run metadata. Resumable and idempotent by construction.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator

import sqlite_vec

# Serializes writes across threads (WAL allows concurrent reads). Paired with
# check_same_thread=False so the verification fan-out can judge candidates
# concurrently while writes stay safe.
_WRITE_LOCK = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
  id             TEXT PRIMARY KEY,
  arxiv_id       TEXT,
  s2_id          TEXT,
  title          TEXT NOT NULL,
  abstract       TEXT,
  authors        TEXT,
  published      TEXT,
  url            TEXT,
  full_text      TEXT,
  citation_count INTEGER,
  embedding      BLOB,
  fetched_at     TEXT,
  run_id         TEXT
);

CREATE TABLE IF NOT EXISTS ideas (
  id            TEXT PRIMARY KEY,
  source_paper  TEXT NOT NULL REFERENCES papers(id),
  text          TEXT NOT NULL,
  structured    TEXT,
  provenance    TEXT NOT NULL,           -- stated | inferred
  source_quote  TEXT,
  embedding     BLOB,
  status        TEXT,                    -- open | partial | done | pending | skipped_taste
  confidence    REAL,
  review_state  TEXT DEFAULT 'none',     -- none | needs_review | reviewed
  human_verdict TEXT,
  depth         INTEGER NOT NULL,
  created_at    TEXT,
  run_id        TEXT
);

CREATE TABLE IF NOT EXISTS taste (
  idea_id            TEXT PRIMARY KEY REFERENCES ideas(id),
  atypicality        REAL,
  atypicality_reason TEXT,
  feasibility        TEXT,
  bitter_lesson_risk TEXT,
  disrupt_or_extend  TEXT,
  importance         REAL,
  diversity_cluster  TEXT,
  judged_at          TEXT,
  judge_model        TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
  idea_id    TEXT NOT NULL REFERENCES ideas(id),
  paper_id   TEXT NOT NULL,
  source     TEXT NOT NULL,              -- citation | semantic | web
  relevance  REAL,
  verdict    TEXT,                       -- addresses | partial | unrelated
  confidence REAL,
  reason     TEXT,
  judged_by  TEXT,
  PRIMARY KEY (idea_id, paper_id)
);

CREATE TABLE IF NOT EXISTS edges (
  src        TEXT NOT NULL,
  dst        TEXT NOT NULL,
  type       TEXT NOT NULL,              -- cites | addresses | extends | duplicate_of
  evidence   TEXT,
  created_at TEXT,
  PRIMARY KEY (src, dst, type)
);

CREATE TABLE IF NOT EXISTS frontier (
  id          TEXT PRIMARY KEY,
  node_type   TEXT NOT NULL,            -- paper
  node_id     TEXT NOT NULL,
  depth       INTEGER NOT NULL,
  priority    REAL NOT NULL,
  state       TEXT NOT NULL,            -- pending | active | done | failed
  parent_idea TEXT,
  created_at  TEXT,
  updated_at  TEXT
);

CREATE TABLE IF NOT EXISTS cache (
  source     TEXT NOT NULL,             -- arxiv | s2 | openalex | web | embed
  key        TEXT NOT NULL,
  payload    TEXT NOT NULL,
  fetched_at TEXT,
  PRIMARY KEY (source, key)
);

CREATE TABLE IF NOT EXISTS runs (
  id          TEXT PRIMARY KEY,
  config      TEXT,
  started_at  TEXT,
  finished_at TEXT,
  status      TEXT,                      -- running | done | aborted
  tokens_used INTEGER,
  dollars     REAL,
  notes       TEXT
);

CREATE INDEX IF NOT EXISTS idx_frontier_pending
  ON frontier(state, priority DESC);
CREATE INDEX IF NOT EXISTS idx_ideas_run ON ideas(run_id, status);
CREATE INDEX IF NOT EXISTS idx_candidates_idea ON candidates(idea_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst, type);
"""


def connect(db_path: str) -> sqlite3.Connection:
    """Open a connection with sqlite-vec loaded and sane pragmas."""
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: str) -> sqlite3.Connection:
    """Create tables if absent and return a live connection."""
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error. Serialized across threads."""
    with _WRITE_LOCK:
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def vec_version(conn: sqlite3.Connection) -> str:
    return conn.execute("SELECT vec_version()").fetchone()[0]
