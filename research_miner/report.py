"""Emit the run's artifacts (spec section 10).

report.json  -- ranked leaves + graph, for programmatic use
report.md    -- human-readable top leaves with provenance, taste, lineage,
                nearest prior attempts, and why each is judged still open
"""

from __future__ import annotations

import json
from pathlib import Path

from .clients.embeddings import Embedder
from .config import Config
from . import rank


def _prior_attempts(conn, idea_id: str, limit: int = 3) -> list[dict]:
    rows = conn.execute(
        """SELECT c.relevance, c.verdict, c.confidence, c.reason, p.title
             FROM candidates c LEFT JOIN papers p ON p.id = c.paper_id
            WHERE c.idea_id = ? AND c.verdict IN ('addresses','partial')
            ORDER BY c.relevance DESC LIMIT ?""",
        (idea_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def build(conn, run_id: str, embedder: Embedder, config: Config, out_dir: str = ".") -> tuple[str, str]:
    leaves = rank.rank_leaves(conn, run_id, embedder, config)
    top = rank.apply_diversity_guard(leaves, config)

    # --- JSON ---
    payload = {
        "run_id": run_id,
        "config": json.loads(config.to_json()),
        "n_leaves": len(leaves),
        "ranked_leaves": [
            {
                "idea": leaf["text"],
                "score": round(leaf["score"], 4),
                "status": leaf["status"],
                "provenance": leaf["provenance"],
                "source_quote": leaf["source_quote"],
                "source_paper": leaf["source_title"],
                "taste": {
                    "feasibility": leaf["feasibility"],
                    "importance": leaf["importance"],
                    "atypicality": leaf["atypicality"],
                    "bitter_lesson_risk": leaf["bitter_lesson_risk"],
                    "disrupt_or_extend": leaf["disrupt_or_extend"],
                    "cluster": leaf["diversity_cluster"],
                },
                "lineage": rank.lineage(conn, leaf),
                "prior_attempts": _prior_attempts(conn, leaf["id"]),
                "needs_review": leaf["review_state"] == "needs_review",
            }
            for leaf in top
        ],
    }
    json_path = str(Path(out_dir) / "report.json")
    Path(json_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # --- Markdown ---
    lines: list[str] = []
    a = lines.append
    a(f"# Research Frontier Report\n")
    a(f"Run `{run_id[:8]}` · topic: *{config.topic}*\n")
    a(f"{len(leaves)} open/partial leaves found; showing top {len(top)} after diversity guard.\n")
    for i, leaf in enumerate(top, 1):
        flag = "  ⚑ NEEDS REVIEW" if leaf["review_state"] == "needs_review" else ""
        a(f"\n## {i}. {leaf['text']}{flag}\n")
        a(f"- **score** {leaf['score']:.3f} · **{leaf['status']}** · "
          f"*{leaf['provenance']}* · cluster: {leaf['diversity_cluster']}")
        a(f"- **taste**: feasibility={leaf['feasibility']}, importance={leaf['importance']:.2f}, "
          f"atypicality={leaf['atypicality']:.2f}, bitter={leaf['bitter_lesson_risk']}, "
          f"{leaf['disrupt_or_extend']}")
        a(f"  - _{leaf['atypicality_reason']}_")
        if leaf["source_quote"]:
            a(f'- **from** "{leaf["source_title"]}":')
            a(f'  > {leaf["source_quote"]}')
        else:
            a(f"- **from** \"{leaf['source_title']}\" (inferred)")
        chain = rank.lineage(conn, leaf)
        if len(chain) > 1:
            a("- **lineage**: " + " → ".join(c["title"][:50] for c in chain))
        attempts = _prior_attempts(conn, leaf["id"])
        if attempts:
            a("- **nearest prior attempts**:")
            for at in attempts:
                a(f"  - [{at['verdict']}, {at['confidence']:.2f}] {(at['title'] or '?')[:70]}")
                if at["reason"]:
                    a(f"    ↳ {at['reason']}")
        else:
            a("- **nearest prior attempts**: none found — clean open frontier")
    md_path = str(Path(out_dir) / "report.md")
    Path(md_path).write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
