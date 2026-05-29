"""Export and visualize the knowledge graph (spec sections 4, 11).

The graph lives in the DB: `papers` and `ideas` are nodes, `edges` holds the
relationships. This module turns a run's graph into (1) a full graph.json and
(2) a standalone interactive graph.html you can open in any browser.

The HTML deliberately shows the *meaningful* subgraph — expanded papers, their
ideas, and the addresses/extends/duplicate links — not the hundreds of
unrelated candidate papers, which would bury the structure.
"""

from __future__ import annotations

import json
from pathlib import Path

# Node styling.
_IDEA_COLOR = {"open": "#2ecc71", "partial": "#f1c40f", "done": "#e74c3c"}
_IDEA_FALLBACK = "#95a5a6"
_PROV_SHAPE = {"stated": "dot", "inferred": "diamond", "synthesized": "star"}
_EDGE_STYLE = {
    "proposes": {"color": "#cccccc", "dashes": False},
    "addresses": {"color": "#e74c3c", "dashes": False},
    "extends": {"color": "#3498db", "dashes": False},
    "duplicate_of": {"color": "#bbbbbb", "dashes": True},
}


def _graph_rows(conn, run_id: str):
    ideas = conn.execute(
        """SELECT i.id, i.text, i.status, i.provenance, i.source_paper, i.review_state,
                  t.feasibility, t.importance, t.atypicality
             FROM ideas i LEFT JOIN taste t ON t.idea_id = i.id
            WHERE i.run_id = ?""",
        (run_id,),
    ).fetchall()
    edges = conn.execute(
        "SELECT src, dst, type, evidence FROM edges WHERE type IN ('addresses','extends','duplicate_of')"
    ).fetchall()
    return [dict(r) for r in ideas], [dict(r) for r in edges]


def export_json(conn, run_id: str, out_dir: str = ".") -> str:
    """Write the full graph (all papers, ideas, edges) to graph.json."""
    papers = [dict(r) for r in conn.execute(
        "SELECT id, title, arxiv_id, citation_count, published, url FROM papers"
    ).fetchall()]
    ideas = [dict(r) for r in conn.execute(
        "SELECT id, text, status, provenance, source_paper, depth, review_state FROM ideas WHERE run_id=?",
        (run_id,),
    ).fetchall()]
    edges = [dict(r) for r in conn.execute("SELECT src, dst, type, evidence FROM edges").fetchall()]
    path = str(Path(out_dir) / "graph.json")
    Path(path).write_text(json.dumps(
        {"run_id": run_id, "papers": papers, "ideas": ideas, "edges": edges}, indent=2
    ), encoding="utf-8")
    return path


def build_html(conn, run_id: str, out_dir: str = ".") -> str:
    """Render the meaningful subgraph to a standalone interactive graph.html."""
    from pyvis.network import Network

    ideas, edges = _graph_rows(conn, run_id)
    # Papers to show: idea sources + endpoints of addresses/extends edges.
    paper_ids: set[str] = {i["source_paper"] for i in ideas}
    for e in edges:
        if e["type"] in ("addresses", "extends"):
            paper_ids.add(e["dst"])
    seeds = {r["id"] for r in conn.execute("SELECT id FROM frontier WHERE depth=0")}

    net = Network(height="800px", width="100%", directed=True, bgcolor="#ffffff",
                  font_color="#222", cdn_resources="in_line")  # inline -> opens offline
    net.barnes_hut(spring_length=160)

    for pid in paper_ids:
        p = conn.execute("SELECT title, citation_count, url FROM papers WHERE id=?", (pid,)).fetchone()
        if not p:
            continue
        is_seed = pid in seeds
        title = p["title"] or pid
        net.add_node(pid, label=title[:40] + ("…" if len(title) > 40 else ""),
                     title=f"{title}\n{pid}\ncitations: {p['citation_count']}\n{p['url'] or ''}",
                     color="#e67e22" if is_seed else "#5dade2",
                     shape="square", size=22 if is_seed else 16, group="paper")

    for i in ideas:
        if i["status"] in ("duplicate",):
            continue
        color = _IDEA_COLOR.get(i["status"], _IDEA_FALLBACK)
        flag = " ⚑" if i["review_state"] == "needs_review" else ""
        tip = (f"{i['text']}\n[{i['status']} · {i['provenance']}]"
               f"\nfeasibility={i['feasibility']} importance={i['importance']} atypicality={i['atypicality']}")
        net.add_node(i["id"], label=(i["text"][:32] + "…" + flag),
                     title=tip, color=color, shape=_PROV_SHAPE.get(i["provenance"], "dot"), size=12)
        # proposes: source paper -> idea
        if i["source_paper"] in paper_ids:
            st = _EDGE_STYLE["proposes"]
            net.add_edge(i["source_paper"], i["id"], color=st["color"], dashes=st["dashes"])

    node_ids = set(net.get_nodes())
    for e in edges:
        if e["src"] in node_ids and e["dst"] in node_ids:
            st = _EDGE_STYLE.get(e["type"], {"color": "#999", "dashes": False})
            net.add_edge(e["src"], e["dst"], title=f"{e['type']}: {e['evidence'] or ''}",
                         color=st["color"], dashes=st["dashes"])

    path = str(Path(out_dir) / "graph.html")
    net.write_html(path, notebook=False)
    return path
