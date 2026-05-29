"""Streamlit browser for a run: leaves, the interactive graph, review queue.

Launch with `miner ui` (which runs `streamlit run` on this file). The DB path
comes from the MINER_DB env var.
"""

from __future__ import annotations

import os

import streamlit as st

from .db import init_db
from .config import Config
from .clients.cache import Cache
from .clients.embeddings import Embedder
from . import graph as graph_mod, rank, review as review_mod, store

st.set_page_config(page_title="Research Frontier Miner", layout="wide")
DB = os.environ.get("MINER_DB", "data/miner.db")


@st.cache_resource
def _conn():
    return init_db(DB)


conn = _conn()
runs = conn.execute("SELECT id, status, started_at, round(dollars,3) d FROM runs ORDER BY started_at DESC").fetchall()
if not runs:
    st.warning("No runs in this database yet. Run `miner run --seeds ...` first.")
    st.stop()

st.sidebar.title("Research Frontier Miner")
labels = [f"{r['id'][:8]} · {r['status']} · ${r['d']}" for r in runs]
choice = st.sidebar.selectbox("Run", range(len(runs)), format_func=lambda i: labels[i])
run_id = runs[choice]["id"]
cfg = Config.from_json(conn.execute("SELECT config FROM runs WHERE id=?", (run_id,)).fetchone()["config"])

# Summary metrics.
def _count(sql, *p):
    return conn.execute(sql, p).fetchone()[0]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("papers", _count("SELECT COUNT(*) FROM papers"))
c2.metric("open leaves", _count("SELECT COUNT(*) FROM ideas WHERE status='open' AND run_id=?", run_id))
c3.metric("partial", _count("SELECT COUNT(*) FROM ideas WHERE status='partial' AND run_id=?", run_id))
c4.metric("needs review", _count("SELECT COUNT(*) FROM ideas WHERE review_state='needs_review' AND run_id=?", run_id))
c5.metric("spend", f"${runs[choice]['d']}")

tab_leaves, tab_graph, tab_review = st.tabs(["🍃 Ranked leaves", "🕸 Graph", "⚑ Review queue"])

with tab_leaves:
    embedder = Embedder(cfg, Cache(conn))
    leaves = rank.apply_diversity_guard(rank.rank_leaves(conn, run_id, embedder, cfg), cfg)
    if not leaves:
        st.info("No open/partial leaves for this run.")
    for i, leaf in enumerate(leaves, 1):
        badge = {"open": "🟢", "partial": "🟡"}.get(leaf["status"], "⚪")
        flag = " ⚑" if leaf["review_state"] == "needs_review" else ""
        with st.expander(f"{badge} {i}. [{leaf['score']:.2f}] {leaf['text'][:110]}{flag}"):
            st.markdown(f"**{leaf['provenance']}** · cluster: *{leaf['diversity_cluster']}* · "
                        f"feasibility **{leaf['feasibility']}** · importance {leaf['importance']:.2f} · "
                        f"atypicality {leaf['atypicality']:.2f} · {leaf['disrupt_or_extend']}")
            st.caption(leaf["atypicality_reason"])
            if leaf["source_quote"]:
                st.markdown(f"> {leaf['source_quote']}")
            st.markdown("**lineage:** " + " → ".join(c["title"][:45] for c in rank.lineage(conn, leaf)))
            attempts = conn.execute(
                """SELECT c.verdict, c.confidence, c.reason, p.title FROM candidates c
                     LEFT JOIN papers p ON p.id=c.paper_id
                    WHERE c.idea_id=? AND c.verdict IN ('addresses','partial')
                    ORDER BY c.relevance DESC LIMIT 4""", (leaf["id"],)).fetchall()
            if attempts:
                st.markdown("**nearest prior attempts:**")
                for a in attempts:
                    st.markdown(f"- `{a['verdict']} {a['confidence']:.2f}` {(a['title'] or '?')[:80]} — {a['reason']}")
            else:
                st.markdown("**nearest prior attempts:** none — clean open frontier")

with tab_graph:
    st.caption("Squares = papers (orange = seed). Circles/diamonds/stars = stated/inferred/synthesized ideas. "
               "Green=open, gold=partial, red=done. Red edges = addresses, blue = synthesis (extends).")
    html_path = graph_mod.build_html(conn, run_id, out_dir="data")
    st.components.v1.html(open(html_path, encoding="utf-8").read(), height=820, scrolling=True)

with tab_review:
    items = review_mod.pending(conn, run_id)
    if not items:
        st.success("Review queue empty.")
    for it in items:
        st.markdown(f"**{it['text']}**")
        st.caption(f"[{it['status']} conf={it['confidence']:.2f} · {it['provenance']}] from {it['source_title']}")
        cols = st.columns(4)
        for k, verdict in enumerate(["open", "partial", "done"]):
            if cols[k].button(f"mark {verdict}", key=f"{it['id']}-{verdict}"):
                review_mod.resolve(conn, it["id"], verdict)
                st.rerun()
        st.divider()
