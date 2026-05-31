"""Export and visualize the knowledge graph (spec sections 4, 11).

The graph lives in the DB: `papers` and `ideas` are nodes, `edges` holds the
relationships. This module turns a run's graph into (1) a full graph.json and
(2) a standalone interactive graph.html you can open in any browser.

The HTML deliberately shows the *meaningful* subgraph — expanded papers, their
ideas, and the addresses/extends/duplicate links — not the hundreds of
unrelated candidate papers, which would bury the structure.

Clicking a node opens a side panel with full paper details (incl. arXiv link)
or full idea details (text, taste, source quote, status, review flag). Hover
still works as a quick preview.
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

# Larger nodes — easier to click and read.
_PAPER_SEED_SIZE = 38
_PAPER_SIZE = 26
_IDEA_SIZE = 22


def _graph_rows(conn, run_id: str):
    ideas = conn.execute(
        """SELECT i.id, i.text, i.status, i.provenance, i.source_paper,
                  i.review_state, i.source_quote, i.depth, i.confidence,
                  t.feasibility, t.importance, t.atypicality,
                  t.atypicality_reason, t.disrupt_or_extend,
                  t.bitter_lesson_risk, t.diversity_cluster
             FROM ideas i LEFT JOIN taste t ON t.idea_id = i.id
            WHERE i.run_id = ?""",
        (run_id,),
    ).fetchall()
    edges = conn.execute(
        "SELECT src, dst, type, evidence FROM edges "
        "WHERE type IN ('addresses','extends','duplicate_of')"
    ).fetchall()
    return [dict(r) for r in ideas], [dict(r) for r in edges]


def export_json(conn, run_id: str, out_dir: str = ".") -> str:
    """Write the full graph (all papers, ideas, edges) to graph.json."""
    papers = [dict(r) for r in conn.execute(
        "SELECT id, title, arxiv_id, citation_count, published, url FROM papers"
    ).fetchall()]
    ideas = [dict(r) for r in conn.execute(
        "SELECT id, text, status, provenance, source_paper, depth, review_state "
        "FROM ideas WHERE run_id=?",
        (run_id,),
    ).fetchall()]
    edges = [dict(r) for r in conn.execute("SELECT src, dst, type, evidence FROM edges").fetchall()]
    path = str(Path(out_dir) / "graph.json")
    Path(path).write_text(json.dumps(
        {"run_id": run_id, "papers": papers, "ideas": ideas, "edges": edges}, indent=2
    ), encoding="utf-8")
    return path


def _paper_details(conn, pid: str, is_seed: bool) -> dict:
    """Per-node detail record consumed by the click handler."""
    p = conn.execute(
        "SELECT title, arxiv_id, citation_count, published, url, abstract "
        "FROM papers WHERE id=?", (pid,)
    ).fetchone()
    if not p:
        return {}
    arxiv_id = p["arxiv_id"]
    return {
        "kind": "paper",
        "id": pid,
        "title": p["title"] or pid,
        "arxiv_id": arxiv_id,
        "arxiv_url": (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id
                      else (p["url"] or "")),
        "citation_count": p["citation_count"],
        "published": p["published"],
        "abstract": (p["abstract"] or "")[:1200],
        "is_seed": bool(is_seed),
    }


def _idea_details(i: dict, paper_title_by_id: dict) -> dict:
    return {
        "kind": "idea",
        "id": i["id"],
        "text": i["text"],
        "status": i["status"],
        "provenance": i["provenance"],
        "review_state": i["review_state"],
        "source_quote": i["source_quote"],
        "source_paper_id": i["source_paper"],
        "source_paper_title": paper_title_by_id.get(i["source_paper"], i["source_paper"]),
        "depth": i["depth"],
        "confidence": i["confidence"],
        "feasibility": i["feasibility"],
        "importance": i["importance"],
        "atypicality": i["atypicality"],
        "atypicality_reason": i["atypicality_reason"],
        "disrupt_or_extend": i["disrupt_or_extend"],
        "bitter_lesson_risk": i["bitter_lesson_risk"],
        "cluster": i["diversity_cluster"],
    }


def build_html(conn, run_id: str, out_dir: str = ".") -> str:
    """Render the meaningful subgraph to a standalone interactive graph.html."""
    from pyvis.network import Network

    ideas, edges = _graph_rows(conn, run_id)
    paper_ids: set[str] = {i["source_paper"] for i in ideas}
    for e in edges:
        if e["type"] in ("addresses", "extends"):
            paper_ids.add(e["dst"])
    seeds = {r["id"] for r in conn.execute("SELECT id FROM frontier WHERE depth=0")}

    # Pre-fetch paper titles once for idea source-paper rendering in the panel.
    paper_title_by_id: dict[str, str] = {}
    for pid in paper_ids:
        row = conn.execute("SELECT title FROM papers WHERE id=?", (pid,)).fetchone()
        if row:
            paper_title_by_id[pid] = row["title"] or pid

    net = Network(height="800px", width="100%", directed=True, bgcolor="#ffffff",
                  font_color="#222", cdn_resources="in_line")
    net.barnes_hut(spring_length=160)

    details: dict[str, dict] = {}

    # Paper nodes
    for pid in paper_ids:
        d = _paper_details(conn, pid, pid in seeds)
        if not d:
            continue
        details[pid] = d
        is_seed = d["is_seed"]
        title = d["title"]
        size = _PAPER_SEED_SIZE if is_seed else _PAPER_SIZE
        net.add_node(
            pid,
            label=title[:40] + ("…" if len(title) > 40 else ""),
            title=f"{title}\n{pid}\ncitations: {d['citation_count']}\nClick for details + arXiv link",
            color="#e67e22" if is_seed else "#5dade2",
            shape="square", size=size, group="paper",
        )

    # Idea nodes
    for i in ideas:
        if i["status"] in ("duplicate",):
            continue
        details[i["id"]] = _idea_details(i, paper_title_by_id)
        color = _IDEA_COLOR.get(i["status"], _IDEA_FALLBACK)
        flag = " ⚑" if i["review_state"] == "needs_review" else ""
        tip = (f"{i['text']}\n[{i['status']} · {i['provenance']}]"
               f"\nfeasibility={i['feasibility']} importance={i['importance']} "
               f"atypicality={i['atypicality']}\nClick for full details")
        net.add_node(
            i["id"],
            label=(i["text"][:32] + "…" + flag),
            title=tip, color=color,
            shape=_PROV_SHAPE.get(i["provenance"], "dot"),
            size=_IDEA_SIZE,
        )
        if i["source_paper"] in paper_ids:
            st = _EDGE_STYLE["proposes"]
            net.add_edge(i["source_paper"], i["id"], color=st["color"], dashes=st["dashes"])

    node_ids = set(net.get_nodes())
    for e in edges:
        if e["src"] in node_ids and e["dst"] in node_ids:
            st = _EDGE_STYLE.get(e["type"], {"color": "#999", "dashes": False})
            net.add_edge(e["src"], e["dst"],
                         title=f"{e['type']}: {e['evidence'] or ''}",
                         color=st["color"], dashes=st["dashes"])

    path = str(Path(out_dir) / "graph.html")
    net.write_html(path, notebook=False)

    # Inject side panel + click handler.
    html = Path(path).read_text(encoding="utf-8")
    html = html.replace("</body>", _panel_html(details) + "</body>")
    Path(path).write_text(html, encoding="utf-8")
    return path


def _panel_html(details: dict[str, dict]) -> str:
    """Side-panel CSS + node-details JSON + click handler JS, all inline.

    Plain-string template (not f-string) so the JS template literals don't
    fight Python's brace-escaping rules. Single placeholder ``__DETAILS_JSON__``
    is substituted with the JSON below.
    """
    template = """
<style>
  #miner-panel {
    position: fixed; top: 12px; right: 12px;
    width: 400px; max-height: calc(100vh - 24px);
    background: #ffffff; border: 1px solid #ddd; border-radius: 10px;
    padding: 16px 18px; overflow-y: auto; z-index: 1000;
    box-shadow: 0 6px 20px rgba(0,0,0,0.08);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    font-size: 13px; line-height: 1.45; color: #222;
    display: none;
  }
  #miner-panel.visible { display: block; }
  #miner-panel a { color: #2980b9; text-decoration: none; }
  #miner-panel a:hover { text-decoration: underline; }
  #miner-panel h3 { margin: 0 0 8px 0; font-size: 14px; font-weight: 600; }
  #miner-panel .mp-row { margin: 6px 0; }
  #miner-panel .mp-label { color: #888; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.04em; margin-top: 12px; }
  #miner-panel .mp-text { font-size: 13px; color: #222; }
  #miner-panel .mp-quote { border-left: 3px solid #ddd; margin: 8px 0;
    padding: 6px 12px; color: #555; background: #fafafa; font-style: italic; }
  #miner-panel .mp-close { position: absolute; top: 8px; right: 12px;
    background: none; border: none; font-size: 18px; cursor: pointer; color: #aaa; }
  #miner-panel .mp-close:hover { color: #333; }
  .mp-badge { display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 11px; font-weight: 600; margin-right: 4px; color: #fff; }
  .mp-tag { display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 11px; background: #eee; color: #555; margin-right: 4px; }
  .mp-empty { color: #999; font-style: italic; }
</style>
<div id="miner-panel" role="dialog" aria-label="Node details">
  <button class="mp-close" onclick="document.getElementById('miner-panel').classList.remove('visible')" title="Close">×</button>
  <div id="miner-content"></div>
</div>
<script>
  // Inline node-details map. Keyed by node id; one record per paper/idea.
  const MINER_DETAILS = __DETAILS_JSON__;

  function escHtml(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, c =>
      ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }
  function fmt(x, dp=2) {
    return (x == null || x === '') ? '—' : Number(x).toFixed(dp);
  }
  function statusColor(s) {
    return ({open: '#2ecc71', partial: '#f1c40f', done: '#e74c3c'})[s] || '#95a5a6';
  }

  function renderPaper(d) {
    const link = d.arxiv_url
      ? `<a href="${d.arxiv_url}" target="_blank" rel="noopener">${escHtml(d.arxiv_id || 'open')} ↗</a>`
      : '<span class="mp-empty">no arXiv id</span>';
    const seed = d.is_seed ? ' <span class="mp-tag" style="background:#e67e22;color:#fff">seed</span>' : '';
    const abs = d.abstract
      ? `<div class="mp-text" style="margin-top:6px;color:#444">${escHtml(d.abstract)}…</div>`
      : '<div class="mp-empty">no abstract</div>';
    return `
      <h3>${escHtml(d.title)}${seed}</h3>
      <div class="mp-row">${link} · ${d.citation_count ?? '—'} citations${d.published ? ' · ' + escHtml(d.published.slice(0,10)) : ''}</div>
      <div class="mp-label">Abstract</div>
      ${abs}
    `;
  }

  function renderIdea(d) {
    const sb = `<span class="mp-badge" style="background:${statusColor(d.status)}">${escHtml(d.status)}</span>`;
    const pb = `<span class="mp-tag">${escHtml(d.provenance)}</span>`;
    const review = d.review_state === 'needs_review'
      ? '<span class="mp-badge" style="background:#e67e22">⚑ needs review</span>' : '';
    const cluster = d.cluster
      ? `<span class="mp-tag">${escHtml(d.cluster)}</span>` : '';
    const taste = `
      <div class="mp-row">
        <span class="mp-tag">feasibility: ${escHtml(d.feasibility || '—')}</span>
        <span class="mp-tag">importance ${fmt(d.importance)}</span>
        <span class="mp-tag">atypicality ${fmt(d.atypicality)}</span>
        <span class="mp-tag">${escHtml(d.disrupt_or_extend || '')}</span>
        <span class="mp-tag">bitter ${escHtml(d.bitter_lesson_risk || '')}</span>
      </div>`;
    const reason = d.atypicality_reason
      ? `<div class="mp-row mp-text" style="color:#555;font-style:italic">${escHtml(d.atypicality_reason)}</div>`
      : '';
    const quote = d.source_quote
      ? `<div class="mp-label">Source quote</div><blockquote class="mp-quote">${escHtml(d.source_quote)}</blockquote>`
      : '';
    const source = d.source_paper_title
      ? `<div class="mp-label">From paper</div>
         <div class="mp-row"><a href="#" onclick="window.MINER_focusNode('${escHtml(d.source_paper_id)}');return false;">${escHtml(d.source_paper_title)}</a></div>`
      : '';
    return `
      <h3>${sb}${pb}${review} ${cluster}</h3>
      <div class="mp-row mp-text">${escHtml(d.text)}</div>
      <div class="mp-label">Taste</div>
      ${taste}
      ${reason}
      ${quote}
      ${source}
      <div class="mp-row" style="margin-top:10px;color:#888;font-size:11px">
        depth ${d.depth ?? '—'}${d.confidence != null ? ' · confidence ' + fmt(d.confidence) : ''}
      </div>
    `;
  }

  function showNode(nodeId) {
    const d = MINER_DETAILS[nodeId];
    if (!d) return;
    const c = document.getElementById('miner-content');
    c.innerHTML = (d.kind === 'paper') ? renderPaper(d) : renderIdea(d);
    document.getElementById('miner-panel').classList.add('visible');
  }

  // Allow the idea panel's "From paper" link to refocus the graph on it.
  window.MINER_focusNode = function(id) {
    try {
      if (typeof network !== 'undefined') {
        network.selectNodes([id]);
        network.focus(id, {scale: 1.0, animation: true});
      }
    } catch (e) {}
    showNode(id);
  };

  // Hook the click handler once the network exists (pyvis defines `network`).
  function _hookMinerPanel() {
    if (typeof network === 'undefined') {
      setTimeout(_hookMinerPanel, 200);
      return;
    }
    network.on('selectNode', (params) => {
      if (params.nodes && params.nodes.length) showNode(params.nodes[0]);
    });
  }
  window.addEventListener('load', _hookMinerPanel);
</script>
"""
    return template.replace("__DETAILS_JSON__", json.dumps(details))
