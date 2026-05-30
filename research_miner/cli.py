"""Command-line entry point (spec section 13).

Phase 1 commands: `initdb` and `fetch`. The full `run` / `review` commands
arrive with later phases.
"""

from __future__ import annotations

import json
from typing import Optional

import typer

from .config import Config
from .db import init_db, vec_version
from .clients.cache import Cache
from .clients.llm import LLM
from . import store
from .pipeline import ingest
from .pipeline import extract as extract_mod
from .pipeline import taste as taste_mod
from .pipeline import verify as verify_mod
from .pipeline import run as run_mod
from .clients.embeddings import Embedder
from . import report as report_mod
from . import review as review_mod
from . import graph as graph_mod

app = typer.Typer(add_completion=False, help="Research Frontier Miner")


@app.command()
def initdb(db_path: str = "data/miner.db"):
    """Create the database and verify sqlite-vec loads."""
    conn = init_db(db_path)
    typer.echo(f"initialized {db_path}  (sqlite-vec {vec_version(conn)})")


@app.command()
def fetch(
    paper_id: str,
    citers: bool = typer.Option(False, help="also fetch and store citing papers"),
    limit: int = typer.Option(50, help="max citers to fetch"),
    db_path: str = "data/miner.db",
):
    """Phase 1 acceptance: fetch a paper (and optionally its citers) into the db."""
    cfg = Config(db_path=db_path)
    conn = init_db(db_path)
    cache = Cache(conn)
    run_id = store.start_run(conn, cfg)

    pid = ingest.ingest_paper(conn, cache, paper_id, run_id)
    if pid is None:
        store.finish_run(conn, run_id, "aborted")
        typer.secho(f"could not resolve {paper_id!r}", fg="red")
        raise typer.Exit(1)

    paper = store.get_paper(conn, pid)
    typer.secho(f"\n{pid}", fg="green", bold=True)
    typer.echo(f"  title: {paper['title']}")
    typer.echo(f"  citations: {paper['citation_count']}  published: {paper['published']}")
    typer.echo(f"  authors: {', '.join(json.loads(paper['authors'])[:5])}")

    if citers:
        ids = ingest.fetch_and_store_citers(conn, cache, pid, run_id, limit=limit)
        typer.echo(f"\n  stored {len(ids)} citing papers")
        for cid in ids[:10]:
            cp = store.get_paper(conn, cid)
            typer.echo(f"    - {cp['title'][:90]}")

    store.finish_run(conn, run_id)

    n_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    n_cache = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
    typer.echo(f"\n  papers in db: {n_papers}   cache rows: {n_cache}")


@app.command()
def extract(
    paper_id: str,
    db_path: str = "data/miner.db",
):
    """Phase 2 acceptance: extract structured ideas from one paper."""
    cfg = Config(db_path=db_path)
    conn = init_db(db_path)
    cache = Cache(conn)
    run_id = store.start_run(conn, cfg)

    pid = ingest.ingest_paper(conn, cache, paper_id, run_id)
    if pid is None:
        store.finish_run(conn, run_id, "aborted")
        typer.secho(f"could not resolve {paper_id!r}", fg="red")
        raise typer.Exit(1)

    llm = LLM(conn, run_id)
    ideas = extract_mod.extract_ideas(conn, cache, llm, pid, cfg, depth=0, run_id=run_id)
    store.finish_run(conn, run_id)

    paper = store.get_paper(conn, pid)
    typer.secho(f"\n{paper['title']}\n", fg="green", bold=True)
    if not ideas:
        typer.secho("no extensions extracted (no Limitations/Future Work found?)", fg="yellow")
        return
    for row in store.get_ideas(conn, pid):
        tag = "STATED  " if row["provenance"] == "stated" else "INFERRED"
        color = "cyan" if row["provenance"] == "stated" else "magenta"
        typer.secho(f"[{tag}] {row['text']}", fg=color)
        if row["source_quote"]:
            typer.echo(f'           ↳ "{row["source_quote"][:140]}"')
    _, dollars = store.run_spend(conn, run_id)
    typer.echo(f"\n  {len(ideas)} ideas   est. ${dollars:.4f}")


@app.command()
def taste(paper_id: str, db_path: str = "data/miner.db"):
    """Phase 3 acceptance: extract then score one paper's ideas on taste."""
    cfg = Config(db_path=db_path)
    conn = init_db(db_path)
    cache = Cache(conn)
    run_id = store.start_run(conn, cfg)

    pid = ingest.ingest_paper(conn, cache, paper_id, run_id)
    if pid is None:
        store.finish_run(conn, run_id, "aborted")
        typer.secho(f"could not resolve {paper_id!r}", fg="red")
        raise typer.Exit(1)

    llm = LLM(conn, run_id)
    extract_mod.extract_ideas(conn, cache, llm, pid, cfg, depth=0, run_id=run_id)
    scored = taste_mod.score_paper_ideas(conn, cache, llm, pid, cfg)
    store.finish_run(conn, run_id)

    paper = store.get_paper(conn, pid)
    typer.secho(f"\n{paper['title']}\n", fg="green", bold=True)
    for s in scored:
        t = s["taste"]
        gate = typer.style(" GATED", fg="red") if s["gated"] else ""
        typer.secho(f"• {s['text']}", fg="white", bold=True)
        typer.echo(
            f"    feasibility={t.feasibility}  importance={t.importance:.2f}  "
            f"atypicality={t.atypicality:.2f}  bitter={t.bitter_lesson_risk}  "
            f"{t.disrupt_or_extend}  [{t.diversity_cluster}]{gate}"
        )
        typer.echo(f"    atypical: {t.atypicality_reason}")
    n_gated = sum(1 for s in scored if s["gated"])
    _, dollars = store.run_spend(conn, run_id)
    typer.echo(f"\n  scored {len(scored)} ideas, {n_gated} gated to skip verification   est. ${dollars:.4f}")


@app.command()
def run(
    seeds: str = typer.Option(None, help="comma-separated seed paper ids (arXiv or S2)"),
    topic: str = typer.Option(None, help="taste profile description"),
    max_depth: Optional[int] = typer.Option(None, help="recursion depth cap (default: unbounded)"),
    max_nodes: Optional[int] = typer.Option(None, help="max papers to expand (default: unbounded)"),
    max_dollars: Optional[float] = typer.Option(None, help="spend guard (default: 25)"),
    batch: Optional[bool] = typer.Option(None, "--batch/--no-batch",
        help="Anthropic batch API for verification: 50% cheaper, async-friendly "
             "(overrides MINER_USE_BATCH env)"),
    paper_workers: Optional[int] = typer.Option(None,
        help="papers to expand concurrently (with --batch); 1 = sequential "
             "(overrides MINER_PAPER_WORKERS env)"),
    resume: bool = typer.Option(False, help="resume the latest aborted/incomplete run"),
    run_id: str = typer.Option(None, help="run to resume (with --resume; defaults to latest)"),
    db_path: str = "data/miner.db",
):
    """Run the full best-first loop, or --resume an interrupted one.

    With no --max-depth/--max-nodes, recursion is unbounded — it runs until the
    frontier empties (nobody is found doing the idea). Budget guards backstop it.

    --batch enables Anthropic's batch endpoint for verification (50% cheaper,
    decouples LLM latency from the per-paper critical path). Combine with
    --paper-workers N to run N papers concurrently for a further wall-clock win.
    """
    conn = init_db(db_path)
    cache = Cache(conn)

    if resume:
        rid = run_id or _latest_run(conn)
        if not rid:
            typer.secho("no run to resume", fg="red")
            raise typer.Exit(1)
        row = conn.execute("SELECT config FROM runs WHERE id=?", (rid,)).fetchone()
        cfg = Config.from_json(row["config"])
        cfg.db_path = db_path
        # Optional overrides so a guard-stopped run can continue with more budget.
        if max_nodes is not None:
            cfg.max_nodes = max_nodes
        if max_depth is not None:
            cfg.max_depth = max_depth
        if max_dollars is not None:
            cfg.max_dollars = max(cfg.max_dollars, max_dollars)
        cap = cfg.max_nodes if cfg.max_nodes is not None else "∞"
        typer.secho(f"resuming run {rid[:8]} (nodes<={cap}, ${cfg.max_dollars})", fg="cyan")
        rid = run_mod.run(conn, cache, [], cfg, run_id=rid, resume=True)
    else:
        if not seeds:
            typer.secho("--seeds required (or use --resume)", fg="red")
            raise typer.Exit(1)
        cfg = Config(db_path=db_path)  # unbounded depth/nodes by default
        if max_depth is not None:
            cfg.max_depth = max_depth
        if max_nodes is not None:
            cfg.max_nodes = max_nodes
        if max_dollars is not None:
            cfg.max_dollars = max_dollars
        if batch is not None:
            cfg.use_batch = batch
        if paper_workers is not None:
            cfg.paper_workers = paper_workers
        if topic:
            cfg.topic = topic
        seed_ids = [s.strip() for s in seeds.split(",") if s.strip()]
        d = cfg.max_depth if cfg.max_depth is not None else "∞"
        n = cfg.max_nodes if cfg.max_nodes is not None else "∞"
        mode = (f"batch ×{cfg.paper_workers}" if (cfg.use_batch and cfg.paper_workers > 1)
                else ("batch" if cfg.use_batch else "sync"))
        typer.secho(
            f"running on {len(seed_ids)} seed(s), depth<={d}, nodes<={n}, "
            f"${cfg.max_dollars} guard, mode={mode}", fg="cyan")
        rid = run_mod.run(conn, cache, seed_ids, cfg)

    _run_summary(conn, rid)
    run_id = rid

    embedder = Embedder(cfg, cache)
    json_path, md_path = report_mod.build(conn, run_id, embedder, cfg)
    typer.secho(f"\n  report: {md_path}  +  {json_path}", fg="green")


def _run_summary(conn, run_id: str):
    expanded = conn.execute("SELECT COUNT(*) FROM frontier WHERE state='done'").fetchone()[0]
    failed = conn.execute("SELECT COUNT(*) FROM frontier WHERE state='failed'").fetchone()[0]
    dupes = conn.execute("SELECT COUNT(*) FROM ideas WHERE status='duplicate' AND run_id=?", (run_id,)).fetchone()[0]
    by_status = conn.execute(
        "SELECT status, COUNT(*) n FROM ideas WHERE run_id=? GROUP BY status", (run_id,)
    ).fetchall()
    review = conn.execute(
        "SELECT COUNT(*) FROM ideas WHERE review_state='needs_review' AND run_id=?", (run_id,)
    ).fetchone()[0]
    tokens, dollars = store.run_spend(conn, run_id)

    typer.secho(f"\n=== run {run_id[:8]} ===", fg="green", bold=True)
    typer.echo(f"  papers expanded: {expanded}   failed: {failed}   duplicate ideas linked: {dupes}")
    typer.echo("  ideas by status:")
    for r in by_status:
        typer.echo(f"    {r['status'] or 'pending':>14}: {r['n']}")
    typer.echo(f"  needs_review: {review}")
    typer.echo(f"  spend: {tokens} tokens, ~${dollars:.4f}")


@app.command()
def verify(
    paper_id: str,
    idea_index: int = typer.Option(0, help="which non-gated idea to verify (0-based)"),
    db_path: str = "data/miner.db",
):
    """Phase 4 acceptance: verify one idea, showing every candidate + reason."""
    cfg = Config(db_path=db_path)
    conn = init_db(db_path)
    cache = Cache(conn)
    run_id = store.start_run(conn, cfg)

    pid = ingest.ingest_paper(conn, cache, paper_id, run_id)
    if pid is None:
        store.finish_run(conn, run_id, "aborted")
        typer.secho(f"could not resolve {paper_id!r}", fg="red")
        raise typer.Exit(1)

    llm = LLM(conn, run_id)
    embedder = Embedder(cfg, cache)
    extract_mod.extract_ideas(conn, cache, llm, pid, cfg, depth=0, run_id=run_id)
    taste_mod.score_paper_ideas(conn, cache, llm, pid, cfg)

    ideas = [i for i in store.get_ideas(conn, pid) if i["status"] != "skipped_taste"]
    if not ideas:
        typer.secho("all ideas gated by taste; nothing to verify", fg="yellow")
        raise typer.Exit(1)
    idea = ideas[min(idea_index, len(ideas) - 1)]

    typer.secho(f"\nIDEA: {idea['text']}\n", fg="green", bold=True)
    verdict = verify_mod.verify_idea(conn, cache, embedder, llm, idea, cfg, run_id)
    store.finish_run(conn, run_id)

    for c in store.get_candidates(conn, idea["id"]):
        vcolor = {"addresses": "red", "partial": "yellow", "unrelated": "bright_black"}.get(c["verdict"], "white")
        model = (c["judged_by"] or "").replace("claude-", "").split("-2025")[0]
        typer.secho(
            f"  [{c['source']:>8}] rel={c['relevance']:.2f}  "
            + typer.style(f"{c['verdict'] or '-':>9}", fg=vcolor)
            + f" conf={c['confidence'] if c['confidence'] is not None else 0:.2f}  ({model})",
        )
        typer.echo(f"             {(c['title'] or '(untitled)')[:80]}")
        if c["reason"]:
            typer.echo(f"             ↳ {c['reason'][:120]}")

    vc = {"done": "red", "partial": "yellow", "open": "green"}.get(verdict.status, "white")
    typer.secho(f"\n  VERDICT: {verdict.status.upper()}  conf={verdict.confidence:.2f}"
                + ("  [NEEDS REVIEW]" if verdict.needs_review else ""), fg=vc, bold=True)
    n_esc = sum(1 for c in store.get_candidates(conn, idea["id"]) if "opus" in (c["judged_by"] or ""))
    _, dollars = store.run_spend(conn, run_id)
    typer.echo(f"  {len(store.get_candidates(conn, idea['id']))} candidates, {n_esc} escalated to Opus   est. ${dollars:.4f}")


def _latest_run(conn) -> str | None:
    row = conn.execute("SELECT id FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()
    return row["id"] if row else None


@app.command()
def report(run_id: str = typer.Option(None, help="defaults to the latest run"), db_path: str = "data/miner.db"):
    """Phase 6: (re)generate report.json + report.md for a run."""
    cfg = Config(db_path=db_path)
    conn = init_db(db_path)
    rid = run_id or _latest_run(conn)
    if not rid:
        typer.secho("no runs found", fg="red")
        raise typer.Exit(1)
    json_path, md_path = report_mod.build(conn, rid, Embedder(cfg, Cache(conn)), cfg)
    typer.secho(f"wrote {md_path} and {json_path}", fg="green")


@app.command()
def review(
    resolve: str = typer.Option(None, help="idea id to resolve"),
    verdict: str = typer.Option(None, help="open | partial | done (with --resolve)"),
    run_id: str = typer.Option(None, help="defaults to the latest run"),
    db_path: str = "data/miner.db",
):
    """Phase 6: work the async review queue (list, or --resolve <id> --verdict <v>)."""
    conn = init_db(db_path)
    if resolve:
        if verdict not in ("open", "partial", "done"):
            typer.secho("--verdict must be open|partial|done", fg="red")
            raise typer.Exit(1)
        review_mod.resolve(conn, resolve, verdict)
        typer.secho(f"resolved {resolve[:8]} -> {verdict}", fg="green")
        return
    rid = run_id or _latest_run(conn)
    items = review_mod.pending(conn, rid)
    if not items:
        typer.secho("review queue empty", fg="green")
        return
    typer.secho(f"\n{len(items)} idea(s) need review:\n", fg="yellow", bold=True)
    for it in items:
        typer.secho(f"  {it['id'][:8]}  [{it['status']} conf={it['confidence']:.2f}]  {it['text'][:90]}")
        typer.echo(f"            from: {it['source_title'][:80]}")
    typer.echo("\n  resolve with: miner review --resolve <id> --verdict <open|partial|done>")


@app.command()
def graph(
    run_id: str = typer.Option(None, help="defaults to the latest run"),
    out_dir: str = typer.Option("data", help="where to write graph.html / graph.json"),
    db_path: str = "data/miner.db",
):
    """Export the knowledge graph: interactive graph.html + full graph.json."""
    conn = init_db(db_path)
    rid = run_id or _latest_run(conn)
    if not rid:
        typer.secho("no runs found", fg="red")
        raise typer.Exit(1)
    json_path = graph_mod.export_json(conn, rid, out_dir)
    html_path = graph_mod.build_html(conn, rid, out_dir)
    typer.secho(f"wrote {html_path}  (open in a browser)  +  {json_path}", fg="green")


@app.command()
def ui(db_path: str = "data/miner.db", port: int = 8501):
    """Launch the Streamlit browser (leaves, graph, review queue)."""
    import subprocess, sys, os
    from pathlib import Path
    env = {**os.environ, "MINER_DB": db_path}
    viewer = str(Path(__file__).parent / "viewer.py")
    typer.secho(f"starting UI at http://localhost:{port}  (ctrl-c to stop)", fg="green")
    subprocess.run([sys.executable, "-m", "streamlit", "run", viewer,
                    "--server.port", str(port), "--server.headless", "true"], env=env)


@app.command()
def sections(paper_id: str, db_path: str = "data/miner.db"):
    """Show which Limitations/Future Work sections were parsed (no LLM)."""
    from . import textproc
    from .clients import arxiv

    conn = init_db(db_path)
    cache = Cache(conn)
    run_id = store.start_run(conn, Config(db_path=db_path))
    pid = ingest.ingest_paper(conn, cache, paper_id, run_id)
    store.finish_run(conn, run_id)
    if pid is None:
        typer.secho(f"could not resolve {paper_id!r}", fg="red")
        raise typer.Exit(1)
    paper = store.get_paper(conn, pid)
    html = arxiv.fetch_full_text(paper["arxiv_id"], cache) if paper.get("arxiv_id") else None
    secs = textproc.extract_sections(html) if html else {}
    typer.secho(f"\n{paper['title']}", fg="green", bold=True)
    typer.echo(f"  html fetched: {bool(html)}   sections matched: {len(secs)}")
    for title, body in secs.items():
        typer.secho(f"\n## {title}  ({len(body)} chars)", fg="cyan")
        typer.echo(f"  {body[:300]}...")


if __name__ == "__main__":
    app()
