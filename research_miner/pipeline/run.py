"""The control loop: best-first graph search over papers and ideas (spec 5).

Single-threaded and fully resumable — all state lives in the DB, so a killed
process picks up from the frontier with no lost work or repeated spend. Never
blocks on a human; uncertain verdicts are flagged for async review instead.
"""

from __future__ import annotations

import faulthandler
import sys
import time
from datetime import datetime, timezone

from .. import store

# Watchdog: if a paper takes longer than this with no progress, dump a stack
# trace to stderr so a future stall is self-diagnosing (no py-spy needed).
# Tunable via Config.paper_watchdog_seconds; default 600s for sync. Batch path
# needs more headroom (multiple batches × max_wait_seconds), so the loop scales
# this when config.use_batch is on.
_PAPER_WATCHDOG_SECONDS = 600
faulthandler.enable()


def _watchdog_seconds(config) -> int:
    if not config.use_batch:
        return config.paper_watchdog_seconds
    # Batch path: filter + judge + escalate, each up to batch_max_wait_seconds.
    # Triple it + a candidate-gather buffer; well above the typical happy path.
    return max(config.paper_watchdog_seconds,
               3 * config.batch_max_wait_seconds + 300)
from ..clients.cache import Cache
from ..clients.embeddings import Embedder
from ..clients.llm import LLM
from ..config import Config
from . import extract, frontier, ingest, synthesize, taste, verify


def _budget_exceeded(conn, run_id: str, config: Config, t0: float) -> str | None:
    tokens, dollars = store.run_spend(conn, run_id)
    if tokens >= config.max_tokens:
        return f"max_tokens ({tokens})"
    if dollars >= config.max_dollars:
        return f"max_dollars (${dollars:.2f})"
    if config.max_nodes is not None and store.count_expanded(conn, run_id) >= config.max_nodes:
        return f"max_nodes ({config.max_nodes})"
    if time.monotonic() - t0 >= config.max_wall_seconds:
        return "max_wall_seconds"
    return None


def run(conn, cache: Cache, seed_ids: list[str], config: Config, *,
        run_id: str | None = None, resume: bool = False) -> str:
    if resume and run_id:
        # Reset items left 'active' by a killed process so they re-run, and
        # flip the run back to running. Cache + frontier make this lossless.
        store.reset_active(conn)
        store.set_run_status(conn, run_id, "running")
    else:
        run_id = run_id or store.start_run(conn, config)
    llm = LLM(conn, run_id)
    embedder = Embedder(config, cache)
    topic_vec = embedder.embed(config.topic + " " + " ".join(config.seed_phrases))
    t0 = time.monotonic()

    # Seed the frontier at depth 0 (skipped on resume; seeds already enqueued).
    # Per-seed isolation: one transient failure (e.g. arXiv 429) must not kill
    # the whole run, mirroring the per-paper/idea/candidate guards below.
    if not resume:
        for raw in seed_ids:
            try:
                pid = ingest.ingest_paper(conn, cache, raw, run_id)
                if pid:
                    paper = store.get_paper(conn, pid)
                    store.enqueue(conn, pid, depth=0,
                                  priority=frontier.score_paper(paper, topic_vec, embedder),
                                  parent_idea=None, run_id=run_id)
                else:
                    store.add_run_note(conn, run_id, f"seed failed (unresolved): {raw}")
                    print(f"[warn] seed unresolved: {raw}")
            except Exception as e:
                store.add_run_note(conn, run_id, f"seed failed: {raw}: {e}")
                print(f"[warn] seed failed ({raw}): {e}")

    while True:
        item = store.pop_highest_pending(conn)
        if item is None:
            break
        reason = _budget_exceeded(conn, run_id, config, t0)
        if reason:
            store.mark_frontier(conn, item["id"], "pending")  # leave it for a resume
            store.finish_run(conn, run_id, "aborted")
            print(f"[stop] budget guard tripped: {reason}")
            return run_id

        pid, depth = item["node_id"], item["depth"]

        def _handle_verdict(idea: dict, verdict, paper: dict) -> None:
            """Post-verdict: enqueue addressing papers; flag synthesized leaves."""
            if verdict.status == "done" and (config.max_depth is None or depth < config.max_depth):
                for ap in verdict.addressing_paper_ids:
                    if not store.is_enqueued(conn, ap):
                        ap_paper = store.get_paper(conn, ap)
                        if ap_paper:
                            store.enqueue(conn, ap, depth=depth + 1,
                                          priority=frontier.score_paper(ap_paper, topic_vec, embedder),
                                          parent_idea=idea["id"], run_id=run_id)
            if idea["provenance"] == "synthesized" and verdict.status in ("open", "partial"):
                store.set_review_state(conn, idea["id"], "needs_review")

        def process_idea_sync(idea: dict, paper: dict) -> None:
            """Sync path: per-idea taste + verify + handle inline."""
            try:
                t = taste.judge_taste(llm, idea["text"], paper)
                store.persist_taste(conn, idea["id"], t, _smart())
                if taste.below_taste_floor(t, config):
                    store.set_idea_status(conn, idea["id"], "skipped_taste")
                    return
                v = verify.verify_idea(conn, cache, embedder, llm, idea, config, run_id)
                _handle_verdict(idea, v, paper)
            except Exception as e:
                store.set_idea_status(conn, idea["id"], "failed")
                print(f"[warn] idea failed ({idea['id'][:8]}): {e}")

        # Arm the watchdog for this paper; cancel on clean exit or exception.
        faulthandler.dump_traceback_later(_watchdog_seconds(config), file=sys.stderr)
        try:
            paper = store.get_paper(conn, pid)
            ideas = extract.extract_ideas(conn, cache, llm, pid, config,
                                          depth=depth, run_id=run_id, embedder=embedder)
            if config.enable_synthesis:
                ideas += synthesize.synthesize_ideas(conn, cache, llm, embedder, pid, config,
                                                      depth=depth, run_id=run_id)

            if config.use_batch:
                # Batch path: phases must be explicit so a single verify call
                # covers ALL the paper's ideas at once (3 batches/paper, not
                # 3 × N_ideas). Taste stays per-idea (small, fast, gates cheaply).
                survivors: list[dict] = []
                for idea_summary in ideas:
                    idea = next((i for i in store.get_ideas(conn, pid) if i["id"] == idea_summary["id"]), None)
                    if not idea:
                        continue
                    try:
                        t = taste.judge_taste(llm, idea["text"], paper)
                        store.persist_taste(conn, idea["id"], t, _smart())
                        if taste.below_taste_floor(t, config):
                            store.set_idea_status(conn, idea["id"], "skipped_taste")
                        else:
                            survivors.append(idea)
                    except Exception as e:
                        store.set_idea_status(conn, idea["id"], "failed")
                        print(f"[warn] taste failed ({idea['id'][:8]}): {e}")

                if survivors:
                    try:
                        verdicts = verify.verify_paper_batch(
                            conn, cache, embedder, llm, paper, survivors, config, run_id,
                        )
                    except Exception as e:
                        print(f"[warn] paper batch verify failed ({pid}): {e}")
                        verdicts = {}
                    for idea in survivors:
                        v = verdicts.get(idea["id"])
                        if v is None:
                            store.set_idea_status(conn, idea["id"], "failed")
                            continue
                        try:
                            _handle_verdict(idea, v, paper)
                        except Exception as e:
                            store.set_idea_status(conn, idea["id"], "failed")
                            print(f"[warn] post-verdict failed ({idea['id'][:8]}): {e}")
            else:
                # Sync path: per-idea inline (unchanged behavior).
                for idea_summary in ideas:
                    idea = next((i for i in store.get_ideas(conn, pid) if i["id"] == idea_summary["id"]), None)
                    if idea:
                        process_idea_sync(idea, paper)

            store.mark_frontier(conn, item["id"], "done")
        except Exception as e:  # one bad paper shouldn't kill the run
            store.mark_frontier(conn, item["id"], "failed")
            print(f"[warn] failed expanding {pid}: {e}")
        finally:
            faulthandler.cancel_dump_traceback_later()

    store.finish_run(conn, run_id, "done")
    return run_id


def _smart() -> str:
    from .. import config as cfg_mod
    return cfg_mod.SMART_MODEL
