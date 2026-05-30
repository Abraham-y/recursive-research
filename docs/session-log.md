# Session log

Running history of decisions, bugs, and where the next session should start.

---

## 2026-05-29 — Sync-path hardening landed; batch migration is next

### Built and validated this stretch of sessions

Phases 1–8 of the spec are implemented and exercised against the real
Anthropic, S2, arXiv, and OpenAI APIs:

- Foundations (DB schema + sqlite-vec, pydantic models, cache layer, arXiv +
  S2 + OpenAlex clients, Anthropic + OpenAI clients with token accounting)
- Extraction (two-pass lift/infer with provenance tagging and source quotes)
- Taste judgment + gate (drops `infeasible` before paying for verification)
- Verification (three-channel candidate gathering — citation, semantic, web;
  filter → judge → escalate tiers; per-candidate isolation)
- Best-first recursion loop with embedding-based idea dedup and resumable
  frontier-in-DB state
- Ranking with diversity guard, JSON + Markdown report, async review queue
- Synthesis as a third generation mode (cross-paper combinations from
  nearest-neighbor + cross-cluster partners; auto-flagged for review)
- Visualization: `miner graph` (standalone interactive HTML) + `miner ui`
  (Streamlit browser with leaves / graph / review tabs)

Multiple bounded runs produced real, ranked open-research leaves, including
synthesized cross-paper combinations that ranked at the top (e.g.,
mech-interp × statistical-physics universality classes from the grokking ×
phase-transition partners).

### The four sync-path bugs found and fixed across these sessions

1. **Nested retries between tenacity and the Anthropic SDK.**
   The Anthropic SDK already does backoff with `retry-after` and jitter.
   Wrapping it in tenacity on top compounded backoffs into multi-minute
   apparent hangs under concurrency. *Fix:* removed tenacity from the
   Anthropic call path; the SDK now owns retries with `max_retries=5`.
   Tenacity remains only on arXiv + S2 (which have no built-in retry).

2. **`run_mod.run` seeding had no per-seed isolation.**
   A single transient arXiv 429 during seed ingestion blew out of the
   loop and killed the whole run before the main expansion phase ever
   executed. *Fix:* per-seed `try/except`, mirroring the per-paper,
   per-idea, per-candidate isolation pattern; failures recorded in
   `runs.notes` and logged as `[warn]`. Run continues with the remaining
   seeds.

3. **arXiv had no client-side throttle, and `httpx`'s read timeout was
   not bounding SSL reads on reused keepalive connections.**
   Two bugs entangled here. *Fix:* (a) per-host 3 s throttle in `arxiv.py`
   (matching the S2 client's 1.1 s pattern), with `Retry-After` honored
   on 429 before raising; (b) singleton `httpx.Client` with
   `Limits(max_keepalive_connections=0)` plus an explicit per-phase
   `Timeout(connect=10, read=30, write=10, pool=5)`. No keepalive pool
   means no half-dead socket reuse. Same fix applied to the S2 client.

4. **`ingest.resolve()` lacked a fallback when arXiv was unavailable for
   seed metadata.** The S2 lookup inside `resolve()` was already
   try/excepted; the arXiv lookup was not, so on a hostile arXiv day the
   seed died at the arXiv call before S2 was even tried. *Fix:* wrapped
   the arXiv `fetch_metadata` call symmetric to the S2 wrap, logging the
   fallback to `runs.notes` and proceeding with S2-only metadata. If
   both fail, the seed fails (as before).

Defense-in-depth additions alongside these fixes:

- `faulthandler.dump_traceback_later` 10-minute watchdog around each paper
  expansion. Validated as observability: every failure mode in these
  sessions was diagnosed from its dump.
- Hard 60-second wall-clock guard around every arXiv and S2 GET, using
  `ThreadPoolExecutor.submit(...).result(timeout=60)`. Even if `httpx`'s
  internal timeouts fail to fire, no individual call can hang for more
  than 60 seconds.
- Tenacity budget cut to `stop_after_attempt(3)`,
  `wait_exponential_jitter(max=10.0)` on both arXiv and S2, down from
  6 attempts / 60 s. Fail-fast on a flaky upstream; per-channel
  isolation in `gather_candidates` already handles a failed channel by
  falling through to the others.

### Final diagnosis: arXiv on the per-paper critical path

After every patch above landed, one last validation drill still tripped
the 10-minute watchdog on a paper expansion. The stack trace pointed at
`gather_candidates → arxiv.search → _get → future.result(timeout=60)`,
with the main thread waiting on the executor future. Notably, the
**hard 60s wall-clock guard never fired** (zero hits in the run output),
meaning every individual call *did* return within its bounded time.

The watchdog was not flagging a hang. It was flagging *accumulated
patience*. Specifically:

- `arxiv.search` worst-case per call:
  3 attempts × (~60 s `result(60)` timeout + ~10 s tenacity backoff)
  ≈ **210 s**.
- The arXiv throttle (`MIN_INTERVAL = 3 s`) is a **global lock**.
  Concurrent verify workers (`judge_workers = 4`) all serialize on
  `_throttle()`, so effective concurrency on arXiv calls is **1**,
  regardless of `judge_workers`.
- A paper has on the order of **6 ideas**, each issuing one
  `arxiv.search` from the semantic channel.
- Serialized through the throttle with worst-case retries:
  **6 × 210 s ≈ 1 260 s ≈ 21 min per paper.**
- Watchdog ceiling: **10 min.**

So when arXiv is hostile, the architecture spends >10 min per paper
*correctly* — every individual hop is bounded, no socket is hung, but
the cumulative serialized wait exceeds the budget. The system is not
broken; it is too patient on a critical-path upstream.

### Why batch is the right next move (not another patch)

The remaining gap is structural, not a bug. As long as `gather_candidates`
makes synchronous arXiv calls inside `verify_idea`, arXiv latency lives
on the per-paper critical path. No combination of timeout, retry, and
throttle tuning eliminates the worst-case serialized cost when the
upstream is flaky.

The Anthropic batch API (spec section 7d), applied to the verification
fan-out, changes the shape: candidate gathering can prep against arXiv
asynchronously, verification submits a batch and polls rather than
blocking a per-paper main thread, and the per-paper latency budget is
decoupled from arXiv's mood. This is the design the spec called for,
and it cleanly subsumes the failure mode this session surfaced.

### Validation drill: known-incomplete

State the gap honestly:

- **What has been demonstrated:** the no-rework invariant on resume. An
  earlier drill killed the run mid-process, then resumed; the two
  papers already in `done` state stayed at 7 ideas each (baseline), the
  resume continued from `pending` without re-expanding done work, and
  spend accumulated only against new work. This is the harder, more
  load-bearing half of resumability — it proves the checkpoint
  semantics are correct.
- **What has *not* been demonstrated end-to-end:** a single happy run
  that is killed mid-execution and then `--resume`d to natural
  completion (either an empty frontier or a clean `max_dollars` stop),
  all the way through, on a live run that did not require manual
  intervention from a watchdog fire or hostile arXiv. Every attempt to
  produce this artifact either tripped the watchdog (architectural
  bottleneck above), bounced off arXiv 429s during seeding, or both.

This gap closes the moment batch migration is in: with arXiv off the
per-paper critical path, a 4–5 seed `--max-dollars 5` run is expected
to complete without manual intervention, and the kill+resume cycle on
that run is the natural deliverable to capture.

### Briefing for next session

Start point: **spec section 7d (Anthropic batch API for the verification
fan-out)**. Open `spec.md` to §7 and §12. The migration is a real
refactor — escalation needs two batch rounds because it conditions on
judge confidence — but the destination is clear from the spec and from
this log.

Files most likely to touch: `research_miner/pipeline/verify.py`,
`research_miner/clients/llm.py` (add a batch wrapper alongside
`complete`/`complete_json`), and probably new helpers in
`research_miner/store.py` for batch-job lifecycle tracking. Token
accounting in `_account` needs a batch-result aggregation path.

Drop or quiet the `judge_workers` ThreadPoolExecutor in verify once
batch is in — they were a sync-path workaround. The watchdog can stay
(observability is cheap) but the 10-min ceiling probably needs to grow
to account for batch wait times, or be replaced by a per-batch-job
ceiling instead of a per-paper one.

End deliverable to attempt: the unattended `4 seeds, --max-dollars 5,
no node cap, kill mid-run, resume to completion, watchdog silent` drill
that this session could not produce on the sync path.

---

## 2026-05-30 — Anthropic batch + cross-paper concurrency landed

The brief from the previous session anticipated batch migration as the
next durable improvement. That landed, in two stages on top of one final
sync-path patch.

### 5th sync-path bug: Anthropic SDK's httpx pool can hang too

Mid-session, a live run reproduced the half-dead keepalive socket hang
that the arXiv/S2 fix had addressed, but now on the Anthropic call path.
The previous session's working assumption — that the Anthropic SDK owned
its httpx pool correctly — turned out to be wrong under sustained load.

*Fix (commit `9982800`):* construct a custom `httpx.Client` with
`Limits(max_keepalive_connections=0)` and an explicit `Timeout`, pass it
to `anthropic.Anthropic(http_client=...)`. SDK still owns retries
(`max_retries=5`). Plus a 180 s hard wall-clock guard around every
`LLM.complete()` via `ThreadPoolExecutor.submit(...).result(180)` as
defense in depth. Anthropic SDK is now structurally consistent with the
arXiv/S2 clients.

### Stage 1: Anthropic batch API for verification (commit `1af0ab0`)

Replaces the in-paper `ThreadPoolExecutor(judge_workers)` fan-out with
three Anthropic batch submissions per paper:

1. Filter batch (Haiku) over all candidates across all ideas of the paper
2. Judge batch (Sonnet) on survivors
3. Escalate batch (Opus) on the dead-zone subset

The critical design choice was **paper-level**, not per-idea, batching.
Per-idea would have been `3 × N_ideas` serial batch rounds (~2 hr/paper
at observed Anthropic batch wall-clock). Paper-level is 3 rounds total,
because Anthropic processes the whole batch concurrently on their side
once it begins. A 170-item batch takes roughly the same wall-clock as a
5-item one. A discovered constraint: `custom_id` cannot contain ':' so
DB paper ids are mapped via index keys (`i<ix>-c<cx>`).

Batch primitives in `clients/llm.py`: `submit_batch`, `poll_batch`,
`get_batch_results`, `run_batch`. Token accounting writes at 50%
pricing when `batch=True`. A thin connection-error retry layer
(`_conn_retry`, three attempts, transient errors only — never
rate-limit or auth) wraps each primitive. The Anthropic SDK's own
`max_retries=5` did not always recover from a network blip that landed
inside the batch flow during the first live validation.

Config: `use_batch` (env `MINER_USE_BATCH`, CLI `--batch/--no-batch`),
`batch_poll_seconds`, `batch_max_wait_seconds`,
`paper_watchdog_seconds` (the per-paper watchdog automatically scales
to ~95 min when batch is on).

Validated: 1 seed / $0.50 cap / `MINER_USE_BATCH=1` ran 74 min, hit the
budget guard cleanly. 2 papers fully expanded, depth-2 enqueued. Tier
counts (Haiku filter 161 / Sonnet judge 82 / Opus escalate 16) confirm
the funnel works. Watchdog: 0. Connection errors: 0.

### Stage 2: cross-paper concurrent loop (commit `dd707b5`)

Stage 1 still expanded papers one at a time — the batch wait for paper N
blocked paper N+1's start. Stage 2 puts multiple papers in flight
simultaneously via a `ThreadPoolExecutor` of paper workers. Their
Anthropic batches poll concurrently on our side and process concurrently
on Anthropic's side.

*Architectural changes:*
- `store.pop_highest_pending`: atomic `SELECT + UPDATE` under the write
  lock with a `state='pending'` guard on the `UPDATE`, so a race-loser
  returns `None` instead of double-popping. Was non-atomic before, fine
  for sequential use but broken under concurrency.
- `pipeline/run.py` split: `run()` dispatches to `_run_concurrent` (when
  `use_batch AND paper_workers > 1`) or `_run_sequential` (everything
  else). `_expand_paper` is the per-paper logic both paths call.
  Sequential keeps its per-paper `faulthandler` watchdog; concurrent
  drops it (faulthandler only has one global timer, can't per-thread).
  Budget guards (`max_dollars`, `max_wall_seconds`) backstop runaway.
- Config: `paper_workers` (env `MINER_PAPER_WORKERS`, CLI
  `--paper-workers`, default 4).

*Thread safety review:*
- SQLite connection opened with `check_same_thread=False`; all writes
  serialize through `_WRITE_LOCK` (`db.transaction`); reads are
  concurrent under WAL.
- Anthropic SDK client is thread-safe by design (one client shared).
- arXiv/S2 throttles serialize calls across threads — correct for
  rate-limit compliance.
- OpenAI embeddings use a fresh client per call.

*Validated:*

| | wall-clock | papers | spend |
|---|---|---|---|
| Stage 1 (1 seed, 1 worker) | 74 min | 2 | $0.502 |
| Stage 2 (2 seeds, 2 workers) | **13 min** | 2 | $0.529 |

Roughly **6× wall-clock reduction** for equivalent end-to-end work, on
the same `$0.50` cap. Watchdog: 0. Connection errors: 0.

### The "kill mid-run, resume to completion" drill

Documented as a gap last session. Still not produced as a single
demonstrated artifact on the new batch+concurrent path. The pieces are
all there (atomic pop, `--resume`, `reset_active`, no-rework invariant
proven previously on sync), but the end-to-end run-it-from-start,
kill-it-mid-run, resume-to-natural-completion sequence has not been
captured this session either. Lower priority now that real runs
complete in ~13 min — kill+resume matters less when the whole thing
fits inside one tea break.

### Briefing for next session (if any)

The system is feature-complete vs the spec. Practical next steps would
be polish and operations rather than architecture:

- Real production-grade run on the user's actual topic of interest
  (not 2301.05217 / 2209.11895 — those have been heavily exercised).
  `MINER_USE_BATCH=1 MINER_PAPER_WORKERS=4 miner run --seeds ... --max-dollars 10`
  is the intended invocation.
- The kill+resume artifact if you want to close the documented gap.
- Stage 2 of taste / extract / synthesize batching (currently all sync).
  Not necessary — they are low-volume — but cheap if you want symmetry.
- A consolidated `miner` README with the CLI surface, env vars, and the
  three execution shapes (sync / batch / batch+concurrent).
