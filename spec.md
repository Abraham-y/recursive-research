# Research Frontier Miner: Design Spec

A build brief for an agent that mines recent papers (mech interp, interpretability, alignment, RL), extracts their proposed extensions, recursively checks whether anyone has done them, scores them against empirical findings about what predicts research impact, and surfaces a ranked list of open problems nobody has tackled yet.

This document is written to be handed to a coding agent (Claude Code). It is opinionated on purpose. Where a choice exists, it picks one so the builder is not paralyzed, and notes the alternative in a sentence.

The system runs **unattended**. It explores, judges, scores, and writes a report on its own. A human is in the loop only as an *asynchronous reviewer* of borderline calls after the fact — the loop never blocks waiting for a person (see section 9).

---

## 1. What we are building

A system that takes a handful of seed papers and produces a ranked list of **open research leaves**: concrete extensions that a paper proposed (or that follow naturally from its limitations), that as far as the citation graph and semantic search can tell nobody has done yet, and that score well on a taste judgment grounded in empirical meta-science.

Three core insights make this tractable:

1. **"Has someone done extension X" is best answered by the citation graph plus broad semantic search, not by blind web search.** The papers that cite the source paper give a high-signal first pass. But the highest-value open problem is often solved by someone in an adjacent field who never cited the source — so a semantic search keyed on the *idea itself* is a co-equal channel, not an afterthought. General web search is a noisy third tier, used to surface, never to decide.
2. **Extensions come from the papers, not the LLM.** Most papers in this space state their extensions explicitly in a Limitations / Future Work section. The LLM's primary job is to *lift* those, verbatim and traceable, not to invent research directions. Anything the LLM derives on its own is tagged separately and trusted less.
3. **"Is extension X worth doing" benefits from operationalizing the science-of-science literature.** Uzzi et al on atypical combinations, Park/Leahey/Funk on disruption, and Si/Yang/Hashimoto on LLM idea feasibility all give rankable features. Treat these as noisy signals, not truth, and combine them with the openness verdict (see section 8).

And one operational principle: **a search hit is a candidate, not a verdict.** Surfacing a paper that might address an idea is cheap and high-recall. Deciding that it *does* is the expensive, error-prone step, and gets the most care and the strongest model.

## 2. The mental model

Treat the whole thing as a best-first graph search.

* **Nodes** are of two kinds: `paper` nodes and `idea` nodes. An idea node is a single proposed extension belonging to one paper.
* **Edges** encode relationships: a paper `cites` another, a paper `addresses` an idea, a paper `extends` another, an idea is a `duplicate_of` another idea.
* **The frontier** is the queue of nodes still to expand.
* **Leaves** are idea nodes that came back `open` after verification, scored by taste. These are the product. Everything else is scaffolding to find and rank them.

The recursion: expand a paper, get its ideas, score each idea on taste, verify each surviving idea against the citation graph and semantic search. If an idea is `done` by some paper Y, push Y onto the frontier (depth + 1) and expand it later. If an idea is `open`, record it as a leaf and rank it. Borderline verdicts get queued for human review without stopping the run. Stop at a depth cap or a budget cap, whichever comes first.

## 3. System overview

```
seed papers
   |
   v
[ingest]  fetch metadata + full text, cache everything
   |
   v
[extract] LLM lifts stated extensions from Limitations + Future Work,
          then optionally infers a few more; each tagged with provenance
   |
   v
[dedup]   collapse ideas that are semantically identical to ones already seen
   |
   v
[taste]   LLM scores each idea on atypicality, feasibility, importance,
          bitter-lesson risk, disrupt vs extend, diversity cluster
   |       (cheap gate: ideas below the taste floor skip verification)
   v
[verify]  for each surviving idea: gather candidates from (a) citing papers,
          (b) semantic search on the idea text, (c) noisy web search;
          filter, judge, escalate uncertain calls; aggregate a verdict
   |
   +---- done     -> create `addresses` edge, enqueue the addressing paper (depth+1)
   +---- partial  -> record as weak leaf
   +---- open     -> record as strong leaf
   +---- uncertain-> record leaf AND flag for async human review (non-blocking)
   |
   v
[frontier] best-first queue with visited set, depth cap, budget guard
   |
   v
[rank + report]  score open leaves (openness + taste + topic match),
                 enforce diversity, top-N flagged for review, write JSON + Markdown
```

Single control loop drives this. State lives in one database so the run is resumable and idempotent.

## 4. Memory: how state is maintained

"Memory" here is not one thing, it is five layers, and they are what let the system recurse without looping forever, resume after a crash, and avoid paying twice for the same API call.

### Layer 1: The knowledge graph (long-term substantive memory)

Everything the system has ever learned: papers, ideas, taste judgments, candidate sets, and the edges between them. This is the durable record. Use **SQLite** (single file, trivially resumable, perfect for a coding agent to build and for you to inspect with any SQL browser). Add the **sqlite-vec** extension for vector columns so embeddings live in the same file. If it ever outgrows this, the same schema ports to Postgres + pgvector with no logic change.

### Layer 2: The frontier queue (working memory)

What is left to do, with explicit state per item so a killed process resumes exactly where it stopped. This is a table, not an in-memory list, precisely so it survives restarts.

### Layer 3: The cache (idempotency memory)

Raw responses from arXiv, Semantic Scholar, OpenAlex, web search, and embeddings, keyed by a stable id. Before any external call, check the cache. This makes reruns nearly free and means a crash never loses fetched data.

### Layer 4: The dedup index (the memory that prevents loops)

Every idea and every paper gets an embedding. Before expanding a node, check whether it (or an equivalent) has already been seen, first by canonical id, then by embedding similarity above a threshold. Without this layer the search does not terminate cleanly.

### Layer 5: Run metadata (provenance and budget memory)

One row per run: config used, start time, status, tokens spent, dollar estimate, node count. Lets you cap spend, compare runs, and attribute every node and edge to the run that created it.

### Schema

```sql
CREATE TABLE papers (
  id            TEXT PRIMARY KEY,        -- canonical id, prefer arxiv id, else s2 id
  arxiv_id      TEXT,
  s2_id         TEXT,                    -- Semantic Scholar paper id
  title         TEXT NOT NULL,
  abstract      TEXT,
  authors       TEXT,                    -- JSON array
  published     TEXT,                    -- ISO date
  url           TEXT,
  full_text     TEXT,                    -- extracted body, may be null if fetch failed
  citation_count INTEGER,
  embedding     BLOB,                    -- sqlite-vec, from title + abstract
  fetched_at    TEXT,
  run_id        TEXT
);

CREATE TABLE ideas (
  id            TEXT PRIMARY KEY,        -- uuid
  source_paper  TEXT NOT NULL REFERENCES papers(id),
  text          TEXT NOT NULL,          -- the extension stated plainly
  structured    TEXT,                   -- JSON: {mechanism, proposed_change, expected_outcome, why_open}
  provenance    TEXT NOT NULL,          -- stated | inferred  (see section 7)
  source_quote  TEXT,                   -- for `stated`: the exact sentence it was lifted from
  embedding     BLOB,
  status        TEXT,                   -- open | partial | done | pending | skipped_taste
  confidence    REAL,                   -- 0..1 on the status verdict
  review_state  TEXT DEFAULT 'none',    -- none | needs_review | reviewed (see section 9)
  human_verdict TEXT,                   -- set by the reviewer, overrides status when present
  depth         INTEGER NOT NULL,
  created_at    TEXT,
  run_id        TEXT
);

CREATE TABLE taste (
  idea_id            TEXT PRIMARY KEY REFERENCES ideas(id),
  atypicality        REAL,              -- 0..1, atypical combination of fields/methods
  atypicality_reason TEXT,              -- one sentence naming what is bridged
  feasibility        TEXT,              -- "single PhD 6mo" | "team 1yr" | "needs lab compute" | "infeasible"
  bitter_lesson_risk TEXT,              -- "low" | "medium" | "high"
  disrupt_or_extend  TEXT,              -- "disrupt" | "extend" | "ambiguous"
  importance         REAL,              -- 0..1, expert view of "is this a real open question"
  diversity_cluster  TEXT,              -- short label
  judged_at          TEXT,
  judge_model        TEXT
);

CREATE TABLE candidates (
  idea_id       TEXT NOT NULL REFERENCES ideas(id),
  paper_id      TEXT NOT NULL,          -- the candidate paper considered
  source        TEXT NOT NULL,          -- citation | semantic | web
  relevance     REAL,                   -- similarity to the idea embedding
  verdict       TEXT,                   -- addresses | partial | unrelated
  confidence    REAL,
  reason        TEXT,                   -- one-sentence LLM justification with a quote
  judged_by     TEXT,                   -- which model produced the verdict
  PRIMARY KEY (idea_id, paper_id)
);

CREATE TABLE edges (
  src           TEXT NOT NULL,          -- paper id or idea id
  dst           TEXT NOT NULL,
  type          TEXT NOT NULL,          -- cites | addresses | extends | duplicate_of
  evidence      TEXT,                   -- short LLM justification or citation context
  created_at    TEXT,
  PRIMARY KEY (src, dst, type)
);

CREATE TABLE frontier (
  id            TEXT PRIMARY KEY,
  node_type     TEXT NOT NULL,          -- paper
  node_id       TEXT NOT NULL,
  depth         INTEGER NOT NULL,
  priority      REAL NOT NULL,          -- higher expands first
  state         TEXT NOT NULL,          -- pending | active | done | failed
  parent_idea   TEXT,                   -- the idea that led here, for lineage
  created_at    TEXT,
  updated_at    TEXT
);

CREATE TABLE cache (
  source        TEXT NOT NULL,          -- arxiv | s2 | openalex | web | embed
  key           TEXT NOT NULL,
  payload       TEXT NOT NULL,          -- JSON
  fetched_at    TEXT,
  PRIMARY KEY (source, key)
);

CREATE TABLE runs (
  id            TEXT PRIMARY KEY,
  config        TEXT,                   -- JSON snapshot of the run config
  started_at    TEXT,
  finished_at   TEXT,
  status        TEXT,                   -- running | done | aborted
  tokens_used   INTEGER,
  notes         TEXT
);
```

Two tables carry the provenance trail. `candidates` records every paper considered for every idea, with the channel it came from, the model that judged it, and the reason — this is what lets you re-judge offline with a better prompt or stronger model without refetching, and it is what the human reviewer reads. `taste` records the meta-science scoring per idea.

## 5. How it functions: the control loop

Best-first, not breadth-first, so the most promising lines get explored before the budget runs out. Single threaded first; add concurrency only once it is correct. The loop is fully unattended — it never blocks on a human.

```python
def run(seed_ids, config):
    run_id = start_run(config)
    for pid in seed_ids:
        ingest_paper(pid, depth=0, run_id=run_id)   # writes paper, enqueues it
    while True:
        item = pop_highest_priority_pending()        # from frontier table
        if item is None:
            break
        if budget_exceeded(run_id, config):
            break
        mark_active(item)

        paper = get_paper(item.node_id)
        if paper.full_text is None:
            paper = fetch_full_text(paper)            # cache-checked

        ideas = extract_ideas(paper)                  # LLM, structured, provenance-tagged
        for idea in ideas:
            if is_duplicate_idea(idea):               # embedding dedup, layer 4
                link_duplicate(idea)
                continue
            persist_idea(idea)

            taste = judge_taste(idea, paper)          # see section 8
            persist_taste(idea.id, taste)
            if below_taste_floor(taste, config):      # cheap gate before costly verify
                set_status(idea, "skipped_taste")
                continue

            verdict = verify_idea(idea, paper)        # see section 6
            set_status(idea, verdict)                 # also sets review_state if uncertain
            if verdict.status == "done":
                for addressing_paper in verdict.papers:
                    add_edge(addressing_paper.id, idea.id, "addresses")
                    if not visited(addressing_paper) and idea.depth < config.max_depth:
                        ingest_paper(addressing_paper.id,
                                     depth=idea.depth + 1,
                                     priority=score_paper(addressing_paper),
                                     parent_idea=idea.id,
                                     run_id=run_id)
            # partial and open ideas are recorded as leaves by set_status
            # uncertain verdicts are recorded AND flagged needs_review, non-blocking

        mark_done(item)
    finish_run(run_id)
    return rank_and_report(run_id, config)            # also flags top-N for review
```

### The taste gate

Taste runs before verification on purpose. It is one cheap call per idea; verification is ~12 calls. An idea scored `infeasible` or below an importance floor would never be reported regardless of its openness verdict, so it should not consume the expensive stage. `below_taste_floor` is conservative (default: drop only `infeasible`, or `importance < 0.15`) so it prunes obvious junk without silently discarding borderline ideas. Skipped ideas are kept with status `skipped_taste` for audit, never deleted.

### Termination and budget

The loop ends when the frontier empties or any guard trips. Guards, all in config:

* `max_depth` (3 is usually plenty; recursion gets noisy below the seed by depth 4)
* `max_nodes` (hard cap on papers expanded)
* `max_tokens` and a dollar estimate
* `max_wall_seconds`

Priority for a paper node is a score: recency, citation count, and semantic relevance to the run's taste profile (see section 8). This focuses spend on the lines you care about.

A note on the recursion's actual value: an idea only spawns a child node when it is verified `done`, and a `done` idea is not itself a leaf. So the recursion's job is to walk from solved work toward newer frontiers. Most product value will sit at depth 0–1. Keep `max_depth` low and measure how often deeper levels produce surviving leaves before investing in deep-recursion hardening.

## 6. Verification: the hard part, done honestly

Deciding whether an idea is already solved is the most error-prone step and the place quality lives. It is staged so that volume is cheap and the decisive judgment is strong.

**Stage A, gather candidates from three channels.** For an idea belonging to paper P:

1. **Citation channel.** Pull the papers that **cite P** from Semantic Scholar (the people most likely to have built on it), keep those published after P. OpenAlex is a drop-in fallback if S2 is down.
2. **Semantic channel.** Run a semantic search of the *idea text* (not P's text) against arXiv + Semantic Scholar search, embed the results, rank by similarity to the idea embedding. **This is the channel that catches work which solved the idea without citing P** — the main blind spot of a pure citation approach — so treat it as co-equal with the citation channel and give it a generous candidate budget.
3. **Web channel (noisy, optional).** A general web search API keyed on the idea text, used only to *surface* candidates the first two channels missed. Never auto-trusted. (Google Scholar is deliberately excluded: no official API and it blocks scrapers; S2 + arXiv + OpenAlex cover the same ground reliably.)

Union the channels, dedupe, keep the top k (say 15–20) by relevance to the idea embedding. Persist every candidate to the `candidates` table with its source channel.

**Stage B, judge in three tiers.**

1. **Filter (cheap, high volume).** A fast model rates each candidate `relevant | not` against the idea. Discard the obvious no's. This is where most candidates die, so it must be cheap — it is the bulk of the call volume.
2. **Judge (strong, lower volume).** For each survivor, a stronger model decides `addresses | partial | unrelated`, with a confidence and a one-sentence reason quoting the supporting text. Batch these calls (Anthropic batch API) to cut cost.
3. **Escalate (strongest, rare).** When a survivor's confidence lands in the dead zone (default 0.4–0.6), or when surviving candidates contradict each other, re-judge with the strongest model. This is the single highest-leverage place to spend tokens, because a wrong verdict here is the expensive silent error.

**Aggregate.** Any high-confidence `addresses` makes the idea `done` and the candidate becomes a new node. Only `partial` hits make it `partial` (a weak leaf — the area is live but incomplete). Nothing relevant makes it `open` (a strong leaf). If the aggregate confidence is still in the dead zone after escalation, the idea is recorded with its best-guess status **and** flagged `needs_review` for the async human pass (section 9). The run does not wait.

This stage is where quality lives. Budget more tokens here than anywhere else, and spend them on the judge/escalate tiers rather than the filter.

## 7. Extraction: lifting, not inventing

Most papers in this space state their extensions outright. So extraction is primarily a *lift*: pull the authors' own stated extensions verbatim and record the sentence they came from. Only secondarily does the LLM infer additional extensions from limitations the authors did not frame as future work.

Every idea carries a `provenance` tag:

* **`stated`** — proposed by the authors in the text. High trust. Stores the `source_quote`. Ranked above inferred ideas.
* **`inferred`** — derived by the LLM. Lower trust. Useful but speculative, and never the dominant signal in ranking.

The `why_open` field is, by nature, the LLM guessing why the authors did not pursue something. The paper rarely says. Keep it as a weak, descriptive signal only — never a ranking input.

### Two-pass extraction

Run extraction as two passes so the cheap, reliable lift is not gated behind expensive inference:

1. **Lift pass (fast model).** Extract `stated` extensions verbatim with their source sentences.
2. **Infer pass (strong model, optional).** Propose a small number of `inferred` extensions from the limitations. Capped tight.

### Lift prompt (stated extensions)

```
You are extracting the extensions a paper EXPLICITLY proposes.
Read only the Limitations, Discussion, and Future Work content below.
Lift only extensions the authors themselves state. Do not invent any.
Emit a JSON array. Each element:
{
  "text": one sentence stating the extension plainly,
  "source_quote": the exact sentence(s) from the paper it came from,
  "mechanism": what technique or change it involves,
  "proposed_change": what is different from the current paper,
  "expected_outcome": what it would show if it worked
}
Rules: only extensions specific enough to be a project. Drop vague gestures
like "more work is needed." If the paper states none, return []. Max 6.
Return only JSON.

PAPER TITLE: {title}
SECTIONS: {limitations_and_future_work_text}
```

### Infer prompt (optional, capped)

```
The paper below states the extensions in STATED. Propose AT MOST 2 further
extensions that follow from its limitations but that the authors did NOT
state. Be conservative; omit anything speculative. Same JSON shape, with
"source_quote": null and an added "why_open" (your best guess at why it
wasn't done). Return only JSON, [] if nothing solid.

PAPER TITLE: {title}
SECTIONS: {limitations_and_future_work_text}
STATED: {already_lifted_ideas}
```

Keep all prompts in a `prompts/` dir as editable files, not inline strings, so you can iterate without touching logic.

## 8. Taste and meta-research scoring

This stage operationalizes empirical meta-science into rankable features. The literature it draws on:

* **Uzzi et al, Science 2013, "Atypical Combinations and Scientific Impact."** Highest-impact papers ground themselves in highly conventional combinations of prior work while injecting one or two unusual combinations. Atypicality on a conventional base predicts impact.
* **Park, Leahey, Funk, Nature 2023, "Papers and patents are becoming less disruptive over time."** Introduces the CD index distinguishing disruptive work (which redirects citations away from predecessors) from consolidating work (which extends them).
* **Si, Yang, Hashimoto 2024, "Can LLMs Generate Novel Research Ideas?"** LLM-generated research ideas are rated more novel than expert human ideas but slightly less feasible (p < 0.05), and LLM idea sets show low diversity. This is the most directly applicable finding, and the reason a feasibility filter and a diversity guard are non-negotiable.
* **Researcher craft.** Hamming on importance ("are you working on what matters?"), Sutton's Bitter Lesson (bet against scale at your peril), Olah on research debt (distillation has its own value).

### Taste profile (run config)

A short natural language description of what the user wants ("mechanistic interpretability of small language models, abstract representations, information bottleneck") plus seed phrases. Embed once. Used three ways: to score paper priority in the frontier, to drive the semantic-search channel in verification (section 6), and to weight features at ranking time. Editable in `config.py`.

### Taste judgment (pipeline stage)

After extraction and dedup, before verification, run one LLM call per idea using the taste prompt below. Results land in the `taste` table keyed by idea id. Cache by idea hash so it never re-runs. Runs on both `stated` and `inferred` ideas.

The single most important field is `feasibility`. Without it, the system produces a pile of novel-sounding but undoable extensions, which is exactly the failure mode Si et al documented. Feasibility also drives the taste gate (section 5): `infeasible` ideas skip verification entirely.

### Taste prompt (idea to scored judgment)

```
You are scoring a proposed research extension on dimensions drawn from
empirical findings about what predicts research impact. Be strict and
honest, especially on feasibility, where LLM-extracted ideas tend to be
over-optimistic.

EXTENSION (from "{source_title}"):
{idea_text}

Source paper abstract: {source_abstract}

Return only JSON:
{
  "atypicality": 0.0 to 1.0,
  "atypicality_reason": one sentence naming the fields or methods bridged,
  "feasibility": "single PhD 6mo" | "team 1yr" | "needs lab compute" | "infeasible",
  "bitter_lesson_risk": "low" | "medium" | "high",
  "disrupt_or_extend": "disrupt" | "extend" | "ambiguous",
  "importance": 0.0 to 1.0,
  "diversity_cluster": 2 to 4 word label naming the cluster of work this belongs in
}

Definitions:
- atypicality: combines fields, methods, or framings that rarely co-occur.
- bitter_lesson_risk: would a future scaling run absorb the gain?
  low = analysis or interpretability that aids understanding regardless of scale.
  medium = a specific architectural prior.
  high = hand-crafted features or rules that compute would replace.
- disrupt_or_extend: would success consolidate the source paper's framework
  (extend) or supersede its framing (disrupt)?
- importance: would an expert in this field call this a real open question,
  or a footnote?
```

### Diversity guard

After scoring, group ideas by `diversity_cluster` plus an embedding-based clustering pass. When reporting the top N leaves, force coverage across clusters rather than sampling the highest-scoring slice. Typical setting: at most 2 leaves per cluster in the top 20. This mitigates the LLM-idea mode-collapse problem.

### Honesty about limits

The findings above are statistical regularities at population scale, not causal recipes. The CD index has known measurement critiques (citation truncation bias, in particular). Atypicality predicts impact correlationally; it does not generate it. LLM judgment on "is this disruptive" will be noisy and somewhat susceptible to verbal pattern matching. Treat the taste scores as a ranking signal that combines with the structural "is it open" signal, not as ground truth — and as a *gate* only for the clearest negatives (`infeasible`), never as the final word on a borderline idea.

## 9. Human in the loop: asynchronous, non-blocking

The run is unattended and must never stall waiting for a person. The human is a reviewer of a *queue*, consulted after the run (or alongside it), never inline in the loop.

Two things get flagged `needs_review`:

1. **Dead-zone verdicts** — any idea whose verification confidence stays in the uncertain band (default 0.4–0.6) even after escalation. These are the calls the models could not make confidently, which is exactly where a human adds the most value.
2. **Top-N leaves** — the highest-ranked open/partial leaves in the final report, regardless of confidence. These are the ones you are about to act on, so they are worth a glance before you commit months to them.

Everything confident and unremarkable auto-classifies and never reaches you. In practice this puts roughly 10–15% of leaves in front of a human — only the uncertain calls and the ones that matter most.

The review surface is minimal: a CLI command (`miner review`) or the optional viewer that lists `needs_review` ideas, each shown with its text, provenance and source quote, taste judgment, lineage, and the full candidate set with each candidate's verdict and reason. The reviewer sets `human_verdict`, which overrides `status` wherever present. Because dead-zone reviews can flip an idea from `open` to `done`, a review pass can optionally re-enqueue the addressing paper to extend the graph — but this is a separate, explicit step, not part of the unattended loop.

Trade-off noted honestly: because review is async, the loop may briefly recurse down an idea that a human would later mark `done`. That is the price of running unattended, and it is cheap — at most a little wasted expansion, caught at the depth cap, and fully recorded so nothing is lost. Blocking review would prevent that waste but would kill the kick-it-off-overnight use case, which is the one we want.

## 10. Ranking and output

Score each open (and partial) leaf and sort. The score is a weighted combination, all weights editable in config:

```
score = w_open         * openness
      + w_quality      * source_paper_quality       # citations, recency
      + w_match        * topic_profile_similarity
      + w_provenance   * provenance_score            # stated > inferred
      + w_feasibility  * feasibility_score           # mapped from the categorical
      + w_atypicality  * atypicality
      + w_importance   * importance
      + w_disrupt      * disrupt_match               # 1 if matches user preference, else 0
      - w_bitter       * bitter_lesson_risk_score
```

Defaults bias toward feasible, important, atypical, author-stated, with a small positive weight on disrupt. Run the diversity guard after scoring.

Emit three artifacts:

1. `report.json`: the full graph, candidate sets, taste judgments, and ranked leaves, for programmatic use.
2. `report.md`: human readable. For each top leaf, show the idea, its provenance and source quote, its taste judgment with reasons, its lineage (seed paper to this idea, with any intermediate addressing papers), the nearest prior attempts found (from the candidate set), and why it is judged still open.
3. `review.md` (or the `miner review` CLI queue): the `needs_review` ideas awaiting a human verdict.

## 11. External services

* **arXiv API** for metadata and PDF or HTML body, and for the semantic-search channel. Be gentle, it rate limits (build backoff in from the start with tenacity).
* **Semantic Scholar Graph API** for citations, references, and paper search. Get a free API key for a higher rate limit. This is the backbone of verification. **OpenAlex** is a drop-in fallback if S2 is down.
* **Web search API** (any provider) as the noisy third candidate channel, surface-only. Google Scholar is deliberately not used (no API, blocks scrapers).
* **Embeddings**: any small embedding model. A hosted embeddings API is fine, or a local sentence-transformers model if you want zero per-call cost.
* **Anthropic API** for extraction, taste judgment, and verification. Use the batch endpoint for the verification fan-out, it is much cheaper at volume. Use prompt caching on the verification and taste templates (the instructions are identical across thousands of calls).

Every external call goes through the cache layer and a retry wrapper with exponential backoff. Treat rate limits as expected, not exceptional.

## 12. Model assignments

Models are assigned by where cost and risk actually sit. Extraction's lift is a forgiving verbatim task; taste needs nuance but runs once per idea; verification splits into a high-volume filter and a quality-critical judgment, so it spans tiers rather than sitting on one model.

```python
# config.py
FAST_MODEL     = "claude-haiku-4-5-20251001"   # extraction lift pass; verification filter (Stage B.1)
SMART_MODEL    = "claude-sonnet-4-6"           # extraction infer pass; taste; verification judge (Stage B.2); ranking
ESCALATE_MODEL = "claude-opus-4-7"             # verification escalate (Stage B.3): dead-zone / contradictory only
```

Rationale: the verification **filter** is the call volume (50 papers × ~4 ideas × ~12 candidates ≈ 2400 calls), is a narrow relevance classification, and belongs on Haiku. The verification **judge** runs only on the survivors of that filter (a fraction of the volume) and is the quality-critical decision, so it earns Sonnet. Taste and the infer pass happen once per idea, need nuance, and are low volume — Sonnet pays for itself. Opus is reserved for re-judging the dead-zone and contradictory cases, where a wrong verdict is the expensive silent error.

Keep the *roles* in code and the *model ids* in `config`, so swapping a model is a one-line change. (The current `config` file still uses the older names `EXTRACT_MODEL` / `VERIFY_MODEL` / `ESCALATE_MODEL`; align it to these three role names, since extraction and verification now each span two tiers.)

Estimated cost per run (50 seed papers, depth 3, batch + prompt caching enabled, judge on Sonnet): roughly $7–10. Without batch and caching, more like $20. Wrap calls in a small `llm.py` with token accounting that writes to the `runs` table.

## 13. Tech stack and project structure

Python. SQLite + sqlite-vec. httpx + tenacity. anthropic SDK. pydantic for the idea, taste, candidate, and verdict schemas (so the LLM JSON is validated, not trusted). typer for the CLI. uv for env and deps. Optional: a tiny textual or streamlit viewer to browse the graph, the frontier, and the review queue live.

```
research_miner/
  config.py            # run config dataclass, budgets, thresholds, taste profile, model ids, weights
  db.py                # schema, migrations, connection, vec setup
  models.py            # pydantic: Idea, Taste, Candidate, Verdict
  clients/
    arxiv.py
    semantic_scholar.py
    openalex.py        # fallback for citations/search
    websearch.py       # noisy candidate channel, surface-only
    embeddings.py
    llm.py             # anthropic wrapper, single + batch, prompt caching, tiered models, token accounting
    cache.py           # check-then-fetch decorator used by all clients
  pipeline/
    ingest.py          # fetch + persist + enqueue a paper
    extract.py         # paper -> ideas (lift pass + infer pass, provenance-tagged)
    dedup.py           # idea and paper similarity checks
    taste.py           # idea -> taste judgment, plus the taste gate
    verify.py          # candidate gathering (3 channels) + tiered judgment + escalation
    frontier.py        # priority queue over the frontier table
    run.py             # the main loop in section 5
  review.py            # list/resolve the needs_review queue (async, non-blocking)
  prompts/
    lift.txt
    infer.txt
    taste.txt
    verify.txt
  rank.py
  report.py
  cli.py               # `miner run --seeds ... --topic ... --max-depth 3`
                       # `miner review`  (work the review queue)
  data/miner.db
  cache/
```

## 14. Build plan (phased, so each piece is verifiable)

Hand these to Claude Code in order. Each phase ends in something you can run and check.

1. **Foundations.** Schema in `db.py`, pydantic models, the cache decorator, the arXiv + S2 clients (OpenAlex fallback), and the `llm.py` wrapper with token accounting. Acceptance: fetch one paper by id, fetch its citers, everything lands in cache and `papers`.
2. **Extraction.** `extract.py` plus the lift and infer prompts. Acceptance: given one paper, print a clean validated list of structured ideas, each tagged `stated` (with source quote) or `inferred`.
3. **Taste judgment.** `taste.py` plus the prompt and the gate. Acceptance: for one paper's ideas, the `taste` table populated with all fields, scores look reasonable, and `infeasible` ideas are correctly marked to skip verification.
4. **Verification on one idea.** Three-channel candidate gathering (citation + semantic + web), the filter/judge/escalate tiers, aggregation. Acceptance: for one idea, print the verdict with every candidate considered, its source channel, the model that judged it, and the reason — including a case that lands in the dead zone and gets escalated.
5. **The loop, single threaded.** Frontier table, best-first pop, dedup, taste gate, depth cap, budget guards, `needs_review` flagging. Acceptance: run from 2 seed papers to depth 2, watch it terminate cleanly with a populated graph, no duplicate expansions, and a populated review queue — without ever blocking.
6. **Review, ranking, diversity, and report.** `review.py`, `rank.py`, `report.py`. Acceptance: work the review queue from the CLI and override a verdict; produce a readable `report.md` of ranked open leaves with lineage, taste reasons, and prior attempts, with cluster coverage enforced.
7. **Hardening.** Batch the verification calls, prompt caching on the verification and taste templates, concurrency on ingestion, prove resumability by killing the process mid run and restarting (it should pick up from the frontier with no lost work or repeated spend).

## 15. Things to get right (the gotchas)

* **Feasibility is the most important taste field.** Si et al established that LLM-generated research ideas are systematically more novel but less feasible than human expert ideas. The taste judgment must be strict here, it gates verification, and the ranking must weight it heavily. Skip it and you get a pile of unbuildable cleverness.
* **Diversity guard is not cosmetic.** LLM idea sets mode-collapse. Without forcing cluster coverage in the top N, the report will be three variations of the same idea.
* **Dedup is not optional.** Skip it and the recursion balloons and repeats. Build it in phase 5, not later.
* **Cache before you optimize.** Every external call cached and idempotent from day one, otherwise iterating on prompts gets expensive and slow.
* **Verification false negatives are the main failure mode.** The semantic channel and the escalate tier exist to fight them. Store every candidate set (the `candidates` table) so you can re-judge with an improved prompt or stronger model offline, without refetching. Tune strictness here more than anywhere else.
* **Trust extraction by provenance.** A `stated` extension with a source quote is solid; an `inferred` one is a hypothesis. Never let `why_open` (always a guess) drive a decision.
* **Search surfaces, it does not decide.** Especially the web channel. A candidate is an input to judgment, never a verdict.
* **Frontier state in the DB, not in memory.** This single choice is what makes the whole thing resumable.
* **Review is async by design.** The loop must never block on a human. The cost is a little possibly-wasted expansion; the payoff is a system that runs unattended end to end.
* **Cap depth low.** Signal degrades fast below the seed papers. Depth 3 finds the interesting frontier; deeper mostly finds noise.
* **Taste scores are noisy signals, not truth.** The CD index has known measurement critiques. Atypicality predicts impact correlationally. LLM judgment is approximate. Use these as ranking inputs and as a gate only for the clearest negatives — never as gates on borderline ideas.
* **The leaves are the product.** Everything else can be approximate. Spend the engineering care on extraction provenance, taste honesty, and verification strictness, because a wrong "open" verdict sends you to work on something already solved, a wrong "done" verdict buries a real opportunity, and a wrong feasibility score sends you to chase a beautiful unbuildable mirage.
