# Research Frontier Miner: Design Spec

A build brief for an agent that mines recent papers (mech interp, interpretability, alignment, RL), extracts their proposed extensions, recursively checks whether anyone has done them, scores them against empirical findings about what predicts research impact, and surfaces a ranked list of open problems nobody has tackled yet.

This document is written to be handed to a coding agent (Claude Code). It is opinionated on purpose. Where a choice exists, it picks one so the builder is not paralyzed, and notes the alternative in a sentence.

---

## 1. What we are building

A system that takes a handful of seed papers and produces a ranked list of **open research leaves**: concrete extensions that a paper proposed (or that follow naturally from its limitations), that as far as the citation graph and semantic search can tell nobody has done yet, and that score well on a taste judgment grounded in empirical meta-science.

Two core insights that make this tractable:

1. **"Has someone done extension X" is best answered by the citation graph, not by blind web search.** The set of papers that cite the source paper, filtered to those that are semantically close to the extension idea and judged by an LLM, gives a high signal answer. Web search is a noisy fallback, not the primary tool.
2. **"Is extension X worth doing" benefits from operationalizing the science-of-science literature.** Uzzi et al on atypical combinations, Park/Leahey/Funk on disruption, and Si/Yang/Hashimoto on LLM idea feasibility all give rankable features. Treat these as noisy signals, not truth, and combine them with the openness verdict.

## 2. The mental model

Treat the whole thing as a best-first graph search.

* **Nodes** are of two kinds: `paper` nodes and `idea` nodes. An idea node is a single proposed extension belonging to one paper.
* **Edges** encode relationships: a paper `cites` another, a paper `addresses` an idea, a paper `extends` another, an idea is a `duplicate_of` another idea.
* **The frontier** is the queue of nodes still to expand.
* **Leaves** are idea nodes that came back `open` after verification, scored by taste. These are the product. Everything else is scaffolding to find and rank them.

The recursion: expand a paper, get its ideas, judge each idea on taste, verify each idea against the citation graph. If an idea is `done` by some paper Y, push Y onto the frontier (depth + 1) and expand it later. If an idea is `open`, record it as a leaf and rank it. Stop at a depth cap or a budget cap, whichever comes first.

## 3. System overview

```
seed papers
   |
   v
[ingest]  fetch metadata + full text, cache everything
   |
   v
[extract] LLM reads Limitations + Future Work, emits structured idea objects
   |
   v
[dedup]   collapse ideas that are semantically identical to ones already seen
   |
   v
[taste]   LLM scores each idea on atypicality, feasibility, importance,
          bitter-lesson risk, disrupt vs extend, diversity cluster
   |
   v
[verify]  for each new idea: pull citing papers + semantic neighbors,
          LLM judges done / partial / open per candidate, aggregate a verdict
   |
   +---- done    -> create `addresses` edge, enqueue the addressing paper (depth+1)
   +---- partial -> record as weak leaf
   +---- open    -> record as strong leaf
   |
   v
[frontier] best-first queue with visited set, depth cap, budget guard
   |
   v
[rank + report]  score open leaves (openness + taste + topic match),
                 enforce diversity, write JSON + Markdown report
```

Single control loop drives this. State lives in one database so the run is resumable and idempotent.

## 4. Memory: how state is maintained

"Memory" here is not one thing, it is five layers, and they are what let the system recurse without looping forever, resume after a crash, and avoid paying twice for the same API call.

### Layer 1: The knowledge graph (long-term substantive memory)

Everything the system has ever learned: papers, ideas, taste judgments, and the edges between them. This is the durable record. Use **SQLite** (single file, trivially resumable, perfect for a coding agent to build and for you to inspect with any SQL browser). Add the **sqlite-vec** extension for vector columns so embeddings live in the same file. If it ever outgrows this, the same schema ports to Postgres + pgvector with no logic change.

### Layer 2: The frontier queue (working memory)

What is left to do, with explicit state per item so a killed process resumes exactly where it stopped. This is a table, not an in-memory list, precisely so it survives restarts.

### Layer 3: The cache (idempotency memory)

Raw responses from arXiv, Semantic Scholar, and any web fetch, keyed by a stable id. Before any external call, check the cache. This makes reruns nearly free and means a crash never loses fetched data.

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
  text          TEXT NOT NULL,           -- the extension stated plainly
  structured    TEXT,                    -- JSON: {mechanism, proposed_change, expected_outcome, why_open}
  embedding     BLOB,
  status        TEXT,                    -- open | partial | done | pending
  confidence    REAL,                    -- 0..1 on the status verdict
  depth         INTEGER NOT NULL,
  created_at    TEXT,
  run_id        TEXT
);

CREATE TABLE taste (
  idea_id            TEXT PRIMARY KEY REFERENCES ideas(id),
  atypicality        REAL,               -- 0..1, atypical combination of fields/methods
  atypicality_reason TEXT,               -- one sentence naming what is bridged
  feasibility        TEXT,               -- "single PhD 6mo" | "team 1yr" | "needs lab compute" | "infeasible"
  bitter_lesson_risk TEXT,               -- "low" | "medium" | "high"
  disrupt_or_extend  TEXT,               -- "disrupt" | "extend" | "ambiguous"
  importance         REAL,               -- 0..1, expert view of "is this a real open question"
  diversity_cluster  TEXT,               -- short label
  judged_at          TEXT,
  judge_model        TEXT
);

CREATE TABLE edges (
  src           TEXT NOT NULL,           -- paper id or idea id
  dst           TEXT NOT NULL,
  type          TEXT NOT NULL,           -- cites | addresses | extends | duplicate_of
  evidence      TEXT,                    -- short LLM justification or citation context
  created_at    TEXT,
  PRIMARY KEY (src, dst, type)
);

CREATE TABLE frontier (
  id            TEXT PRIMARY KEY,
  node_type     TEXT NOT NULL,           -- paper
  node_id       TEXT NOT NULL,
  depth         INTEGER NOT NULL,
  priority      REAL NOT NULL,           -- higher expands first
  state         TEXT NOT NULL,           -- pending | active | done | failed
  parent_idea   TEXT,                    -- the idea that led here, for lineage
  created_at    TEXT,
  updated_at    TEXT
);

CREATE TABLE cache (
  source        TEXT NOT NULL,           -- arxiv | s2 | web | embed
  key           TEXT NOT NULL,
  payload       TEXT NOT NULL,           -- JSON
  fetched_at    TEXT,
  PRIMARY KEY (source, key)
);

CREATE TABLE runs (
  id            TEXT PRIMARY KEY,
  config        TEXT,                    -- JSON snapshot of the run config
  started_at    TEXT,
  finished_at   TEXT,
  status        TEXT,                    -- running | done | aborted
  tokens_used   INTEGER,
  notes         TEXT
);
```

## 5. How it functions: the control loop

Best-first, not breadth-first, so the most promising lines get explored before the budget runs out. Single threaded first; add concurrency only once it is correct.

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

        ideas = extract_ideas(paper)                  # LLM, structured output
        for idea in ideas:
            if is_duplicate_idea(idea):               # embedding dedup, layer 4
                link_duplicate(idea)
                continue
            persist_idea(idea)
            taste = judge_taste(idea, paper)          # see section 8
            persist_taste(idea.id, taste)
            verdict = verify_idea(idea, paper)        # see section 6
            set_status(idea, verdict)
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

        mark_done(item)
    finish_run(run_id)
    return rank_and_report(run_id, config)
```

### Termination and budget

The loop ends when the frontier empties or any guard trips. Guards, all in config:

* `max_depth` (3 is usually plenty; recursion gets noisy below the seed by depth 4)
* `max_nodes` (hard cap on papers expanded)
* `max_tokens` and a dollar estimate
* `max_wall_seconds`

Priority for a paper node is a score: recency, citation count, and semantic relevance to the run's topic profile (see section 8). This focuses spend on the lines you care about.

## 6. Verification: the hard part, done honestly

Deciding whether an idea is already solved is the most error prone step. Do it in two stages and store the evidence so you can audit false negatives.

**Stage A, gather candidates.** For an idea belonging to paper P:

1. Pull the papers that **cite P** from Semantic Scholar (these are the people most likely to have built on it), keep those published after P.
2. Run a **semantic search** of the idea text against a paper index (arXiv API search + embeddings over results) to catch work that solved it without citing P.
3. Union the two, dedupe, keep the top k (say 15) by relevance to the idea embedding.

**Stage B, judge each candidate with an LLM.** For each candidate, ask Claude: does this paper address this specific extension? Return `addresses | partial | unrelated`, a confidence, and a one sentence reason with a quote or section pointer. Batch these calls (Anthropic batch API) to cut cost.

**Aggregate.** Any high confidence `addresses` makes the idea `done` and the candidate becomes a new node. Only `partial` hits make it `partial` (a weak leaf, still interesting, means the area is live but incomplete). Nothing relevant makes it `open` (a strong leaf). Persist the full candidate set as provenance on the idea so you can re-judge later with a better prompt without refetching.

This stage is where quality lives. Budget more tokens here than anywhere else.

## 7. The prompts that determine quality

Three prompts. Keep them in a `prompts/` dir as editable files, not inline strings, so you can iterate without touching logic.

### Extraction prompt (paper to ideas)

```
You are mining a research paper for concrete, testable extensions.
Read only the Limitations, Discussion, and Future Work content below.
Emit a JSON array. Each element:
{
  "text": one sentence stating the extension plainly,
  "mechanism": what technique or change it involves,
  "proposed_change": what is different from the current paper,
  "expected_outcome": what it would show if it worked,
  "why_open": why the authors did not do it (compute, scope, unknown, etc.)
}
Rules: only include extensions specific enough to be a project. Drop vague
gestures like "more work is needed." Maximum 6 ideas. Return only JSON.

PAPER TITLE: {title}
SECTIONS: {limitations_and_future_work_text}
```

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

### Verification prompt (idea vs candidate)

```
EXTENSION IDEA (from paper "{source_title}"):
{idea_text}

CANDIDATE PAPER:
title: {cand_title}
abstract: {cand_abstract}

Does the candidate paper substantially do what the extension proposes?
Return only JSON:
{ "verdict": "addresses" | "partial" | "unrelated",
  "confidence": 0.0 to 1.0,
  "reason": one sentence, cite the part of the abstract that supports it }
Be strict. "Related topic" is not "addresses." Partial means it does some
but leaves the core of the extension open.
```

## 8. Taste and meta-research scoring

This stage operationalizes empirical meta-science into rankable features. The literature it draws on:

* **Uzzi et al, Science 2013, "Atypical Combinations and Scientific Impact."** Highest-impact papers ground themselves in highly conventional combinations of prior work while injecting one or two unusual combinations. Atypicality on a conventional base predicts impact.
* **Park, Leahey, Funk, Nature 2023, "Papers and patents are becoming less disruptive over time."** Introduces the CD index distinguishing disruptive work (which redirects citations away from predecessors) from consolidating work (which extends them).
* **Si, Yang, Hashimoto 2024, "Can LLMs Generate Novel Research Ideas?"** LLM-generated research ideas are rated more novel than expert human ideas but slightly less feasible (p < 0.05), and LLM idea sets show low diversity. This is the most directly applicable finding, and the reason a feasibility filter and a diversity guard are non-negotiable.
* **Researcher craft.** Hamming on importance ("are you working on what matters?"), Sutton's Bitter Lesson (bet against scale at your peril), Olah on research debt (distillation has its own value).

### Taste profile (run config)

A short natural language description of what the user wants ("mechanistic interpretability of small language models, abstract representations, information bottleneck") plus seed phrases. Embed once. Used to score paper priority in the frontier and to weight features at ranking time. Editable in `config.py`.

### Taste judgment (new pipeline stage)

After extraction and dedup, before verification, run one LLM call per idea using the taste prompt in section 7. Results land in the `taste` table keyed by idea id. Cache by idea hash so it never re-runs.

The single most important field is `feasibility`. Without this filter, the system will produce a pile of novel-sounding but undoable extensions, which is exactly the failure mode Si et al documented.

### Diversity guard

After scoring, group ideas by `diversity_cluster` plus an embedding-based clustering pass. When reporting the top N leaves, force coverage across clusters rather than sampling the highest-scoring slice. Typical setting: at most 2 leaves per cluster in the top 20. This mitigates the LLM-idea-mode-collapse problem.

### Honesty about limits

The findings above are statistical regularities at population scale, not causal recipes. The CD index has known measurement critiques (citation truncation bias, in particular). Atypicality predicts impact correlationally; it does not generate it. LLM judgment on "is this disruptive" will be noisy and somewhat susceptible to verbal pattern matching. Treat the taste scores as a ranking signal that combines with the structural "is it open" signal, not as ground truth.

## 9. Ranking and output

Score each open (and partial) leaf and sort. The score is a weighted combination, all weights editable in config:

```
score = w_open         * openness
      + w_quality      * source_paper_quality       # citations, recency
      + w_match        * topic_profile_similarity
      + w_feasibility  * feasibility_score          # mapped from the categorical
      + w_atypicality  * atypicality
      + w_importance   * importance
      + w_disrupt      * disrupt_match              # 1 if matches user preference, else 0
      - w_bitter       * bitter_lesson_risk_score
```

Defaults bias toward feasible, important, atypical, with a small positive weight on disrupt. Run the diversity guard after scoring.

Emit two artifacts:

1. `report.json`: the full graph and ranked leaves, for programmatic use.
2. `report.md`: human readable. For each top leaf, show the idea, its taste judgment with reasons, its lineage (seed paper to this idea, with any intermediate addressing papers), the nearest prior attempts found, and why it is judged still open.

## 10. External services and model selection

### Services

* **arXiv API** for metadata and PDF or HTML body. Be gentle, it rate limits (build backoff in from the start with tenacity).
* **Semantic Scholar Graph API** for citations and references. Get a free API key for a higher rate limit. This is the backbone of verification. OpenAlex is a drop-in fallback if S2 is down.
* **Embeddings**: any small embedding model. A hosted embeddings API is fine, or a local sentence-transformers model if you want zero per-call cost.
* **Anthropic API** for extraction, taste judgment, and verification. Use the batch endpoint for the verification fan-out, it is much cheaper at volume. Use prompt caching on the verification template (the instructions are identical across thousands of calls).

Every external call goes through the cache layer and a retry wrapper with exponential backoff. Treat rate limits as expected, not exceptional.

### Models per stage

Three Claude models, picked for cost-to-quality fit at each stage:

```python
# config.py
EXTRACT_MODEL  = "claude-sonnet-4-6"             # paper to ideas, needs judgment
TASTE_MODEL    = "claude-sonnet-4-6"             # idea to scored judgment, needs nuance
VERIFY_MODEL   = "claude-haiku-4-5-20251001"    # idea vs candidate, narrow classification
ESCALATE_MODEL = "claude-opus-4-7"               # re-judge on low-confidence verification only
```

Rationale: verification dominates volume by 10x to 100x (50 papers x 4 ideas x ~12 candidates = ~2400 calls per run) and is a narrow classification, so Haiku is right. Extraction and taste happen once per paper and idea respectively, need more nuance, and are low volume, so Sonnet pays for itself. Opus is reserved for re-judging cases where verification confidence is low or candidates split.

Estimated cost per run (50 seed papers, depth 3, with batch + prompt caching enabled): roughly $5 to $7. Without batch and caching, more like $15.

Use the Anthropic SDK directly. Wrap calls in a small `llm.py` with token accounting that writes to the `runs` table.

## 11. Tech stack and project structure

Python. SQLite + sqlite-vec. httpx + tenacity. anthropic SDK. pydantic for the idea, taste, and verdict schemas (so the LLM JSON is validated, not trusted). typer for the CLI. uv for env and deps. Optional: a tiny textual or streamlit viewer to browse the graph and the frontier live.

```
research_miner/
  config.py            # run config dataclass, budgets, thresholds, taste profile, model strings
  db.py                # schema, migrations, connection, vec setup
  models.py            # pydantic: Idea, Taste, Verdict, Candidate
  clients/
    arxiv.py
    semantic_scholar.py
    embeddings.py
    llm.py             # anthropic wrapper, single + batch, prompt caching, token accounting
    cache.py           # check-then-fetch decorator used by all clients
  pipeline/
    ingest.py          # fetch + persist + enqueue a paper
    extract.py         # paper -> ideas
    dedup.py           # idea and paper similarity checks
    taste.py           # idea -> taste judgment
    verify.py          # candidate gathering + LLM judgment + aggregation
    frontier.py        # priority queue over the frontier table
    run.py             # the main loop in section 5
  prompts/
    extract.txt
    taste.txt
    verify.txt
  rank.py
  report.py
  cli.py               # `miner run --seeds ... --topic ... --max-depth 3`
  data/miner.db
  cache/
```

## 12. Build plan (phased, so each piece is verifiable)

Hand these to Claude Code in order. Each phase ends in something you can run and check.

1. **Foundations.** Schema in `db.py`, pydantic models, the cache decorator, and the arXiv + S2 clients. Acceptance: fetch one paper by id, fetch its citers, everything lands in cache and `papers`.
2. **Extraction.** `extract.py` plus the prompt, plus the `llm.py` wrapper with token accounting. Acceptance: given one paper, print a clean validated list of structured ideas.
3. **Taste judgment.** `taste.py` plus the prompt. Acceptance: for one paper's ideas, the `taste` table populated with all fields, scores look reasonable.
4. **Verification on one idea.** Candidate gathering from citers + semantic neighbors, the judgment prompt, aggregation. Acceptance: for one idea, print the verdict with the candidates considered and reasons.
5. **The loop, single threaded.** Frontier table, best-first pop, dedup, depth cap, budget guards. Acceptance: run from 2 seed papers to depth 2, watch it terminate cleanly, populated graph, no duplicate expansions.
6. **Ranking, diversity guard, and report.** `rank.py` and `report.py`. Acceptance: a readable `report.md` of ranked open leaves with lineage and taste reasons, with cluster coverage enforced.
7. **Hardening.** Batch the verification calls, prompt caching on the verification template, concurrency on ingestion, prove resumability by killing the process mid run and restarting (it should pick up from the frontier with no lost work or repeated spend).

## 13. Things to get right (the gotchas)

* **Feasibility is the most important field.** Si et al established that LLM-generated research ideas are systematically more novel but less feasible than human expert ideas. The taste judgment must be strict here, and the ranking must weight it heavily. Skip this and you get a pile of unbuildable cleverness.
* **Diversity guard is not cosmetic.** LLM idea sets mode-collapse. Without forcing cluster coverage in the top N, the report will be three variations of the same idea.
* **Dedup is not optional.** Skip it and the recursion balloons and repeats. Build it in phase 5, not later.
* **Cache before you optimize.** Every external call cached and idempotent from day one, otherwise iterating on prompts gets expensive and slow.
* **Verification false negatives are the main failure mode.** Store every candidate set so you can re-judge with an improved prompt offline, without refetching. Tune the strictness here more than anywhere else.
* **Frontier state in the DB, not in memory.** This single choice is what makes the whole thing resumable.
* **Cap depth low.** Signal degrades fast below the seed papers. Depth 3 finds the interesting frontier; deeper mostly finds noise.
* **Taste scores are noisy signals, not truth.** The CD index has known measurement critiques. Atypicality predicts impact correlationally. LLM judgment is approximate. Use these as ranking inputs, never as gates.
* **The leaves are the product.** Everything else can be approximate. Spend the engineering care on extraction quality, taste honesty, and verification strictness, because a wrong "open" verdict sends you to work on something already solved, a wrong "done" verdict buries a real opportunity, and a wrong feasibility score sends you to chase a beautiful unbuildable mirage.