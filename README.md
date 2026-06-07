# Research Frontier Miner

Mines recent papers in interpretability, alignment, RL, and small language
models for **open research leaves**: concrete extensions that a paper proposed
(or that follow naturally from its limitations), that nobody has done yet (per
the citation graph + semantic search), and that score well on a taste model
grounded in empirical meta-science (Uzzi 2013, Park/Leahey/Funk 2023,
Si/Yang/Hashimoto 2024).

It also **synthesises** cross-paper combinations the original authors never
proposed — feasible, atypical bridges across different lines of work, which
is the Uzzi atypical-combinations result run as a *generation* step.

A 5-seed run on $3 took 34 minutes wall-clock (with concurrent batch mode)
and surfaced 109 ranked open leaves, 53 of them synthesised cross-paper
ideas. Top result was a novel mech-interp × alignment bridge: "Investigate
whether DPO fine-tuning suppresses or amplifies induction heads, and design
a preference-alignment objective that explicitly targets them" — clean open
frontier, no prior attempts found.

## What you need

- Python 3.13 (or 3.11+, untested below 3.13)
- [`uv`](https://docs.astral.sh/uv/) for env + dependency management
- An [Anthropic API key](https://console.anthropic.com/) (required)
- A [Semantic Scholar API key](https://www.semanticscholar.org/product/api) (free, strongly recommended)
- An OpenAI key OR a willingness to download a ~90 MB embedding model locally
- Optionally, a Voyage AI key if you prefer their embedder

## Quickstart

```bash
git clone <this repo>
cd <this repo>
uv venv --python 3.13
uv pip install -e '.[openai-embed,viz]'   # or .[local-embed,viz] for zero-key embeddings
cp .env.example .env
# edit .env: paste your ANTHROPIC_API_KEY, S2_API_KEY, OPENAI_API_KEY
miner initdb
miner run --seeds 2301.05217,2209.11895 --max-dollars 0.5
miner graph && open data/graph.html
```

That last command opens an interactive node graph in your browser: orange
squares are seed papers, circles/diamonds/stars are stated/inferred/synthesised
ideas, green/gold/red is open/partial/done, red edges are "addresses", blue
edges are synthesis lineage. Click any node for full details with arXiv links.

## Three execution modes

The same code path runs in three shapes — pick the one matching your patience
and budget. The mode prints in the startup line.

| mode | command flags | per paper | full $3 run |
|---|---|---|---|
| **sync** (default, full API price) | `miner run --seeds ...` | ~3–5 min, ~$0.50 | ~5–7 hr |
| **batch** (Anthropic batch API, 50% off) | `--batch` | ~20 min, ~$0.25 | ~5–7 hr |
| **batch + concurrent** | `--batch --paper-workers 4` | ~20 min × N parallel | **~30–40 min** |

Concurrent batch is the right choice for anything more than a couple of
seeds. It overlaps each paper's filter/judge/escalate batches on Anthropic's
side, dropping wall-clock by roughly the worker count.

Env-var equivalents: `MINER_USE_BATCH=1`, `MINER_PAPER_WORKERS=4`.

## CLI surface

```
miner initdb                          create the database
miner run --seeds X,Y,Z [...]         best-first recursion from seed papers
miner run --resume                    pick up an aborted/incomplete run
miner report                          regenerate report.md + report.json
miner graph                           regenerate data/graph.html (standalone)
miner ui                              launch the Streamlit browser
miner review                          list ⚑ needs-review leaves
miner review --resolve <id> --verdict open|partial|done
miner extract / taste / verify <paper_id>    single-paper diagnostics
miner fetch <paper_id> [--citers]            fetch + cache a paper
```

Each `miner run` writes:

- `report.md` — top 20 leaves with taste, lineage, source quote, prior attempts
- `report.json` — full ranked-leaves structure for programmatic use
- `data/graph.html` — standalone interactive graph (no server, opens offline)
- `data/graph.json` — full graph dump for downstream tooling
- `data/miner.db` — SQLite holding the entire run (papers, ideas, edges, runs)

## Run budgets

Roughly, with `--batch --paper-workers 4`:

| budget | papers expanded | wall-clock | what you get |
|---|---|---|---|
| `$0.50` | ~2 | ~15 min | pilot — confirms output quality on your topic |
| `$3` | ~15 | ~35 min | full run — produces ~100 ranked leaves |
| `$10` | ~40 | ~1.5 hr | deep frontier — depth 3+ recursion |

`max_wall_seconds` (default 6 h) and `max_dollars` (default $25) are the
hard guards. Resume any interrupted run with `miner run --resume`.

## Configuration

All overridable via env vars or CLI flags. Important ones:

| env var | CLI | default |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | required |
| `S2_API_KEY` | — | recommended (free; raises rate limit) |
| `OPENAI_API_KEY` | — | required if `MINER_EMBED_PROVIDER=openai` |
| `MINER_EMBED_PROVIDER` | — | `local` \| `openai` \| `voyage` |
| `MINER_EMBED_MODEL` | — | matches provider; e.g. `text-embedding-3-small` |
| `MINER_USE_BATCH` | `--batch` | `0` |
| `MINER_PAPER_WORKERS` | `--paper-workers` | `4` (only used with batch) |
| `MINER_FAST_MODEL` | — | `claude-haiku-4-5-...` (filter tier) |
| `MINER_SMART_MODEL` | — | `claude-sonnet-4-6` (judge tier) |
| `MINER_ESCALATE_MODEL` | — | `claude-opus-4-7` (dead-zone re-judge) |
| `MINER_MAILTO` | — | your email (for OpenAlex politeness pool) |

See [`.env.example`](.env.example) for the full list.

## Architecture, briefly

Five layers of state in one SQLite file:

1. **Knowledge graph**: `papers`, `ideas`, `edges`, `taste`, `candidates`
2. **Frontier queue**: `frontier` table; pop highest-priority pending
3. **Cache**: every external call (arXiv, S2, embeddings, web) cached by key
4. **Dedup index**: idea embeddings; cosine threshold prevents recursion loops
5. **Run metadata**: `runs` table; budgets, spend, notes

The control loop is best-first graph search over papers and ideas: pop a
paper, extract its stated extensions + infer a couple + synthesise a few
cross-paper combinations, taste-gate the obvious junk, verify the rest in
three Anthropic batches (filter → judge → escalate), enqueue addressing
papers from `done` verdicts, repeat until the frontier empties or a budget
guard trips.

Under `--batch --paper-workers N` the loop runs N papers concurrently;
their batches process in parallel on Anthropic's side.

Full design rationale in [`spec.md`](spec.md). Engineering history with
post-mortems on the sync-path bugs we hit in [`docs/session-log.md`](docs/session-log.md).

## Acknowledgments

- Uzzi, Mukherjee, Stringer, Jones, *Science* 2013 — Atypical Combinations and Scientific Impact
- Park, Leahey, Funk, *Nature* 2023 — Papers and patents are becoming less disruptive over time
- Si, Yang, Hashimoto 2024 — Can LLMs Generate Novel Research Ideas?
- Hamming on what matters; Sutton's Bitter Lesson; Olah on research debt

## License

MIT — see [LICENSE](LICENSE).
