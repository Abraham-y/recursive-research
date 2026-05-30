"""Run configuration: budgets, thresholds, taste profile, model ids, weights.

Keep model *roles* referenced in code and the concrete model *ids* here, so
swapping a model is a one-line change (spec section 12).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json
import os

# --- Model assignments (spec section 12) ---------------------------------
# Roles in code, ids here. Override per-process with env vars if you like.
FAST_MODEL = os.environ.get("MINER_FAST_MODEL", "claude-haiku-4-5-20251001")
SMART_MODEL = os.environ.get("MINER_SMART_MODEL", "claude-sonnet-4-6")
ESCALATE_MODEL = os.environ.get("MINER_ESCALATE_MODEL", "claude-opus-4-7")


@dataclass
class RankWeights:
    """Editable weights for the final leaf score (spec section 10)."""

    open: float = 1.0
    quality: float = 0.5
    match: float = 1.0
    provenance: float = 0.5
    feasibility: float = 1.2
    atypicality: float = 0.8
    importance: float = 1.0
    disrupt: float = 0.3
    bitter: float = 0.6  # subtracted


@dataclass
class Config:
    """Everything one run needs. A JSON snapshot is stored in runs.config."""

    # Taste profile (spec section 8): natural-language description + seed phrases.
    topic: str = "mechanistic interpretability of small language models"
    seed_phrases: list[str] = field(
        default_factory=lambda: [
            "abstract representations",
            "information bottleneck",
            "sparse autoencoders",
        ]
    )

    # Recursion (spec section 5). None = unbounded: recurse until the frontier
    # empties (i.e. until ideas stop coming back `done`). Budget guards below
    # are then the only backstop against a runaway/expensive run.
    max_depth: Optional[int] = None
    max_nodes: Optional[int] = None

    # Budget guards — the real safety rails when depth/nodes are unbounded.
    max_tokens: int = 50_000_000
    max_dollars: float = 25.0
    max_wall_seconds: int = 6 * 60 * 60

    # Verification (spec section 6).
    candidate_k: int = 18  # candidates kept per idea after union+dedupe
    citers_after_source_only: bool = True
    enable_web_channel: bool = False  # noisy third tier, off by default
    judge_workers: int = 4  # concurrent candidate judgments (LLM-bound; sync path only)

    # Batch path (spec section 7d). When on, verify_idea submits filter/judge/
    # escalate as Anthropic batch jobs instead of live calls. 50% cheaper, no
    # ThreadPool concurrency on the judging side, no live-call SSL surface.
    use_batch: bool = os.environ.get("MINER_USE_BATCH", "0") not in ("0", "", "false", "False")
    batch_poll_seconds: int = 20
    batch_max_wait_seconds: int = 1800  # 30 min ceiling per batch round
    # Per-paper watchdog must rise when batches are in flight (legitimate waits).
    paper_watchdog_seconds: int = 600

    # Cross-paper concurrency (Stage 2). When > 1 AND use_batch is on, multiple
    # papers' batches are in flight simultaneously — wall-clock for a full run
    # drops from sequential paper-time to ~max(per-paper times). 1 = sequential.
    paper_workers: int = int(os.environ.get("MINER_PAPER_WORKERS", "4"))

    # Synthesis: combine papers to propose novel cross-paper extensions (spec §8,
    # Uzzi atypical combinations). Both nearest-neighbor and cross-cluster pairs.
    enable_synthesis: bool = True
    synth_nearest_k: int = 2        # most-similar partner papers (incremental combos)
    synth_crosscluster_k: int = 2   # mid-similarity partners (atypical combos)
    synth_ideas_per_pair: int = 1
    synth_nearest_min: float = 0.55   # nearest band: sim >= this (excluding near-dupes)
    synth_cross_low: float = 0.30     # cross-cluster band: synth_cross_low..synth_cross_high
    synth_cross_high: float = 0.50
    synth_dup_ceiling: float = 0.95   # ignore partners this similar (basically the same paper)

    # Confidence bands.
    addresses_confidence: float = 0.7  # >= this -> a `done` verdict stands
    dead_zone_low: float = 0.4
    dead_zone_high: float = 0.6

    # Dedup (spec section 4, layer 4).
    dup_idea_threshold: float = 0.90  # cosine sim above which ideas are duplicates
    dup_paper_threshold: float = 0.97

    # Taste gate (spec section 5): conservative — only drop obvious junk.
    taste_floor_importance: float = 0.15
    drop_infeasible: bool = True
    infer_pass_enabled: bool = True
    max_inferred_ideas: int = 2
    max_ideas_per_paper: int = 6

    # Diversity guard (spec section 8).
    max_leaves_per_cluster: int = 2
    report_top_n: int = 20

    # Embeddings.
    embed_provider: str = os.environ.get("MINER_EMBED_PROVIDER", "local")  # local | voyage | openai
    embed_model: str = os.environ.get("MINER_EMBED_MODEL", "all-MiniLM-L6-v2")
    embed_dim: int = 0  # auto-derived from embed_model in __post_init__

    weights: RankWeights = field(default_factory=RankWeights)

    # Paths.
    db_path: str = "data/miner.db"
    cache_dir: str = "cache"

    # Known embedding dimensions, so embed_dim stays correct across providers.
    _KNOWN_DIMS = {
        "all-MiniLM-L6-v2": 384,
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "voyage-3.5": 1024,
        "voyage-3": 1024,
    }

    def __post_init__(self):
        if not self.embed_dim:
            self.embed_dim = self._KNOWN_DIMS.get(self.embed_model, 1536)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, blob: str) -> "Config":
        data = json.loads(blob)
        w = data.pop("weights", {})
        cfg = cls(**data)
        cfg.weights = RankWeights(**w)
        return cfg
