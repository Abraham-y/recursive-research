"""Verification: has someone already done this extension? (spec section 6)

Three candidate channels (citation, semantic, noisy web), then a three-tier
judgment: a cheap relevance FILTER, a strong JUDGE on survivors, and an
ESCALATE re-judge on dead-zone/contradictory calls. Aggregate to one verdict,
flag the genuinely uncertain ones for async human review.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .. import config as cfg_mod, prompts, store
from ..clients import arxiv, semantic_scholar as s2
from ..clients.cache import Cache
from ..clients.embeddings import Embedder, cosine
from ..clients.llm import LLM, _extract_json
from ..config import Config
from ..models import Candidate, CandidateVerdict, IdeaVerdict

JUDGE_SYSTEM = prompts.load("verify")  # static -> cached across all candidates
FILTER_SYSTEM = (
    "You screen whether a candidate paper is even topically relevant to a "
    "proposed research extension. Return only JSON: "
    '{"relevant": true|false}. When unsure, answer true.'
)


# --- candidate gathering ------------------------------------------------

def _published_after(cand: dict, source: dict) -> bool:
    cp, sp = cand.get("published"), source.get("published")
    if not cp or not sp:
        return True  # don't over-filter on missing dates
    return str(cp)[:10] >= str(sp)[:10]


def _dedupe(recs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in recs:
        key = store.canonical_id(r) or (r.get("title", "").lower().strip())
        if key and key not in seen:
            seen.add(key)
            out.append(r)
    return out


def gather_candidates(
    conn, cache: Cache, embedder: Embedder, idea: dict, source: dict, config: Config, run_id: str
) -> list[Candidate]:
    raw: list[tuple[str, dict]] = []

    # 1. Citation channel: who cited the source paper.
    query_id = f"arXiv:{source['arxiv_id']}" if source.get("arxiv_id") else source.get("s2_id")
    if query_id:
        try:
            for c in s2.get_citers(query_id, cache, limit=100):
                if _published_after(c, source):
                    raw.append(("citation", c))
        except Exception:
            pass

    # 2. Semantic channel: search the idea text itself (co-equal, spec section 6).
    idea_text = idea["text"]
    try:
        for c in arxiv.search(idea_text, cache, max_results=15):
            raw.append(("semantic", c))
    except Exception:
        pass
    try:
        for c in s2.search(idea_text, cache, limit=15):
            raw.append(("semantic", c))
    except Exception:
        pass

    # 3. Web channel: noisy, surface-only, off by default.
    # (enabled via config.enable_web_channel; implemented in clients/websearch.py)

    # Dedupe, drop the source paper itself, rank by relevance to the idea embedding.
    src_id = source["id"]
    merged = _dedupe([r for _, r in raw])
    src_by_id = {}
    for chan, r in raw:
        cid = store.canonical_id(r) or r.get("title", "").lower().strip()
        src_by_id.setdefault(cid, chan)

    idea_vec = embedder.embed(idea_text)
    cands: list[Candidate] = []
    for r in merged:
        cid = store.canonical_id(r)
        if not cid or cid == src_id or not r.get("title"):
            continue
        store.upsert_paper(conn, r, run_id)  # candidate may become a node later
        text = f"{r['title']}. {r.get('abstract') or ''}"
        rel = cosine(idea_vec, embedder.embed(text))
        key = cid or r.get("title", "").lower().strip()
        cands.append(
            Candidate(
                paper_id=cid,
                source=src_by_id.get(key, "semantic"),
                relevance=rel,
                title=r["title"],
                abstract=r.get("abstract") or "",
            )
        )
    cands.sort(key=lambda c: c.relevance, reverse=True)
    return cands[: config.candidate_k]


# --- judging tiers ------------------------------------------------------

def _judge_user(idea_text: str, source_title: str, c: Candidate) -> str:
    return (
        f'EXTENSION IDEA (from paper "{source_title}"):\n{idea_text}\n\n'
        f"CANDIDATE PAPER:\ntitle: {c.title}\nabstract: {c.abstract[:1500]}\n"
    )


def _filter(llm: LLM, idea_text: str, c: Candidate) -> bool:
    user = _judge_user(idea_text, "", c)
    try:
        res = llm.complete_json(cfg_mod.FAST_MODEL, FILTER_SYSTEM, user, max_tokens=64)
        return bool(res.get("relevant", True))
    except Exception:
        return True  # fail open: let the judge decide rather than drop silently


def _judge(llm: LLM, model: str, idea_text: str, source_title: str, c: Candidate) -> CandidateVerdict:
    user = _judge_user(idea_text, source_title, c)
    return llm.complete_json(model, JUDGE_SYSTEM, user, CandidateVerdict, max_tokens=256)


# --- top-level ----------------------------------------------------------

def verify_idea(
    conn, cache: Cache, embedder: Embedder, llm: LLM, idea: dict, config: Config, run_id: str
) -> IdeaVerdict:
    """Single-idea entry, always sync. Batch consumers call verify_paper_batch
    directly so that one paper -> 3 batches total, not 3 × N_ideas."""
    source = store.get_paper(conn, idea["source_paper"])
    idea_text = idea["text"]
    cands = gather_candidates(conn, cache, embedder, idea, source, config, run_id)

    def judge_one(c: Candidate) -> Candidate:
        """Filter -> judge -> escalate. No DB writes (runs in worker threads)."""
        try:
            if not _filter(llm, idea_text, c):
                c.verdict, c.confidence, c.judged_by = "unrelated", 0.5, cfg_mod.FAST_MODEL + ":filter"
                return c
            v = _judge(llm, cfg_mod.SMART_MODEL, idea_text, source["title"], c)
            c.verdict, c.confidence, c.reason, c.judged_by = v.verdict, v.confidence, v.reason, cfg_mod.SMART_MODEL
            if config.dead_zone_low <= v.confidence <= config.dead_zone_high:
                v2 = _judge(llm, cfg_mod.ESCALATE_MODEL, idea_text, source["title"], c)
                c.verdict, c.confidence, c.reason, c.judged_by = v2.verdict, v2.confidence, v2.reason, cfg_mod.ESCALATE_MODEL
        except Exception as e:  # one bad judgment must not sink the idea
            c.verdict, c.confidence, c.reason, c.judged_by = "unrelated", 0.5, "error"
            print(f"[warn] candidate judge failed ({c.paper_id}): {e}")
        return c

    # Judge candidates concurrently (LLM-bound); persist in the main thread.
    with ThreadPoolExecutor(max_workers=config.judge_workers) as pool:
        judged = list(pool.map(judge_one, cands))
    for c in judged:
        store.persist_candidate(conn, idea["id"], c)

    return _aggregate(conn, idea, judged, config)


def verify_paper_batch(
    conn, cache: Cache, embedder: Embedder, llm: LLM,
    paper: dict, ideas: list[dict], config: Config, run_id: str,
) -> dict[str, IdeaVerdict]:
    """Verify all of one paper's (non-gated) ideas in 3 batches TOTAL.

    Per-idea batching was 3 × N_ideas serial batch rounds (~2 hr/paper).
    Paper-level is 3 rounds total — Anthropic processes the whole batch
    concurrently, so 100 items takes ~the same wall-clock as 5.

    Returns {idea_id: IdeaVerdict}. Candidates are persisted for every idea;
    idea status is set via _aggregate as a side effect (same as the sync path).
    """
    # --- gather per-idea candidates (still uses arxiv + s2 sync) ---
    idea_cands: dict[str, list[Candidate]] = {}
    idea_by_id = {i["id"]: i for i in ideas}
    for idea in ideas:
        idea_cands[idea["id"]] = gather_candidates(
            conn, cache, embedder, idea, paper, config, run_id
        )

    # --- build the flat (idea, candidate) -> custom_id map ---
    # custom_id format "i<ix>-c<cx>"; we map back via index dicts so the API
    # never sees DB ids (which contain ':' etc.).
    iid_list = list(idea_cands.keys())
    cid_to_cand: dict[str, Candidate] = {}
    cid_to_iid: dict[str, str] = {}
    filter_items: list[dict] = []
    for ix, iid in enumerate(iid_list):
        idea_text = idea_by_id[iid]["text"]
        for cx, c in enumerate(idea_cands[iid]):
            cid = f"i{ix}-c{cx}"
            cid_to_cand[cid] = c
            cid_to_iid[cid] = iid
            filter_items.append({"custom_id": cid, "user": _judge_user(idea_text, "", c)})

    # Short-circuit: nothing to verify at all (no candidates for any idea)
    if not filter_items:
        return _persist_and_aggregate_all(conn, idea_cands, idea_by_id, config)

    # --- Tier 1: filter batch (FAST_MODEL), covers ALL ideas' candidates ---
    try:
        filter_results = llm.run_batch(
            cfg_mod.FAST_MODEL, FILTER_SYSTEM, filter_items, max_tokens=64,
            poll_seconds=config.batch_poll_seconds,
            max_wait_seconds=config.batch_max_wait_seconds,
        )
    except Exception as e:
        print(f"[warn] paper-level filter batch failed: {e}")
        filter_results = {}

    survivors_cid: list[str] = []
    for cid, c in cid_to_cand.items():
        raw = filter_results.get(cid)
        keep = True
        if raw:
            try:
                keep = bool(_extract_json(raw).get("relevant", True))
            except Exception:
                keep = True  # fail open
        if keep:
            survivors_cid.append(cid)
        else:
            c.verdict, c.confidence, c.judged_by = "unrelated", 0.5, cfg_mod.FAST_MODEL + ":filter"

    # --- Tier 2: judge batch (SMART_MODEL) on survivors across all ideas ---
    if survivors_cid:
        judge_items = []
        for cid in survivors_cid:
            iid = cid_to_iid[cid]
            judge_items.append({
                "custom_id": cid,
                "user": _judge_user(idea_by_id[iid]["text"], paper["title"], cid_to_cand[cid]),
            })
        try:
            judge_results = llm.run_batch(
                cfg_mod.SMART_MODEL, JUDGE_SYSTEM, judge_items, max_tokens=256,
                poll_seconds=config.batch_poll_seconds,
                max_wait_seconds=config.batch_max_wait_seconds,
            )
        except Exception as e:
            print(f"[warn] paper-level judge batch failed: {e}")
            judge_results = {}

        dead_zone_cid: list[str] = []
        for cid in survivors_cid:
            c = cid_to_cand[cid]
            raw = judge_results.get(cid)
            if not raw:
                c.verdict, c.confidence, c.judged_by = "unrelated", 0.5, "error"
                continue
            try:
                v = CandidateVerdict.model_validate(_extract_json(raw))
                c.verdict, c.confidence, c.reason, c.judged_by = (
                    v.verdict, v.confidence, v.reason, cfg_mod.SMART_MODEL
                )
                if config.dead_zone_low <= v.confidence <= config.dead_zone_high:
                    dead_zone_cid.append(cid)
            except Exception as e:
                c.verdict, c.confidence, c.judged_by = "unrelated", 0.5, "error"
                print(f"[warn] judge parse failed ({c.paper_id}): {e}")

        # --- Tier 3: escalate batch (ESCALATE_MODEL) on dead-zone only ---
        if dead_zone_cid:
            esc_items = []
            for cid in dead_zone_cid:
                iid = cid_to_iid[cid]
                esc_items.append({
                    "custom_id": cid,
                    "user": _judge_user(idea_by_id[iid]["text"], paper["title"], cid_to_cand[cid]),
                })
            try:
                esc_results = llm.run_batch(
                    cfg_mod.ESCALATE_MODEL, JUDGE_SYSTEM, esc_items, max_tokens=256,
                    poll_seconds=config.batch_poll_seconds,
                    max_wait_seconds=config.batch_max_wait_seconds,
                )
            except Exception as e:
                print(f"[warn] paper-level escalate batch failed: {e}")
                esc_results = {}
            for cid in dead_zone_cid:
                c = cid_to_cand[cid]
                raw = esc_results.get(cid)
                if not raw:
                    continue  # keep judge verdict if escalation missed
                try:
                    v = CandidateVerdict.model_validate(_extract_json(raw))
                    c.verdict, c.confidence, c.reason, c.judged_by = (
                        v.verdict, v.confidence, v.reason, cfg_mod.ESCALATE_MODEL
                    )
                except Exception as e:
                    print(f"[warn] escalate parse failed ({c.paper_id}): {e}")

    return _persist_and_aggregate_all(conn, idea_cands, idea_by_id, config)


def _persist_and_aggregate_all(
    conn, idea_cands: dict, idea_by_id: dict, config: Config
) -> dict[str, IdeaVerdict]:
    """Persist candidates and aggregate to per-idea verdicts."""
    verdicts: dict[str, IdeaVerdict] = {}
    for iid, cands in idea_cands.items():
        for c in cands:
            store.persist_candidate(conn, iid, c)
        verdicts[iid] = _aggregate(conn, idea_by_id[iid], cands, config)
    return verdicts


def _aggregate(conn, idea: dict, cands: list[Candidate], config: Config) -> IdeaVerdict:
    addresses = [c for c in cands if c.verdict == "addresses" and c.confidence is not None]
    partials = [c for c in cands if c.verdict == "partial"]
    m = max((c.confidence for c in addresses), default=0.0)

    if m >= config.addresses_confidence:
        status, conf = "done", m
        addressing = [c.paper_id for c in addresses if (c.confidence or 0) >= config.addresses_confidence]
    elif addresses or partials:
        status, conf = "partial", max(m, *(c.confidence or 0 for c in partials)) if partials else m
        addressing = []
    else:
        status, conf = "open", 1.0 - m
        addressing = []

    # Uncertain when the strongest "addresses" signal sits in the dead zone.
    needs_review = config.dead_zone_low <= m <= config.dead_zone_high

    store.set_idea_status(conn, idea["id"], status, conf)
    if needs_review:
        store.set_review_state(conn, idea["id"], "needs_review")
    for pid in addressing:
        store.add_edge(conn, pid, idea["id"], "addresses", "verified addresses")

    return IdeaVerdict(status=status, confidence=conf, needs_review=needs_review, addressing_paper_ids=addressing)
