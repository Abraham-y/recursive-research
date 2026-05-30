"""Anthropic wrapper: tiered models, prompt caching, JSON validation, accounting.

Roles (FAST/SMART/ESCALATE) live in config; this module just spends tokens and
records them against the run (spec sections 11, 12). `anthropic` is imported
lazily so the rest of the package imports fine without a key installed.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from ..db import transaction


def _conn_retry(fn, *args, **kwargs):
    """Call fn with up to 3 attempts on Anthropic connection-level errors only.

    The SDK already retries internally with max_retries=5, but the 3-hour live
    run showed those retries do not always recover from a network blip that
    lands inside the batch flow. This is a thin defensive wrapper on top of
    the SDK, restricted to APIConnectionError/APITimeoutError. Critically,
    we do NOT retry rate-limit or auth errors — stacking retries there is
    the bug we proved earlier on the sync path.
    """
    import time as _time
    import anthropic
    transient = (anthropic.APIConnectionError, anthropic.APITimeoutError)
    last_exc = None
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except transient as e:
            last_exc = e
            if attempt < 2:
                _time.sleep(2.0 + attempt * 4.0)  # 2s, 6s
    raise last_exc

# Hard wall-clock guard around every Anthropic call. Same root-cause as the
# arXiv/s2 fix: a half-dead keepalive socket can hang SSL recv past httpx's
# internal timeout. The Anthropic SDK does not own its pool any more carefully
# than ours, despite earlier assumption. 180s is generous for a Sonnet
# judgment with prompt caching; well under a per-paper budget.
_LLM_HARD_TIMEOUT = 180.0
_executor = ThreadPoolExecutor(max_workers=16, thread_name_prefix="llm-call")

T = TypeVar("T", bound=BaseModel)

# Approximate USD per million tokens (input, output). Editable — verify against
# current pricing. Used only for the budget estimate, not billing.
PRICING = {
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-opus-4-7": (15.0, 75.0),
}


def _estimate_dollars(model: str, in_tok: int, out_tok: int) -> float:
    pin, pout = PRICING.get(model, (3.0, 15.0))
    return (in_tok * pin + out_tok * pout) / 1_000_000


def _extract_json(text: str):
    """Best-effort: parse JSON even if the model wrapped it in prose/fences."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Grab the first balanced { } or [ ] span.
        for opener, closer in (("[", "]"), ("{", "}")):
            i, j = text.find(opener), text.rfind(closer)
            if i != -1 and j > i:
                return json.loads(text[i : j + 1])
        raise


class LLM:
    def __init__(self, conn, run_id: str):
        self.conn = conn
        self.run_id = run_id
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic  # lazy
            import httpx

            # Same no-keepalive fix we shipped for arXiv/S2: do not reuse
            # sockets across requests, so a half-dead one can never hang
            # SSL recv past timeout. Pass a custom httpx.Client to the SDK.
            http_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=0),
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=5.0),
            )
            # SDK still owns retries (max_retries=5, respects retry-after);
            # we just gave it a healthier transport.
            self._client = anthropic.Anthropic(
                timeout=120.0, max_retries=5, http_client=http_client
            )
        return self._client

    def _account(self, model: str, usage, *, batch: bool = False) -> None:
        in_tok = getattr(usage, "input_tokens", 0) + getattr(usage, "cache_read_input_tokens", 0)
        out_tok = getattr(usage, "output_tokens", 0)
        dollars = _estimate_dollars(model, in_tok, out_tok)
        if batch:
            dollars *= 0.5  # Anthropic batch is 50% of sync pricing
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE runs SET tokens_used = COALESCE(tokens_used,0) + ?, "
                "dollars = COALESCE(dollars,0) + ? WHERE id = ?",
                (in_tok + out_tok, dollars, self.run_id),
            )

    def _raw_complete(self, model, system_param, user, max_tokens):
        resp = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_param,
            messages=[{"role": "user", "content": user}],
        )
        self._account(model, resp.usage)
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")

    def complete(
        self,
        model: str,
        system: str,
        user: str,
        *,
        max_tokens: int = 2048,
        cache_system: bool = True,
    ) -> str:
        """One completion, with a hard wall-clock guard.

        Even with the no-keepalive transport above, defense in depth: a future
        that does not return within _LLM_HARD_TIMEOUT is abandoned and we raise.
        The worker thread may still finish in the background; we move on.
        """
        system_param = (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if cache_system
            else system
        )
        fut = _executor.submit(self._raw_complete, model, system_param, user, max_tokens)
        try:
            return fut.result(timeout=_LLM_HARD_TIMEOUT)
        except FutureTimeout:
            fut.cancel()
            raise RuntimeError(
                f"hard {int(_LLM_HARD_TIMEOUT)}s wall-clock exceeded on Anthropic call ({model})"
            )

    def complete_json(
        self,
        model: str,
        system: str,
        user: str,
        schema: Optional[Type[T]] = None,
        *,
        max_tokens: int = 2048,
        cache_system: bool = True,
        as_list: bool = False,
    ):
        """Complete and parse JSON. If `schema` given, validate into model(s)."""
        raw = self.complete(model, system, user, max_tokens=max_tokens, cache_system=cache_system)
        data = _extract_json(raw)
        if schema is None:
            return data
        if as_list:
            return [schema.model_validate(d) for d in data]
        return schema.model_validate(data)

    # --- Anthropic batch API (spec section 7d) ----------------------------
    # The verification fan-out is the dominant cost. Submit a batch of all
    # filter or judge requests for one paper, poll until done, parse results.
    # 50% cheaper than sync; no live-connection concerns; bounded per-call
    # SSL surface (just three submit + poll cycles per paper).

    def submit_batch(
        self,
        model: str,
        system: str,
        items: list[dict],
        *,
        max_tokens: int = 256,
        cache_system: bool = True,
    ) -> str:
        """Submit a batch of completions sharing a system prompt. Returns batch_id.

        `items` is a list of {"custom_id": str, "user": str}. Each request reuses
        the same system + model; only the user content varies.
        """
        if not items:
            raise ValueError("submit_batch: empty items")
        system_param = (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if cache_system
            else system
        )
        requests = [
            {
                "custom_id": item["custom_id"],
                "params": {
                    "model": model,
                    "max_tokens": max_tokens,
                    "system": system_param,
                    "messages": [{"role": "user", "content": item["user"]}],
                },
            }
            for item in items
        ]
        batch = _conn_retry(self.client.messages.batches.create, requests=requests)
        return batch.id

    def poll_batch(self, batch_id: str) -> dict:
        """Return {'status': str, 'counts': dict-like}. status one of
        'in_progress' | 'canceling' | 'ended'."""
        batch = _conn_retry(self.client.messages.batches.retrieve, batch_id)
        counts = batch.request_counts
        return {
            "status": batch.processing_status,
            "succeeded": getattr(counts, "succeeded", 0),
            "errored": getattr(counts, "errored", 0),
            "processing": getattr(counts, "processing", 0),
            "canceled": getattr(counts, "canceled", 0),
            "expired": getattr(counts, "expired", 0),
        }

    def get_batch_results(self, batch_id: str, model: str) -> dict[str, str]:
        """Return {custom_id: response_text}; only succeeded entries included.
        Token accounting written at batch-rate (50% of sync pricing).

        Retry-safe: collect first, then account, so a mid-stream connection
        error that gets retried does not double-charge usage."""

        def _collect():
            collected = []
            for entry in self.client.messages.batches.results(batch_id):
                collected.append(entry)
            return collected

        entries = _conn_retry(_collect)
        out: dict[str, str] = {}
        for entry in entries:
            if entry.result.type != "succeeded":
                continue
            msg = entry.result.message
            text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
            out[entry.custom_id] = text
            self._account(model, msg.usage, batch=True)
        return out

    def run_batch(
        self,
        model: str,
        system: str,
        items: list[dict],
        *,
        max_tokens: int = 256,
        cache_system: bool = True,
        poll_seconds: int = 20,
        max_wait_seconds: int = 1800,
    ) -> dict[str, str]:
        """Submit, poll, fetch — the common end-to-end shape. Returns
        {custom_id: response_text}. Raises RuntimeError on timeout or unexpected
        terminal status. Missing custom_ids in the returned dict failed/errored."""
        import time
        batch_id = self.submit_batch(
            model, system, items, max_tokens=max_tokens, cache_system=cache_system
        )
        deadline = time.monotonic() + max_wait_seconds
        while True:
            status = self.poll_batch(batch_id)
            if status["status"] == "ended":
                return self.get_batch_results(batch_id, model)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"batch {batch_id} ({model}) exceeded {max_wait_seconds}s wait "
                    f"(status={status['status']}, processing={status['processing']})"
                )
            time.sleep(poll_seconds)
