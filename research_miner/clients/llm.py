"""Anthropic wrapper: tiered models, prompt caching, JSON validation, accounting.

Roles (FAST/SMART/ESCALATE) live in config; this module just spends tokens and
records them against the run (spec sections 11, 12). `anthropic` is imported
lazily so the rest of the package imports fine without a key installed.
"""

from __future__ import annotations

import json
import re
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from ..db import transaction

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

            # Let the SDK own retries — it honors retry-after headers and adds
            # proper jitter. Wrapping with tenacity on top compounds backoffs
            # across both layers and creates apparent hangs under concurrency.
            self._client = anthropic.Anthropic(timeout=120.0, max_retries=5)
        return self._client

    def _account(self, model: str, usage) -> None:
        in_tok = getattr(usage, "input_tokens", 0) + getattr(usage, "cache_read_input_tokens", 0)
        out_tok = getattr(usage, "output_tokens", 0)
        dollars = _estimate_dollars(model, in_tok, out_tok)
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE runs SET tokens_used = COALESCE(tokens_used,0) + ?, "
                "dollars = COALESCE(dollars,0) + ? WHERE id = ?",
                (in_tok + out_tok, dollars, self.run_id),
            )

    def complete(
        self,
        model: str,
        system: str,
        user: str,
        *,
        max_tokens: int = 2048,
        cache_system: bool = True,
    ) -> str:
        """One completion. Caches the system block when it is reused across calls."""
        system_param = (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if cache_system
            else system
        )
        resp = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_param,
            messages=[{"role": "user", "content": user}],
        )
        self._account(model, resp.usage)
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")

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
