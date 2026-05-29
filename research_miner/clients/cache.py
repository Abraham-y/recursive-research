"""Idempotency memory (spec section 4, layer 3).

Every external call checks the cache first, keyed by (source, key). A hit
returns the stored JSON payload; a miss runs the fetch and stores the result.
This makes reruns nearly free and means a crash never loses fetched data.

Usage:
    cache = Cache(conn)
    payload = cache.get_or_fetch("arxiv", arxiv_id, lambda: _http_fetch(arxiv_id))
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from ..db import transaction


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Cache:
    def __init__(self, conn):
        self.conn = conn

    def get(self, source: str, key: str) -> Optional[Any]:
        row = self.conn.execute(
            "SELECT payload FROM cache WHERE source = ? AND key = ?",
            (source, key),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload"])

    def put(self, source: str, key: str, payload: Any) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "INSERT OR REPLACE INTO cache (source, key, payload, fetched_at) "
                "VALUES (?, ?, ?, ?)",
                (source, key, json.dumps(payload), _now()),
            )

    def get_or_fetch(
        self,
        source: str,
        key: str,
        fetch: Callable[[], Any],
    ) -> Any:
        """Return cached payload if present, else run `fetch`, store, return it.

        `fetch` must return something JSON-serializable.
        """
        hit = self.get(source, key)
        if hit is not None:
            return hit
        payload = fetch()
        self.put(source, key, payload)
        return payload
