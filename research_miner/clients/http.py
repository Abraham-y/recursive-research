"""Shared HTTP with exponential backoff (spec section 11).

Rate limits are expected, not exceptional. Every external GET retries on
429 and 5xx with jittered exponential backoff.
"""

from __future__ import annotations

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

DEFAULT_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
USER_AGENT = "research-miner/0.1 (+https://github.com; mailto:research@example.com)"


class RetryableStatus(Exception):
    """Raised for 429/5xx so tenacity retries."""


@retry(
    retry=retry_if_exception_type((httpx.TransportError, RetryableStatus)),
    wait=wait_exponential_jitter(initial=1.0, max=60.0),
    stop=stop_after_attempt(6),
    reraise=True,
)
def get(url: str, *, params: dict | None = None, headers: dict | None = None) -> httpx.Response:
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    resp = httpx.get(url, params=params, headers=h, timeout=DEFAULT_TIMEOUT, follow_redirects=True)
    if resp.status_code == 429 or resp.status_code >= 500:
        raise RetryableStatus(f"{resp.status_code} from {url}")
    resp.raise_for_status()
    return resp
