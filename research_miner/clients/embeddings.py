"""Embeddings: pluggable provider behind one interface (spec sections 4, 8, 11).

Providers:
  local  -> sentence-transformers on this machine, zero per-call cost
  voyage -> Voyage AI hosted API (VOYAGE_API_KEY)
  openai -> OpenAI embeddings (OPENAI_API_KEY)

Results are cached in the `cache` table keyed by (model, text-hash), so an
idea or paper is embedded at most once across a run and its reruns.
"""

from __future__ import annotations

import hashlib
import struct
from functools import lru_cache
from typing import Optional

import numpy as np

from ..config import Config
from .cache import Cache


def _key(model: str, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
    return f"{model}:{h}"


def to_blob(vec: np.ndarray) -> bytes:
    v = np.asarray(vec, dtype=np.float32)
    return struct.pack(f"{len(v)}f", *v)


def from_blob(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@lru_cache(maxsize=1)
def _local_model(name: str):
    from sentence_transformers import SentenceTransformer  # lazy, heavy import

    return SentenceTransformer(name)


class Embedder:
    def __init__(self, config: Config, cache: Cache):
        self.config = config
        self.cache = cache
        self.provider = config.embed_provider
        self.model = config.embed_model

    def _embed_raw(self, texts: list[str]) -> list[np.ndarray]:
        if self.provider == "local":
            vecs = _local_model(self.model).encode(texts, normalize_embeddings=False)
            return [np.asarray(v, dtype=np.float32) for v in vecs]
        if self.provider == "voyage":
            import voyageai

            res = voyageai.Client().embed(texts, model=self.model)
            return [np.asarray(e, dtype=np.float32) for e in res.embeddings]
        if self.provider == "openai":
            from openai import OpenAI

            res = OpenAI(timeout=60.0, max_retries=2).embeddings.create(model=self.model, input=texts)
            return [np.asarray(d.embedding, dtype=np.float32) for d in res.data]
        raise ValueError(f"unknown embed provider: {self.provider}")

    def embed(self, text: str) -> np.ndarray:
        """Embed one string, cache-backed."""
        hit = self.cache.get("embed", _key(self.model, text))
        if hit is not None:
            return np.array(hit, dtype=np.float32)
        vec = self._embed_raw([text])[0]
        self.cache.put("embed", _key(self.model, text), vec.tolist())
        return vec

    def embed_many(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a batch; only uncached items hit the provider."""
        out: list[Optional[np.ndarray]] = [None] * len(texts)
        missing_idx, missing_txt = [], []
        for i, t in enumerate(texts):
            hit = self.cache.get("embed", _key(self.model, t))
            if hit is not None:
                out[i] = np.array(hit, dtype=np.float32)
            else:
                missing_idx.append(i)
                missing_txt.append(t)
        if missing_txt:
            for j, vec in zip(missing_idx, self._embed_raw(missing_txt)):
                out[j] = vec
                self.cache.put("embed", _key(self.model, texts[j]), vec.tolist())
        return [v for v in out]  # type: ignore[return-value]
