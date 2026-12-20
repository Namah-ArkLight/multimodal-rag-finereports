"""A deterministic, download-free stand-in for ColQwen2.

It turns each word of the page text into a pseudo-random unit vector, so MaxSim
behaves like a soft keyword match. It exists so the whole pipeline (Qdrant
multivector storage, two-stage search, LangGraph agent, API, evaluation code)
can be exercised on a CPU in CI. It is a test double, not a retrieval model:
never report its scores as results.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from ..types import Page
from .base import MultiVectorEmbedder

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were what which who "
    "with how much many did does do during year".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class HashingEmbedder(MultiVectorEmbedder):
    name = "hashing"

    def __init__(self, dim: int = 128, max_vectors: int = 1024):
        self.dim = dim
        self.max_vectors = max_vectors
        self._cache: dict[str, np.ndarray] = {}

    def _vec(self, token: str) -> np.ndarray:
        v = self._cache.get(token)
        if v is None:
            seed = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            v /= np.linalg.norm(v)
            self._cache[token] = v
        return v

    def _embed_text(self, text: str, unique: bool) -> np.ndarray:
        toks = tokenize(text)
        if unique:
            toks = list(dict.fromkeys(toks))
        toks = toks[: self.max_vectors] or ["<empty>"]
        return np.stack([self._vec(t) for t in toks])

    def embed_pages(self, pages: list[Page]) -> list[np.ndarray]:
        return [self._embed_text(p.text, unique=True) for p in pages]

    def embed_queries(self, queries: list[str]) -> list[np.ndarray]:
        return [self._embed_text(q, unique=False) for q in queries]
