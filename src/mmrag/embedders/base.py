from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Page


class MultiVectorEmbedder(ABC):
    """Late-interaction embedder: each page and each query becomes a bag of
    L2-normalised vectors, scored with MaxSim (sum over query vectors of the
    best-matching page vector)."""

    name: str = "base"
    dim: int

    @abstractmethod
    def embed_pages(self, pages: list[Page]) -> list[np.ndarray]:
        """Return one ``(n_vectors, dim)`` float32 array per page."""

    @abstractmethod
    def embed_queries(self, queries: list[str]) -> list[np.ndarray]:
        """Return one ``(n_tokens, dim)`` float32 array per query."""


def maxsim(query: np.ndarray, doc: np.ndarray) -> float:
    """Reference MaxSim score (used in tests to check Qdrant's scoring)."""
    return float((query @ doc.T).max(axis=1).sum())
