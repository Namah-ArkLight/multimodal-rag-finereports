"""Text-only RAG retrieval baseline: BM25 over each page's extracted text.

This mirrors the classic pipeline (PDF text layer, OCR for scanned pages,
lexical retrieval) that page-image retrieval is compared against in the
ColPali paper. Pages are the retrieval unit for both systems so the
comparison is like-for-like.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .types import Hit, Page

_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def bm25_tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25PageRetriever:
    name = "bm25"

    def __init__(self, pages: list[Page], k1: float = 1.5, b: float = 0.75):
        if not pages:
            raise ValueError("BM25PageRetriever needs at least one page")
        self.pages = pages
        corpus = [bm25_tokenize(p.text) or ["<empty>"] for p in pages]
        self.bm25 = BM25Okapi(corpus, k1=k1, b=b)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        scores = self.bm25.get_scores(bm25_tokenize(query))
        order = np.argsort(-scores, kind="stable")[:top_k]
        top = float(scores[order[0]]) if len(order) else 0.0
        return [
            Hit(page=self.pages[i], score=float(scores[i]), norm_score=(float(scores[i]) / top if top > 0 else 0.0))
            for i in order
        ]
