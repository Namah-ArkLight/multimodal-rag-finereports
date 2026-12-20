"""Qdrant storage for multi-vector page embeddings.

Each page is one Qdrant point with two named vectors:

* ``multi`` – the full ColQwen2 bag of patch vectors, compared with MaxSim.
  HNSW is disabled for it (``m=0``): MaxSim is only used to re-rank.
* ``mean``  – the mean-pooled page vector, HNSW-indexed. It is a cheap first
  stage that shortlists ``prefetch_k`` candidates so MaxSim does not have to
  scan every page once the corpus grows to thousands of pages.

Point ids are UUIDv5 of ``doc_id#page`` so re-ingesting a report overwrites it.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from .types import Hit, Page

log = logging.getLogger(__name__)

MULTI = "multi"
MEAN = "mean"
_NS = uuid.UUID("5b0a8c3e-7f1d-4a43-9a52-1f6f2b9d1c11")


def point_id(page_key: str) -> str:
    return str(uuid.uuid5(_NS, page_key))


def mean_pool(vectors: np.ndarray) -> np.ndarray:
    m = vectors.mean(axis=0)
    n = np.linalg.norm(m)
    return m / n if n > 0 else m


def make_client(url: str = "", path: str = "") -> QdrantClient:
    """Qdrant server if ``url`` is set, embedded on-disk Qdrant if ``path`` is
    set, otherwise (or with ``path=":memory:"``) an in-process in-memory store."""
    if url:
        return QdrantClient(url=url, timeout=60)
    if path and path != ":memory:":
        return QdrantClient(path=path)
    return QdrantClient(":memory:")


class PageStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if exists:
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                MULTI: models.VectorParams(
                    size=self.dim,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
                MEAN: models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            },
        )
        log.info("created collection %s (dim=%d)", self.collection, self.dim)

    def upsert(self, pages: list[Page], embeddings: list[np.ndarray], batch_size: int = 16) -> int:
        if len(pages) != len(embeddings):
            raise ValueError("pages and embeddings differ in length")
        points = []
        for p, e in zip(pages, embeddings):
            if e.ndim != 2 or e.shape[1] != self.dim:
                raise ValueError(f"bad embedding shape {e.shape} for {p.key}")
            points.append(
                models.PointStruct(
                    id=point_id(p.key),
                    vector={MULTI: e.tolist(), MEAN: mean_pool(e).tolist()},
                    payload={
                        "doc_id": p.doc_id,
                        "page": p.page,
                        "image_path": p.image_path,
                        "text_source": p.text_source,
                        "n_vectors": int(e.shape[0]),
                    },
                )
            )
        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i : i + batch_size], wait=True)
        return len(points)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
        prefetch_k: int = 0,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        """MaxSim search. ``norm_score`` = MaxSim / n_query_tokens, i.e. the
        average best cosine per query token (comparable across queries)."""
        flt = None
        if doc_ids:
            flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))])
        q = query.tolist()
        if prefetch_k and prefetch_k > top_k:
            res = self.client.query_points(
                self.collection,
                prefetch=models.Prefetch(query=mean_pool(query).tolist(), using=MEAN, limit=prefetch_k, filter=flt),
                query=q,
                using=MULTI,
                limit=top_k,
                with_payload=True,
            )
        else:
            res = self.client.query_points(
                self.collection, query=q, using=MULTI, limit=top_k, query_filter=flt, with_payload=True
            )
        n_tok = max(1, query.shape[0])
        hits = []
        for pt in res.points:
            pl = pt.payload or {}
            page = Page(
                doc_id=pl.get("doc_id", ""),
                page=int(pl.get("page", 0)),
                image_path=pl.get("image_path", ""),
                text_source=pl.get("text_source", ""),
            )
            hits.append(Hit(page=page, score=float(pt.score), norm_score=float(pt.score) / n_tok))
        return hits
