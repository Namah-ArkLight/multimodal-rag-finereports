import os

import numpy as np
import pytest

from mmrag.embedders.base import maxsim
from mmrag.store import PageStore, make_client
from mmrag.types import Page


def _unit(rng, n, d):
    v = rng.standard_normal((n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def store_and_data():
    rng = np.random.default_rng(0)
    d = 16
    pages = [Page(doc_id=f"doc{i % 3}", page=i + 1, image_path=f"/x/{i}.png") for i in range(30)]
    embs = [_unit(rng, int(rng.integers(5, 40)), d) for _ in pages]
    store = PageStore(make_client(), "t", d)
    store.ensure_collection()
    store.upsert(pages, embs)
    return store, pages, embs, rng, d


def test_qdrant_maxsim_matches_reference(store_and_data):
    store, pages, embs, rng, d = store_and_data
    q = _unit(rng, 7, d)
    hits = store.search(q, top_k=5)
    ref = sorted(((maxsim(q, e), p.key) for p, e in zip(pages, embs)), reverse=True)[:5]
    assert [h.page.key for h in hits] == [k for _, k in ref]
    assert hits[0].score == pytest.approx(ref[0][0], rel=1e-4)
    assert hits[0].norm_score == pytest.approx(ref[0][0] / 7, rel=1e-4)


def test_two_stage_prefetch_returns_maxsim_ranked_subset(store_and_data):
    store, pages, embs, rng, d = store_and_data
    q = embs[4][:6] + 0.05 * _unit(rng, 6, d)  # a query close to page 5
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    hits = store.search(q, top_k=3, prefetch_k=10)
    assert hits[0].page.page == 5
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)


def test_upsert_is_idempotent_and_filter_works(store_and_data):
    store, pages, embs, rng, d = store_and_data
    store.upsert(pages[:5], embs[:5])
    assert store.count() == 30
    hits = store.search(_unit(rng, 4, d), top_k=10, doc_ids=["doc1"])
    assert hits and all(h.page.doc_id == "doc1" for h in hits)


def test_rejects_wrong_dimension(store_and_data):
    store, pages, *_ = store_and_data
    with pytest.raises(ValueError):
        store.upsert(pages[:1], [np.zeros((3, 8), dtype=np.float32)])


@pytest.mark.skipif(not os.environ.get("MMRAG_TEST_QDRANT_URL"), reason="set MMRAG_TEST_QDRANT_URL to test a Qdrant server")
def test_against_qdrant_server():
    rng = np.random.default_rng(1)
    d = 16
    pages = [Page(doc_id="srv", page=i + 1, image_path="") for i in range(20)]
    embs = [_unit(rng, 12, d) for _ in pages]
    store = PageStore(make_client(url=os.environ["MMRAG_TEST_QDRANT_URL"]), "pytest_server", d)
    store.ensure_collection(recreate=True)
    store.upsert(pages, embs)
    q = _unit(rng, 5, d)
    ref = sorted(((maxsim(q, e), p.key) for p, e in zip(pages, embs)), reverse=True)[:3]
    assert [h.page.key for h in store.search(q, top_k=3)] == [k for _, k in ref]
    assert [h.page.key for h in store.search(q, top_k=3, prefetch_k=20)] == [k for _, k in ref]
    store.client.delete_collection("pytest_server")
