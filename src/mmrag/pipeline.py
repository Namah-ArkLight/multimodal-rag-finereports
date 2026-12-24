"""High-level API that wires ingestion, the Qdrant store, retrieval and the agent."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterable
from functools import cached_property
from pathlib import Path

import numpy as np

from .config import Settings
from .embedders import MultiVectorEmbedder, build_embedder
from .generators import Generator, build_generator
from .graph import build_graph
from .ingest import iter_pdfs, read_manifest, render_pdf, slugify, write_manifest
from .store import PageStore, make_client
from .text_baseline import BM25PageRetriever
from .types import Answer, Hit, Page

log = logging.getLogger(__name__)


def rrf(rankings: list[list[Hit]], top_k: int, k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score = sum over rankings of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    pages: dict[str, Page] = {}
    for hits in rankings:
        for rank, h in enumerate(hits, 1):
            fused[h.page.key] = fused.get(h.page.key, 0.0) + 1.0 / (k + rank)
            pages.setdefault(h.page.key, h.page)
    order = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [Hit(page=pages[key], score=fused[key], norm_score=fused[key]) for key in order]


class MultimodalRAG:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: MultiVectorEmbedder | None = None,
        generator: Generator | None = None,
        client=None,
    ):
        self.settings = settings or Settings.from_env()
        s = self.settings
        self.embedder = embedder or build_embedder(s)
        if generator is not None:
            self.generator = generator
        self.store = PageStore(client or make_client(s.qdrant_url, s.qdrant_location), s.collection, self.embedder.dim)
        self.store.ensure_collection()
        self.catalog: dict[str, Page] = {p.key: p for p in read_manifest(s.manifest_path)}
        self._bm25: BM25PageRetriever | None = None

    @cached_property
    def generator(self) -> Generator:
        """Loaded on first use: indexing only needs the embedder, and the VLM
        takes about 7 GB of GPU memory."""
        return build_generator(self.settings)

    def _build_graph(self, retrieve_fn, confidence_threshold: float, context_pages: int | None = None,
                     page_text: bool | None = None):
        s = self.settings
        page_text = s.page_text if page_text is None else page_text
        return build_graph(
            retrieve_fn,
            self.generator,
            context_pages=context_pages or s.context_pages,
            confidence_threshold=confidence_threshold,
            max_retries=s.max_retries,
            verify=s.verify_answers,
            mode="image_text" if page_text else "image",
            answer_policy=s.answer_policy,
        )

    def _graph_for(self, search: str, context_pages: int | None = None, page_text: bool | None = None):
        """The agent graph for one search (image or hybrid) and context setup, built once."""
        graphs = self.__dict__.setdefault("_graphs", {})
        key = (search, context_pages or self.settings.context_pages,
               self.settings.page_text if page_text is None else page_text)
        if key not in graphs:
            if search == "hybrid":
                # Fused scores are not on the MaxSim scale, so the low-score rewrite is off;
                # a rewrite still follows an answer that fails the check.
                graphs[key] = self._build_graph(self.retrieve_hybrid, 0.0, key[1], key[2])
            else:
                graphs[key] = self._build_graph(self.retrieve, self.settings.confidence_threshold, key[1], key[2])
        return graphs[key]

    @property
    def _graph(self):
        return self._graph_for("image")

    @property
    def _hybrid_graph(self):
        return self._graph_for("hybrid")

    def close(self) -> None:
        self.store.client.close()

    # ---------------- ingestion ----------------
    def _page_embeddings(self, pages: list[Page]) -> list[np.ndarray]:
        """Embed one report's pages, or load them from ``embeddings_dir`` if an
        earlier run already did. A GPU session that stops half way then only
        repeats the report it was working on."""
        s = self.settings
        if not s.embeddings_dir or not pages:
            return self.embedder.embed_pages(pages)
        model = slugify(s.colqwen_model) if self.embedder.name == "colqwen2" else self.embedder.name
        path = Path(s.embeddings_dir) / f"{pages[0].doc_id}-{len(pages)}p-{s.render_dpi}dpi-{model}.npz"
        if path.exists():
            with np.load(path) as z:
                flat, counts = z["vectors"].astype(np.float32), z["counts"]
            log.info("reusing saved embeddings: %s", path.name)
            return np.split(flat, np.cumsum(counts)[:-1])
        embs = self.embedder.embed_pages(pages)
        flat = np.concatenate(embs)
        half = flat.astype(np.float16)  # exact for a model that runs in fp16, at half the size
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, vectors=half if np.array_equal(half, flat) else flat, counts=[len(e) for e in embs])
        os.replace(tmp, path)
        return embs

    def ingest(self, paths: Iterable[str | Path], max_pages: int | None = None) -> list[Page]:
        s = self.settings
        all_pages: list[Page] = []
        for pdf in iter_pdfs(paths):
            pages = render_pdf(
                pdf, s.pages_dir, dpi=s.render_dpi, ocr_if_no_text=s.ocr_if_no_text,
                max_pages=max_pages, text_mode=s.text_mode,
            )
            embs = self._page_embeddings(pages)
            self.store.upsert(pages, embs)
            write_manifest(pages, s.manifest_path)
            for p in pages:
                self.catalog[p.key] = p
            all_pages.extend(pages)
            log.info("indexed %s: %d pages", pdf.name, len(pages))
        self._bm25 = None
        return all_pages

    # ---------------- retrieval ----------------
    def _enrich(self, hits: list[Hit]) -> list[Hit]:
        for h in hits:
            full = self.catalog.get(h.page.key)
            if full is not None:
                h.page = full
        return hits

    def retrieve(self, query: str, top_k: int | None = None) -> list[Hit]:
        s = self.settings
        q = self.embedder.embed_queries([query])[0]
        return self._enrich(self.store.search(q, top_k=top_k or s.top_k, prefetch_k=s.prefetch_k))

    def retrieve_text(self, query: str, top_k: int | None = None) -> list[Hit]:
        if self._bm25 is None:
            if not self.catalog:
                return []
            self._bm25 = BM25PageRetriever(list(self.catalog.values()))
        return self._bm25.search(query, top_k=top_k or self.settings.top_k)

    def retrieve_hybrid(self, query: str, top_k: int | None = None, depth: int = 20, k: int = 60) -> list[Hit]:
        """Reciprocal rank fusion of ColQwen2 and BM25: score = sum of 1 / (k + rank)
        over both rankings (Cormack et al. 2009; k = 60 is their value, not tuned)."""
        rankings = [self.retrieve(query, top_k=depth), self.retrieve_text(query, top_k=depth)]
        return rrf(rankings, top_k or self.settings.top_k, k)

    # ---------------- answering ----------------
    def ask(self, question: str, context_pages: int | None = None, page_text: bool | None = None) -> Answer:
        """ColQwen2 search, page images to the VLM. ``context_pages`` and ``page_text``
        override the settings for this call (used to compare setups on one loaded model)."""
        return self._ask(self._graph_for("image", context_pages, page_text), question)

    def ask_hybrid(self, question: str, context_pages: int | None = None, page_text: bool | None = None) -> Answer:
        """Like ``ask`` (page images, same agent), with pages found by fused text and image search."""
        return self._ask(self._graph_for("hybrid", context_pages, page_text), question)

    def _ask(self, graph, question: str) -> Answer:
        t0 = time.perf_counter()
        state = graph.invoke({"question": question})
        timings = dict(state.get("timings_ms") or {})
        timings["total"] = (time.perf_counter() - t0) * 1000
        pool = state.get("pool") or {}
        cited = [pool[k].citation() for k in state.get("context_keys", []) if k in pool]
        supported = state.get("supported")
        return Answer(
            question=question,
            answer=state.get("answer", ""),
            citations=cited,
            confidence=round(float(state.get("confidence", 0.0)), 4),
            supported=supported,
            queries_tried=state.get("tried", []),
            timings_ms={k: round(v, 1) for k, v in timings.items()},
            low_confidence=supported is False,
            attempts=[
                {"answer": a["answer"], "pages": a["context_keys"], "supported": a["supported"]}
                for a in state.get("attempts", [])
            ],
        )

    def ask_text_baseline(self, question: str, context_pages: int | None = None) -> Answer:
        """Text-only RAG: BM25 over extracted page text, generator sees text only.
        Same generator and number of context pages as ``ask`` so the comparison
        isolates the effect of reading page images."""
        t0 = time.perf_counter()
        hits = self.retrieve_text(question, top_k=context_pages or self.settings.context_pages)
        ans = self.generator.answer(question, [h.page for h in hits], mode="text")
        return Answer(
            question=question,
            answer=ans,
            citations=[h.citation() for h in hits],
            timings_ms={"total": round((time.perf_counter() - t0) * 1000, 1)},
        )
