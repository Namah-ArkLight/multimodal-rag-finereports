"""Retrieval evaluation on ViDoRe: ColQwen2 page-image retrieval vs. a
text-only baseline (Tesseract OCR + BM25), reported as nDCG@k / Recall@k / MRR.

Run on a GPU (free Colab/Kaggle T4 is enough):

    python -m eval.vidore_retrieval --datasets vidore/tatdqa_test vidore/shiftproject_test \
        --methods colqwen2 bm25_ocr --out results/

Supports both dataset layouts on the Hugging Face Hub:
* ViDoRe v1 "QA" layout: one ``test`` split, one row per (query, page image).
  The corpus is every distinct page image; a query is relevant to its row's page.
* ViDoRe v2/v3 BEIR layout: ``corpus`` / ``queries`` / ``qrels`` configs.

The ColQwen2 path indexes pages through the project's own Qdrant
``PageStore`` (exact MaxSim by default), so the number measures the deployed
retrieval code, not a separate script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from eval.metrics import evaluate_run
from mmrag.store import PageStore, make_client
from mmrag.text_baseline import BM25PageRetriever
from mmrag.types import Page

log = logging.getLogger("vidore")


@dataclass
class RetrievalTask:
    name: str
    corpus_ids: list[str]
    images: list  # PIL images aligned with corpus_ids
    queries: dict[str, str]  # qid -> text
    qrels: dict[str, dict[str, int]]  # qid -> {corpus id: grade}
    corpus_text: dict[str, str] = field(default_factory=dict)  # optional text provided by the dataset


def _col(row: dict, *names: str):
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    return None


def _image_key(row: dict, image) -> str:
    fn = _col(row, "image_filename", "image_path", "file_name")
    if fn:
        return str(fn)
    return hashlib.sha1(image.tobytes()).hexdigest()[:16]


def task_from_qa_rows(name: str, rows) -> RetrievalTask:
    """ViDoRe v1 layout: each row = (query, page image). Pages are de-duplicated;
    identical query strings are merged and keep every page they point to."""
    corpus_ids, images, seen = [], [], {}
    queries: dict[str, str] = {}
    qid_by_text: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in rows:
        image = row["image"]
        key = _image_key(row, image)
        if key not in seen:
            seen[key] = len(corpus_ids)
            corpus_ids.append(key)
            images.append(image)
        q = _col(row, "query")
        if not q:
            continue  # distractor page without a query
        q = str(q).strip()
        qid = qid_by_text.setdefault(q, f"q{len(qid_by_text)}")
        queries[qid] = q
        qrels[qid][key] = 1
    return RetrievalTask(name, corpus_ids, images, queries, dict(qrels))


def task_from_beir(name: str, corpus_rows, query_rows, qrel_rows, language: str | None = None) -> RetrievalTask:
    corpus_ids, images, text = [], [], {}
    for r in corpus_rows:
        cid = str(_col(r, "corpus-id", "corpus_id", "id", "_id"))
        corpus_ids.append(cid)
        images.append(r["image"])
        t = _col(r, "markdown", "text", "ocr_text")
        if t:
            text[cid] = str(t)
    queries = {}
    for r in query_rows:
        if language and "language" in r and r["language"] not in (language, None):
            continue
        queries[str(_col(r, "query-id", "query_id", "id", "_id"))] = str(_col(r, "query", "text"))
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for r in qrel_rows:
        qid = str(_col(r, "query-id", "query_id"))
        if qid in queries:
            qrels[qid][str(_col(r, "corpus-id", "corpus_id"))] = int(_col(r, "score", "relevance") or 1)
    return RetrievalTask(name, corpus_ids, images, queries, dict(qrels), text)


def load_task(dataset: str, max_queries: int | None = None, language: str | None = "english") -> RetrievalTask:
    from datasets import get_dataset_config_names, load_dataset

    short = dataset.split("/")[-1]
    configs = set(get_dataset_config_names(dataset))
    if {"corpus", "queries", "qrels"} <= configs:
        split = "test"
        corpus = load_dataset(dataset, "corpus", split=split)
        queries = load_dataset(dataset, "queries", split=split)
        qrels = load_dataset(dataset, "qrels", split=split)
        task = task_from_beir(short, corpus, queries, qrels, language=language)
    else:
        task = task_from_qa_rows(short, load_dataset(dataset, split="test"))
    if max_queries and len(task.queries) > max_queries:
        rng = np.random.default_rng(0)  # fixed seed -> reproducible subset
        keep = sorted(rng.choice(sorted(task.queries), size=max_queries, replace=False).tolist())
        task.queries = {q: task.queries[q] for q in keep}
        task.qrels = {q: task.qrels[q] for q in keep if q in task.qrels}
    log.info("%s: %d pages, %d queries", short, len(task.corpus_ids), len(task.queries))
    return task


# ---------------- methods ----------------


def ocr_corpus(task: RetrievalTask, cache_dir: Path) -> dict[str, str]:
    from mmrag.ingest import ocr_image

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"ocr_{task.name}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    todo = [i for i, cid in enumerate(task.corpus_ids) if cid not in cache]
    for n, i in enumerate(todo):
        cache[task.corpus_ids[i]] = ocr_image(task.images[i].convert("RGB"))
        if n % 50 == 49:
            path.write_text(json.dumps(cache))
    path.write_text(json.dumps(cache))
    return cache


def run_bm25(task: RetrievalTask, texts: dict[str, str], k: int) -> dict[str, list[str]]:
    pages = [Page(doc_id=task.name, page=i + 1, image_path="", text=texts.get(cid, "")) for i, cid in enumerate(task.corpus_ids)]
    r = BM25PageRetriever(pages)
    return {qid: [task.corpus_ids[h.page.page - 1] for h in r.search(q, top_k=k)] for qid, q in task.queries.items()}


def run_late_interaction(
    task: RetrievalTask, embedder, k: int, prefetch_k: int = 0, texts: dict[str, str] | None = None
) -> tuple[dict[str, list[str]], dict[str, float], dict[str, float]]:
    """Index pages in an in-memory Qdrant collection and search every query.
    Returns (run, top-1 normalised score per query, timing stats)."""
    pages = [
        Page(doc_id=task.name, page=i + 1, image_path="", text=(texts or {}).get(cid, ""))
        for i, cid in enumerate(task.corpus_ids)
    ]
    t0 = time.perf_counter()
    if hasattr(embedder, "embed_images"):
        embs = embedder.embed_images(task.images)
    else:
        embs = embedder.embed_pages(pages)
    t_index = time.perf_counter() - t0
    store = PageStore(make_client(), f"eval_{task.name}", embedder.dim)
    store.ensure_collection(recreate=True)
    store.upsert(pages, embs, batch_size=32)

    qids = list(task.queries)
    t1 = time.perf_counter()
    qembs = embedder.embed_queries([task.queries[q] for q in qids])
    run, top1 = {}, {}
    for qid, qe in zip(qids, qembs):
        hits = store.search(qe, top_k=k, prefetch_k=prefetch_k)
        run[qid] = [task.corpus_ids[h.page.page - 1] for h in hits]
        top1[qid] = hits[0].norm_score if hits else 0.0
    t_query = time.perf_counter() - t1
    timing = {
        "index_s_per_page": t_index / max(1, len(pages)),
        "query_ms_mean": 1000 * t_query / max(1, len(qids)),
        "mean_vectors_per_page": float(np.mean([e.shape[0] for e in embs])),
    }
    return run, top1, timing


def suggest_threshold(top1: dict[str, float], run: dict[str, list[str]], qrels) -> dict:
    """Pick the normalised-score threshold that best separates queries whose
    top-1 page is relevant from those whose top-1 is wrong (max balanced
    accuracy). Use it as MMRAG_CONFIDENCE_THRESHOLD for query rewriting."""
    pairs = [(top1[q], qrels.get(q, {}).get(run[q][0], 0) > 0) for q in run if run[q]]
    if not pairs or all(c for _, c in pairs) or not any(c for _, c in pairs):
        return {}
    best = (0.0, 0.0)
    for t in sorted({s for s, _ in pairs}):
        tpr = np.mean([s >= t for s, c in pairs if c])
        tnr = np.mean([s < t for s, c in pairs if not c])
        bal = (tpr + tnr) / 2
        if bal > best[1]:
            best = (t, bal)
    return {"threshold": round(float(best[0]), 4), "balanced_accuracy": round(float(best[1]), 4)}


def evaluate_task(task: RetrievalTask, methods: list[str], embedders: dict, ks=(1, 5, 10), prefetch_k=0, cache_dir=Path("results/cache")) -> dict:
    out: dict[str, dict] = {}
    texts: dict[str, str] | None = None
    k = max(ks)
    for m in methods:
        if m == "bm25_ocr":
            texts = texts or ocr_corpus(task, cache_dir)
            out[m] = evaluate_run(run_bm25(task, texts, k), task.qrels, ks)
        elif m == "bm25_dataset_text":
            if not task.corpus_text:
                log.warning("%s has no text column; skipping %s", task.name, m)
                continue
            out[m] = evaluate_run(run_bm25(task, task.corpus_text, k), task.qrels, ks)
        else:
            emb = embedders[m]
            if m == "hashing":
                texts = texts or ocr_corpus(task, cache_dir)
            run, top1, timing = run_late_interaction(task, emb, k, prefetch_k=prefetch_k, texts=texts)
            res = evaluate_run(run, task.qrels, ks)
            res.update({f"timing_{a}": round(b, 4) for a, b in timing.items()})
            res["confidence_threshold"] = suggest_threshold(top1, run, task.qrels)
            out[m] = res
        log.info("%s / %s: %s", task.name, m, {a: b for a, b in out.get(m, {}).items() if a.startswith("ndcg")})
    return out


def markdown_table(results: dict, metrics=("ndcg@5", "ndcg@10", "recall@1", "recall@5", "mrr@10")) -> str:
    lines = ["| dataset | method | queries | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 3) + "|"]
    for ds, by_method in results.items():
        for m, r in by_method.items():
            vals = " | ".join(f"{r[x]:.3f}" if x in r else "-" for x in metrics)
            lines.append(f"| {ds} | {m} | {r.get('n_queries', '-')} | {vals} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["vidore/tatdqa_test"])
    ap.add_argument("--methods", nargs="+", default=["colqwen2", "bm25_ocr"],
                    choices=["colqwen2", "bm25_ocr", "bm25_dataset_text", "hashing"])
    ap.add_argument("--colqwen-model", default="vidore/colqwen2-v1.0")
    ap.add_argument("--max-queries", type=int, default=None, help="random fixed-seed subset per dataset")
    ap.add_argument("--prefetch-k", type=int, default=0, help="0 = exact MaxSim over all pages")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    embedders = {}
    if "colqwen2" in args.methods:
        from mmrag.embedders.colqwen import ColQwen2Embedder

        embedders["colqwen2"] = ColQwen2Embedder(args.colqwen_model, dtype=os.environ.get("MMRAG_DTYPE", "auto"))
    if "hashing" in args.methods:
        from mmrag.embedders.hashing import HashingEmbedder

        embedders["hashing"] = HashingEmbedder()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for ds in args.datasets:
        task = load_task(ds, max_queries=args.max_queries)
        results[task.name] = evaluate_task(task, args.methods, embedders, prefetch_k=args.prefetch_k,
                                           cache_dir=out_dir / "cache")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {"run_at_utc": stamp, "args": vars(args), "results": results}
    (out_dir / f"vidore_{stamp}.json").write_text(json.dumps(payload, indent=2))
    table = markdown_table(results)
    (out_dir / f"vidore_{stamp}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
