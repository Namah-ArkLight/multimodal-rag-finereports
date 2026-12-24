"""End-to-end on CPU: synthetic PDFs -> pages -> Qdrant -> LangGraph -> answer."""

import json

from eval.metrics import answer_correct
from mmrag.cli import main as cli_main


def _questions(synthetic):
    return [json.loads(line) for line in (synthetic / "qa.jsonl").read_text().splitlines()]


def test_ingest_indexes_every_page(indexed):
    rag, pages = indexed
    assert len(pages) == 12 and rag.store.count() == 12
    assert len(rag.catalog) == 12


def test_retrieval_finds_text_and_table_pages(indexed, synthetic):
    rag, _ = indexed
    for q in _questions(synthetic):
        if q["type"] in ("table", "text"):
            hits = rag.retrieve(q["question"], top_k=3)
            assert any(h.page.doc_id.startswith(q["doc"].replace("_", "-")) for h in hits), q["question"]


def test_ask_returns_cited_answer(indexed, synthetic):
    rag, _ = indexed
    q = _questions(synthetic)[0]  # table question: revenue from operations
    ans = rag.ask(q["question"])
    assert ans.citations and ans.timings_ms["total"] > 0
    assert answer_correct(ans.answer, q["answer"]), ans.answer
    assert ans.citations[0]["page"] == 2


def test_text_baseline(indexed, synthetic):
    rag, _ = indexed
    q = _questions(synthetic)[2]
    ans = rag.ask_text_baseline(q["question"])
    assert answer_correct(ans.answer, q["answer"]), ans.answer


def test_cli(tmp_path, synthetic, monkeypatch, capsys):
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MMRAG_QDRANT_PATH", str(tmp_path / "qdrant"))
    pdf = next((synthetic / "pdfs").glob("*.pdf"))
    cli_main(["ingest", str(pdf)])
    out = json.loads(capsys.readouterr().out)
    assert out["pages_indexed"] == 4 and out["collection_size"] == 4
    cli_main(["ask", "What was the EBITDA margin?"])
    ans = json.loads(capsys.readouterr().out)
    assert ans["citations"]


def test_ingest_does_not_load_the_generator(synthetic, tmp_path, monkeypatch):
    import mmrag.pipeline as pipeline
    from mmrag.config import Settings

    def fail(settings):
        raise AssertionError("indexing loaded the answer model")

    monkeypatch.setattr(pipeline, "build_generator", fail)
    rag = pipeline.MultimodalRAG(Settings(data_dir=tmp_path / "data", qdrant_path=":memory:"))
    try:
        pdf = sorted((synthetic / "pdfs").glob("*.pdf"))[0]
        assert len(rag.ingest([pdf], max_pages=1)) == 1
    finally:
        rag.close()


def test_saved_embeddings_are_reused(synthetic, tmp_path, monkeypatch):
    import numpy as np

    from mmrag.config import Settings
    from mmrag.pipeline import MultimodalRAG

    pdf = sorted((synthetic / "pdfs").glob("*.pdf"))[0]
    question = _questions(synthetic)[0]["question"]
    hits, embs = [], []
    for run in ("first", "second"):
        rag = MultimodalRAG(
            Settings(data_dir=tmp_path / run, qdrant_path=":memory:", embeddings_dir=str(tmp_path / "saved"))
        )
        if run == "second":
            monkeypatch.setattr(rag.embedder, "embed_pages", lambda pages: 1 / 0)
        pages = rag.ingest([pdf])
        embs.append(rag._page_embeddings(pages))
        hits.append([(h.page.key, h.score) for h in rag.retrieve(question)])
        rag.close()
    assert hits[0] == hits[1]
    assert all(np.array_equal(a, b) for a, b in zip(*embs, strict=True))


def test_second_gpu_gets_half_precision_too(monkeypatch):
    import sys
    from types import SimpleNamespace

    from mmrag.embedders.colqwen import pick_dtype

    asked = []
    cuda = SimpleNamespace(get_device_capability=lambda d=None: asked.append(d) or (7, 5))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, float16="fp16", bfloat16="bf16", float32="fp32"))
    assert pick_dtype("cuda:1") == "fp16"  # a T4; float32 would not fit next to ColQwen2
    assert asked == ["cuda:1"]
    assert pick_dtype("cpu") == "fp32"


def test_page_images_are_capped_at_1280_visual_tokens():
    from PIL import Image

    from mmrag.generators.qwen_vl import fit_to_pixels

    cap = 1280 * 28 * 28
    for size in [(1190, 1684), (2380, 1684), (595, 842), (100, 3000)]:
        out = fit_to_pixels(Image.new("RGB", size), cap)
        w, h = out.size
        assert w % 28 == 0 and h % 28 == 0 and (w // 28) * (h // 28) <= 1280
        assert abs(w / h - size[0] / size[1]) / (size[0] / size[1]) < 0.15
    small = Image.new("RGB", (560, 784))
    assert fit_to_pixels(small, cap) is small  # already fits: left alone


def test_spreads_get_twice_the_image_budget():
    from PIL import Image

    from mmrag.generators.qwen_vl import fit_to_pixels, is_degenerate, page_budget

    cap = 1280 * 28 * 28
    a4, spread, letter_landscape = Image.new("RGB", (1190, 1684)), Image.new("RGB", (2382, 1684)), Image.new("RGB", (1584, 1224))
    assert page_budget(a4, cap) == cap and page_budget(letter_landscape, cap) == cap
    assert page_budget(spread, cap) == 2 * cap and page_budget(spread, cap, scale_spreads=False) == cap
    w, h = fit_to_pixels(spread, page_budget(spread, cap)).size
    assert 2400 < (w // 28) * (h // 28) <= 2560
    assert is_degenerate("!!!!!!!!!!!!!!!!!!!!!!") and not is_degenerate("NOT FOUND") and not is_degenerate("1,000,000")


def test_hybrid_search_fuses_both_rankings(indexed, synthetic):
    rag, _ = indexed
    q = _questions(synthetic)[0]["question"]
    image, text, fused = rag.retrieve(q, top_k=20), rag.retrieve_text(q, top_k=20), rag.retrieve_hybrid(q, top_k=5)
    rrf = {}
    for hits in (image, text):
        for rank, h in enumerate(hits, 1):
            rrf[h.page.key] = rrf.get(h.page.key, 0) + 1 / (60 + rank)
    assert [h.page.key for h in fused] == sorted(rrf, key=rrf.get, reverse=True)[:5]
    ans = rag.ask_hybrid(q)
    assert ans.attempts and ans.citations


def test_gpu_check_runs_on_the_stand_ins(indexed, synthetic):
    from eval.gpu_check import degenerate_part, memory_part, search_part, to_markdown

    rag, _ = indexed
    qs = _questions(synthetic)
    for i, q in enumerate(qs):
        q.setdefault("id", f"q{i}")
    summary, rows = search_part(rag, {"test": qs})
    assert len(rows) == len(qs) and summary["test"]["colqwen_exact"]["n"] == len(qs)
    q = qs[0]
    exact = rag.store.search(rag.embedder.embed_queries([q["question"]])[0], top_k=10, prefetch_k=0)
    from eval.qa_accuracy import search_rank

    assert rows[0]["colqwen_exact_rank"] == search_rank(rag._enrich(exact), q)
    deg, calls = degenerate_part(rag, qs)
    assert "skipped" in deg and calls == []  # the extractive stand-in has no model to inspect
    mem = memory_part(rag)
    assert len(mem) == 2 and all("error" in r for r in mem)
    md = to_markdown({"run_at_utc": "x", "environment": {}, "search": summary, "degenerate": deg, "memory": mem})
    assert "recall@5" in md and "Three largest pages" in md


def test_page_text_and_more_pages_reach_the_generator(tmp_path):
    from mmrag.generators.base import context_parts
    from mmrag.types import Page

    pages = [Page(doc_id="r", page=i, image_path=f"p{i}.png", text=f"Revenue {i}00") for i in (1, 2)]
    parts = context_parts(pages, "image_text")
    assert [p["type"] for p in parts] == ["text", "image", "text"] * 2
    assert "Revenue 200" in parts[5]["text"] and "[P2]" in parts[5]["text"]
    assert [p["type"] for p in context_parts(pages, "image")] == ["text", "image"] * 2

    seen = []

    class Spy:
        name = "spy"

        def answer(self, question, pages, mode="image"):
            seen.append((len(pages), mode))
            return "42 [P1]"

        def rewrite(self, question, tried):
            return question

        def verify(self, question, answer, pages, mode="image"):
            return True

    from mmrag.config import Settings
    from mmrag.embedders.hashing import HashingEmbedder
    from mmrag.pipeline import MultimodalRAG
    from mmrag.types import Hit

    rag = MultimodalRAG(Settings(data_dir=tmp_path, qdrant_path=":memory:"), embedder=HashingEmbedder(), generator=Spy())
    many = [Hit(page=Page(doc_id="r", page=i, image_path=""), score=1.0 / i, norm_score=1.0 / i) for i in range(1, 7)]
    rag.retrieve = rag.retrieve_hybrid = lambda q, top_k=None: many[: top_k or 6]
    rag.ask_hybrid("q")
    rag.ask_hybrid("q", context_pages=5, page_text=True)
    rag.ask("q", context_pages=5)
    assert seen == [(3, "image"), (5, "image_text"), (5, "image")]
