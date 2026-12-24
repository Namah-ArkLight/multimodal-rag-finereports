import json
"""Offline tests of the evaluation harness (the real ViDoRe run needs a GPU)."""

import pytest
from PIL import Image, ImageDraw, ImageFont

from eval.latency import percentiles
from eval.qa_accuracy import load_questions, page_hit, summarize
from eval.vidore_retrieval import evaluate_task, markdown_table, suggest_threshold, task_from_beir, task_from_qa_rows
from mmrag.embedders.hashing import HashingEmbedder


def _img(text):
    im = Image.new("RGB", (900, 200), "white")
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
    except OSError:
        f = ImageFont.load_default()
    ImageDraw.Draw(im).text((20, 70), text, fill="black", font=f)
    return im


def test_qa_rows_layout_dedups_pages_and_merges_queries():
    a, b = _img("revenue grew"), _img("dividend paid")
    rows = [
        {"query": "revenue?", "image": a, "image_filename": "a.png"},
        {"query": "dividend?", "image": b, "image_filename": "b.png"},
        {"query": "revenue?", "image": b, "image_filename": "b.png"},
        {"query": None, "image": _img("other"), "image_filename": "c.png"},
    ]
    t = task_from_qa_rows("toy", rows)
    assert t.corpus_ids == ["a.png", "b.png", "c.png"]
    assert len(t.queries) == 2
    qid = next(q for q, s in t.queries.items() if s == "revenue?")
    assert t.qrels[qid] == {"a.png": 1, "b.png": 1}


def test_beir_layout_and_language_filter():
    corpus = [{"corpus-id": 1, "image": _img("x"), "markdown": "net profit table"}, {"corpus-id": 2, "image": _img("y")}]
    queries = [{"query-id": "q1", "query": "net profit", "language": "english"},
               {"query-id": "q2", "query": "bénéfice net", "language": "french"}]
    qrels = [{"query-id": "q1", "corpus-id": 1, "score": 2}, {"query-id": "q2", "corpus-id": 1, "score": 1}]
    t = task_from_beir("toy", corpus, queries, qrels, language="english")
    assert t.queries == {"q1": "net profit"} and t.qrels == {"q1": {"1": 2}}
    assert t.corpus_text == {"1": "net profit table"}


def test_evaluate_task_end_to_end_offline(tmp_path):
    texts = ["revenue from operations 9305", "dividend per share 4.5", "order book 14747", "employees 12000"]
    rows = [{"query": f"what is the {t.split()[0]}", "image": _img(t), "image_filename": f"{i}.png"} for i, t in enumerate(texts)]
    task = task_from_qa_rows("toy", rows)
    res = evaluate_task(task, ["bm25_ocr", "hashing"], {"hashing": HashingEmbedder()}, ks=(1, 5), cache_dir=tmp_path)
    assert res["bm25_ocr"]["n_queries"] == 4
    assert res["bm25_ocr"]["recall@1"] == 1.0  # OCR + BM25 solves this toy task
    assert res["hashing"]["ndcg@5"] == 1.0
    assert (tmp_path / "ocr_toy.json").exists()
    assert "| toy | bm25_ocr | 4 |" in markdown_table({"toy": res})


def test_suggest_threshold_separates_scores():
    run = {"a": ["d1"], "b": ["d2"], "c": ["x"], "d": ["y"]}
    qrels = {"a": {"d1": 1}, "b": {"d2": 1}, "c": {"d3": 1}, "d": {"d4": 1}}
    top1 = {"a": 0.8, "b": 0.7, "c": 0.4, "d": 0.3}
    out = suggest_threshold(top1, run, qrels)
    assert out == {"threshold": 0.7, "balanced_accuracy": 1.0}


def test_qa_helpers(tmp_path):
    p = tmp_path / "qa.jsonl"
    p.write_text('// comment\n{"question": "q?", "answer": "1", "type": "chart", "doc": "My Report.pdf", "page": 3}\n')
    rows = load_questions(p)
    assert rows[0]["id"] == "q2"
    assert page_hit([{"doc_id": "my-report-1a2b3c4d", "page": 3}], rows[0]) is True
    assert page_hit([{"doc_id": "my-report-2-1a2b3c4d", "page": 3}], rows[0]) is False
    recs = [
        {"type": "chart", "multimodal_correct": True, "text_only_correct": False, "multimodal_page_hit": True, "text_only_page_hit": None},
        {"type": "table", "multimodal_correct": False, "text_only_correct": False, "multimodal_page_hit": None, "text_only_page_hit": None},
    ]
    s = summarize(recs)
    assert s["multimodal"]["all"] == {"n": 2, "accuracy": 0.5, "page_hit_rate": 1.0, "errors": 0}
    assert "hybrid" not in s
    assert s["text_only"]["chart"]["accuracy"] == 0.0


def test_percentiles():
    out = percentiles([float(x) for x in range(1, 101)])
    assert out["n"] == 100 and out["p50_ms"] == 50.5 and out["p95_ms"] == 95.0


def test_qa_run_continues_after_a_stop(tmp_path):
    from types import SimpleNamespace

    from eval.qa_accuracy import run

    class FakeRAG:
        def __init__(self, stop_at=None):
            self.asked, self.stop_at = [], stop_at

        def ask(self, question):
            if question == self.stop_at:
                raise RuntimeError("session ended")
            self.asked.append(question)
            return SimpleNamespace(answer="42", citations=[], queries_tried=[question], timings_ms={"total": 1.0})

        ask_text_baseline = ask

        def retrieve(self, question, top_k=5):
            return []

        retrieve_text = retrieve

    qs = [{"id": f"q{i}", "type": "table", "question": f"question {i}", "answer": "42"} for i in range(3)]
    progress = tmp_path / "qa_progress.jsonl"
    with pytest.raises(RuntimeError):
        run(qs, FakeRAG(stop_at="question 2"), progress, {"model": "a"})
    with progress.open("a", encoding="utf-8") as f:
        f.write('\n{"setup": {"mod')  # cut off mid-write

    rag = FakeRAG()
    records = run(qs, rag, progress, {"model": "a"})
    assert [r["id"] for r in records] == ["q0", "q1", "q2"]
    assert set(rag.asked) == {"question 2"}

    other = FakeRAG()
    run(qs, other, progress, {"model": "b"})
    assert len(set(other.asked)) == 3


def test_out_of_memory_costs_one_answer_not_the_run(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from eval.qa_accuracy import run, summarize

    class OutOfMemoryError(RuntimeError):
        pass

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeRAG:
        def ask(self, question):
            if question == "big":
                raise OutOfMemoryError("CUDA out of memory")
            return SimpleNamespace(answer="42", citations=[], queries_tried=[question], timings_ms={"total": 1.0})

        ask_text_baseline = ask

        def retrieve(self, question, top_k=5):
            return []

        retrieve_text = retrieve

    qs = [{"id": "a", "type": "table", "question": "small", "answer": "42"},
          {"id": "b", "type": "table", "question": "big", "answer": "42"}]
    records = run(qs, FakeRAG(), tmp_path / "p.jsonl", {})
    assert [r["multimodal_correct"] for r in records] == [True, False]
    assert records[1]["multimodal_error"] == "out of GPU memory"
    s = summarize(records)["multimodal"]
    assert s["table"]["accuracy"] == 0.5 and s["table"]["errors"] == 1 and s["all"]["errors"] == 1


def test_any_other_error_still_stops_the_run(tmp_path):
    from eval.qa_accuracy import run

    class FakeRAG:
        def ask(self, question):
            raise ValueError("bug")

        ask_text_baseline = ask

        def retrieve(self, question, top_k=5):
            return []

        retrieve_text = retrieve

    with pytest.raises(ValueError):
        run([{"id": "a", "type": "table", "question": "q", "answer": "1"}], FakeRAG(), tmp_path / "p.jsonl", {})


def test_search_rank_is_scored_apart_from_the_cited_pages(tmp_path):
    from types import SimpleNamespace

    from eval.qa_accuracy import run, summarize
    from mmrag.types import Hit, Page

    def hits(*pages):
        return [Hit(page=Page(doc_id="rep-1a2b3c4d", page=p, image_path=""), score=1.0) for p in pages]

    class FakeRAG:
        def ask(self, question):  # the agent ends up citing page 9, not the answer page
            return SimpleNamespace(answer="42", citations=[h.citation() for h in hits(9)], queries_tried=[question],
                                   timings_ms={"total": 1.0}, attempts=[{"answer": "42", "pages": ["x"], "supported": False}])

        ask_text_baseline = ask_hybrid = ask

        def retrieve(self, question, top_k=5):
            return hits(4, 3, 7)[:top_k]

        def retrieve_text(self, question, top_k=5):
            return hits(5, 6)[:top_k]

        retrieve_hybrid = retrieve

    qs = [{"id": "a", "type": "table", "question": "q", "answer": "42", "doc": "rep.pdf", "page": 3}]
    records = run(qs, FakeRAG(), tmp_path / "p.jsonl", {}, systems=("multimodal", "hybrid", "text_only"))
    assert records[0]["multimodal_search_rank"] == 2 and records[0]["text_only_search_rank"] is None
    assert records[0]["multimodal_page_hit"] is False and '"supported": false' in records[0]["multimodal_attempts"]
    s = summarize(records)
    assert s["multimodal"]["all"]["search_recall@1"] == 0.0 and s["multimodal"]["all"]["search_recall@3"] == 1.0
    assert s["multimodal"]["all"]["search_mrr@10"] == 0.5 and s["text_only"]["all"]["search_recall@10"] == 0.0
    assert set(s) == {"multimodal", "hybrid", "text_only"}


def test_latency_records_a_failed_request_instead_of_stopping():
    import httpx

    from eval.latency import measure

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        q = json.loads(request.content)["question"]
        if q == "big":
            return httpx.Response(500, json={"error": "OutOfMemoryError: CUDA out of memory"})
        return httpx.Response(200, json={"answer": "42"}, headers={"X-Process-Time-Ms": "5.0"})

    with httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler)) as c:
        res = measure(c, ["a", "big", "b"], warmup=1)
    assert res["valid"] is False and res["client"]["n"] == 2
    assert res["failed"] == [{"question": "big", "status": 500, "error": "OutOfMemoryError: CUDA out of memory"}]


def test_stop_on_error_does_not_save_the_failed_question(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from eval.qa_accuracy import StoppedOnError, load_progress, run

    class OutOfMemoryError(RuntimeError):
        pass

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))

    class FakeRAG:
        def ask(self, question):
            if question == "big":
                raise OutOfMemoryError("CUDA out of memory")
            return SimpleNamespace(answer="42", citations=[], queries_tried=[question], timings_ms={"total": 1.0})

        ask_text_baseline = ask

        def retrieve(self, question, top_k=5):
            return []

        retrieve_text = retrieve

    qs = [{"id": "a", "type": "table", "question": "small", "answer": "42"},
          {"id": "b", "type": "table", "question": "big", "answer": "42"}]
    progress = tmp_path / "p.jsonl"
    with pytest.raises(StoppedOnError):
        run(qs, FakeRAG(), progress, {}, stop_on_error=True)
    assert set(load_progress(progress, {})) == {"a"}


def test_system_variants_pass_their_context_setup():
    from types import SimpleNamespace

    from eval.qa_accuracy import parse_system, run, summarize

    assert parse_system("hybrid_p5_text") == ("hybrid", 5, True)
    assert parse_system("multimodal") == ("multimodal", None, False)
    for bad in ("text_only_text", "hybrid_p0", "hybrid_text_p5", "bm25"):
        with pytest.raises(ValueError):
            parse_system(bad)

    calls = []

    class FakeRAG:
        def ask_hybrid(self, question, **kw):
            calls.append(kw)
            return SimpleNamespace(answer="42", citations=[], queries_tried=[question], timings_ms={"total": 1.0})

        def ask_text_baseline(self, question, **kw):
            calls.append(kw)
            return SimpleNamespace(answer="7", citations=[], queries_tried=[question], timings_ms={"total": 1.0})

        def retrieve_hybrid(self, question, top_k=5):
            return []

        retrieve_text = retrieve_hybrid

    qs = [{"id": "a", "type": "table", "question": "q", "answer": "42"}]
    records = run(qs, FakeRAG(), None, {}, systems=("hybrid", "hybrid_p5", "hybrid_p5_text", "text_only_p5"))
    assert calls == [{}, {"context_pages": 5}, {"context_pages": 5, "page_text": True}, {"context_pages": 5}]
    s = summarize(records)
    assert list(s) == ["hybrid", "hybrid_p5", "hybrid_p5_text", "text_only_p5"]
    assert s["hybrid_p5_text"]["all"]["accuracy"] == 1.0 and s["text_only_p5"]["all"]["accuracy"] == 0.0


def test_choose_variant_needs_a_clear_practice_gain():
    from eval.choose_variant import choose, settings_for

    def summary(**right):
        return {k: {"all": {"n": 41, "accuracy": v / 41, "errors": 0}} for k, v in right.items()}

    def records(**secs):
        return [{f"{k}_latency_ms": str(s * 1000) for k, s in secs.items()}]

    cands = ["hybrid_p5", "hybrid_text", "hybrid_p5_text"]
    lat = records(hybrid=19, hybrid_p5=28, hybrid_text=25, hybrid_p5_text=36)
    # one answer better is not enough
    assert choose(summary(hybrid=19, hybrid_p5=20, hybrid_text=19, hybrid_p5_text=18), lat, cands)["choice"] == "hybrid"
    # the most right wins; a tie goes to the faster one
    assert choose(summary(hybrid=19, hybrid_p5=23, hybrid_text=23, hybrid_p5_text=22), lat, cands)["choice"] == "hybrid_text"
    # too slow does not count
    slow = records(hybrid=19, hybrid_p5=28, hybrid_text=25, hybrid_p5_text=50)
    assert choose(summary(hybrid=19, hybrid_p5=19, hybrid_text=19, hybrid_p5_text=30), slow, cands)["choice"] == "hybrid"
    s = summary(hybrid=19, hybrid_p5=19, hybrid_text=19, hybrid_p5_text=30)
    s["hybrid_p5_text"]["all"]["errors"] = 1
    assert choose(s, lat, cands)["choice"] == "hybrid"
    assert settings_for("hybrid_p5_text") == {"MMRAG_SEARCH": "hybrid", "MMRAG_CONTEXT_PAGES": "5", "MMRAG_PAGE_TEXT": "true"}
    assert settings_for("hybrid") == {"MMRAG_SEARCH": "hybrid", "MMRAG_PAGE_TEXT": "false"}
