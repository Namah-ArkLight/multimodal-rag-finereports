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
