import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path / "d"))
    from mmrag import api

    api.get_rag.cache_clear()
    yield TestClient(api.app)
    api.get_rag.cache_clear()


def test_api_flow(client, synthetic):
    assert client.get("/health").json()["pages_indexed"] == 0
    pdf = next((synthetic / "pdfs").glob("kestrel*.pdf"))
    r = client.post("/ingest", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
    assert r.status_code == 200 and r.json()["pages_indexed"] == 4
    doc_id = r.json()["doc_id"]

    r = client.post("/query", json={"question": "What was the revenue from operations of Kestrel Rail Systems?"})
    body = r.json()
    assert r.status_code == 200 and body["citations"][0]["page"] == 2
    assert float(r.headers["X-Process-Time-Ms"]) > 0

    r = client.post("/query", json={"question": "order book of Kestrel", "text_baseline": True})
    assert r.status_code == 200 and r.json()["citations"]

    img = client.get(f"/pages/{doc_id}/2")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(f"/pages/{doc_id}/99").status_code == 404


def test_api_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    r = client.post("/ingest", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
