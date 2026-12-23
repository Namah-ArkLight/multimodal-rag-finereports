"""FastAPI service.

    uvicorn mmrag.api:app --host 0.0.0.0 --port 8000

Endpoints: ``GET /health``, ``POST /ingest`` (PDF upload), ``POST /query``,
``GET /pages/{doc_id}/{page}`` (rendered page image, for the UI's citations).
Every response carries an ``X-Process-Time-Ms`` header; ``eval/latency.py``
uses the API to measure p50/p95 end-to-end latency.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import threading
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import MultimodalRAG

log = logging.getLogger("mmrag.api")
app = FastAPI(title="Multimodal RAG over financial reports", version="0.1.0")
_lock = threading.Lock()  # models are not re-entrant; serialise GPU work


@lru_cache(maxsize=1)
def get_rag() -> MultimodalRAG:
    rag = MultimodalRAG(Settings.from_env())
    rag.generator  # load it now, not inside the first query
    return rag


class QueryIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    text_baseline: bool = False


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response


@app.get("/health")
def health() -> dict:
    rag = get_rag()
    return {
        "status": "ok",
        "embedder": rag.embedder.name,
        "generator": rag.generator.name,
        "pages_indexed": rag.store.count(),
    }


@app.post("/query")
def query(body: QueryIn):
    rag = get_rag()
    with _lock:
        try:
            if body.text_baseline:
                ans = rag.ask_text_baseline(body.question)
            elif rag.settings.search == "hybrid":
                ans = rag.ask_hybrid(body.question)
            else:
                ans = rag.ask(body.question)
        except Exception as e:  # say what failed instead of a bare 500
            log.exception("query failed: %s", body.question)
            if type(e).__name__ == "OutOfMemoryError":
                import torch

                torch.cuda.empty_cache()
            return JSONResponse(status_code=500, content={"error": f"{type(e).__name__}: {str(e)[:500]}"})
    return asdict(ans)


@app.post("/ingest")
def ingest(file: UploadFile = File(...)) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "upload a .pdf file")
    rag = get_rag()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename).name)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / safe
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        with _lock:
            pages = rag.ingest([dest])
    return {"doc_id": pages[0].doc_id if pages else None, "pages_indexed": len(pages)}


@app.get("/pages/{doc_id}/{page}")
def page_image(doc_id: str, page: int):
    rag = get_rag()
    p = rag.catalog.get(f"{doc_id}#p{page}")
    if p is None or not Path(p.image_path).exists():
        raise HTTPException(404, "page not found")
    return FileResponse(p.image_path, media_type="image/png")
