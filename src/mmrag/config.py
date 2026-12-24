"""Runtime configuration, read from environment variables (prefix ``MMRAG_``).

Every setting has a default that runs on a laptop CPU with no downloads
(hashing embedder + extractive generator + in-process Qdrant). Switch to the
real models on a GPU with::

    MMRAG_EMBEDDER=colqwen2 MMRAG_GENERATOR=qwen_vl
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path


def _env(name: str, default):
    raw = os.environ.get(f"MMRAG_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, Path):
        return Path(raw)
    return raw


@dataclass
class Settings:
    # storage
    data_dir: Path = Path("data")
    qdrant_url: str = ""  # e.g. http://localhost:6333 ; empty -> embedded Qdrant
    qdrant_path: str = ""  # embedded Qdrant folder; empty -> <data_dir>/qdrant ; ":memory:" -> in-memory
    collection: str = "finreports"
    embeddings_dir: str = ""  # keep each report's page embeddings here and reuse them; empty -> off

    # ingestion
    render_dpi: int = 144  # ~1190x1684 px for A4; ColQwen2 resizes internally
    ocr_if_no_text: bool = True  # OCR scanned pages so the text baseline is fair
    text_mode: str = "rows"  # rows (keeps table rows, follows columns) | blocks (PyMuPDF's order); baseline text only

    # models
    embedder: str = "hashing"  # hashing | colqwen2
    colqwen_model: str = "vidore/colqwen2-v1.0"
    generator: str = "extractive"  # extractive | qwen_vl | openai
    vlm_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    openai_base_url: str = ""  # e.g. a vLLM server: http://localhost:8000/v1
    openai_model: str = ""
    device: str = "auto"  # auto | cuda | cpu | mps
    vlm_dtype: str = ""  # dtype for the answer model only; empty -> same as dtype
    vlm_vision_dtype: str = "auto"  # its image encoder; auto: float32 when the model runs in float16
    # A page twice the area of A4 (a two-page spread) gets twice the image tokens. Off: on a T4 the answer model
    # runs in bfloat16, which only has the math attention kernel there, and doubled spreads ran out of memory.
    vlm_scale_spreads: bool = False
    vlm_device: str = ""  # GPU for the answer model, e.g. cuda:1 on a 2-GPU machine; empty -> same as device
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    max_new_tokens: int = 256

    # retrieval + agent
    top_k: int = 5  # pages returned by retrieval
    context_pages: int = 3  # pages shown to the generator
    page_text: bool = False  # with page images, also give the generator each page's PDF text
    prefetch_k: int = 0  # 0: exact MaxSim over every page; N: shortlist N pages by the mean vector first
    confidence_threshold: float = 0.45  # normalised MaxSim below this -> rewrite query
    max_retries: int = 2  # query rewrites allowed per question
    verify_answers: bool = True  # self-check that the answer is supported by the pages
    search: str = "hybrid"  # what the API answers with: hybrid (ColQwen2 + BM25) or image (ColQwen2 only)
    answer_policy: str = "best"  # best: a checked answer, else the first real one | last: the last attempt (run 1)

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        kwargs = {}
        for f in fields(cls):
            if f.name == "extra":
                continue
            kwargs[f.name] = _env(f.name, f.default)
        return cls(**kwargs)

    @property
    def pages_dir(self) -> Path:
        return self.data_dir / "pages"

    @property
    def qdrant_location(self) -> str:
        """Where embedded Qdrant keeps its data when no server URL is given."""
        return self.qdrant_path or str(self.data_dir / "qdrant")

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "index" / "pages.jsonl"
