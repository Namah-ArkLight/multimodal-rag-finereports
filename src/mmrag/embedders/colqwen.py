"""ColQwen2 page-image embedder (needs a GPU; a free Colab/Kaggle T4 works).

ColQwen2 (Faysse et al., "ColPali", 2024) feeds the page image through the
Qwen2-VL vision-language backbone and projects every output token to a
128-d vector. A page becomes ~700 patch vectors and a query ~20 token vectors,
matched with late interaction (MaxSim), so tables and charts are retrieved
from their pixels with no OCR or chunking.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from PIL import Image

from ..types import Page
from .base import MultiVectorEmbedder

log = logging.getLogger(__name__)


def strip_padding(embeddings, attention_mask) -> list[np.ndarray]:
    """Turn a padded ``(B, T, D)`` batch into a list of ``(n_i, D)`` arrays.

    ColQwen2 zeroes the vectors of padding tokens (and, for images, of
    non-image tokens), so rows that are masked out or all-zero are dropped:
    storing them would waste space and they never win a MaxSim anyway.
    """
    out = []
    emb = embeddings.float().cpu().numpy()
    mask = attention_mask.bool().cpu().numpy()
    for e, m in zip(emb, mask):
        e = e[m]
        e = e[np.linalg.norm(e, axis=1) > 1e-6]
        out.append(np.ascontiguousarray(e, dtype=np.float32))
    return out


def pick_dtype(device: str, dtype: str = "auto"):
    """``auto``: bfloat16 on Ampere or newer GPUs, float16 on older ones (a T4
    only emulates bfloat16, which is much slower), float32 on CPU.
    Override with MMRAG_DTYPE=bfloat16|float16|float32."""
    import torch

    if dtype != "auto":
        return getattr(torch, dtype)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.float32


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ColQwen2Embedder(MultiVectorEmbedder):
    name = "colqwen2"
    dim = 128

    def __init__(
        self,
        model_name: str = "vidore/colqwen2-v1.0",
        device: str = "auto",
        dtype: str = "auto",
        image_batch_size: int = 4,
        query_batch_size: int = 32,
    ):
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        self.device = pick_device(device)
        dtype = pick_dtype(self.device, dtype)
        log.info("loading %s on %s (%s)", model_name, self.device, dtype)
        self.model = ColQwen2.from_pretrained(model_name, dtype=dtype, device_map=self.device).eval()
        self.processor = ColQwen2Processor.from_pretrained(model_name)
        self.image_batch_size = image_batch_size
        self.query_batch_size = query_batch_size
        self._torch = torch

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(images), self.image_batch_size):
            chunk = [im.convert("RGB") for im in images[i : i + self.image_batch_size]]
            batch = self.processor.process_images(chunk).to(self.model.device)
            with self._torch.inference_mode():
                emb = self.model(**batch)
            out.extend(strip_padding(emb, batch["attention_mask"]))
        return out

    def embed_pages(self, pages: list[Page]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(pages), self.image_batch_size):
            chunk = pages[i : i + self.image_batch_size]
            images = []
            for p in chunk:
                with Image.open(p.image_path) as im:
                    images.append(im.convert("RGB"))
            out.extend(self.embed_images(images))
            if len(out) % 100 < self.image_batch_size or len(out) == len(pages):
                log.info("embedded %d of %d pages", len(out), len(pages))
        return out

    def embed_queries(self, queries: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(queries), self.query_batch_size):
            batch = self.processor.process_queries(queries=list(queries[i : i + self.query_batch_size]))
            batch = batch.to(self.model.device)
            with self._torch.inference_mode():
                emb = self.model(**batch)
            out.extend(strip_padding(emb, batch["attention_mask"]))
        return out
