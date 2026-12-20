"""Checks of the GPU-path helpers that do not need model weights (skipped without torch)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_strip_padding_drops_masked_and_zero_rows():
    from mmrag.embedders.colqwen import strip_padding

    emb = torch.zeros(2, 4, 3)
    emb[0, :3] = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 0]])  # 3rd row zeroed (non-image token)
    emb[1, :1] = torch.tensor([[0, 0, 1.0]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]])
    out = strip_padding(emb.to(torch.bfloat16), mask)
    assert [o.shape for o in out] == [(2, 3), (1, 3)]
    assert out[0].dtype == np.float32


def test_gpu_modules_import():
    pytest.importorskip("colpali_engine")
    from colpali_engine.models import ColQwen2, ColQwen2Processor  # noqa: F401
    from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401

    from mmrag.embedders.colqwen import ColQwen2Embedder  # noqa: F401
    from mmrag.generators.qwen_vl import QwenVLGenerator  # noqa: F401
