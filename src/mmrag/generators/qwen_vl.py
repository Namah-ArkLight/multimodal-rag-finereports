"""Qwen2.5-VL answer generator via Hugging Face transformers (GPU).

The 3B model in fp16 needs ~8 GB of VRAM, so it shares a free 16 GB T4 with
ColQwen2. ``max_pixels`` caps the visual tokens per page (1280*28*28 ~ 1.0 MP,
about 1280 tokens), which keeps three pages of context inside T4 memory while
leaving table digits legible.
"""

from __future__ import annotations

import logging

from PIL import Image

from .base import ChatGenerator, Parts

log = logging.getLogger(__name__)


class QwenVLGenerator(ChatGenerator):
    name = "qwen_vl"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "auto",
        max_new_tokens: int = 256,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        from ..embedders.colqwen import pick_device

        self.device = pick_device(device)
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        log.info("loading %s on %s (%s)", model_name, self.device, dtype)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, dtype=dtype, device_map=self.device, attn_implementation="sdpa"
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_name, min_pixels=min_pixels, max_pixels=max_pixels)
        self.max_new_tokens = max_new_tokens
        self._torch = torch

    def _chat(self, system: str, parts: Parts, max_new_tokens: int | None = None) -> str:
        content, images = [], []
        for part in parts:
            if part["type"] == "image":
                with Image.open(part["path"]) as im:
                    images.append(im.convert("RGB"))
                content.append({"type": "image"})
            else:
                content.append({"type": "text", "text": part["text"]})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images or None, padding=True, return_tensors="pt").to(
            self.model.device
        )
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens or self.max_new_tokens, do_sample=False
            )
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
