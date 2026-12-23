"""Qwen2.5-VL answer generator via Hugging Face transformers (GPU).

The 3B model in fp16 needs ~8 GB of VRAM, so it shares a free 16 GB T4 with
ColQwen2. ``max_pixels`` caps the visual tokens per page (1280*28*28 ~ 1.0 MP,
about 1280 tokens), which keeps three pages of context inside T4 memory while
leaving table digits legible. Pages are resized to that cap here, before the
processor sees them: transformers 5 can keep the checkpoint's own 12.8 MP
limit instead, which doubles the tokens of an A4 page and ran a T4 out of memory.
"""

from __future__ import annotations

import logging
import math

from PIL import Image

from .base import ChatGenerator, Parts, is_degenerate  # noqa: F401 (re-exported)

log = logging.getLogger(__name__)

A4_PIXELS = 1190 * 1684  # an A4 page rendered at the default 144 dpi


def page_budget(im: Image.Image, max_pixels: int, scale_spreads: bool = True) -> int:
    """Pixel budget for one page image. With ``scale_spreads`` a page larger
    than A4 (a two-page spread is about twice the area) gets up to twice the
    budget, so each printed page keeps the same detail."""
    if not scale_spreads:
        return max_pixels
    return int(max_pixels * min(2.0, max(1.0, im.width * im.height / A4_PIXELS)))




def fit_to_pixels(im: Image.Image, max_pixels: int, factor: int = 28) -> Image.Image:
    """Shrink ``im`` to sides that are multiples of ``factor`` with at most
    ``max_pixels`` pixels (the rule of Qwen2-VL's ``smart_resize``), keeping the
    aspect ratio. Each 28x28 block becomes one visual token."""
    w, h = im.size
    h_bar, w_bar = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    return im if (w_bar, h_bar) == (w, h) else im.resize((w_bar, h_bar), Image.BICUBIC)


_ORIGINAL_USE_GQA = None


def restore_gqa() -> None:
    """Undo ``_repeat_kv_on_old_gpus`` (used by eval.gpu_check to compare)."""
    if _ORIGINAL_USE_GQA is not None:
        from transformers.integrations import sdpa_attention

        sdpa_attention.use_gqa_in_sdpa = _ORIGINAL_USE_GQA


def _repeat_kv_on_old_gpus(torch, device: str) -> None:
    """Before Ampere there is no flash kernel, and SDPA with ``enable_gqa`` then
    falls back to the math kernel, which builds the full tokens x tokens
    attention matrix (about 4 GB for three pages). Repeating the key/value heads
    instead lets the memory-efficient kernel run. Same result, less memory."""
    if not device.startswith("cuda") or torch.cuda.get_device_capability(device)[0] >= 8:
        return
    try:
        from transformers.integrations import sdpa_attention
    except ImportError:
        return
    if hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        global _ORIGINAL_USE_GQA
        _ORIGINAL_USE_GQA = _ORIGINAL_USE_GQA or sdpa_attention.use_gqa_in_sdpa
        sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
        log.info("GPU before Ampere: attention repeats key/value heads instead of using enable_gqa")


class QwenVLGenerator(ChatGenerator):
    name = "qwen_vl"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "auto",
        dtype: str = "auto",
        vision_dtype: str = "auto",
        max_new_tokens: int = 256,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1280 * 28 * 28,
        scale_spreads: bool = False,
        repeat_kv: bool = True,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        from ..embedders.colqwen import pick_device, pick_dtype

        self.device = pick_device(device)
        # auto: bfloat16 on Ampere or newer, float16 on a T4. Not bfloat16 on a T4: it has no
        # memory-efficient attention kernel there and is emulated, so the void final run of
        # 23 Dec 2026 ran out of memory on 28-30 of 100 questions and took ~54 s per answer.
        dtype = pick_dtype(self.device, dtype)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, dtype=dtype, device_map=self.device, attn_implementation="sdpa"
        ).eval()
        # The image encoder overflows in float16 on some pages (non-finite image features,
        # decoded as "!!!!"; results/gpu_check_20261223), so with a float16 language model it
        # runs in float32. Its features are cast back to the language model's dtype.
        if vision_dtype == "auto":
            vision_dtype = "float32" if dtype == torch.float16 else str(dtype).removeprefix("torch.")
        visual = getattr(self.model, "visual", None) or self.model.model.visual
        visual.to(getattr(torch, vision_dtype))
        self.vision_dtype = vision_dtype
        log.info("loaded %s on %s: language model %s, image encoder %s", model_name, self.device, dtype, vision_dtype)
        # The processor applies its own cap: set it to the largest budget (a spread's), since
        # fit_to_pixels has already sized each page to its own budget.
        cap = 2 * max_pixels if scale_spreads else max_pixels
        self.processor = AutoProcessor.from_pretrained(model_name, min_pixels=min_pixels, max_pixels=cap)
        self.max_pixels = max_pixels
        self.scale_spreads = scale_spreads
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        if repeat_kv:
            _repeat_kv_on_old_gpus(torch, self.device)
        self._logged_size = False
        self.degenerate_outputs = 0
        self.degenerate_calls: list[tuple] = []  # (system, parts, max_new_tokens), for eval.gpu_check
        self._torch = torch

    def prepare(self, system: str, parts: Parts):
        """Model inputs for one call (on the model's device) and the number of images."""
        content, images = [], []
        for part in parts:
            if part["type"] == "image":
                with Image.open(part["path"]) as im:
                    im = im.convert("RGB")
                    images.append(fit_to_pixels(im, page_budget(im, self.max_pixels, self.scale_spreads)))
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
        return inputs, len(images)

    def _chat(self, system: str, parts: Parts, max_new_tokens: int | None = None) -> str:
        inputs, n_images = self.prepare(system, parts)
        if not self._logged_size:
            log.info("first prompt: %d tokens for %d page image(s)", inputs["input_ids"].shape[1], n_images)
            self._logged_size = True
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens or self.max_new_tokens, do_sample=False
            )
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        if is_degenerate(text):
            self.degenerate_outputs += 1
            self.degenerate_calls.append((system, parts, max_new_tokens))
            log.warning("degenerate output %r (%d images, %d tokens)", text[:20], n_images, inputs["input_ids"].shape[1])
        return text
