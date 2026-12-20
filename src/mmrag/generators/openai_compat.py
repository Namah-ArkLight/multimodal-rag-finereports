"""Generator for any OpenAI-compatible chat endpoint that accepts images,
e.g. Qwen2.5-VL served with vLLM (``vllm serve Qwen/Qwen2.5-VL-7B-Instruct``)
or a hosted VLM. Set MMRAG_OPENAI_BASE_URL / MMRAG_OPENAI_MODEL and the
OPENAI_API_KEY environment variable."""

from __future__ import annotations

import base64
import io

from PIL import Image

from .base import ChatGenerator, Parts


def image_data_url(path: str, max_side: int = 1600) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class OpenAICompatGenerator(ChatGenerator):
    name = "openai"

    def __init__(self, base_url: str | None, model: str, max_new_tokens: int = 256):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url)
        self.model = model
        self.max_new_tokens = max_new_tokens

    def _chat(self, system: str, parts: Parts, max_new_tokens: int | None = None) -> str:
        content = [
            {"type": "image_url", "image_url": {"url": image_data_url(p["path"])}}
            if p["type"] == "image"
            else {"type": "text", "text": p["text"]}
            for p in parts
        ]
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            max_tokens=max_new_tokens or self.max_new_tokens,
            temperature=0,
        )
        return resp.choices[0].message.content or ""
