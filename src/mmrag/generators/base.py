from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Literal

from .. import prompts
from ..types import Page

_DEGENERATE = re.compile(r"^(.)\1{15,}")  # e.g. "!!!!!!!!": what non-finite scores decode to


def is_degenerate(text: str) -> bool:
    return bool(_DEGENERATE.match(text.strip()))

Mode = Literal["image", "text", "image_text"]
# A chat turn is a list of parts: {"type": "text", "text": ...} or {"type": "image", "path": ...}
Parts = list[dict]


def page_label(i: int) -> str:
    return f"P{i + 1}"


def context_parts(pages: list[Page], mode: Mode, max_chars_per_page: int = 6000) -> Parts:
    """Pages as chat parts. In ``image`` mode the VLM sees the rendered page;
    in ``text`` mode (the baseline) it sees only the extracted text; in
    ``image_text`` mode it sees the page image followed by the page's text."""
    parts: Parts = []
    for i, p in enumerate(pages):
        header = f"[{page_label(i)}] {p.doc_id}, page {p.page}"
        if mode in ("image", "image_text"):
            parts.append({"type": "text", "text": header})
            parts.append({"type": "image", "path": p.image_path})
            if mode == "image_text" and p.text:
                body = p.text[:max_chars_per_page]
                parts.append({"type": "text", "text": f"Text of [{page_label(i)}] (from the PDF, table columns may be out of order):\n{body}"})
        else:
            body = (p.text or "")[:max_chars_per_page] or "(no extractable text)"
            parts.append({"type": "text", "text": f"{header}\n{body}"})
    return parts


class Generator(ABC):
    name = "base"

    @abstractmethod
    def answer(self, question: str, pages: list[Page], mode: Mode = "image") -> str: ...

    @abstractmethod
    def rewrite(self, question: str, tried: list[str]) -> str: ...

    @abstractmethod
    def verify(self, question: str, answer: str, pages: list[Page], mode: Mode = "image") -> bool: ...


class ChatGenerator(Generator):
    """Shared prompting for chat-style VLM backends; subclasses implement ``_chat``."""

    @abstractmethod
    def _chat(self, system: str, parts: Parts, max_new_tokens: int | None = None) -> str: ...

    def answer(self, question: str, pages: list[Page], mode: Mode = "image") -> str:
        parts = context_parts(pages, mode) + [{"type": "text", "text": f"Question: {question}"}]
        return self._chat(prompts.ANSWER_SYSTEM, parts).strip()

    def rewrite(self, question: str, tried: list[str]) -> str:
        text = prompts.REWRITE_PROMPT.format(question=question, tried="; ".join(tried) or "none")
        out = self._chat("You rewrite search queries.", [{"type": "text", "text": text}], max_new_tokens=48)
        out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
        return out or question

    def verify(self, question: str, answer: str, pages: list[Page], mode: Mode = "image") -> bool:
        if answer.strip().upper().startswith(prompts.NOT_FOUND):
            return False
        text = prompts.VERIFY_PROMPT.format(question=question, answer=answer)
        out = self._chat("You check answers against documents.", context_parts(pages, mode) + [
            {"type": "text", "text": text}
        ], max_new_tokens=4)
        return out.strip().upper().startswith("YES")
