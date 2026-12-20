"""Download-free generator for CPU tests: returns the page line that best
overlaps the question. It reads page *text*, so it cannot read charts; it only
exists to run the pipeline end to end without a GPU."""

from __future__ import annotations

import re

from .. import prompts
from ..embedders.hashing import tokenize
from ..types import Page
from .base import Generator, Mode, page_label

_FIGURE = re.compile(r"(?<![\w.,])(?!(?:19|20)\d\d\b)\d[\d,]*(?:\.\d+)?(?![\w])")

ABBREVIATIONS = {
    "fy": "fiscal year",
    "pat": "profit after tax",
    "pbt": "profit before tax",
    "yoy": "year on year",
    "ebitda": "earnings before interest tax depreciation amortisation ebitda",
    "eps": "earnings per share",
    "capex": "capital expenditure",
    "opm": "operating profit margin",
    "rev": "revenue",
}


class ExtractiveGenerator(Generator):
    name = "extractive"

    def answer(self, question: str, pages: list[Page], mode: Mode = "image") -> str:
        q = set(tokenize(question))
        lines = [
            (i, line.strip(), set(tokenize(line)))
            for i, p in enumerate(pages)
            for line in (p.text or "").splitlines()
            if tokenize(line)
        ]
        if not lines:
            return prompts.NOT_FOUND
        # weight question words by how rare they are among the context lines, so the
        # company name (on every page) counts less than "order book" or "EBITDA"
        df: dict[str, int] = {}
        for _, _, toks in lines:
            for t in toks & q:
                df[t] = df.get(t, 0) + 1
        best, best_score, best_i = "", 0.0, -1
        for i, line, toks in lines:
            overlap = sum(1.0 / df[t] for t in toks & q)
            # financial answers are usually figures: favour lines with a number that is not a year
            score = overlap + (1.0 if overlap and _FIGURE.search(line) else 0.0)
            if score > best_score:
                best, best_score, best_i = line, score, i
        if best_i < 0:
            return prompts.NOT_FOUND
        return f"{best} [{page_label(best_i)}]"

    def rewrite(self, question: str, tried: list[str]) -> str:
        words = re.findall(r"\w+|\W+", question)
        out = "".join(ABBREVIATIONS.get(w.lower(), w) for w in words)
        if out == question or out in tried:
            out = f"{question} table chart annual report"
        return out

    def verify(self, question: str, answer: str, pages: list[Page], mode: Mode = "image") -> bool:
        return not answer.upper().startswith(prompts.NOT_FOUND)
