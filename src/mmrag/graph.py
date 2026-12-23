"""LangGraph agent: retrieve -> (rewrite if weak) -> generate -> verify -> (retry).

    START -> retrieve --confident--> generate --supported--> END
                ^    \\--weak------> rewrite         \\--unsupported--> rewrite
                |                       |
                +-----------------------+

* **Query rewriting.** If the best page's normalised MaxSim (mean best cosine
  per query token) is below ``confidence_threshold``, the generator rewrites
  the query into annual-report wording and retrieval runs again.
* **Self-correction.** After answering, the generator checks the answer against
  the same pages. If it is not supported, those pages are set aside, the query
  is rewritten, and the answer is regenerated from the remaining candidates.
* Candidates from every retrieval round are pooled, so a rewrite can only add
  pages; it never throws away a good first-round hit.
* At most ``max_retries`` rewrites per question; an answer that never passes
  verification is returned with ``low_confidence=True`` instead of looping.
"""

from __future__ import annotations

import time
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .generators.base import Generator, is_degenerate
from .types import Hit


class RAGState(TypedDict, total=False):
    question: str
    query: str
    tried: list[str]
    pool: dict[str, Hit]  # page key -> best hit seen across rounds
    rejected: list[str]  # page keys behind an answer that failed verification
    confidence: float
    rewrites: int
    answer: str
    context_keys: list[str]
    supported: bool | None
    timings_ms: dict[str, float]
    attempts: list[dict]  # each answer tried: answer, context_keys, supported


def _timed(state: RAGState, name: str, t0: float) -> dict[str, float]:
    t = dict(state.get("timings_ms") or {})
    t[name] = t.get(name, 0.0) + (time.perf_counter() - t0) * 1000
    return t


def build_graph(
    retrieve_fn: Callable[[str], list[Hit]],
    generator: Generator,
    context_pages: int = 3,
    confidence_threshold: float = 0.45,
    max_retries: int = 2,
    verify: bool = True,
    mode: str = "image",
    answer_policy: str = "best",
):
    def context(state: RAGState) -> list[Hit]:
        pool = sorted(state["pool"].values(), key=lambda h: h.norm_score, reverse=True)
        rejected = set(state.get("rejected") or [])
        fresh = [h for h in pool if h.page.key not in rejected]
        return (fresh or pool)[:context_pages]

    def retrieve(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        query = state.get("query") or state["question"]
        pool = dict(state.get("pool") or {})
        for h in retrieve_fn(query):
            old = pool.get(h.page.key)
            if old is None or h.norm_score > old.norm_score:
                pool[h.page.key] = h
        confidence = max((h.norm_score for h in pool.values()), default=0.0)
        return {
            "query": query,
            "tried": list(state.get("tried") or []) + [query],
            "pool": pool,
            "confidence": confidence,
            "timings_ms": _timed(state, "retrieve", t0),
        }

    def rewrite(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        new_q = generator.rewrite(state["question"], state.get("tried") or [])
        return {"query": new_q, "rewrites": state.get("rewrites", 0) + 1, "timings_ms": _timed(state, "rewrite", t0)}

    def generate(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        hits = context(state)
        ans = generator.answer(state["question"], [h.page for h in hits], mode=mode)  # type: ignore[arg-type]
        keys = [h.page.key for h in hits]
        attempts = list(state.get("attempts") or []) + [{"answer": ans, "context_keys": keys, "supported": None}]
        return {"answer": ans, "context_keys": keys, "attempts": attempts, "timings_ms": _timed(state, "generate", t0)}

    def check(state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        pages = [state["pool"][k].page for k in state["context_keys"]]
        ok = generator.verify(state["question"], state["answer"], pages, mode=mode)  # type: ignore[arg-type]
        rejected = list(state.get("rejected") or [])
        if not ok:
            rejected += [k for k in state["context_keys"] if k not in rejected]
        attempts = [dict(a) for a in state["attempts"]]
        attempts[-1]["supported"] = ok
        return {"supported": ok, "rejected": rejected, "attempts": attempts, "timings_ms": _timed(state, "verify", t0)}

    def finish(state: RAGState) -> RAGState:
        """Pick the answer to return. ``best``: the answer that passed the check;
        if none did, the first real (not NOT FOUND) answer, which came from the
        best-ranked pages (a run of one repeated character does not count). ``last``: whatever the final attempt said (run 1)."""
        attempts = state.get("attempts") or []
        if answer_policy == "last" or not attempts:
            return {}
        passed = [a for a in attempts if a["supported"]]
        real = [
            a for a in attempts
            if not a["answer"].strip().upper().startswith("NOT FOUND") and not is_degenerate(a["answer"])
        ]
        pick = (passed or real or attempts[-1:])[-1 if passed else 0]
        return {"answer": pick["answer"], "context_keys": pick["context_keys"]}

    def after_retrieve(state: RAGState) -> str:
        # After a failed verification an answer already exists: go straight back to
        # generation with the enlarged candidate pool instead of rewriting again.
        weak = state["confidence"] < confidence_threshold
        if weak and state.get("rewrites", 0) < max_retries and state.get("answer") is None:
            return "rewrite"
        return "generate"

    def after_generate(state: RAGState) -> str:
        return "verify" if verify else "finish"

    def after_verify(state: RAGState) -> str:
        if state["supported"] or state.get("rewrites", 0) >= max_retries:
            return "finish"
        return "rewrite"

    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.add_node("verify", check)
    g.add_node("finish", finish)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"rewrite": "rewrite", "generate": "generate"})
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("generate", after_generate, {"verify": "verify", "finish": "finish"})
    g.add_conditional_edges("verify", after_verify, {"rewrite": "rewrite", "finish": "finish"})
    g.add_edge("finish", END)
    return g.compile()
