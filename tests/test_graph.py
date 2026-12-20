from mmrag.generators.base import Generator
from mmrag.graph import build_graph
from mmrag.types import Hit, Page


def hit(key_page: int, score: float) -> Hit:
    return Hit(page=Page(doc_id="d", page=key_page, image_path=""), score=score, norm_score=score)


class FakeGen(Generator):
    def __init__(self, verdicts=None):
        self.verdicts = list(verdicts or [])
        self.answered_with = []
        self.rewrites = 0

    def answer(self, question, pages, mode="image"):
        self.answered_with.append([p.page for p in pages])
        return "answer"

    def rewrite(self, question, tried):
        self.rewrites += 1
        return f"rewrite{self.rewrites}"

    def verify(self, question, answer, pages, mode="image"):
        return self.verdicts.pop(0) if self.verdicts else True


def test_confident_retrieval_skips_rewrite():
    gen = FakeGen()
    g = build_graph(lambda q: [hit(1, 0.8), hit(2, 0.5)], gen, context_pages=1, confidence_threshold=0.5)
    out = g.invoke({"question": "q"})
    assert gen.rewrites == 0 and out["tried"] == ["q"] and out["supported"] is True
    assert gen.answered_with == [[1]]


def test_weak_retrieval_rewrites_until_limit_and_keeps_best_pages():
    rounds = {"q": [hit(1, 0.30)], "rewrite1": [hit(2, 0.20)], "rewrite2": [hit(3, 0.35)]}
    gen = FakeGen()
    g = build_graph(lambda q: rounds[q], gen, context_pages=2, confidence_threshold=0.5, max_retries=2)
    out = g.invoke({"question": "q"})
    assert out["tried"] == ["q", "rewrite1", "rewrite2"]
    assert out["confidence"] == 0.35
    assert gen.answered_with == [[3, 1]]  # pooled across rounds, best first


def test_rewrite_that_finds_strong_page_stops_early():
    rounds = {"q": [hit(1, 0.2)], "rewrite1": [hit(2, 0.9)]}
    gen = FakeGen()
    g = build_graph(lambda q: rounds[q], gen, context_pages=1, confidence_threshold=0.5, max_retries=3)
    out = g.invoke({"question": "q"})
    assert gen.rewrites == 1 and gen.answered_with == [[2]] and out["supported"]


def test_failed_verification_sets_pages_aside_and_retries():
    rounds = {"q": [hit(1, 0.9), hit(2, 0.8)], "rewrite1": [hit(3, 0.7)]}
    gen = FakeGen(verdicts=[False, True])
    g = build_graph(lambda q: rounds[q], gen, context_pages=1, confidence_threshold=0.5, max_retries=2)
    out = g.invoke({"question": "q"})
    assert gen.answered_with == [[1], [2]]  # page 1 rejected, next best used
    assert out["supported"] is True and out["rejected"] == ["d#p1"]


def test_verification_never_passes_is_bounded():
    gen = FakeGen(verdicts=[False] * 10)
    g = build_graph(lambda q: [hit(1, 0.9)], gen, context_pages=1, confidence_threshold=0.5, max_retries=2)
    out = g.invoke({"question": "q"})
    assert gen.rewrites == 2 and out["supported"] is False
    assert gen.answered_with == [[1], [1], [1]]  # falls back to the pool when every page was rejected


def test_verify_disabled():
    gen = FakeGen(verdicts=[False])
    g = build_graph(lambda q: [hit(1, 0.9)], gen, verify=False)
    out = g.invoke({"question": "q"})
    assert "supported" not in out and gen.verdicts == [False]
