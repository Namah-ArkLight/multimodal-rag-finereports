import math

import pytest

from eval.metrics import answer_correct, evaluate_run, mrr_at_k, ndcg_at_k, parse_numbers, recall_at_k


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k(["a", "b"], {"a": 1}, 5) == 1.0
    assert ndcg_at_k(["x", "y"], {"a": 1}, 5) == 0.0


def test_ndcg_hand_computed():
    # relevant docs a, b; ranking puts a at rank 2 and b at rank 4
    got = ndcg_at_k(["x", "a", "y", "b"], {"a": 1, "b": 1}, 5)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert got == pytest.approx(dcg / idcg)


def test_ndcg_cutoff_and_graded():
    assert ndcg_at_k(["x", "a"], {"a": 1}, 1) == 0.0
    # graded: ideal puts the grade-2 doc first
    got = ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2)
    assert got == pytest.approx((1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))


def test_recall_mrr():
    assert recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, 3) == pytest.approx(2 / 3)
    assert mrr_at_k(["x", "y", "a"], {"a": 1}, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"], {"a": 1}, 10) == 0.0


def test_evaluate_run_ignores_queries_without_relevant_docs():
    res = evaluate_run({"q1": ["a"], "q2": ["b"]}, {"q1": {"a": 1}, "q2": {"b": 0}}, ks=(1, 5))
    assert res["n_queries"] == 1 and res["ndcg@5"] == 1.0 and res["recall@1"] == 1.0


def test_parse_numbers_accounting_formats():
    assert parse_numbers("Rs 1,234.5 crore and (56) loss, -7") == [1234.5, -56.0, -7.0]


@pytest.mark.parametrize(
    "pred,gold,ok",
    [
        ("Revenue was Rs 9,305 crore [P1]", "9,305", True),
        ("Revenue was Rs 9,350 crore", "9,305", False),
        ("Free cash flow was negative at 22,236 crore", "22,236", False),
        ("Free cash flow was negative at 26,823 crore", "(26,823)", True),
        ("Revenue was 9305.0", "9,305", True),
        ("The margin was 23.18%", "23.2", True),
        ("Loss of (1,200)", "-1,200", True),
        ("The margin was 23.2%", "23.2", True),
        ("Signalling had the highest revenue", "Signalling", True),
        ("Services", "Signalling", False),
        ("NOT FOUND", "9,305", False),
        ("", "x", False),
        ("12 August 2024", "12 August", True),
    ],
)
def test_answer_correct(pred, gold, ok):
    assert answer_correct(pred, gold) is ok


def test_answer_correct_accepts_number_words_for_small_counts():
    from eval.metrics import answer_correct

    assert answer_correct("The committee held four meetings in FY 2025-26.", "4")
    assert not answer_correct("The committee held five meetings.", "4")
    assert not answer_correct("HDFC Bank has five key subsidiaries.", "15")
    assert not answer_correct("one share became 16,384 shares", "4,096")  # words only count for small golds
