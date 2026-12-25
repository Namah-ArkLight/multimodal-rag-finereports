"""Retrieval and answer metrics.

Retrieval metrics follow the ViDoRe / BEIR (pytrec_eval) definitions:
nDCG@k uses gain = relevance grade and discount = log2(rank + 1), with the
ideal DCG computed from all judged-relevant documents for the query.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

Qrels = Mapping[str, Mapping[str, int]]  # query id -> {doc id: relevance grade}
Run = Mapping[str, Sequence[str]]  # query id -> ranked doc ids


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], rels: Mapping[str, int], k: int) -> float:
    gains = [float(rels.get(d, 0)) for d in ranked[:k]]
    ideal = sorted((float(r) for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[str], rels: Mapping[str, int], k: int) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], rels: Mapping[str, int], k: int) -> float:
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_run(run: Run, qrels: Qrels, ks: Sequence[int] = (1, 5, 10)) -> dict[str, float]:
    """Mean metrics over the queries that have at least one relevant document."""
    qids = [q for q in qrels if any(r > 0 for r in qrels[q].values())]
    if not qids:
        return {}
    out: dict[str, float] = {}
    for k in ks:
        out[f"ndcg@{k}"] = sum(ndcg_at_k(run.get(q, []), qrels[q], k) for q in qids) / len(qids)
        out[f"recall@{k}"] = sum(recall_at_k(run.get(q, []), qrels[q], k) for q in qids) / len(qids)
    out[f"mrr@{max(ks)}"] = sum(mrr_at_k(run.get(q, []), qrels[q], max(ks)) for q in qids) / len(qids)
    out["n_queries"] = len(qids)
    return out


# ---------------- answer accuracy ----------------

_NUM = re.compile(r"-?\(?\d[\d,]*\.?\d*\)?")
_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_WORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.I)


def parse_numbers(text: str) -> list[float]:
    """Numbers in ``text``; accounting negatives like ``(1,234)`` become -1234."""
    out = []
    for m in _NUM.findall(text or ""):
        neg = (m.startswith("(") and m.endswith(")")) or m.startswith("-")
        digits = m.strip("()-").replace(",", "")
        if not digits or digits == ".":
            continue
        try:
            v = float(digits)
        except ValueError:
            continue
        out.append(-v if neg else v)
    return out


def normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9.%\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _decimals(token: str) -> int:
    token = token.strip("()-").replace(",", "")
    return len(token.split(".")[1]) if "." in token else 0


def answer_correct(prediction: str, gold: str) -> bool:
    """Automatic correctness check for financial QA.

    * Numeric gold answers: every gold number must appear in the prediction
      at the gold answer's precision, so "Rs 9,305 crore" and "9305.0" match
      "9,305", "23.18%" matches "23.2", but "9,350" does not.
    * Otherwise: the normalised gold string must appear in the prediction.
    * A prediction that says "negative" has its numbers read as negative.
    * A whole-number gold answer up to 20 also matches its word: "four meetings" for 4.
    * "NOT FOUND" is always wrong.
    """
    if not prediction or prediction.strip().upper().startswith("NOT FOUND"):
        return False
    gold_tokens = _NUM.findall(gold or "")
    gold_nums = parse_numbers(gold)
    if gold_nums:
        pred_nums = parse_numbers(prediction)
        if all(g == int(g) and 0 <= g <= 20 for g in gold_nums):
            pred_nums += [float(_WORDS[w.lower()]) for w in _WORD.findall(prediction)]
        if re.search(r"\bnegative\b", prediction, re.I):  # "negative at 22,236" means -22,236
            pred_nums = [-abs(p) for p in pred_nums]
        decimals = [_decimals(t) for t in gold_tokens if t.strip("()-").replace(",", "") not in ("", ".")]
        return all(any(round(p, d) == round(g, d) for p in pred_nums) for g, d in zip(gold_nums, decimals))
    g = normalize_text(gold)
    return bool(g) and g in normalize_text(prediction)
