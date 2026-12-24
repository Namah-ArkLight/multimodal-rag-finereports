# Improvement round: plan fixed before any result

Written on 24 December 2026, after the second final run (`results/final2_20261224/`) and before any answer was
generated for what follows. Nothing below changes after results are seen.

## Why

In the second final run, hybrid got 34 of the 100 test questions wrong. In 20 of them it did not cite the answer
page. In 6 of those 20, first search had the answer page at rank 4 or 5, but the answer model reads only the top 3
pages. The model also never sees a page's PDF text, only its image, while text-only answered 16 questions that
hybrid missed.

Those 100 test questions have now been seen, so tuning on them would inflate the score. The choice below is made
on the 41 practice questions only, and the result is measured on new questions.

## What is compared

All four use hybrid search, Qwen2.5-VL-3B and the same agent, in one run on one GPU:

| setup | the answer model reads |
|---|---|
| `hybrid` | the top 3 page images (the second final run) |
| `hybrid_p5` | the top 5 page images |
| `hybrid_text` | the top 3 page images, each followed by the page's PDF text (the text text-only reads, up to 6,000 characters) |
| `hybrid_p5_text` | the top 5 page images, each with its text |

A re-ranking step was considered and left for later: reading 5 pages already covers ranks 4 and 5, and a reranker
would add a model and more time per answer. A bigger answer model (7B) is also left for later.

## The rule

Applied by `eval/choose_variant.py` to the practice results, before the held-out questions are run:

1. A setup counts only if none of its practice answers failed and its median answer time is at most 45 s.
2. The setup with the most practice answers right is chosen if it beats `hybrid` by **2 or more** of 41.
   A tie goes to the faster one.
3. Otherwise `hybrid` stays.

The practice set is small: 2 of 41 is the smallest gain that is not a single answer flipping.

## The held-out questions

`data/qa/annual_reports_heldout.jsonl`: 73 new questions (20 chart, 26 table, 27 text) across the five reports,
written on 24 December 2026 from pages that no test or practice question uses. Each answer was checked against
its page's text, and each chart value against the rendered page. No system has been run on them. Reliance has no
chart questions because its report has no charts with values on unused pages.

Namah checks the questions and their gold answers. A gold answer corrected by that check is re-scored from the
saved predictions; the answers are not generated again.

Page hit counts only the page named in each question: no other pages were added for figures that appear twice.

## The run

`notebooks/improve_kaggle.ipynb`, one Kaggle run (2 x T4, about 4 to 5 hours):

1. Practice questions with the four setups. A setup with an out-of-memory error is left out by the rule; the
   others are still compared.
2. The choice, written to `choice.json`.
3. Held-out questions with the chosen setup, `hybrid`, multimodal and text-only. This step stops at the first
   out-of-memory error, and a run that stops is not valid.
4. API latency with the chosen setup on the held-out questions.

## What gets reported

* The chosen setup's held-out accuracy (all, table, chart, text) against text-only and against `hybrid`,
  whichever was chosen, with the latency it was measured at.
* The practice results of all four setups, labelled as practice.
* The 24 December numbers stay on the CV until the held-out results are checked by hand. They are then replaced
  only if the held-out run is valid; if the new numbers are lower, the lower numbers are the ones reported.
