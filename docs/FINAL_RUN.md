# Final run: settings fixed before the 100 test questions

Decided on 23 December 2026, after the GPU check (`results/gpu_check_20261223/`) and before any answer to
the 100 test questions was generated with these settings. Nothing below changes after the test results
are seen. If a bug forces a change, every system is run again and the change is stated next to the numbers.

## Headline system

**Hybrid**: pages found by reciprocal rank fusion (k = 60) of ColQwen2 exact MaxSim and BM25, then
Qwen2.5-VL reads the page images. Reported alongside it, from the same run, the same questions and the same
answer model:

* **Multimodal**: pages found by ColQwen2 alone, page images to Qwen2.5-VL.
* **Text-only**: pages found by BM25 over the page text, page text to Qwen2.5-VL.

Why hybrid, on the 41 practice questions (`data/qa/annual_reports_dev.jsonl`):

| | hybrid | multimodal | text-only |
|---|---|---|---|
| answers right (re-scored, see below) | 21 | 21 | 13 |
| answer page in the first search's top 5 | 0.78 | 0.63 (exact) | 0.61 |

Equal accuracy, and the answer page is found more often. Those practice answers came from float16, where 3
multimodal and 2 hybrid final answers were runs of "!" (fixed below), so they are not a measurement of the final
settings. The GPU check also ranked the first search for the 100 test questions (no answers were generated):
the answer page was in the top 5 for hybrid 0.87, BM25 0.84, ColQwen2 exact 0.81. Those figures were seen before
this decision and point the same way as the practice set.

## Settings

| setting | run 1 | final | evidence |
|---|---|---|---|
| `PREFETCH_K` | 100 | 0 (exact MaxSim over all 2,250 pages) | practice top-5 0.44 to 0.63; search time about the same (1.5 s median) |
| answer model precision on a T4 | float16 | bfloat16 | float16 gave non-finite values from the first layer on all 8 calls re-run; bfloat16 gave readable text on all 8. About 16 s to 23-26 s per call |
| answer kept by the agent | the last attempt | an answer that passed the self-check, else the first real answer (not NOT FOUND, not a run of one character) | run 1: 44 questions entered the retry loop and 3 came back right |
| two-page spreads | capped at 1,280 image tokens per page | up to 2,560 for pages larger than A4 | the GPU check showed the doubling had no effect (the image processor kept its own cap); now fixed. Not measured on accuracy |
| scorer | | an answer that says "negative" has negative numbers | practice tata-chart-d2: "negative at 22,236" had been scored right against +22,236 |

Unchanged: `TOP_K` 5, `CONTEXT_PAGES` 3, `CONFIDENCE_THRESHOLD` 0.45 (fixed, not calibrated), `MAX_RETRIES` 2,
self-check on, page text capped at 6,000 characters for the text-only reader, pages rendered at 144 dpi,
`ANSWER_VERSION` 3.

## What is reported

From `notebooks/final_run_kaggle.ipynb` (results in `results/final_*`):

* accuracy on the 100 test questions for each system, overall and by question type (table, chart, text),
  with the answer-page hit rate, first-search recall@k, and the `errors` count (a GPU out-of-memory error costs
  that answer and is counted);
* API latency p50 and p95 on a Kaggle T4 for the hybrid system;
* the practice-set results from the same run, labelled as practice, not test.

## Known limits of the test set

* The questions reuse the wording of their pages, which favours BM25.
* Every test answer is in the PDF text layer, so no test question needs the image alone. Two practice questions
  do (itc-chart-d7, itc-chart-d8: brand names that appear only as logos).
* The predictions still need a person's check (`manual_check` column) before any number goes on a CV.
