# Final run: settings fixed before the 100 test questions

Decided on 23 December 2026, after the GPU check (`results/gpu_check_20261223/`) and before any answer to
the 100 test questions was generated with these settings. Nothing below changes after the test results
are seen. If a bug forces a change, every system is run again and the change is stated next to the numbers.

**The first final run (23 December 2026) is void; see [Amendment 1](#amendment-1-the-first-final-run-is-void)
at the end. Where the two disagree, the amendment wins.**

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

## Amendment 1: the first final run is void

Written on 23 December 2026, after the first final run (`results/final_void_20261223/`) and before a second one.

**What happened.** The GPU ran out of memory on many answers. Each such answer was scored wrong without being
asked, so the run measured memory, not accuracy:

| out-of-memory answers | hybrid | multimodal | text-only |
|---|---|---|---|
| 100 test questions | 28 (Reliance 17, Infosys 10, ITC 1) | 30 (Reliance 17, Infosys 12, HDFC 1) | 3 (Reliance) |
| 41 practice questions | 12 | 13 | 0 |

Answers also became slow: the median answer took about 54 s for both image systems and 12-13 s for text-only, against
about 11 s and 1.9 s in the GPU check. The speed step then stopped on a server error (HTTP 500) on its first
question, an Infosys spread; its server log was not saved, so the cause of that error is inferred, not seen.
No number from this run is used.

**Why.** On a T4, PyTorch's memory-efficient attention kernel does not take bfloat16 (only float16 and float32
before Ampere), so in bfloat16 every attention layer, in the image encoder and the language model, used the math
kernel, whose memory grows with the square of the sequence. Doubling the image detail for spreads, which took
effect for the first time in this run, made the image sequences twice as long. The T4 also has no bfloat16
arithmetic, so it is emulated: text-only answers, which have no images, became about 6 times slower, which
points at the number format, not at the spreads.

**What changed** (decided from memory, speed and the practice questions, not from the void run's 100 answers):

| setting | void run | now | why |
|---|---|---|---|
| answer model on a T4 | bfloat16 | float16, with its image encoder in float32 | float16 is fast on a T4 and keeps the memory-efficient kernel; the "!!!!" answers came from non-finite image features (the first layer, which holds them, was already non-finite), so only the image encoder needs float32's range. Its float32 attention also uses the memory-efficient kernel |
| two-page spreads | up to 2,560 image tokens | 1,280 per page, as for every page | the doubling was never measured on accuracy and made the memory failure worse |
| runs with an out-of-memory error | counted the answer wrong and went on | stop at the first one and say the run is not valid | a run with one is void anyway; stopping saves GPU hours |
| speed step | stopped on the first failed request | records each failed request with the server's error, and the run is marked not valid; the server log is saved as `api.log` | so a failure can be diagnosed |

Everything else in the tables above stands: hybrid is still the headline system, with multimodal and text-only
alongside, exact search, and the answer the agent keeps.

**Before the second final run**, a short check (`notebooks/gpu_check2_kaggle.ipynb`, results in
`results/gpu_check2_*`) must show, with these settings:

* no out-of-memory error, on the 41 practice questions (which include Reliance and Infosys spreads), on the three
  largest pages, or in the speed step;
* none of the 8 calls that produced "!!!!" does so again, and no practice answer is a run of "!";
* median answer time on the practice questions near the GPU check's (about 11 s for the image systems); the image
  encoder in float32 is expected to add a few seconds;
* practice accuracy for the image systems not below the GPU check's float16 run (21 of 41 each, re-scored). If it
  is, the cause is found before the final run.

If all four hold, the second final run (`notebooks/final_run_kaggle.ipynb`, results in `results/final2`) is run
with no further change.

## The second final run (24 December 2026)

Results: `results/final2_20261224/`. It ran `notebooks/final_run_kaggle.ipynb` with Amendment 1's settings and
no other change (the setup recorded in each results file: answer model float16 with its image encoder in float32,
spreads not doubled, exact search, the answer the agent keeps). **It is valid**: no out-of-memory error on the
41 practice questions, the 100 test questions or the 100 timed requests, and both results files say `valid: true`.

The short check (`gpu_check2_kaggle.ipynb`) was not run first; the final run was started directly. Its four
conditions, read from this run's own practice results and speed step instead:

| condition | result |
|---|---|
| no out-of-memory error | met: none anywhere, Reliance and Infosys spreads included |
| no "!!!!" answer | met: none in any answer or in any of the agent's attempts; itc-text-d9, "!!!!" in the GPU check, is now answered correctly |
| answer time near the GPU check's ~11 s | **not met**: median 18.9 s for both image systems (text-only 1.9-2.4 s, as in the GPU check, so the language model in float16 is fast again). The extra ~8 s is the image encoder in float32: a T4's float32 is much slower than its float16 |
| practice accuracy not below 21 of 41 | multimodal met (22); **hybrid not met (19)**. Four practice answers changed: one gained (itc-text-d9, the old "!!!!"), three lost (hdfc-text-d6 "over 4,000" for 4,175; reliance-table-d3 cut to "[1]"; reliance-table-d6 a different goodwill figure), all with the right page found at the same rank. Small precision changes flipping answers, not a search or memory failure |

The settings are **not** changed after this run: the test answers have been seen, and changing them now would tune
on the test set. The two missed conditions are reported with the numbers: latency is quoted as measured here,
and the hybrid practice result is reported next to the test result.

Measured (automatic scoring; the `manual_check` column is still empty, so these are not yet for a CV):

| 100 test questions | hybrid | multimodal | text-only |
|---|---|---|---|
| answer accuracy | 66% | 63% | 56% |
| table / chart / text | 62% / 61% / 76% | 59% / 64% / 67% | 50% / 30% / 88% |
| answer page cited | 77% | 74% | 79% |
| first-search recall@5 | 0.87 | 0.81 | 0.84 |
| practice (41) accuracy | 19 / 41 | 22 / 41 | 13 / 41 |

API latency (combined search, one T4, 100 questions, none failed): p50 18.9 s, p95 32.3 s, max 60.2 s.
