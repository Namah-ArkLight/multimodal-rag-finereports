# Where each CV number comes from

Every `[X]` in the CV entry maps to one command and one results file. Quote a number only after the command
has produced it, and keep the results file in the repo so it can be shown in an interview.

| CV phrase | Command (GPU unless noted) | Where the number is |
|---|---|---|
| Indexed **[X]K pages** of **[X] Indian company annual reports** | `python -m mmrag.cli ingest data/reports/` (`notebooks/gpu_reports.ipynb`, step 2) | `results/index_summary.json`: `pages_indexed` and `documents` |
| **nDCG@5 of 0.814** on **ViDoRe** (TAT-DQA subset; OCR + BM25 baseline: 0.546) | `python -m eval.vidore_retrieval --datasets vidore/tatdqa_test --methods colqwen2 bm25_ocr` (step 2) | `results/vidore_*.md`, row `colqwen2`, column `ndcg@5`. Say which ViDoRe subset (e.g. "TAT-DQA subset of ViDoRe"). |
| **table/chart answer accuracy from [X]% to [X]%** vs. a **text-only RAG baseline** | `python -m eval.qa_accuracy data/qa/annual_reports_qa.jsonl` (step 4) | `results/qa_*.json`: `text_only.table/chart.accuracy` -> `multimodal.table/chart.accuracy`. Review the predictions CSV first. |
| **<[X]s p95 latency** | `python -m eval.latency --url http://localhost:8000 --questions data/qa/annual_reports_qa.jsonl` (step 5) | `results/latency_*.json`, `client.p95_ms` / 1000. Mention the GPU (T4). |

Interview notes:

* The text-only baseline is BM25 over each page's text layer (Tesseract OCR for scanned pages), at page granularity,
  feeding the **same** Qwen2.5-VL model in text mode. So the accuracy gap measures what reading page images adds.
* nDCG@5 uses the BEIR definition (relevance-graded gain, log2 discount). On ViDoRe v1 each query has one relevant
  page, so nDCG@5 = 1/log2(rank+1) if the page is in the top 5, else 0, averaged over queries.
* The agent rewrites a query when the mean best cosine per query token (MaxSim / query length) is below a threshold
  (0.45, a fixed default; ViDoRe `tatdqa_test` suggested 0.67 but separated right from wrong top-1 pages poorly,
  balanced accuracy 0.58, so it was not adopted), and re-answers if the self-check says the answer is unsupported
  (max 2 retries). It returns an answer that passed the self-check, or else its first real answer, marked low confidence.
* Before the frozen run, settings are checked only on `data/qa/annual_reports_dev.jsonl` (41 practice questions on
  other pages), never on the 100 test questions.
