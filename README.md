# Multimodal RAG over Financial Reports

[![ci](https://github.com/Namah-ArkLight/multimodal-rag-finereports/actions/workflows/ci.yml/badge.svg)](https://github.com/Namah-ArkLight/multimodal-rag-finereports/actions/workflows/ci.yml) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Namah-ArkLight/multimodal-rag-finereports/blob/main/notebooks/gpu_eval.ipynb)

Question answering over long financial PDFs (annual reports) where the answer often lives in a **table or chart**, not in running text. Pages are indexed **as images** with **ColQwen2** late-interaction embeddings in **Qdrant**, answered by **Qwen2.5-VL** reading the retrieved page images, and orchestrated by a **LangGraph** agent that rewrites weak queries and checks its own answers. Retrieval is evaluated on the **ViDoRe** benchmark against a text-only (OCR + BM25) baseline.

```
PDF ──render──▶ page images ──ColQwen2──▶ ~700 patch vectors/page ──▶ Qdrant (MaxSim)
                     │                                                    │
                     └──text layer / OCR──▶ BM25 (text-only baseline)      ▼
question ──▶ LangGraph: retrieve ─weak?─▶ rewrite ─▶ retrieve ─▶ Qwen2.5-VL answer ─▶ verify ─unsupported?─▶ rewrite
```

## Why

Text-only RAG first turns a PDF into text: OCR, layout parsing, chunking. Tables lose their row and column structure, and charts become a caption with no numbers. ColPali-style retrieval ([Faysse et al., 2024](https://arxiv.org/abs/2407.01449)) skips that step: a vision-language model embeds the page pixels directly, so a query like "segment revenue FY24" can match a bar chart. A VLM then reads the retrieved page image to answer.

## What is in the repo

| Component | File | Notes |
|---|---|---|
| Ingestion | `src/mmrag/ingest.py` | PyMuPDF renders each page to PNG (144 dpi). Text is kept only for the baseline; table rows are rebuilt from word positions, and scanned pages are OCR'd with Tesseract so the baseline is fair. |
| Retriever | `src/mmrag/embedders/colqwen.py` | ColQwen2 (`vidore/colqwen2-v1.0`) multi-vector embeddings, padding stripped, 128-d. |
| Vector store | `src/mmrag/store.py` | Qdrant named vectors: `multi` (multivector, MaxSim, HNSW off) for exact re-ranking and `mean` (mean-pooled, HNSW) for a fast first stage at scale. Idempotent UUIDv5 ids. |
| Generator | `src/mmrag/generators/` | Qwen2.5-VL (transformers, local GPU) or any OpenAI-compatible VLM endpoint (e.g. vLLM). Same prompts for both. |
| Agent | `src/mmrag/graph.py` | LangGraph: query rewriting when the normalised MaxSim score is low, answer verification, candidate pooling across rounds, bounded retries. |
| Text-only baseline | `src/mmrag/text_baseline.py` | BM25 over page text, same page granularity and the same generator in text mode. |
| Hybrid search | `MultimodalRAG.retrieve_hybrid` | Reciprocal rank fusion (k = 60) of ColQwen2 and BM25; the VLM still reads page images. Scored as a third system. |
| API / UI | `src/mmrag/api.py`, `app/streamlit_app.py` | FastAPI (`/ingest`, `/query`, `/pages`, `/health`, latency header) and a Streamlit front end that shows the cited page images. |
| Evaluation | `eval/` | ViDoRe retrieval (nDCG@k, Recall@k, MRR), end-to-end QA accuracy by question type, API p50/p95 latency. |
| GPU notebook | `notebooks/gpu_eval.ipynb` | Runs every GPU step on a free Colab/Kaggle T4 and writes results to `results/`. |
| Tests | `tests/` | 72 tests: metrics against hand-computed values, Qdrant MaxSim against a NumPy reference (embedded and server mode), agent control flow, ingestion, API, evaluation harness, CLI, GPU helper functions. |

## Results

> All numbers below come from files in [`results/`](results/). The GPU runs used a free Kaggle session (2 x NVIDIA T4): ColQwen2 retrieval and Qwen2.5-VL-3B answers, over 5 FY2025-26 Indian annual reports (HDFC Bank, Infosys, ITC, Reliance Industries, Tata Motors Passenger Vehicles; 2,250 pages). Answers are scored automatically (numbers must match at the gold answer's precision), and the predictions CSVs are kept so every mark can be checked.

**Retrieval on ViDoRe** (`python -m eval.vidore_retrieval`, [results/vidore_20261221T154104Z.json](results/vidore_20261221T154104Z.json))

| Dataset | Method | nDCG@5 | Recall@1 | Recall@5 |
|---|---|---|---|---|
| tatdqa_test (1,646 queries) | ColQwen2 (this repo, Qdrant MaxSim) | **0.814** | 0.697 | 0.911 |
| tatdqa_test (1,646 queries) | Tesseract OCR + BM25 | 0.546 | 0.407 | 0.671 |

**Answer accuracy on the annual reports**: 100 test questions, the same Qwen2.5-VL-3B generator for every system, run on 24 December 2026 ([results/final2_20261224/](results/final2_20261224/), settings fixed in advance in [docs/FINAL_RUN.md](docs/FINAL_RUN.md))

| Question type | Text-only RAG (BM25) | Multimodal RAG (ColQwen2) | Hybrid RAG (ColQwen2 + BM25) |
|---|---|---|---|
| Table (34) | 50.0% | 58.8% | 61.8% |
| Chart (33) | 30.3% | 63.6% | 60.6% |
| Text (33) | 87.9% | 66.7% | 75.8% |
| **All (100)** | **56%** | **63%** | **66%** |
| Answer page in the first search's top 5 | 0.84 | 0.81 | 0.87 |

Reading page images more than doubles chart accuracy over the text-only baseline; text-only stays best on plain-text questions. A first hand check of these marks found one text-only answer that was probably marked right in error (text-only would then be 55%); that check is not finished.

**On new questions** (73 held-out questions written after the system was built, from pages no earlier question used; [docs/IMPROVEMENT_ROUND.md](docs/IMPROVEMENT_ROUND.md), [results/improve1_20261224/](results/improve1_20261224/)): hybrid 69.9%, multimodal 69.9%, text-only 57.5%, after a hand check of the doubtful marks. Giving the model 5 pages plus each page's text won on the practice questions but not on the new ones (68.5%), at twice the time per answer, so the 3-page hybrid setup stays.

**Latency** (`python -m eval.latency`, the hybrid API on one T4, 3 context pages, 100 questions, [results/final2_20261224/latency_20261224T105806.json](results/final2_20261224/latency_20261224T105806.json)): p50 18.9 s, p95 32.3 s. Most of the time is the answer model; on a T4 its image encoder runs in float32 to avoid float16 overflow.

**What has been measured (CPU pipeline check, not a model result).** `results/cpu_smoke/` holds a run of the whole pipeline on three synthetic reports with the download-free stand-ins (hashing embedder + extractive generator): the answer page was in the cited pages for 18/18 questions; table 6/6 and text 6/6 correct, chart 0/6 (text-only baseline: table 6/6, text 3/6, chart 0/6). The same run against a Qdrant 1.20 server, with two-stage search on, gave the same answers. This shows the plumbing works and why the project exists: even when the chart page is retrieved, a text-based reader cannot get the value out of it. These stand-in numbers say nothing about ColQwen2 or Qwen2.5-VL.

## Quickstart

### CPU (no GPU, no model downloads)

```bash
pip install -e ".[dev,api,ui]"        # Tesseract is also needed: apt install tesseract-ocr / brew install tesseract
pytest -q                             # 44 pass on CPU; torch-only and Qdrant-server tests skip unless available
MMRAG_TEST_QDRANT_URL=http://localhost:6333 pytest -q   # also test against a Qdrant server
make smoke                            # synthetic reports -> index -> QA eval
make api   # then, in another shell:  make ui   -> http://localhost:8501
```

The defaults (`MMRAG_EMBEDDER=hashing`, `MMRAG_GENERATOR=extractive`) are test doubles that make the full pipeline run anywhere. They are not retrieval or generation models.

### GPU (free Colab / Kaggle T4)

Click **Open in Colab** above, choose Runtime > Change runtime type > T4 GPU, and run the cells top to bottom. The notebook clones this repo itself. For the annual-report steps alone (index, accuracy, latency), use [gpu_reports.ipynb](https://colab.research.google.com/github/Namah-ArkLight/multimodal-rag-finereports/blob/main/notebooks/gpu_reports.ipynb): it saves its progress to Google Drive and continues after a disconnect. On Kaggle, use [gpu_reports_kaggle.ipynb](https://kaggle.com/kernels/welcome?src=https://github.com/Namah-ArkLight/multimodal-rag-finereports/blob/main/notebooks/gpu_reports_kaggle.ipynb) with **GPU T4 x2** (current PyTorch no longer runs on Kaggle's P100). [gpu_check_kaggle.ipynb](notebooks/gpu_check_kaggle.ipynb) is a shorter diagnostic that reuses a finished run's saved embeddings: first-search ranks, the questions that produced degenerate answers, memory on two-page spreads, and the practice questions (`eval/gpu_check.py`). [gpu_check2_kaggle.ipynb](notebooks/gpu_check2_kaggle.ipynb) checks the fixes made after the void first final run, and [final_run_kaggle.ipynb](notebooks/final_run_kaggle.ipynb) is the run whose settings were fixed in advance in [docs/FINAL_RUN.md](docs/FINAL_RUN.md). Both stop at the first out-of-memory error. [improve_kaggle.ipynb](notebooks/improve_kaggle.ipynb) is the improvement round planned in [docs/IMPROVEMENT_ROUND.md](docs/IMPROVEMENT_ROUND.md): it compares reading 5 pages and adding page text on the practice questions, then scores the pick on 73 held-out questions. Or by hand:

```bash
pip install -e ".[gpu,api]"
export MMRAG_EMBEDDER=colqwen2 MMRAG_GENERATOR=qwen_vl MMRAG_QDRANT_PATH=data/qdrant
python -m mmrag.cli ingest data/reports/                       # index annual-report PDFs
python -m mmrag.cli ask "What was revenue from operations in FY24?"
python -m eval.vidore_retrieval --datasets vidore/tatdqa_test --methods colqwen2 bm25_ocr
python -m eval.qa_accuracy data/qa/annual_reports_qa.jsonl --systems multimodal,hybrid,text_only
```

ColQwen2 (~4.4 GB) and Qwen2.5-VL-3B (~7.5 GB) fit together on a 16 GB T4. For a bigger generator, serve `Qwen/Qwen2.5-VL-7B-Instruct` with vLLM and set `MMRAG_GENERATOR=openai MMRAG_OPENAI_BASE_URL=http://host:8000/v1`.

### Docker

```bash
docker compose up --build          # Qdrant + API + Streamlit UI (CPU stand-ins)
EXTRAS=api,gpu MMRAG_EMBEDDER=colqwen2 MMRAG_GENERATOR=qwen_vl docker compose up --build   # GPU host (uncomment the deploy block)
```

## Configuration

All settings are environment variables with the `MMRAG_` prefix (see `src/mmrag/config.py`). The important ones:

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDER` | `hashing` | `colqwen2` for the real retriever |
| `GENERATOR` | `extractive` | `qwen_vl` (local) or `openai` (any OpenAI-compatible VLM endpoint) |
| `QDRANT_URL` / `QDRANT_PATH` | `data/qdrant` | Qdrant server URL, or a folder for embedded on-disk Qdrant (`:memory:` for a throwaway store) |
| `EMBEDDINGS_DIR` | off | folder that keeps each report's page embeddings, so indexing it again skips the GPU work |
| `VLM_DEVICE` | same as `DEVICE` | put the answer model on another GPU, e.g. `cuda:1` |
| `VLM_DTYPE` | bfloat16 on Ampere or newer, float16 before | precision of the answer model. Not bfloat16 on a T4: it is emulated there and has no memory-efficient attention |
| `VLM_VISION_DTYPE` | float32 when the answer model is float16 | its image encoder; in float16 it overflows on some pages (answers of repeated "!") |
| `PAGE_TEXT` | false | with page images, also give the answer model each page's PDF text |
| `VLM_SCALE_SPREADS` | false | pages larger than A4 (two-page spreads) get up to twice the image tokens |
| `SEARCH` | hybrid | what the API answers with: `hybrid` (ColQwen2 + BM25) or `image` (ColQwen2 only) |
| `TOP_K` / `CONTEXT_PAGES` | 5 / 3 | pages retrieved / pages shown to the VLM |
| `PREFETCH_K` | 0 | 0 = exact MaxSim over every page; N = shortlist N pages by the mean vector first (on the annual reports the shortlist lost the answer page often: top-5 0.66 vs 0.81 exact, same speed) |
| `CONFIDENCE_THRESHOLD` | 0.45 | normalised MaxSim below which the agent rewrites the query |
| `MAX_RETRIES` | 2 | rewrites per question |

`CONFIDENCE_THRESHOLD` should be calibrated: `eval.vidore_retrieval` reports, per dataset, the threshold that best separates queries whose top-1 page is correct from those whose top-1 is wrong.

## Evaluation method

* **Retrieval (ViDoRe).** Supports the v1 layout (one row per query/page; the corpus is every distinct page) and the v2/v3 BEIR layout (`corpus`/`queries`/`qrels`). nDCG@k follows the BEIR/pytrec_eval definition (gain = relevance grade, log2 discount, ideal DCG over all relevant pages). ColQwen2 is evaluated through the project's own Qdrant store, so the number reflects the deployed code. The baseline OCRs every page with Tesseract and ranks with BM25. `--max-queries` takes a fixed-seed subset; `--prefetch-k` measures the cost of two-stage search.
* **Answer accuracy.** Questions are written from real reports and tagged `table`, `chart` or `text`. Both systems use the same generator and the same number of context pages, so the difference isolates "reading page images" against "reading extracted text". Scoring: every number in the gold answer must appear in the prediction at the gold answer's precision (so `9,305` matches `Rs 9,305 crore` but not `9,350`); non-numeric answers need a normalised substring match; `NOT FOUND` is wrong. Every prediction goes to a CSV with a `manual_check` column for review.
* **Latency.** Sequential requests to the running API after warm-up; client-side and server-side p50/p95/p99.

## Design choices

* **Page images, no chunking.** The retrieval unit is a page for both systems. That keeps tables and charts intact and makes the comparison like-for-like.
* **MaxSim in Qdrant with a pooled first stage.** Exact MaxSim over every page costs O(pages × patches). The `mean` vector shortlists `PREFETCH_K` pages through HNSW and MaxSim re-ranks only those. HNSW is disabled on the multivector field (`m=0`), which is Qdrant's recommendation for re-ranking-only multivectors.
* **Comparable confidence.** The raw MaxSim score grows with query length, so the agent uses MaxSim / number of query tokens (the mean best cosine per token) as its confidence signal.
* **Rewrites only add candidates.** Hits from every round are pooled and ranked by normalised score, so a bad rewrite cannot push out a good first-round page. Pages behind an answer that fails verification are set aside for the next attempt, and an answer that never verifies is returned flagged `low_confidence` instead of looping.

## Layout

```
src/mmrag/       ingestion, embedders, Qdrant store, generators, LangGraph agent, pipeline, API, CLI
eval/            metrics, ViDoRe retrieval, QA accuracy, latency
app/             Streamlit UI
notebooks/       GPU notebook (Colab/Kaggle)
scripts/         synthetic report generator (test fixtures)
data/qa/         QA file template
results/         evaluation outputs (cpu_smoke/ = pipeline check only)
tests/           pytest suite
```

## Limitations and next steps

* ViDoRe `shiftproject_test` was not run. The answer model is the 3B Qwen2.5-VL; the 7B model was not tried.
* The test questions were written from the report pages, so their wording often matches the page text, which favours BM25.
* The baseline's text extraction (`MMRAG_TEXT_MODE=rows`) keeps table rows on one line and reads text columns and two-page spreads one after the other, using word positions only. Tables whose cells are mostly text can still be read column by column. A layout parser (e.g. table detection) would give a stronger text baseline.
* One page per retrieval unit. Facts that span pages (a table that continues) depend on `CONTEXT_PAGES`.
* The verifier uses the same VLM as the generator. A separate judge, or checking that the cited figure appears on the page, would be stronger.
* Possible extensions: binary quantisation of the multivectors to cut memory, token pooling (ColPali's hierarchical pooling) to reduce vectors per page, and a re-ranking step after the hybrid search.

## References

* Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models*, 2024. [arXiv:2407.01449](https://arxiv.org/abs/2407.01449) (ColQwen2 and the ViDoRe benchmark)
* Qwen Team, *Qwen2.5-VL Technical Report*, 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
* Qdrant docs: multivector representations and MaxSim.
* Zhu et al., *TAT-DQA* (the financial-report source of `vidore/tatdqa_test`).

## License

MIT
