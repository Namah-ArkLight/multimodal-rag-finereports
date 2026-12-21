# Results

Every number quoted in the README or a CV must come from a file in this folder.

* `cpu_smoke/`: pipeline check on CPU with the download-free stand-ins (hashing embedder, extractive
  generator) over synthetic reports from `scripts/make_synthetic_reports.py`. It shows the code runs end to
  end; it is **not** a measurement of ColQwen2 or Qwen2.5-VL. Produced by `make smoke` and `eval.latency`.
* `vidore_tatdqa_test.md`: ViDoRe retrieval on `tatdqa_test`, copied from the table the GPU notebook printed (part B).
* `vidore_<time>.json/.md`, `qa_*.json`, `latency_*.json`: written by the GPU notebook (`notebooks/gpu_eval.ipynb`).
  Not added yet.
