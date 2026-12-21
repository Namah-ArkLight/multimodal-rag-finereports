# Results

Every number quoted in the README or a CV must come from a file in this folder.

* `cpu_smoke/`: pipeline check on CPU with the download-free stand-ins (hashing embedder, extractive
  generator) over synthetic reports from `scripts/make_synthetic_reports.py`. It shows the code runs end to
  end; it is **not** a measurement of ColQwen2 or Qwen2.5-VL. Produced by `make smoke` and `eval.latency`.
* `vidore_20261221T154104Z.json/.md`: ViDoRe retrieval on `tatdqa_test`, written by the GPU notebook
  (`notebooks/gpu_eval.ipynb`, part B) on Google Colab.
* `qa_*.json/.csv`, `latency_*.json`: written by parts D and E of the same notebook. Not added yet.
