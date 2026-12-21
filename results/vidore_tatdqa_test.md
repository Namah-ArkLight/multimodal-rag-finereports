# ViDoRe retrieval, `tatdqa_test`

Run on Google Colab on 21 December 2026 (part B of `notebooks/gpu_eval.ipynb`):

    python -m eval.vidore_retrieval --datasets vidore/tatdqa_test --methods colqwen2 bm25_ocr --out results

This table is copied from the notebook's printed output. The `vidore_<time>.json` file the same run wrote is still to be added.

| dataset | method | queries | ndcg@5 | ndcg@10 | recall@1 | recall@5 | mrr@10 |
|---|---|---|---|---|---|---|---|
| tatdqa_test | colqwen2 | 1646 | 0.814 | 0.827 | 0.697 | 0.911 | 0.788 |
| tatdqa_test | bm25_ocr | 1646 | 0.546 | 0.573 | 0.407 | 0.671 | 0.516 |
