# Results

Every number quoted in the README or a CV must come from a file in this folder.

* `cpu_smoke/`: pipeline check on CPU with the download-free stand-ins (hashing embedder, extractive
  generator) over synthetic reports from `scripts/make_synthetic_reports.py`. It shows the code runs end to
  end; it is **not** a measurement of ColQwen2 or Qwen2.5-VL. Produced by `make smoke` and `eval.latency`.
* `vidore_20261221T154104Z.json/.md`: ViDoRe retrieval on `tatdqa_test`, written by the GPU notebook
  (`notebooks/gpu_eval.ipynb`, part B) on Google Colab.
* `run1_kaggle/`: first full run on the five annual reports (Kaggle, 2 x T4, 22 December 2026): the index summary
  (2,250 pages), the 100-question accuracy run and the latency run. **Kept for the record, not quoted.** The
  agent's retry loop threw away its first answer: 44 of 100 questions went into it and only 3 of those came back
  right, and 4 answers were runs of "!". The code was changed after this run (the agent keeps its best answer,
  spreads get more image detail; `ANSWER_VERSION = 3`), so the next run replaces these numbers.
* `gpu_check_20261223/`: the short diagnostic run (`notebooks/gpu_check_kaggle.ipynb`, 2 x T4) before the final run:
  first-search ranks on the test and practice questions, the float16 "!!!" calls, memory on spreads, and the
  practice questions answered in float16 by all three systems. The settings it led to are in `docs/FINAL_RUN.md`.
  Its practice accuracy predates two scorer and gold-page fixes (see that file); it is not a final number.
* `final_void_20261223/`: the first final run (`notebooks/final_run_kaggle.ipynb`, 2 x T4). **Void**: 28-30 of the
  100 answers of each image system failed with out-of-memory errors and were scored wrong, and the speed step
  stopped. Kept for the record only; `docs/FINAL_RUN.md`, Amendment 1, says why and what changed.
* `final2_20261224/`: the second final run (`notebooks/final_run_kaggle.ipynb`, 2 x T4), valid, no
  out-of-memory error. `docs/FINAL_RUN.md` has its numbers and the two pre-set conditions it missed. The
  predictions still need the `manual_check` column filled in before a number goes on a CV.
* `improve1_20261224/`: the improvement round (`notebooks/improve_kaggle.ipynb`, 2 x T4, 24 December 2026), valid,
  no errors: the four answer setups on the practice questions, the setup the pre-set rule chose (`choice.json`),
  the 73 held-out questions and the API latency of the chosen setup. Re-scored with the current scorer; the
  `manual_check` column holds the three marks changed by hand. `docs/IMPROVEMENT_ROUND.md` has the numbers.
* The README quotes `final2_20261224/` (test questions, latency) and `improve1_20261224/` (held-out questions).
