"""End-to-end answer accuracy: multimodal RAG vs. text-only RAG, by question type.

1. Index the reports:   python -m mmrag.cli ingest data/reports/
2. Write questions:     data/qa/annual_reports_qa.jsonl (see the .template.jsonl), one per line:
       {"id": "q1", "question": "...", "answer": "1,234.5", "type": "table",
        "doc": "<pdf file stem>", "page": 57}
   ``type`` is table | chart | text. ``doc``/``page`` (the page holding the
   answer) are optional but enable retrieval hit-rate.
3. Run on a GPU:        MMRAG_EMBEDDER=colqwen2 MMRAG_GENERATOR=qwen_vl \\
                        python -m eval.qa_accuracy data/qa/annual_reports_qa.jsonl

Both systems use the same generator and the same number of context pages:
* multimodal  = ColQwen2 retrieval -> page images -> VLM (with rewrite/verify agent)
* text-only   = BM25 over extracted text -> page text -> same VLM
so the gap measures what reading the page image adds.

Scoring is automatic (``eval.metrics.answer_correct``: numbers within 1%,
otherwise normalised substring). Every prediction is written to a CSV with an
empty ``manual_check`` column: review it before quoting a number.

Each answered question is saved to ``qa_progress.jsonl`` in ``--out`` straight
away. If the run stops, the same command continues from there; the file is
removed once the final results are written.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from eval.metrics import answer_correct
from mmrag.config import Settings
from mmrag.ingest import slugify


def load_questions(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            r = json.loads(line)
            for key in ("question", "answer"):
                if not r.get(key):
                    raise ValueError(f"{path}:{i} missing {key!r}")
            r.setdefault("id", f"q{i}")
            r.setdefault("type", "text")
            rows.append(r)
    return rows


def page_hit(citations: list[dict], row: dict) -> bool | None:
    if not row.get("doc") or not row.get("page"):
        return None
    name = Path(str(row["doc"])).name
    slug = slugify(name[:-4] if name.lower().endswith(".pdf") else name)
    # doc_id = <slug>-<8-char content hash>
    return any(c["doc_id"].rsplit("-", 1)[0] == slug and int(c["page"]) == int(row["page"]) for c in citations)


def summarize(records: list[dict]) -> dict:
    by: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        for system in ("multimodal", "text_only"):
            for group in ("all", r["type"]):
                by[system][group].append(r[f"{system}_correct"])
                by[system][f"{group}__err"].append(bool(r.get(f"{system}_error")))
                if r.get(f"{system}_page_hit") is not None:
                    by[system][f"{group}__hit"].append(r[f"{system}_page_hit"])
    out = {}
    for system, groups in by.items():
        out[system] = {}
        for g, vals in groups.items():
            if g.endswith(("__hit", "__err")):
                continue
            hits = groups.get(f"{g}__hit", [])
            out[system][g] = {
                "n": len(vals),
                "accuracy": round(sum(vals) / len(vals), 4) if vals else None,
                "page_hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
                "errors": sum(groups.get(f"{g}__err", [])),
            }
    return out


# Bump when a change alters the answers, so saved progress from older code is not reused.
# 2: page images capped at 1280 visual tokens (they had been sent at full size).
ANSWER_VERSION = 2


def _ask(fn, question: str):
    """Run one system; a GPU out-of-memory error costs that one answer, which
    is scored wrong and counted in ``errors``, instead of the whole run."""
    try:
        return fn(question), ""
    except Exception as e:
        if type(e).__name__ != "OutOfMemoryError":
            raise
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
        logging.warning("out of GPU memory on: %s", question)
        return None, "out of GPU memory"


def load_progress(path: Path, setup: dict) -> dict[str, dict]:
    """Records saved by an interrupted run with the same setup, by question id."""
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # the line being written when the run stopped
                continue
            if row["setup"] == setup:
                done[row["record"]["id"]] = row["record"]
    return done


def run(questions: list[dict], rag, progress: Path | None = None, setup: dict | None = None) -> list[dict]:
    records = []
    done = load_progress(progress, setup or {}) if progress else {}
    if done:
        logging.info("continuing: %d of %d questions already answered", len(done), len(questions))
    for q in questions:
        old = done.get(q["id"])
        if old and (old["question"], old["gold"]) == (q["question"], q["answer"]):
            records.append(old)
            continue
        mm, mm_err = _ask(rag.ask, q["question"])
        tx, tx_err = _ask(rag.ask_text_baseline, q["question"])
        mm = mm or SimpleNamespace(answer="", citations=[], queries_tried=[], timings_ms={})
        tx = tx or SimpleNamespace(answer="", citations=[], queries_tried=[], timings_ms={})
        records.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "gold": q["answer"],
                "multimodal_answer": mm.answer,
                "multimodal_correct": answer_correct(mm.answer, str(q["answer"])),
                "multimodal_page_hit": page_hit(mm.citations, q),
                "multimodal_rewrites": max(0, len(mm.queries_tried) - 1),
                "multimodal_latency_ms": mm.timings_ms.get("total"),
                "multimodal_error": mm_err,
                "text_only_answer": tx.answer,
                "text_only_correct": answer_correct(tx.answer, str(q["answer"])),
                "text_only_page_hit": page_hit(tx.citations, q),
                "text_only_error": tx_err,
                "manual_check": "",
            }
        )
        if progress:
            with progress.open("a", encoding="utf-8") as f:
                f.write("\n" + json.dumps({"setup": setup or {}, "record": records[-1]}, ensure_ascii=False))
        logging.info("%s mm=%s text=%s", q["id"], records[-1]["multimodal_correct"], records[-1]["text_only_correct"])
    return records


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from mmrag.pipeline import MultimodalRAG

    settings = Settings.from_env()
    rag = MultimodalRAG(settings)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "qa_progress.jsonl"
    # anything that changes the answers: a saved answer is reused only if all of it matches
    setup = {k: str(v) for k, v in vars(settings).items() if k not in ("data_dir", "embeddings_dir", "extra")}
    setup["pages_indexed"] = str(rag.store.count())
    setup["answer_version"] = str(ANSWER_VERSION)
    records = run(load_questions(args.questions), rag, progress, setup)
    summary = summarize(records)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"qa_{stamp}.json").write_text(
        json.dumps({"run_at_utc": stamp, "embedder": settings.embedder, "generator": settings.generator,
                    "summary": summary}, indent=2)
    )
    with (out / f"qa_{stamp}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    progress.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
