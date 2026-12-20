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
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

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
                if r.get(f"{system}_page_hit") is not None:
                    by[system][f"{group}__hit"].append(r[f"{system}_page_hit"])
    out = {}
    for system, groups in by.items():
        out[system] = {}
        for g, vals in groups.items():
            if g.endswith("__hit"):
                continue
            hits = groups.get(f"{g}__hit", [])
            out[system][g] = {
                "n": len(vals),
                "accuracy": round(sum(vals) / len(vals), 4) if vals else None,
                "page_hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
            }
    return out


def run(questions: list[dict], rag) -> list[dict]:
    records = []
    for q in questions:
        mm = rag.ask(q["question"])
        tx = rag.ask_text_baseline(q["question"])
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
                "text_only_answer": tx.answer,
                "text_only_correct": answer_correct(tx.answer, str(q["answer"])),
                "text_only_page_hit": page_hit(tx.citations, q),
                "manual_check": "",
            }
        )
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
    records = run(load_questions(args.questions), rag)
    summary = summarize(records)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"qa_{stamp}.json").write_text(
        json.dumps({"run_at_utc": stamp, "embedder": settings.embedder, "generator": settings.generator,
                    "summary": summary}, indent=2)
    )
    with (out / f"qa_{stamp}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
