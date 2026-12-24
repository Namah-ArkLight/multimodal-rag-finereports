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

``--systems`` picks the systems (``hybrid`` = fused text and image page search,
page images to the VLM). A system name can end in ``_p<N>`` (the VLM reads N pages
instead of ``MMRAG_CONTEXT_PAGES``) and, for the image systems, ``_text`` (each page
image comes with the page's PDF text): ``hybrid_p5_text``. For each, the first
search with the question as asked is scored too (``search_recall@k``), apart from
the pages the agent ends up citing.

Each answered question is saved to ``qa_progress_<name>.jsonl`` in ``--out`` straight
away. If the run stops, the same command continues from there; the file is
removed once the final results are written.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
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
    pages = {int(row["page"]), *(int(x) for x in row.get("alt_pages") or [])}
    return any(c["doc_id"].rsplit("-", 1)[0] == slug and int(c["page"]) in pages for c in citations)


SYSTEMS = ("multimodal", "hybrid", "text_only")
SEARCH_DEPTH = 10
_SYSTEM = re.compile(r"^(multimodal|hybrid|text_only)(?:_p(\d+))?(_text)?$")


def parse_system(name: str) -> tuple[str, int | None, bool]:
    """``hybrid_p5_text`` -> ("hybrid", 5, True). Raises ValueError for an unknown name."""
    m = _SYSTEM.match(name)
    if not m or (m[1] == "text_only" and m[3]) or (m[2] and int(m[2]) < 1):
        raise ValueError(name)
    return m[1], int(m[2]) if m[2] else None, bool(m[3])


def search_rank(hits, row: dict) -> int | None:
    """1-based rank of the answer page in a search result, or None if absent."""
    for i, h in enumerate(hits, 1):
        if page_hit([h.citation()], row):
            return i
    return None


def summarize(records: list[dict]) -> dict:
    systems = [k[: -len("_correct")] for k in (records[0] if records else {}) if k.endswith("_correct")]
    out = {}
    for system in systems:
        out[system] = {}
        for g in ["all"] + sorted({r["type"] for r in records}):
            rows = [r for r in records if g == "all" or r["type"] == g]
            hits = [r[f"{system}_page_hit"] for r in rows if r.get(f"{system}_page_hit") is not None]
            ranks = [r.get(f"{system}_search_rank") for r in rows if r.get("doc")]
            stats = {
                "n": len(rows),
                "accuracy": round(sum(r[f"{system}_correct"] for r in rows) / len(rows), 4) if rows else None,
                "page_hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
                "errors": sum(bool(r.get(f"{system}_error")) for r in rows),
            }
            if ranks:  # first search with the question as asked, before any rewrite
                for k in (1, 3, 5, 10):
                    stats[f"search_recall@{k}"] = round(sum(1 for x in ranks if x and x <= k) / len(ranks), 4)
                stats["search_mrr@10"] = round(sum(1 / x for x in ranks if x) / len(ranks), 4)
            out[system][g] = stats
    return out


# Bump when a change alters the answers, so saved progress from older code is not reused.
# 2: page images capped at 1280 visual tokens (they had been sent at full size).
# 3: the agent keeps its best answer; spreads get twice the image tokens; hybrid system added.
ANSWER_VERSION = 3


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


def _system_fns(rag, system: str):
    base, pages, page_text = parse_system(system)
    ask, search = {
        "multimodal": ("ask", "retrieve"),
        "hybrid": ("ask_hybrid", "retrieve_hybrid"),
        "text_only": ("ask_text_baseline", "retrieve_text"),
    }[base]
    ask_fn = getattr(rag, ask)
    kwargs = {}
    if pages:
        kwargs["context_pages"] = pages
    if page_text:
        kwargs["page_text"] = True
    if kwargs:
        return (lambda question: ask_fn(question, **kwargs)), getattr(rag, search)
    return ask_fn, getattr(rag, search)


class StoppedOnError(RuntimeError):
    pass


def run(
    questions: list[dict], rag, progress: Path | None = None, setup: dict | None = None,
    systems: tuple[str, ...] = ("multimodal", "text_only"), stop_on_error: bool = False,
) -> list[dict]:
    records = []
    done = load_progress(progress, setup or {}) if progress else {}
    if done:
        logging.info("continuing: %d of %d questions already answered", len(done), len(questions))
    empty = SimpleNamespace(answer="", citations=[], queries_tried=[], timings_ms={}, attempts=[])
    for q in questions:
        old = done.get(q["id"])
        if old and (old["question"], old["gold"]) == (q["question"], q["answer"]):
            records.append(old)
            continue
        rec = {"id": q["id"], "type": q["type"], "doc": q.get("doc", ""), "page": q.get("page", ""),
               "question": q["question"], "gold": q["answer"]}
        for system in systems:
            ask, search = _system_fns(rag, system)
            ans, err = _ask(ask, q["question"])
            ans = ans or empty
            hits, _ = _ask(lambda question: search(question, top_k=SEARCH_DEPTH), q["question"])
            rec[f"{system}_answer"] = ans.answer
            rec[f"{system}_correct"] = answer_correct(ans.answer, str(q["answer"]))
            rec[f"{system}_page_hit"] = page_hit(ans.citations, q)
            rec[f"{system}_search_rank"] = search_rank(hits or [], q) if q.get("doc") else None
            rec[f"{system}_rewrites"] = max(0, len(ans.queries_tried) - 1)
            rec[f"{system}_latency_ms"] = ans.timings_ms.get("total")
            rec[f"{system}_error"] = err
            rec[f"{system}_attempts"] = json.dumps(getattr(ans, "attempts", []), ensure_ascii=False)
            if err and stop_on_error:  # not saved, so a later run asks this question again
                raise StoppedOnError(f"{err} on {q['id']} ({system}): stopped, this run is not valid")
        rec["manual_check"] = ""
        records.append(rec)
        if progress:
            with progress.open("a", encoding="utf-8") as f:
                f.write("\n" + json.dumps({"setup": setup or {}, "record": rec}, ensure_ascii=False))
        logging.info("%s %s", q["id"], " ".join(f"{s}={rec[f'{s}_correct']}" for s in systems))
    return records


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--out", default="results")
    ap.add_argument("--systems", default="multimodal,text_only",
                    help=f"comma-separated, from {','.join(SYSTEMS)}, each optionally with _p<N> and _text")
    ap.add_argument("--stop-on-error", action="store_true", help="stop at the first out-of-memory error")
    args = ap.parse_args(argv)
    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    unknown = set()
    for s in systems:
        try:
            parse_system(s)
        except ValueError:
            unknown.add(s)
    if unknown:
        ap.error(f"unknown systems: {sorted(unknown)}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from mmrag.pipeline import MultimodalRAG

    settings = Settings.from_env()
    rag = MultimodalRAG(settings)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.questions).stem
    progress = out / f"qa_progress_{name}.jsonl"
    # anything that changes the answers: a saved answer is reused only if all of it matches
    setup = {k: str(v) for k, v in vars(settings).items() if k not in ("data_dir", "embeddings_dir", "extra")}
    setup["pages_indexed"] = str(rag.store.count())
    setup["answer_version"] = str(ANSWER_VERSION)
    setup["systems"] = ",".join(systems)
    try:
        records = run(load_questions(args.questions), rag, progress, setup, systems, args.stop_on_error)
    except StoppedOnError as e:
        print(f"\nNOT VALID: {e}")
        raise SystemExit(3)
    summary = summarize(records)
    errors = sum(v["all"]["errors"] for v in summary.values())
    summary["valid"] = errors == 0  # an out-of-memory error scores an answer wrong without asking it

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"qa_{name}_{stamp}.json").write_text(
        json.dumps({"run_at_utc": stamp, "questions": args.questions, "setup": setup, "summary": summary}, indent=2)
    )
    with (out / f"qa_{name}_{stamp}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    progress.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))
    if errors:
        print(f"\nNOT VALID: {errors} answer(s) failed with out-of-memory errors and were scored wrong.")


if __name__ == "__main__":
    main()
