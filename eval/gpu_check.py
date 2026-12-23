"""Short GPU diagnostic to run before the next full run on the annual reports.

Parts (``--parts``, default search,degenerate,memory; bf16 on request):

1. search: where the answer page ranks in the first search (the question as asked, no rewrite)
   for every question in the test and practice sets, with ColQwen2 as in run 1 (mean-vector
   prefetch of 100 pages), ColQwen2 exact MaxSim over every page, BM25 on the page text, and the
   hybrid of exact ColQwen2 and BM25. Nothing is answered, so this part is quick.
2. degenerate: asks again the questions whose run 1 answer was a run of "!", with run 1's
   settings. Every call that gives such an answer is run again four ways: float16 again, float16
   without the repeat-kv patch, a float16 forward pass that finds the first layer with non-finite
   values, and bfloat16.
3. memory: peak GPU memory and time to answer from the three largest pages (two-page spreads),
   with the doubled image budget for spreads and with the old single budget.

Each part is caught on its own, so one failure still leaves the others' results.

    python -m eval.gpu_check --out DIR

writes gpu_check.json, gpu_check.md and gpu_check_search.csv to DIR.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import statistics
import time
import traceback
from pathlib import Path

from eval.qa_accuracy import load_questions, search_rank
from mmrag.config import Settings

log = logging.getLogger("gpu_check")

TEST_QA = "data/qa/annual_reports_qa.jsonl"
DEV_QA = "data/qa/annual_reports_dev.jsonl"
RUN1_PREFETCH = 100
DEPTH = 10
RUN1_BANG = ["infosys-chart-05", "infosys-chart-08", "infosys-text-01", "itc-text-01"]
CALLS_PER_QUESTION = 2  # degenerate calls re-run in part 2, per question


# ---------------- 1. search ----------------
def search_part(rag, sets: dict[str, list[dict]]) -> tuple[dict, list[dict]]:
    from mmrag.pipeline import rrf

    rows = []
    for set_name, questions in sets.items():
        for q in questions:
            emb = rag.embedder.embed_queries([q["question"]])[0]
            t0 = time.perf_counter()
            pre = rag._enrich(rag.store.search(emb, top_k=DEPTH, prefetch_k=RUN1_PREFETCH))
            t1 = time.perf_counter()
            exact = rag._enrich(rag.store.search(emb, top_k=20, prefetch_k=0))
            t2 = time.perf_counter()
            text = rag.retrieve_text(q["question"], top_k=20)
            hybrid = rrf([exact, text], DEPTH)
            rows.append(
                {
                    "set": set_name,
                    "id": q["id"],
                    "type": q["type"],
                    "colqwen_prefetch100_rank": search_rank(pre, q),
                    "colqwen_exact_rank": search_rank(exact[:DEPTH], q),
                    "bm25_rank": search_rank(text[:DEPTH], q),
                    "hybrid_rank": search_rank(hybrid, q),
                    "prefetch_ms": round((t1 - t0) * 1000, 1),
                    "exact_ms": round((t2 - t1) * 1000, 1),
                }
            )
        log.info("search: %s done (%d questions)", set_name, len(questions))
    summary = {}
    for set_name in sets:
        mine = [r for r in rows if r["set"] == set_name]
        summary[set_name] = {}
        for system in ("colqwen_prefetch100", "colqwen_exact", "bm25", "hybrid"):
            ranks = [r[f"{system}_rank"] for r in mine]
            stats = {f"recall@{k}": round(sum(1 for x in ranks if x and x <= k) / len(ranks), 4) for k in (1, 3, 5, 10)}
            stats["mrr@10"] = round(sum(1 / x for x in ranks if x) / len(ranks), 4)
            stats["n"] = len(ranks)
            summary[set_name][system] = stats
        summary[set_name]["median_ms"] = {
            "prefetch100": round(statistics.median(r["prefetch_ms"] for r in mine), 1),
            "exact": round(statistics.median(r["exact_ms"] for r in mine), 1),
        }
    return summary, rows


# ---------------- 2. degenerate answers ----------------
def _forward_check(gen, call) -> dict:
    """One forward pass over the prompt: the first hidden layer with a non-finite value."""
    torch = gen._torch
    system, parts, _ = call
    inputs, _ = gen.prepare(system, parts)
    with torch.inference_mode():
        out = gen.model(**inputs, output_hidden_states=True)
    first_bad, max_abs = None, 0.0
    for i, h in enumerate(out.hidden_states):
        finite = torch.isfinite(h)
        if first_bad is None and not bool(finite.all()):
            first_bad = i
        if bool(finite.any()):
            max_abs = max(max_abs, float(h[finite].abs().max()))
    last = out.logits[0, -1]
    res = {
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "first_nonfinite_layer": first_bad,
        "n_layers": len(out.hidden_states) - 1,
        "max_abs_hidden": round(max_abs, 1),
        "last_logits_finite": bool(torch.isfinite(last).all()),
        "top_token": gen.processor.tokenizer.decode([int(last.float().nan_to_num(-1e4).argmax())]),
    }
    del out
    return res


def _try(fn) -> dict:
    try:
        return fn()
    except Exception as e:  # out of memory, or bfloat16 not supported
        _free()
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def _free():
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _answer(gen, call) -> dict:
    from mmrag.generators.qwen_vl import is_degenerate

    t0 = time.perf_counter()
    text = gen._chat(*call)
    return {"answer": text[:80], "degenerate": is_degenerate(text), "seconds": round(time.perf_counter() - t0, 1)}


def degenerate_part(rag, questions: list[dict]) -> tuple[dict, list]:
    from mmrag.graph import build_graph

    gen = rag.generator
    if not hasattr(gen, "prepare"):
        return {"skipped": "needs the Qwen2.5-VL generator"}, []
    s = rag.settings
    gen.scale_spreads = False  # as in run 1

    def retrieve_run1(query: str, top_k: int | None = None):
        emb = rag.embedder.embed_queries([query])[0]
        return rag._enrich(rag.store.search(emb, top_k=top_k or s.top_k, prefetch_k=RUN1_PREFETCH))

    graph = build_graph(
        retrieve_run1, gen, context_pages=s.context_pages, confidence_threshold=s.confidence_threshold,
        max_retries=s.max_retries, verify=s.verify_answers, mode="image", answer_policy="last",
    )
    by_id = {q["id"]: q for q in questions}
    asked, calls = [], []
    for qid in RUN1_BANG:
        q = by_id.get(qid)
        if q is None:
            continue
        gen.degenerate_calls.clear()
        state = graph.invoke({"question": q["question"]})
        asked.append(
            {
                "id": qid,
                "final_answer": state.get("answer", "")[:80],
                "attempts": [
                    {"answer": a["answer"][:80], "pages": a["context_keys"], "supported": a["supported"]}
                    for a in state.get("attempts", [])
                ],
                "degenerate_calls": len(gen.degenerate_calls),
            }
        )
        calls += [(qid, c) for c in gen.degenerate_calls[:CALLS_PER_QUESTION]]
        log.info("degenerate: %s gave %d degenerate call(s)", qid, len(gen.degenerate_calls))

    import torch

    from mmrag.generators.qwen_vl import _repeat_kv_on_old_gpus, restore_gqa

    reruns = []
    for qid, call in calls:
        r = {"id": qid, "pages": [Path(p["path"]).name for p in call[1] if p["type"] == "image"]}
        r["again"] = _try(lambda: _answer(gen, call))
        r["forward"] = _try(lambda: _forward_check(gen, call))
        restore_gqa()
        r["no_repeat_kv"] = _try(lambda: _answer(gen, call))
        _repeat_kv_on_old_gpus(torch, gen.device)
        reruns.append(r)
    summary = {"questions": asked, "reruns": reruns}
    return summary, calls


def bf16_part(rag, calls: list) -> list[dict]:
    from mmrag.generators.qwen_vl import QwenVLGenerator

    device = rag.generator.device
    for name in ("_graph", "_hybrid_graph", "generator"):
        rag.__dict__.pop(name, None)
    _free()
    gen = QwenVLGenerator(rag.settings.vlm_model, device=device, dtype="bfloat16", scale_spreads=False)
    out = []
    for qid, call in calls:
        out.append({"id": qid, "bf16": _try(lambda: _answer(gen, call)), "bf16_forward": _try(lambda: _forward_check(gen, call))})
    return out


# ---------------- 3. memory on spreads ----------------
def _area(page) -> int:
    if page.width and page.height:
        return page.width * page.height
    from PIL import Image

    with Image.open(page.image_path) as im:
        return im.width * im.height


def memory_part(rag) -> list[dict]:
    gen = rag.generator
    pages = sorted(rag.catalog.values(), key=_area, reverse=True)[:3]
    question = "What was the total revenue reported on these pages?"
    out = []
    for scale in (False, True):
        gen.scale_spreads = scale

        def run():
            import torch

            dev = torch.device(gen.device)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            inputs, _ = gen.prepare("You answer questions.", [{"type": "image", "path": p.image_path} for p in pages])
            n_tok = int(inputs["input_ids"].shape[1])
            del inputs
            t0 = time.perf_counter()
            text = gen.answer(question, pages, mode="image")
            res = {"prompt_tokens": n_tok, "seconds": round(time.perf_counter() - t0, 1), "answer": text[:80]}
            if dev.type == "cuda":
                res["peak_gb"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
                res["gpu_total_gb"] = round(torch.cuda.get_device_properties(dev).total_memory / 2**30, 2)
            return res

        r = _try(run)
        r.update(spreads_doubled=scale, pages=[p.key for p in pages])
        out.append(r)
    gen.scale_spreads = rag.settings.vlm_scale_spreads
    return out


# ---------------- report ----------------
def environment() -> dict:
    env = {}
    try:
        import torch
        import transformers

        env.update(torch=torch.__version__, transformers=transformers.__version__)
        if torch.cuda.is_available():
            env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return env


def to_markdown(report: dict) -> str:
    lines = ["# GPU check", "", f"Run at {report['run_at_utc']} on {report['environment'].get('gpus', 'CPU')}.", ""]
    search = report.get("search")
    if isinstance(search, dict) and "error" not in search:
        lines += ["## First search: rank of the answer page", ""]
        for set_name, systems in search.items():
            lines += [f"**{set_name}** ({systems['colqwen_exact']['n']} questions)", "",
                      "| search | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 |", "|---|---|---|---|---|---|"]
            for system, st in systems.items():
                if system != "median_ms":
                    lines.append(f"| {system} | {st['recall@1']} | {st['recall@3']} | {st['recall@5']} | {st['recall@10']} | {st['mrr@10']} |")
            ms = systems["median_ms"]
            lines += ["", f"Median search time: prefetch {ms['prefetch100']} ms, exact {ms['exact']} ms.", ""]
    for part in ("search", "degenerate", "bf16", "memory"):
        if isinstance(report.get(part), dict) and "error" in report[part]:
            lines += [f"**{part} failed:** `{report[part]['error'][:500]}`", ""]
    deg = report.get("degenerate")
    if isinstance(deg, dict) and "questions" in deg:
        lines += ["## Answers that were runs of \"!\" in run 1", "", "| question | attempts | degenerate calls | final answer |", "|---|---|---|---|"]
        for q in deg["questions"]:
            lines.append(f"| {q['id']} | {len(q['attempts'])} | {q['degenerate_calls']} | {q['final_answer'][:40]!r} |")
        lines.append("")
        bf16 = {r["id"]: r for r in report.get("bf16") or [] if isinstance(r, dict)}
        for i, r in enumerate(deg["reruns"]):
            lines.append(f"* {r['id']} call {i + 1}: again {r['again']}; no repeat-kv {r['no_repeat_kv']}; "
                         f"forward {r['forward']}; bf16 {bf16.get(r['id'], {}).get('bf16')}")
        lines.append("")
    mem = report.get("memory")
    if isinstance(mem, list):
        lines += ["## Three largest pages", "", "| spreads doubled | prompt tokens | peak GB | seconds | error |", "|---|---|---|---|---|"]
        for r in mem:
            lines.append(f"| {r.get('spreads_doubled')} | {r.get('prompt_tokens')} | {r.get('peak_gb')} | {r.get('seconds')} | {r.get('error', '')[:80]} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/gpu_check")
    ap.add_argument("--parts", default="search,degenerate,memory")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parts = set(args.parts.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from mmrag.pipeline import MultimodalRAG

    rag = MultimodalRAG(Settings.from_env())
    sets = {"test": load_questions(TEST_QA)}
    if Path(DEV_QA).exists():
        sets["practice"] = load_questions(DEV_QA)
    report = {"run_at_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), "environment": environment(),
              "pages_indexed": rag.store.count()}
    if parts & {"degenerate", "memory", "bf16"}:
        gen = rag.generator
        report["environment"]["answer_model"] = {"dtype": str(getattr(gen, "dtype", "")),
                                                 "image_encoder": getattr(gen, "vision_dtype", "")}

    def save():
        (out / "gpu_check.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (out / "gpu_check.md").write_text(to_markdown(report), encoding="utf-8")

    def part(name, fn):
        if name not in parts:
            return None
        log.info("part: %s", name)
        try:
            return fn()
        except Exception as e:
            traceback.print_exc()
            _free()
            report[name] = {"error": f"{type(e).__name__}: {e}"}
            return None
        finally:
            save()

    res = part("search", lambda: search_part(rag, sets))
    if res:
        report["search"], rows = res
        with (out / "gpu_check_search.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        save()
    calls = []
    res = part("degenerate", lambda: degenerate_part(rag, sets["test"]))
    if res:
        report["degenerate"], calls = res
        save()
    res = part("memory", lambda: memory_part(rag))
    if res is not None:
        report["memory"] = res
        save()
    if calls and "bf16" in parts:
        res = part("bf16", lambda: bf16_part(rag, calls))
        if res is not None:
            report["bf16"] = res
            save()
    print(to_markdown(report))


if __name__ == "__main__":
    main()
