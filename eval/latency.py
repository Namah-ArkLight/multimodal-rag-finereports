"""End-to-end latency of the deployed API (p50 / p95 / p99).

    python -m eval.latency --url http://localhost:8000 --questions data/qa/annual_reports_qa.jsonl --runs 3

Requests are sent one at a time (the service serialises GPU work), after
``--warmup`` untimed requests so model loading and CUDA warm-up are excluded.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def percentiles(samples_ms: list[float]) -> dict[str, float]:
    a = np.asarray(samples_ms, dtype=float)
    return {
        "n": int(a.size),
        "mean_ms": round(float(a.mean()), 1),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "p99_ms": round(float(np.percentile(a, 99)), 1),
        "max_ms": round(float(a.max()), 1),
    }


def main(argv=None):
    import httpx

    from eval.qa_accuracy import load_questions

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--runs", type=int, default=1, help="passes over the question set")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    qs = [q["question"] for q in load_questions(args.questions)]
    samples, server = [], []
    with httpx.Client(base_url=args.url, timeout=None) as c:
        for q in qs[: args.warmup]:
            c.post("/query", json={"question": q}).raise_for_status()
        for _ in range(args.runs):
            for q in qs:
                t0 = time.perf_counter()
                r = c.post("/query", json={"question": q})
                r.raise_for_status()
                samples.append((time.perf_counter() - t0) * 1000)
                server.append(float(r.headers.get("X-Process-Time-Ms", "nan")))
        health = c.get("/health").json()
    result = {"client": percentiles(samples), "server": percentiles(server), "service": health}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"latency_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
