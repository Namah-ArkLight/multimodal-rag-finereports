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
    with httpx.Client(base_url=args.url, timeout=None) as c:
        result = measure(c, qs, args.runs, args.warmup)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"latency_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        print(f"\nNOT VALID: {len(result['failed'])} request(s) failed; the first error: {result['failed'][0]['error']}")
        raise SystemExit(3)


def measure(c, qs: list[str], runs: int = 1, warmup: int = 2) -> dict:
    """Time each question; a failed request is recorded with the server's error, not timed."""
    samples, server, failed = [], [], []

    def post(q):
        r = c.post("/query", json={"question": q})
        if r.status_code != 200:
            try:
                err = r.json().get("error") or r.text
            except ValueError:
                err = r.text
            failed.append({"question": q, "status": r.status_code, "error": str(err)[:500]})
        return r

    for q in qs[:warmup]:
        post(q)
    for _ in range(runs):
        for q in qs:
            t0 = time.perf_counter()
            r = post(q)
            if r.status_code == 200:
                samples.append((time.perf_counter() - t0) * 1000)
                server.append(float(r.headers.get("X-Process-Time-Ms", "nan")))
    return {
        "client": percentiles(samples) if samples else None,
        "server": percentiles(server) if server else None,
        "failed": failed,
        "valid": not failed,  # a failed request is left out of the timings, which would flatter them
        "service": c.get("/health").json(),
    }


if __name__ == "__main__":
    main()
