"""Pick the answer setup for the held-out run from the practice results, by a rule fixed in advance.

The rule (docs/IMPROVEMENT_ROUND.md):

1. Candidates: ``hybrid`` (the setup of the 24 December run) and the variants in
   ``--candidates``, all scored on the 41 practice questions in one run.
2. A variant counts only if it had no error and its median answer time is at most
   ``--max-median-s`` seconds.
3. The variant with the most practice answers right wins if it beats ``hybrid`` by at
   least ``--min-gain`` answers; ties go to the faster one. Otherwise ``hybrid`` stays.

Usage: python -m eval.choose_variant results/qa_annual_reports_dev_<stamp>.json --out choice.json
Prints the choice and writes it, with the numbers behind it, to ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

BASELINE = "hybrid"


def choose(summary: dict, records: list[dict], candidates: list[str], min_gain: int = 2,
           max_median_s: float = 45.0) -> dict:
    n = summary[BASELINE]["all"]["n"]
    table = {}
    for name in [BASELINE] + candidates:
        st = summary[name]["all"]
        lat = [float(r[f"{name}_latency_ms"]) for r in records if r.get(f"{name}_latency_ms") not in (None, "")]
        median_s = round(statistics.median(lat) / 1000, 1) if lat else None
        table[name] = {"right": round(st["accuracy"] * n), "n": n, "errors": st["errors"], "median_s": median_s}
    base = table[BASELINE]["right"]
    eligible = [
        c for c in candidates
        if table[c]["errors"] == 0 and table[c]["median_s"] is not None and table[c]["median_s"] <= max_median_s
        and table[c]["right"] >= base + min_gain
    ]
    eligible.sort(key=lambda c: (-table[c]["right"], table[c]["median_s"]))
    pick = eligible[0] if eligible else BASELINE
    if eligible:
        why = f"{pick}: {table[pick]['right']} of {n} right against {base} for {BASELINE}, median {table[pick]['median_s']} s"
    else:
        why = f"no variant beat {BASELINE} ({base} of {n}) by {min_gain} or more within {max_median_s} s, so {BASELINE} stays"
    return {"choice": pick, "why": why, "rule": {"min_gain": min_gain, "max_median_s": max_median_s},
            "practice": table}


def settings_for(name: str) -> dict[str, str]:
    """Environment variables that make the API answer like ``name``."""
    from eval.qa_accuracy import parse_system

    base, pages, page_text = parse_system(name)
    env = {"MMRAG_SEARCH": "hybrid" if base == "hybrid" else "image"}
    if pages:
        env["MMRAG_CONTEXT_PAGES"] = str(pages)
    env["MMRAG_PAGE_TEXT"] = "true" if page_text else "false"
    return env


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("practice_json")
    ap.add_argument("--candidates", default="hybrid_p5,hybrid_text,hybrid_p5_text")
    ap.add_argument("--min-gain", type=int, default=2)
    ap.add_argument("--max-median-s", type=float, default=45.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    path = Path(args.practice_json)
    summary = json.loads(path.read_text())["summary"]
    with open(str(path)[: -len(".json")] + "_predictions.csv", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    res = choose(summary, records, [c.strip() for c in args.candidates.split(",") if c.strip()],
                 args.min_gain, args.max_median_s)
    res["api_env"] = settings_for(res["choice"])
    res["practice_file"] = path.name
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
