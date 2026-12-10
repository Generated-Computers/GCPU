"""Compact, trace-free summary of benchmark runs: per run and per task only the outcome and counters (no prompts,
model output, tool calls or grader output). This is what the public release ships instead of results/<tag>.json.

usage: python3 bench/agentic/summarize_results.py --out results/summary.json gcpu_r1 base_r1 ...
"""
import argparse
import json
import os

import common

KEEP = ("passed", "done", "turns", "wall_s", "gen_tokens", "gen_tokens_retok", "grade_exit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for tag in a.tags:
        d = json.load(open(os.path.join(common.RESULTS, tag + ".json")))
        tasks = {}
        for name, r in sorted(d["tasks"].items()):
            row = {k: r[k] for k in KEEP if k in r}
            if isinstance(row.get("turns"), list):
                row["turns"] = len(row["turns"])
            calls = r.get("calls")
            row["calls"] = len(calls) if isinstance(calls, list) else calls
            pl = r.get("placements")
            if isinstance(pl, dict):
                row["placements"] = pl
            tasks[name] = row
        summ = {k: v for k, v in d.get("summary", {}).items() if isinstance(v, (int, float, str, bool)) or v is None}
        out[tag] = dict(summary=summ, tasks=tasks)
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    print("wrote %s (%d runs)" % (a.out, len(out)))


if __name__ == "__main__":
    main()
