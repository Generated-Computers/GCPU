"""Validate the task suite: for every task, the original repo must FAIL its hidden test and repo + solution must PASS.
Both run in the same host jail the harnesses grade with. Writes tasks/VALIDATION.json (merged with existing entries
when --only is given).

usage: python3 bench/agentic/validate_tasks.py [--only 01,02_name,...]
"""
import argparse
import json
import os
import time

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    out_path = os.path.join(common.TASKS, "VALIDATION.json")
    res = {}
    if a.only and os.path.exists(out_path):
        res = json.load(open(out_path)).get("tasks", {})
    for name in common.task_names(a.only):
        t = common.load_task(name)
        g0 = common.grade(t, t["repo"])
        g1 = common.grade(t, common.solved_workspace(t))
        ok = (not g0["passed"]) and g1["passed"]
        res[name] = dict(ok=ok, original_exit=g0["exit"], solution_exit=g1["exit"], repo_files=len(t["repo"]),
                         repo_bytes=sum(len(v) for v in t["repo"].values()), category=t["meta"].get("category"),
                         needs_exec=t["meta"].get("needs_exec"))
        print("%-40s %s  original exit=%s  solution exit=%s" % (name, "OK " if ok else "BAD", g0["exit"], g1["exit"]), flush=True)
        if not ok and not a.quiet:
            print("  --- original:\n" + g0["out"][-1200:] + "\n  --- solution:\n" + g1["out"][-1200:])
    names = set(common.task_names())
    res = {k: v for k, v in res.items() if k in names}
    summary = dict(tasks=len(res), valid=sum(v["ok"] for v in res.values()),
                   date=time.strftime("%Y-%m-%d %H:%M"), jail="bench/agentic/jail_pinned.py (copy of sandbox/py/jail.py as of 2026-12-09 00:40; bwrap, no network, python3.8 stdlib)",
                   rule="original repo must fail test.sh; repo + solution must pass")
    json.dump(dict(summary=summary, tasks=dict(sorted(res.items()))), open(out_path, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
