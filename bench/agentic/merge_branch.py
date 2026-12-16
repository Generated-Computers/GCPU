#!/usr/bin/env python3
"""Merge the shards of a run_gcpu_branch.py run: python merge_branch.py OUT.json SHARD.json ...

Prints how often the chosen branch is right (comparable with one attempt of another stack), branch 0 alone, and any of the
K branches. With --verify-mode visible the losers are cancelled, so the last two count unfinished branches as failed.
"""
import json
import statistics
import sys


def main():
    out, shards = sys.argv[1], sys.argv[2:]
    tasks, cancelled, calls, gpu, py = {}, 0, 0, 0, 0
    modes = set()
    for f in shards:
        d = json.load(open(f))
        assert not set(tasks) & set(d["tasks"]), "a task is in two shards"
        tasks.update(d["tasks"])
        s = d["summary"]
        modes.add((s["k"], s["verify_mode"], tuple(s["temps"])))
        py += s["agentd"].get("py_calls", 0)
    assert len(modes) == 1, "shards with different settings"
    k, mode, temps = modes.pop()
    rows = list(tasks.values())
    num = lambda r: int(r["task"].split("_")[0])  # noqa: E731
    for r in rows:
        cancelled += r["cancelled_branches"]
        calls += r["total_calls"]
        gpu += r["gpu_calls"]
    checked = [r for r in rows if any(b.get("visible_exit") not in (None, 99) for b in r["branches"].values())]
    s = dict(
        tasks=len(rows), k=k, verify_mode=mode, temps=list(temps),
        passed=sum(r["kway_passed"] for r in rows),
        passed_1_40=sum(r["kway_passed"] for r in rows if num(r) <= 40), passed_41_100=sum(r["kway_passed"] for r in rows if num(r) > 40),
        tasks_with_visible_tests=len(checked), passed_with_visible_tests=sum(r["kway_passed"] for r in checked),
        passed_visible_but_failed_hidden=sorted(r["task"] for r in checked if r["pass_wall_s"] is not None and not r["kway_passed"]),
        median_wall_s=round(statistics.median(r["wall_s"] for r in rows), 1), branches_cancelled=cancelled,
        tool_calls=calls, tool_calls_on_gpu=gpu, gpu_share=round(gpu / max(1, calls), 4), gpu_python_calls=py,
    )
    print(json.dumps(s, indent=1))
    json.dump(dict(summary=s, tasks={t: tasks[t] for t in sorted(tasks)}), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
