#!/usr/bin/env python3
"""Merge sharded Milestone 2 100-task K=1 and K=4 GPU-only benchmark results into unified reports."""
from __future__ import annotations
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def merge_k1(tags: list[str], out_tag: str):
    tasks = {}
    shards = []
    tot_placements = {"GPU": 0, "JAIL": 0, "NET": 0, "HOSTFS": 0, "DEVICE": 0, "INVALID": 0}
    tot_py_calls = 0
    tot_boot_cpu = 0.0
    tot_jail_cpu = 0.0
    for tag in tags:
        p = os.path.join(RESULTS, f"{tag}.json")
        if not os.path.exists(p):
            print(f"[MISSING] {p}")
            return None
        d = load_json(p)
        s = d.get("summary", d)
        shards.append(s)
        for k, v in (s.get("placements") or {}).items():
            tot_placements[k] = tot_placements.get(k, 0) + int(v)
        tot_py_calls += int((s.get("agentd") or {}).get("py_calls", 0))
        tot_boot_cpu += float(s.get("boot_cpu_s_while_frozen") or 0.0)
        tot_jail_cpu += float(s.get("jail_worker_cpu_s") or 0.0)
        # run_gcpu.py stores per-task results in <tag>_tasks.jsonl or inside d["tasks"]
        if isinstance(d.get("tasks"), dict):
            tasks.update(d["tasks"])
        elif isinstance(d.get("tasks"), list):
            for row in d["tasks"]:
                tasks[row["task"]] = row
        # Also read <tag>.jsonl if present
        jl = os.path.join(RESULTS, f"{tag}.jsonl")
        if os.path.exists(jl):
            for ln in open(jl, encoding="utf-8"):
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                if "task" in row:
                    tasks[row["task"]] = row

    passed = sum(1 for r in tasks.values() if r.get("passed") or (r.get("grade") or {}).get("passed"))
    t1_40 = sum(1 for k, r in tasks.items() if int(k.split("_")[0]) <= 40 and (r.get("passed") or (r.get("grade") or {}).get("passed")))
    t41_100 = sum(1 for k, r in tasks.items() if int(k.split("_")[0]) > 40 and (r.get("passed") or (r.get("grade") or {}).get("passed")))
    walls = [float(r.get("wall_s") or 0.0) for r in tasks.values() if r.get("wall_s") is not None]
    tot_calls = sum(tot_placements.values())
    gpu_pct = (100.0 * tot_placements["GPU"] / tot_calls) if tot_calls else 0.0
    summary = {
        "tag": out_tag,
        "stack": "gcpu-m2-k1-gpu-only-npyvm-mps",
        "shards": tags,
        "n_tasks": len(tasks),
        "passed": passed,
        "tasks_1_40_passed": t1_40,
        "tasks_41_100_passed": t41_100,
        "median_task_s": round(statistics.median(walls), 2) if walls else 0.0,
        "max_shard_wall_s": round(max(float(s.get("run_wall_s") or 0.0) for s in shards), 1),
        "sum_shard_wall_s": round(sum(float(s.get("run_wall_s") or 0.0) for s in shards), 1),
        "boot_cpu_s_while_frozen_total": round(tot_boot_cpu, 4),
        "jail_worker_cpu_s_total": round(tot_jail_cpu, 4),
        "placements": tot_placements,
        "gpu_placement_pct": round(gpu_pct, 2),
        "native_gpu_py_calls": tot_py_calls,
    }
    compact_tasks = {}
    for k, r in sorted(tasks.items()):
        compact_tasks[k] = {
            "passed": bool(r.get("passed") or (r.get("grade") or {}).get("passed")),
            "wall_s": r.get("wall_s"),
            "turns": r.get("turns"),
            "calls": r.get("calls"),
            "gpu": r.get("gpu"),
            "jail": r.get("jail", 0),
            "denied": r.get("denied", 0),
            "errors": r.get("errors", 0),
        }
    out_path = os.path.join(RESULTS, f"{out_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "tasks": compact_tasks}, f, indent=2)
    print(f"=== K=1 MERGED ({out_tag}) ===")
    print(json.dumps(summary, indent=2))
    return summary, tasks


def merge_k4(tags: list[str], out_tag: str, k1_tasks: dict | None = None):
    tasks = {}
    shards = []
    tot_boot_cpu = 0.0
    tot_py_calls = 0
    tot_gpu_calls = 0
    tot_all_calls = 0
    tot_cancelled = 0
    for tag in tags:
        p = os.path.join(RESULTS, f"{tag}.json")
        if not os.path.exists(p):
            print(f"[MISSING] {p}")
            return None
        d = load_json(p)
        s = d["summary"]
        shards.append(s)
        tot_boot_cpu += float(s.get("boot_cpu_s_while_frozen") or 0.0)
        tot_py_calls += int((s.get("agentd") or {}).get("py_calls", 0))
        tot_cancelled += int(s.get("total_branches_cancelled") or 0)
        for name, row in d["tasks"].items():
            tasks[name] = row
            tot_gpu_calls += int(row.get("gpu_calls") or 0)
            tot_all_calls += int(row.get("total_calls") or 0)

    k4_pass = sum(1 for r in tasks.values() if r.get("kway_passed"))
    t1_40 = sum(1 for k, r in tasks.items() if int(k.split("_")[0]) <= 40 and r.get("kway_passed"))
    t41_100 = sum(1 for k, r in tasks.items() if int(k.split("_")[0]) > 40 and r.get("kway_passed"))
    walls = [float(r.get("wall_s") or 0.0) for r in tasks.values() if r.get("wall_s") is not None]
    pass_walls = [float(r["pass_wall_s"]) for r in tasks.values() if r.get("pass_wall_s") is not None]
    rescued_vs_k1 = []
    if k1_tasks:
        for name, r in sorted(tasks.items()):
            k1_ok = bool(k1_tasks.get(name, {}).get("passed") or (k1_tasks.get(name, {}).get("grade") or {}).get("passed"))
            if r.get("kway_passed") and not k1_ok:
                rescued_vs_k1.append(name)
    gpu_pct = (100.0 * tot_gpu_calls / tot_all_calls) if tot_all_calls else 0.0
    summary = {
        "tag": out_tag,
        "stack": "gcpu-m2-k4-branch-gpu-only-topkp-npyvm-mps",
        "shards": tags,
        "n_tasks": len(tasks),
        "k": 4,
        "kway_passed": k4_pass,
        "tasks_1_40_passed": t1_40,
        "tasks_41_100_passed": t41_100,
        "rescued_vs_k1_count": len(rescued_vs_k1),
        "rescued_vs_k1": rescued_vs_k1,
        "total_branches_cancelled": tot_cancelled,
        "median_task_s": round(statistics.median(walls), 2) if walls else 0.0,
        "median_pass_wall_s": round(statistics.median(pass_walls), 2) if pass_walls else 0.0,
        "max_shard_wall_s": round(max(float(s.get("run_wall_s") or 0.0) for s in shards), 1),
        "sum_shard_wall_s": round(sum(float(s.get("run_wall_s") or 0.0) for s in shards), 1),
        "boot_cpu_s_while_frozen_total": round(tot_boot_cpu, 4),
        "gpu_calls": tot_gpu_calls,
        "total_calls": tot_all_calls,
        "gpu_placement_pct": round(gpu_pct, 2),
        "native_gpu_py_calls": tot_py_calls,
    }
    compact_k4 = {}
    for k, r in sorted(tasks.items(), key=lambda kv: int(kv[0].split("_")[0])):
        compact_k4[k] = {
            "greedy_passed": bool(r.get("greedy_passed")),
            "kway_passed": bool(r.get("kway_passed")),
            "winner_branch": r.get("winner_branch"),
            "cancelled_branches": int(r.get("cancelled_branches") or 0),
            "wall_s": r.get("wall_s"),
            "pass_wall_s": r.get("pass_wall_s"),
            "gpu_calls": int(r.get("gpu_calls") or 0),
            "total_calls": int(r.get("total_calls") or 0),
        }
    out_path = os.path.join(RESULTS, f"{out_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "tasks": compact_k4}, f, indent=2)
    print(f"=== K=4 MERGED ({out_tag}) ===")
    print(json.dumps(summary, indent=2))
    return summary, tasks


if __name__ == "__main__":
    k1 = merge_k1(["m2_k1_p1", "m2_k1_p2"], "m2_k1_100")
    merge_k4(["m2_k4_p1", "m2_k4_p2", "m2_k4_p3"], "m2_k4_100", k1_tasks=(k1[1] if k1 else None))
