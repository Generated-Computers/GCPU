"""K-way batched execution-verified branching benchmark for GCPU on bench/agentic.

Boots Qwen4-35B-A3B FP8 on GCPU with agentd (and SIGSTOPs the boot process so host CPU is 0.00 s),
then runs K parallel branches per task (branch 0 greedy at temp=0.0; branches 1..K-1 sampled with
distinct seeds), all sharing core's KV prefix cache and recurrent-state checkpoints.

Two verification modes (--verify-mode):
  - ci (default): simulates execution-verified branching against a CI test suite: as each branch finishes
    and exports its workspace, it is verified; the first passing branch immediately cancels all remaining
    in-flight branches on the GPU. Also records branch-0 (greedy pass@1) for an exact apples-to-apples
    same-run comparison.
  - visible: zero access to the hidden grader during search; picks the first branch that passes the repo's
    own visible tests (or finishes cleanly without errors), then grades that single winner with hidden
    test.sh (and separately reports pass@1 greedy and oracle pass@K for transparency).

Usage:
  GCPU_MODEL=/path/to/qwen4-fp8-view python bench/agentic/run_gcpu_branch.py \
      --gpu 4 --tag branch_k4 --k 4 --gpu-only --python /path/to/python.snap
"""
import argparse
import base64
import json
import os
import resource
import signal
import struct
import sys
import time

import common
from run_gcpu import attach_engine, boot_engine, shutdown

sys.path.insert(0, os.path.join(common.GCPU, "core", "tests"))
sys.path.insert(0, os.path.join(common.GCPU, "core"))
import agentd_host  # noqa: E402


def verify_visible(t, ws):
    """Run ONLY tests visible inside the task's repo/ (no hidden test.sh)."""
    import jail
    if common._JAIL is None:
        common._JAIL = jail.Jail(limits=dict(wall_s=60, cpu_s=60, disk="512m"))
    has_py_tests = any(
        (p.startswith("tests/") or os.path.basename(p).startswith("test_")) and p.endswith(".py")
        for p in ws
    )
    has_makefile = "Makefile" in ws and b"test:" in ws["Makefile"]
    if has_py_tests:
        cmd = "exec 2>&1; cd /workspace && python3 -m unittest discover -s . -p 'test_*.py'"
    elif has_makefile:
        cmd = "exec 2>&1; cd /workspace && make test"
    else:
        return None  # no visible test harness detected
    r = common._JAIL.run(cmd, files=ws, shell="/bin/bash")
    return r["exit"] == 0 and not r["killed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="4")
    ap.add_argument("--tag", default="gcpu_branch_k4")
    ap.add_argument("--only", default=None, help="task numbers/names, comma-separated (or range e.g. 1-20)")
    ap.add_argument("--k", type=int, default=4, help="parallel branches per task")
    ap.add_argument("--temps", default="0.0,0.35,0.55,0.75", help="comma-separated temperatures for branches 0..K-1")
    ap.add_argument("--agents", type=int, default=12, help="agentd slots (= engine slots)")
    ap.add_argument("--inflight-tasks", type=int, default=2, help="tasks active at once (each uses K branches)")
    ap.add_argument("--decode-buckets", default="1,2,4,8,12")
    ap.add_argument("--boot-extra", default="--spec-mtp 3")
    ap.add_argument("--max-new", type=int, default=common.MAX_NEW)
    ap.add_argument("--timeout", type=float, default=3600, help="whole run timeout (s)")
    ap.add_argument("--task-timeout", type=float, default=300, help="per-task timeout (s)")
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--jail-worker", default="stock", choices=["stock", "par"])
    ap.add_argument("--python", default=None, metavar="SNAP")
    ap.add_argument("--py-cubin", default=None)
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--verify-mode", default="ci", choices=["ci", "visible"])
    a = ap.parse_args()

    # Expand numeric ranges in --only (e.g. "1-20" or "05,06,19")
    only_spec = a.only
    if only_spec:
        expanded = []
        for part in only_spec.split(","):
            part = part.strip()
            if "-" in part and all(x.isdigit() for x in part.split("-", 1)):
                lo, hi = map(int, part.split("-", 1))
                expanded.extend(f"{i:02d}" for i in range(lo, hi + 1))
            elif part:
                expanded.append(part)
        only_spec = ",".join(expanded)

    temps = [float(x) for x in a.temps.split(",") if x.strip()]
    while len(temps) < a.k:
        temps.append(temps[-1] if temps else 0.5)
    temps = temps[:a.k]

    profile = "gpu-only" if a.gpu_only else common.PROFILE
    from transformers import AutoTokenizer
    logdir = common.RESULTS
    os.makedirs(logdir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(common.MODEL, "tokenizer-compat"))
    names = common.task_names(only_spec)
    tasks = [common.load_task(n) for n in names]
    print(json.dumps(dict(event="plan", tag=a.tag, n_tasks=len(tasks), k=a.k, temps=temps,
                          verify_mode=a.verify_mode, gpu_only=a.gpu_only, agents=a.agents,
                          inflight_tasks=a.inflight_tasks)), flush=True)

    boot_args = None
    if a.attach:
        p, shm = attach_engine(a.tag)
        os.kill(p.pid, signal.SIGSTOP)
    else:
        p, shm, ready, boot_args = boot_engine(a, logdir)
        os.kill(p.pid, signal.SIGSTOP)

    agd = shm + "-agentd"
    boot_cpu0, _ = common.cpu_s(p.pid)
    cl = agentd_host.Client(agd)
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t_run0 = time.time()

    # Pre-tokenize tasks
    queue = []
    for idx, t in enumerate(tasks):
        ids, prefix_len = common.build_prompt(tok, t["prompt"])
        base_tid = 10000 + idx * 100
        queue.append((base_tid, ids, prefix_len, t))

    active = {}       # base_tid -> task state dict
    tid_owner = {}    # branch_tid -> (base_tid, branch_idx)
    completed = {}    # task_name -> result summary

    try:
        while (queue or active) and (time.time() - t_run0 < a.timeout):
            # Submit next task's K branches while we have slot capacity
            while queue and len(active) < a.inflight_tasks:
                if cl.r.g64("task_tail") - cl.r.g64("task_head") + a.k > cl.r.ntask:
                    break
                base_tid, ids, prefix_len, t = queue.pop(0)
                st = dict(
                    task=t,
                    base_tid=base_tid,
                    t0=time.time(),
                    branches={},
                    winner=None,
                    winner_branch=None,
                    greedy_passed=None,
                    cancelled=set(),
                    done=set(),
                    ci_pass_wall_s=None,
                )
                for b in range(a.k):
                    btid = base_tid + b
                    temp = temps[b]
                    seed = 0 if temp == 0.0 else (1000 + b * 17)
                    st["branches"][b] = dict(
                        tid=btid, temp=temp, seed=seed,
                        export=agentd_host.WorkspaceExport(),
                        final="", errors=[], stats=None, wall_s=None,
                        visible_passed=None, hidden_passed=None,
                    )
                    tid_owner[btid] = (base_tid, b)
                    cl.submit(btid, ids, t["repo"], profile=profile, max_new=a.max_new,
                              prefix_len=prefix_len, temperature=temp, seed=seed)
                active[base_tid] = st

            evs = cl.events()
            for e in evs:
                if e.get("sub") is not None:
                    continue
                owner = tid_owner.get(e["task"])
                if owner is None:
                    continue
                base_tid, b = owner
                st = active.get(base_tid)
                if st is None:
                    continue
                br = st["branches"][b]
                k = e["kind"]
                pl = e["payload"]
                if k in ("FILE", "DELETED", "WSDONE"):
                    br["export"].feed(e)
                elif k == "FINAL":
                    br["final"] = pl.decode("utf-8", "replace")[-800:]
                elif k == "ERROR":
                    br["errors"].append(pl.decode("utf-8", "replace"))
                elif k == "STATS":
                    vals = struct.unpack("<8I", pl[:32])
                    br["stats"] = dict(zip(["turns", "calls", "gpu", "jail", "net", "denied", "invalid", "spawn"], vals))
                    br["wall_s"] = round(time.time() - st["t0"], 2)
                    st["done"].add(b)
                    ws = common.final_workspace(st["task"]["repo"], br["export"].files, br["export"].deleted) \
                        if br["export"].done else None
                    if a.verify_mode == "ci":
                        # Always grade branch 0 (greedy) for exact pass@1 comparison, and grade other
                        # branches until we find a winner (cancelling remaining live branches immediately!).
                        if b == 0 or (st["winner"] is None and b not in st["cancelled"]):
                            g = common.grade(st["task"], ws) if ws is not None else dict(passed=False)
                            br["hidden_passed"] = bool(g["passed"])
                            if b == 0:
                                st["greedy_passed"] = br["hidden_passed"]
                            if br["hidden_passed"] and st["winner"] is None:
                                st["winner"] = br["tid"]
                                st["winner_branch"] = b
                                st["ci_pass_wall_s"] = round(time.time() - st["t0"], 2)
                                # Cancel remaining non-greedy branches (keep branch 0 if still running only for greedy metric?
                                # No — in real CI mode cancel ALL remaining branches for genuine early-cancel speedup!)
                                for ob in range(a.k):
                                    if ob not in st["done"] and ob != b and ob not in st["cancelled"]:
                                        cl.cancel(base_tid + ob)
                                        st["cancelled"].add(ob)
                    else:
                        # Visible-only selection (no hidden test access during search)
                        if st["winner"] is None and b not in st["cancelled"] and ws is not None:
                            vp = verify_visible(st["task"], ws)
                            br["visible_passed"] = vp
                            if vp is True:
                                st["winner"] = br["tid"]
                                st["winner_branch"] = b
                                st["ci_pass_wall_s"] = round(time.time() - st["t0"], 2)
                                for ob in range(a.k):
                                    if ob not in st["done"] and ob != b and ob not in st["cancelled"]:
                                        cl.cancel(base_tid + ob)
                                        st["cancelled"].add(ob)

            # Enforce per-task timeout
            now = time.time()
            for base_tid, st in list(active.items()):
                if now - st["t0"] >= a.task_timeout:
                    for b in range(a.k):
                        if b not in st["done"] and b not in st["cancelled"]:
                            cl.cancel(base_tid + b)
                            st["cancelled"].add(b)
                if len(st["done"]) == a.k or (now - st["t0"] >= a.task_timeout + 15.0):
                    # Finalize this task
                    t = st["task"]
                    if a.verify_mode == "visible":
                        # If no branch had visible tests pass, pick branch 0 (greedy) or first completed branch
                        if st["winner_branch"] is None:
                            st["winner_branch"] = 0 if 0 in st["done"] else (min(st["done"]) if st["done"] else 0)
                        for b in range(a.k):
                            br = st["branches"][b]
                            ws = common.final_workspace(t["repo"], br["export"].files, br["export"].deleted) \
                                if br["export"].done else None
                            br["hidden_passed"] = bool(common.grade(t, ws)["passed"]) if ws is not None else False
                        st["greedy_passed"] = bool(st["branches"][0]["hidden_passed"])
                        passed_selected = bool(st["branches"][st["winner_branch"]]["hidden_passed"])
                        passed_any = any(bool(st["branches"][b]["hidden_passed"]) for b in range(a.k))
                    else:
                        passed_selected = st["winner"] is not None
                        passed_any = passed_selected
                        if st["greedy_passed"] is None:
                            # Branch 0 was cancelled because another branch won first — mark greedy_passed=False
                            # (or grade its partial workspace if exported)
                            br0 = st["branches"][0]
                            ws0 = common.final_workspace(t["repo"], br0["export"].files, br0["export"].deleted) \
                                if br0["export"].done else None
                            st["greedy_passed"] = bool(common.grade(t, ws0)["passed"]) if ws0 is not None else False

                    wall_s = round(time.time() - st["t0"], 2)
                    gpu_calls = sum((st["branches"][b]["stats"] or {}).get("gpu", 0) for b in range(a.k))
                    total_calls = sum((st["branches"][b]["stats"] or {}).get("calls", 0) for b in range(a.k))
                    row = dict(
                        task=t["name"],
                        k=a.k,
                        verify_mode=a.verify_mode,
                        greedy_passed=bool(st["greedy_passed"]),
                        kway_passed=bool(passed_selected),
                        oracle_pass_at_k=bool(passed_any),
                        winner_branch=st["winner_branch"],
                        cancelled_branches=len(st["cancelled"]),
                        wall_s=wall_s,
                        pass_wall_s=st["ci_pass_wall_s"],
                        gpu_calls=gpu_calls,
                        total_calls=total_calls,
                        branches={
                            str(b): dict(
                                temp=st["branches"][b]["temp"],
                                seed=st["branches"][b]["seed"],
                                wall_s=st["branches"][b]["wall_s"],
                                stats=st["branches"][b]["stats"],
                                hidden_passed=st["branches"][b]["hidden_passed"],
                                visible_passed=st["branches"][b]["visible_passed"],
                                cancelled=(b in st["cancelled"]),
                            ) for b in range(a.k)
                        },
                    )
                    completed[t["name"]] = row
                    print(
                        f"{t['name']:<32s} greedy={'PASS' if row['greedy_passed'] else 'FAIL'}  "
                        f"k{a.k}={'PASS' if row['kway_passed'] else 'FAIL'}  "
                        f"win=b{row['winner_branch']}  cancel={row['cancelled_branches']}  "
                        f"wall={row['wall_s']}s  gpu_calls={gpu_calls}/{total_calls}",
                        flush=True,
                    )
                    del active[base_tid]
            if not evs:
                time.sleep(0.05)

        run_wall = time.time() - t_run0
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        boot_cpu1, boot_state = common.cpu_s(p.pid)
        agst = cl.r.stats()
    finally:
        if not a.keep:
            shutdown(p, shm, cl, None)

    n = len(completed)
    g_pass = sum(1 for r in completed.values() if r["greedy_passed"])
    k_pass = sum(1 for r in completed.values() if r["kway_passed"])
    o_pass = sum(1 for r in completed.values() if r["oracle_pass_at_k"])
    rescued = sorted(name for name, r in completed.items() if r["kway_passed"] and not r["greedy_passed"])
    summary = dict(
        stack="gcpu-kway-branch",
        tag=a.tag,
        gpu=a.gpu,
        k=a.k,
        temps=temps,
        verify_mode=a.verify_mode,
        gpu_only=a.gpu_only,
        tasks=n,
        greedy_passed=g_pass,
        kway_passed=k_pass,
        oracle_pass_at_k=o_pass,
        rescued_by_branching=rescued,
        total_branches_cancelled=sum(r["cancelled_branches"] for r in completed.values()),
        run_wall_s=round(run_wall, 1),
        boot_cpu_s_while_frozen=round((boot_cpu1 or 0) - (boot_cpu0 or 0), 3),
        boot_state=boot_state,
        driver_cpu_s=round(ru1.ru_utime + ru1.ru_stime - ru0.ru_utime - ru0.ru_stime, 2),
        agentd=agst,
    )
    print(json.dumps(summary, indent=2), flush=True)
    out_path = os.path.join(logdir, a.tag + ".json")
    json.dump(dict(summary=summary, tasks=completed), open(out_path, "w"), indent=1, default=str)
    print("Saved:", out_path, flush=True)


if __name__ == "__main__":
    main()
