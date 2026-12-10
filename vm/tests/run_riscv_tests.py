#!/usr/bin/env python3
"""Run the official riscv-tests (rv32ui/um/ua) on every rvvm tier as ONE multi-program batch per
tier (hart h runs test h % ntests, `--copies` harts per test). Pass = exit code 0 on every hart."""
import argparse, glob, json, os, subprocess, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RVVM = os.path.join(HERE, "..", "build", "rvvm")
TIERS = [("ref", []), ("cpu", []), ("gpu-m0-l0", ["--tier", "gpu", "--mode", "0", "--layout", "0"]),
         ("gpu-m1-l1", ["--tier", "gpu", "--mode", "1", "--layout", "1"]),
         ("jit0", ["--tier", "jit", "--jit-mode", "0"]), ("jit1", ["--tier", "jit", "--jit-mode", "1"]),
         ("jit2", ["--tier", "jit", "--jit-mode", "2", "--layout", "0"])]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tests = sorted(glob.glob(os.path.join(HERE, "build", "rv32*.elf")))
    names = [os.path.basename(t)[:-4] for t in tests]
    report = {"tests": names, "tiers": {}}
    ok_all = True
    for tier, extra in TIERS:
        args = extra if extra else ["--tier", tier]
        res = os.path.join(HERE, "build", f"res_{tier}.jsonl")
        n = len(tests) * a.copies
        cmd = [RVVM, "run", *args, "--harts", str(n), "--ram", "64K", "--budget", "2000000", "--results", res, *tests]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(tier, "FAILED TO RUN", p.stderr[-2000:]); ok_all = False; continue
        summ = json.loads(p.stdout.strip().splitlines()[-1])
        fails = collections.OrderedDict()
        icounts = {}
        for line in open(res):
            r = json.loads(line)
            name = names[r["prog"]]
            icounts.setdefault(name, set()).add(r["icount"])
            if r["status"] != "exited" or r["exit"] != 0:
                fails[name] = f'{r["status"]} exit={r["exit"]} (test #{r["exit"] >> 1}) cause={r["cause"]} pc={r["pc"]:#x}'
        nondet = [k for k, v in icounts.items() if len(v) != 1]
        report["tiers"][tier] = {"harts": n, "passed": len(names) - len(fails), "failed": dict(fails),
                                 "nondeterministic": nondet, "digest": summ["digest"],
                                 "icount": {k: min(v) for k, v in icounts.items()}}
        print(f"{tier:10s} {len(names) - len(fails)}/{len(names)} passed  digest={summ['digest']}"
              + (f"  FAIL: {dict(fails)}" if fails else "") + (f" NONDET {nondet}" if nondet else ""))
        ok_all &= not fails and not nondet
    ic = [json.dumps(v["icount"], sort_keys=True) for v in report["tiers"].values()]
    same = len(set(ic)) == 1
    print("retired-instruction counts identical across tiers:", same)
    report["icount_identical_across_tiers"] = same
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    sys.exit(0 if ok_all and same else 1)

if __name__ == "__main__":
    main()
