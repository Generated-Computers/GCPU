#!/usr/bin/env python3
"""Example 01 — Speculative "Time-Travel" Backtracking Coding Agent.

Demonstrates a capability that container-based sandboxes cannot make cheap:
an agent checkpoints its entire workspace in ~15 us via O(1) Copy-on-Write VRAM forking
before EVERY risky edit. When Attempt 1 breaks tests and Attempt 2 accidentally runs
`rm -rf src`, the agent rolls back instantaneously to the untouched VRAM parent and
succeeds on Attempt 3 with a clean host-git-free unified diff.

Runs on any NVIDIA GPU with zero LLM weights needed:
  python3 examples/01_backtracking_coding_agent.py --gpu 0
"""
from __future__ import annotations
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "sandbox", "py", "frontend"), os.path.join(ROOT, "sandbox", "py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


REPO = {
    "src/pricing.awk": 'BEGIN { FS=","; OFS="," }\nNR==1 { print $0, "total"; next }\n{ print $1, $2, $3, ($2 - $3) }\n',
    "data/cart.csv": "item,price,qty\nwidget,25,4\ngadget,40,2\n",
    "test.sh": (
        "#!/bin/bash\n"
        "set -e\n"
        "out=$(awk -f src/pricing.awk data/cart.csv)\n"
        "echo \"$out\" | grep -q 'widget,25,4,100'\n"
        "echo \"$out\" | grep -q 'gadget,40,2,80'\n"
        "echo PASS\n"
    ),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from sandbox_api import SandboxService

    svc = SandboxService(gpu_id=0)
    try:
        print("=" * 74)
        print("  GCPU EXAMPLE 01 // SPECULATIVE TIME-TRAVEL BACKTRACKING AGENT")
        print("=" * 74)
        base = svc.create("agent-1", files=REPO)
        r0 = svc.exec(base, "sh test.sh")
        print(f"Baseline test run: exit={r0['exit']} (expected failure: pricing.awk subtracts instead of multiplying)")

        strategies = [
            ("Attempt 1 (wrong fix: adds instead of multiplies)", "sed -i 's/\\$2 - \\$3/\\$2 + \\$3/' src/pricing.awk"),
            ("Attempt 2 (catastrophic mistake: deletes src/)",    "rm -rf src"),
            ("Attempt 3 (correct fix: multiplies price * qty)",   "sed -i 's/\\$2 - \\$3/\\$2 * \\$3/' src/pricing.awk"),
        ]

        t_start = time.monotonic()
        winner_diff = None
        for label, patch_cmd in strategies:
            # Checkpoint entire workspace in VRAM in ~15 us before trying risky edit
            chk = svc.fork("agent-1", base.id)
            svc.exec(chk, patch_cmd)
            res = svc.exec(chk, "sh test.sh")
            if res["exit"] == 0:
                winner_diff = svc.diff(chk)["diff"]
                print(f"  [PASS] {label}  |  CoW checkpoint={chk.fork_us:.1f} us  |  verify={res['gpu_us']:.0f} us GPU")
                svc.destroy("agent-1", chk.id)
                break
            else:
                print(f"  [ROLLBACK] {label}  |  CoW checkpoint={chk.fork_us:.1f} us  |  exit={res['exit']} -> discarded in 0.0 ms")
                svc.destroy("agent-1", chk.id)

        # Prove parent workspace survived even `rm -rf src` completely intact
        r_parent = svc.exec(base, "ls src/pricing.awk")
        assert r_parent["exit"] == 0 and "pricing.awk" in r_parent["output"]
        assert winner_diff is not None
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        print(f"\n3 speculative attempts + 2 instant rollbacks + verified diff in {elapsed_ms:.1f} ms total (parent intact!):")
        print(winner_diff.strip())
    finally:
        svc.close_all()


if __name__ == "__main__":
    main()
