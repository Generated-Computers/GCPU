#!/usr/bin/env python3
"""Example 02 — Inner Circle: Parallel Best-of-K Coding-Agent Patch Search.

Target buyer: Series A-C agent platforms running thousands of concurrent coding/research agents.
Shows how a single GPU forks one repository K=32 ways via O(1) Copy-on-Write VRAM, evaluates
32 candidate patches against a test suite (using native GPU python3 + unittest when available,
or GPU bash/awk/jq), extracts the winning host-git-free diff, and cleans up losing branches—
with zero Docker/Firecracker containers and zero host CPU sandbox fleet.

Usage:
  python3 examples/02_parallel_patch_search.py --gpu 0 --k 32
  python3 examples/02_parallel_patch_search.py --gpu 0 --k 16 --python-cubin python_sql.cubin --python-usr fsroot/usr
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "sandbox", "py", "frontend"), os.path.join(ROOT, "sandbox", "py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def build_repo() -> dict[str, str]:
    files = {
        "ledger.py": (
            "def net_balance(entries):\n"
            "    # BUG: applies fee twice\n"
            "    return sum(e['gross'] - 2 * e['fee'] for e in entries)\n"
        ),
        "test_ledger.py": (
            "import unittest\n"
            "from ledger import net_balance\n"
            "class T(unittest.TestCase):\n"
            "    def test_net(self):\n"
            "        self.assertEqual(net_balance([{'gross': 100, 'fee': 5}, {'gross': 50, 'fee': 2}]), 143)\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
        ),
        "tx.json": json.dumps([{"gross": 100, "fee": 5}, {"gross": 50, "fee": 2}]) + "\n",
        "formula.jq": "map(.gross - 2 * .fee) | add\n",
    }
    for i in range(40):
        files[f"services/svc_{i:02d}.py"] = f"SERVICE_ID = {i}\n" + ("# padding\n" * 40)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--k", type=int, default=32, help="number of parallel candidate patches")
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"))
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from sandbox_api import SandboxService

    svc = SandboxService(gpu_id=0, max_total=max(128, a.k + 8),
                         python_cubin=a.python_cubin, python_usr=a.python_usr)
    try:
        print("=" * 74)
        print(f"  GCPU EXAMPLE 02 // PARALLEL BEST-OF-{a.k} PATCH SEARCH (GPU PYTHON={svc.python_enabled})")
        print("=" * 74)
        base = svc.create("platform", files=build_repo(), max_sessions=a.k + 8)

        # 1. Fork K isolated candidate branches in VRAM
        t0 = time.monotonic()
        branches = [svc.fork("platform", base.id, max_sessions=a.k + 8) for _ in range(a.k)]
        fork_ms = (time.monotonic() - t0) * 1000.0
        avg_gpu_us = sum(b.fork_us for b in branches) / len(branches)

        # 2. Apply K distinct candidate patches (candidate #11 is the true fix)
        winner_idx = min(11, a.k - 1)
        t1 = time.monotonic()
        passed = []
        winner_diff = ""
        for idx, br in enumerate(branches):
            mult = 1 if idx == winner_idx else (idx % 5 + 2)
            if svc.python_enabled:
                svc.exec(br, f"sed -i 's/2 \\* e/{mult} * e/' ledger.py")
                res = svc.exec(br, "python3 -B -m unittest test_ledger.py")
            else:
                svc.exec(br, f"sed -i 's/2 \\* \\.fee/{mult} * .fee/' formula.jq")
                res = svc.exec(br, "[ \"$(jq -f formula.jq tx.json)\" = \"143\" ]")
            if res["exit"] == 0:
                passed.append(idx)
                winner_diff = svc.diff(br)["diff"]
        eval_ms = (time.monotonic() - t1) * 1000.0

        for br in branches:
            svc.destroy("platform", br.id)
        svc.destroy("platform", base.id)

        assert passed == [winner_idx], f"expected only branch {winner_idx} to pass, got {passed}"
        print(f"  Forked {a.k} isolated workspaces in {fork_ms:.2f} ms total ({avg_gpu_us:.1f} us/branch GPU CoW)")
        print(f"  Evaluated {a.k} candidate patches in {eval_ms:.1f} ms total ({eval_ms / a.k:.2f} ms/candidate)")
        print(f"  Winning candidate: branch #{winner_idx} ({len(passed)}/{a.k} passed, 0 cross-branch leakage)\n")
        print(winner_diff.strip())
    finally:
        svc.close_all()


if __name__ == "__main__":
    main()
