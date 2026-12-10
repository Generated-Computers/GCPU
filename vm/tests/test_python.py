#!/usr/bin/env python3
"""Python-wrapper smoke test: a batch with three programs and per-hart inputs (reps), run on the
CPU, GPU interpreter and JIT tiers; every hart must exit 0, print the natively expected line and
agree across tiers (status, exit, retired count, registers, stdout)."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rvvm

G = os.path.join(HERE, "..", "guests", "build")
progs = ["qsort", "crc32", "strhash"]
b = rvvm.Batch(ram_size=128 << 10, ring_cap=64)  # small ring: exercises blocking writes
ids = [b.add_program(os.path.join(G, p + ".elf")) for p in progs]
plan = []
for h in range(300):
    pi = h % 3
    reps = 1 + h % 3
    b.add_hart(ids[pi], input=reps.to_bytes(4, "little"))
    plan.append((pi, reps))
expected = {}
for p in progs:
    out = subprocess.run([os.path.join(G, p + ".host"), "0", "300"], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        h, e, o = (line.split(" ") + [""])[:3]
        expected[(p, int(h))] = (int(e), bytes.fromhex(o))
results = {}
for tier in ["cpu", "gpu", "jit"]:
    res = b.run(tier=tier, device=0)
    bad = [h for h, r in enumerate(res)
           if (r.status, r.exit_code, r.stdout) != ("exited",) + expected[(progs[plan[h][0]], h)]]
    print(f"{tier}: {len(res)} harts, {sum(r.icount for r in res)} instructions in {b.seconds:.3f}s, mismatches vs native: {len(bad)}")
    results[tier] = [(r.status, r.exit_code, r.icount, tuple(r.regs), r.stdout) for r in res]
    assert not bad, bad[:5]
assert results["cpu"] == results["gpu"] == results["jit"], "tiers disagree"
print("python wrapper: OK (tiers agree, outputs match native)")
