#!/usr/bin/env python3
"""Turn bench JSON logs into the Markdown tables of README.md (numbers are copied, not rounded up)."""
import json, sys, collections

def load(paths):
    runs = []
    for p in paths:
        try:
            runs += json.load(open(p))["runs"]
        except FileNotFoundError:
            pass
    return runs

def fmt(x):
    if x is None: return "-"
    if x >= 100000: return f"{x/1e6:.2f} T"
    if x >= 1000: return f"{x/1e3:.1f} G"
    return f"{x:.1f} M"

PROGS = ["loop", "sieve", "qsort", "crc32", "collatz", "strhash", "matmul"]

def main():
    runs = load(sys.argv[1:])
    by = collections.defaultdict(dict)
    bad = sum(r.get("mismatches") or 0 for r in runs)
    checked = sum(r.get("checked_harts") or 0 for r in runs)
    print(f"<!-- {len(runs)} runs, {checked} hart results checked against native builds, {bad} mismatches -->\n")
    single = [r for r in runs if r["section"] == "single"]
    if single:
        print("| program | instr/hart | CPU interp, 1 core | GPU interp, 1 hart | GPU JIT, 1 hart | native x86, 1 core (guest-instr equiv.) | JIT compile |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for p in PROGS:
            rs = {r["tag"].split()[1]: r for r in single if r["tag"].split()[0] == p}
            if not rs: continue
            nat = rs.get("jit0", {}).get("native_minstr_per_s")
            print(f"| {p} | {rs['cpu1']['total_instr']:,} | {fmt(rs['cpu1']['minstr_per_s'])} | {fmt(rs['interp-m0']['minstr_per_s'])} | "
                  f"{fmt(rs['jit0']['minstr_per_s'])} | {fmt(nat) if nat else '-'} | {rs['jit0']['compile_seconds']:.2f} s |")
        print()
    sweep = [r for r in runs if r["section"] == "sweep"]
    if sweep:
        ns = sorted({r["harts"] for r in sweep})
        for tier, title in [("jit", "GPU JIT, hybrid (jit-mode 2, interleaved RAM)"), ("jit0", "GPU JIT, direct chaining (jit-mode 0, contiguous RAM)"),
                            ("interp", "GPU interpreter, min-pc blocks (mode 1, interleaved RAM)"), ("cpu96", "CPU interpreter, 96 threads")]:
            rows = [r for r in sweep if r["tag"].split()[1] == tier]
            if not rows: continue
            cols = sorted({r["harts"] for r in rows})
            print(f"**{title}** (aggregate guest instr/s, run to completion)\n")
            print("| program | " + " | ".join(f"{n:,} harts" for n in cols) + " |")
            print("|---|" + "---:|" * len(cols))
            for p in PROGS:
                d = {r["harts"]: r["minstr_per_s"] for r in rows if r["tag"].split()[0] == p}
                if d: print(f"| {p} | " + " | ".join(fmt(d.get(n)) for n in cols) + " |")
            print()
    modes = [r for r in runs if r["section"] == "modes"]
    if modes:
        cols = ["interp mode0 layout0", "interp mode0 layout1", "interp mode1 layout0", "interp mode1 layout1",
                "jit mode0 layout0", "jit mode0 layout1", "jit mode1 layout0", "jit mode1 layout1", "jit mode2 layout0", "jit mode2 layout1"]
        print("| program (65,536 harts) | " + " | ".join(c.replace("interp ", "int ").replace("mode", "m").replace("layout", "L") for c in cols) + " |")
        print("|---|" + "---:|" * len(cols))
        for p in PROGS:
            d = {" ".join(r["tag"].split()[1:]): r["minstr_per_s"] for r in modes if r["tag"].split()[0] == p}
            if d:
                best = max(d.values())
                print(f"| {p} | " + " | ".join(("**" + fmt(d.get(c)) + "**") if d.get(c) == best else fmt(d.get(c)) for c in cols) + " |")
        print()
    steady = [r for r in runs if r["section"] == "steady"]
    if steady:
        print("| program (65,536 harts, budget 140,000 each) | GPU interp (mode 1) | GPU JIT (mode 2) | CPU, 96 threads |")
        print("|---|---:|---:|---:|")
        for p in PROGS:
            d = {r["tag"].split()[1]: r["minstr_per_s"] for r in steady if r["tag"].split()[0] == p}
            if d: print(f"| {p} | {fmt(d.get('interp'))} | {fmt(d.get('jit'))} | {fmt(d.get('cpu96'))} |")
        print()
    mixed = [r for r in runs if r["section"] == "mixed"]
    if mixed:
        print("| all 7 programs, 65,536 harts | interp mode 0 | interp mode 1 | JIT mode 0 | JIT mode 2 | CPU, 96 threads |")
        print("|---|---:|---:|---:|---:|---:|")
        for a in ["round", "block"]:
            d = {r["tag"].split()[2]: r["minstr_per_s"] for r in mixed if r["tag"].split()[1] == a}
            label = "round-robin (7 programs in every warp)" if a == "round" else "grouped (contiguous blocks)"
            print(f"| {label} | {fmt(d.get('interp-m0'))} | {fmt(d.get('interp'))} | {fmt(d.get('jit0'))} | {fmt(d.get('jit'))} | {fmt(d.get('cpu96'))} |")
        print()

if __name__ == "__main__":
    main()
