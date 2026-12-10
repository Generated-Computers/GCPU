#!/usr/bin/env python3
"""rvvm benchmarks. Every run's per-hart stdout + exit code is checked against the same C program
compiled natively for the host (guests/build/<name>.host), for every hart.

  single : 1 hart, each tier (CPU interpreter on 1 core, GPU interpreter, GPU JIT)
  sweep  : hart-count sweep, GPU interpreter and JIT vs the CPU interpreter on all cores
  modes  : divergence-handling / memory-layout ablation at a fixed hart count
  steady : budget-limited runs (every hart retires exactly B instructions: no tail effect)
  mixed  : all programs in one batch (round-robin = maximally mixed warps, block = grouped)
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
VM = os.path.dirname(HERE)
RVVM = os.path.join(VM, "build", "rvvm")
G = os.path.join(VM, "guests", "build")
TMP = os.environ.get("RVVM_BENCH_TMP", "/opt/gcpu-data/vm_bench_tmp")
PROGS = ["loop", "sieve", "qsort", "crc32", "collatz", "strhash", "matmul"]
C_PROGS = PROGS[1:]
_expected = {}

def native_expected(name, n):
    """hart -> 'exit hexout' from the natively compiled program (cached, computed in parallel)."""
    have = _expected.get(name, {})
    if len(have) >= n:
        return have
    if name == "loop":  # assembly-only: hash loop result is the same for every hart
        _expected[name] = {h: "47 " for h in range(n)}
        return _expected[name]
    chunks = [(i * n // 64, (i + 1) * n // 64) for i in range(64)]
    def run(c):
        return subprocess.run([os.path.join(G, name + ".host"), str(c[0]), str(c[1])], capture_output=True,
                              text=True, check=True).stdout
    with ThreadPoolExecutor(64) as ex:
        out = "".join(ex.map(run, chunks))
    d = {}
    for line in out.splitlines():
        h, e, o = (line.split(" ") + [""])[:3]
        d[int(h)] = f"{e} {o}"
    _expected[name] = d
    return d

def rvvm(progs, harts, tier_args, extra=(), check=True):
    os.makedirs(TMP, exist_ok=True)
    outf = os.path.join(TMP, "outputs.txt")
    files = [os.path.join(G, p + ".elf") for p in progs]
    cmd = [RVVM, "run", *tier_args, "--harts", str(harts), "--ram", "128K", "--ring", "1024", "--outputs", outf,
           *extra, *files]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + p.stderr[-3000:])
    s = json.loads(p.stdout.strip().splitlines()[-1])
    s["cmd"] = " ".join(cmd[2:]).replace(G + "/", "")
    if check:  # hart h runs progs[h % len(progs)] (round-robin) or a contiguous block
        block = "--assign" in extra and extra[extra.index("--assign") + 1] == "block"
        exp = {p: native_expected(p, harts) for p in progs}
        bad = 0
        for line in open(outf):
            h, e, o = (line.rstrip("\n").split(" ") + [""])[:3]
            h = int(h)
            pi = (h * len(progs) // harts) if block else h % len(progs)
            if exp[progs[pi]][h] != f"{e} {o}":
                bad += 1
        s["checked_harts"] = harts
        s["mismatches"] = bad
    return s

def show(tag, s):
    print(f"{tag:42s} harts={s['harts']:7d} instr={s['total_instr']:>14d} t={s['seconds']:8.4f}s "
          f"{s['minstr_per_s']:>12.1f} Minstr/s  compile={s['compile_seconds']:.2f}s mism={s.get('mismatches')}",
          flush=True)

TIERS = {
    "cpu1": ["--tier", "cpu", "--threads", "1"],
    "cpu96": ["--tier", "cpu", "--threads", "96"],
    "interp": ["--tier", "gpu", "--mode", "1", "--layout", "1"],
    "interp-m0": ["--tier", "gpu", "--mode", "0", "--layout", "1"],
    "jit": ["--tier", "jit", "--jit-mode", "2", "--layout", "1"],
    "jit0": ["--tier", "jit", "--jit-mode", "0", "--layout", "0"],
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="single,sweep,modes,steady,mixed")
    ap.add_argument("--out", default="logs/vm/bench.json")
    ap.add_argument("--sweep", default="1,32,1024,4096,16384,65536,262144")
    a = ap.parse_args()
    secs = a.sections.split(",")
    R = {"host": os.uname().nodename, "date": time.strftime("%Y-%m-%d %H:%M"), "runs": []}
    def rec(section, tag, s):
        s["section"], s["tag"] = section, tag
        R["runs"].append(s)
        show(f"[{section}] {tag}", s)
        json.dump(R, open(a.out, "w"), indent=1)

    if "single" in secs:
        for p in PROGS:
            reps = ["--reps", "1"] if p == "loop" else ["--reps", "20"]
            # native speed of the same work (guest-instruction equivalent), for reference
            if p != "loop":
                t0 = time.time()
                subprocess.run([os.path.join(G, p + ".host"), "0", "1", "200"], check=True, capture_output=True)
                tn = (time.time() - t0)
            for t in ["cpu1", "interp-m0", "jit0"]:
                extra = reps + (["--layout", "0"] if t != "cpu1" else [])
                s = rvvm([p], 1, TIERS[t], extra)
                if p != "loop":
                    s["native_minstr_per_s"] = s["total_instr"] * 10 / tn / 1e6  # 200 native reps vs 20 emulated
                rec("single", f"{p} {t}", s)
    if "sweep" in secs:
        for p in PROGS:
            for n in [int(x) for x in a.sweep.split(",")]:
                for t in ["interp", "jit", "jit0"] + (["cpu96"] if n in (4096, 65536) else []):
                    if n == 1 and t != "jit0":
                        continue
                    rec("sweep", f"{p} {t}", rvvm([p], n, TIERS[t]))
    if "modes" in secs:
        n = 65536
        for p in PROGS:
            for m in ["0", "1"]:
                for l in ["0", "1"]:
                    rec("modes", f"{p} interp mode{m} layout{l}", rvvm([p], n, ["--tier", "gpu", "--mode", m, "--layout", l]))
            for jm in ["0", "1", "2"]:
                for l in ["0", "1"]:
                    rec("modes", f"{p} jit mode{jm} layout{l}", rvvm([p], n, ["--tier", "jit", "--jit-mode", jm, "--layout", l]))
    if "steady" in secs:
        n = 65536
        for p in PROGS:
            for t in ["interp", "jit", "cpu96"]:
                rec("steady", f"{p} {t} budget=140000", rvvm([p], n, TIERS[t], ["--budget", "140000"], check=False))
    if "mixed" in secs:
        n = 65536
        for assign in ["round", "block"]:
            for t in ["interp", "interp-m0", "jit", "jit0", "cpu96"]:
                rec("mixed", f"all7 {assign} {t}", rvvm(PROGS, n, TIERS[t], ["--assign", assign]))
    bad = sum(r.get("mismatches") or 0 for r in R["runs"])
    print("total mismatching harts:", bad)

if __name__ == "__main__":
    main()
