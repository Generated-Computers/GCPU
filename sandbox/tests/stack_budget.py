"""GPU stack budget guard: fail when the shell / agentd device code needs more stack than agentd budgets.

agentd runs with AGENTD_STACK 7168 B per thread; the shell's guarded recursion gets SBX_SH_STACK = 7168 - chain - 576
(sbx_tools.h). A static call chain that grows past the budget overflows the stack: CUDA error 700 for the whole
context (2026-12-10: sh_command's frame grew 0 -> 1288 B and agentd_fake died on its first bash call). Checks:
  - k_cases (sh_gpu_test) cumulative stack     <= 4096 B
  - agd_kernel (agentd, --agentd) cumulative   <= SBX_AGD_CHAIN of ARCH: 4800 B, sm_100 and newer 5120 B (sm_103: 5008)
  - frames of sh_command and sh_step_simple    <= 64 B  (they are on every shell recursion level)
and prints a table of the frames that grew against a baseline (tests/stack_budget_baseline.json, from sh_gpu_test
of 2026-12-09) plus the largest frames.

usage:
  python3 tests/stack_budget.py                      # compiles csrc/sh_gpu_test.cu with -Xptxas -v (ptxas: ~20 min)
  python3 tests/stack_budget.py --log PTXAS.log      # check an existing `nvcc -Xptxas -v` log (seconds)
  python3 tests/stack_budget.py --agentd             # also compile agentd.cu -c with -Xptxas -v (~30 min)
  python3 tests/stack_budget.py --agentd-log LOG     # check an existing agentd ptxas log
  python3 tests/stack_budget.py --write-baseline LOG # refresh the baseline from a known-good sh_gpu_test log
  ... --save-logs DIR                                 # keep the ptxas logs it compiles (for --log / --agentd-log later)
ARCH (default sm_80) and NVCC (default: nvcc on PATH) come from the environment, as for make.
exit status: 0 within budget, 1 over budget, 2 build / parse error.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(HERE, "..", "csrc")
NVCC = os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
ARCH = os.environ.get("ARCH", "sm_80")
FLAGS = ["-O2", "-std=c++17", "-arch=" + ARCH, "-diag-suppress", "1650,20011,20014,177,550", "-Xptxas", "-v"]
BASELINE = os.path.join(HERE, "stack_budget_baseline.json")
_CC = int(re.sub(r"\D", "", ARCH) or 80)                    # sm_103 -> 103, sm_100a -> 100
# agd_kernel: SBX_AGD_CHAIN in sbx_tools.h (agentd's guard rooms are computed from it), per architecture
LIMITS_ENTRY = {"k_cases": 4096, "agd_kernel": 5120 if _CC >= 100 else 4800}
LIMITS_FRAME = {"sh_command": 64, "sh_step_simple": 64}


def demangle_short(name):
    # _ZN45_INTERNAL_..._cu_xxxxxxxx10sh_commandEP5SbxSh... -> sh_command ; _Z7k_casesPh... -> k_cases
    m = re.match(r"_ZN\d+_INTERNAL_\w+?_cu_[0-9a-f]{8}(\d+)", name)
    if m:
        n = int(m.group(1)); s = name[m.end():]
        return s[:n]
    m = re.match(r"_Z(\d+)", name)
    if m:
        n = int(m.group(1)); return name[m.end():m.end() + n]
    return name


def parse(log):
    """ptxas -v log -> ({function: frame bytes}, {entry: cumulative bytes})"""
    frames, entries = {}, {}
    cur_entry = None
    lines = log.splitlines()
    for i, l in enumerate(lines):
        m = re.search(r"Compiling entry function '([^']+)'", l)
        if m:
            cur_entry = demangle_short(m.group(1))
        m = re.search(r"Function properties for (\S+)", l)
        if m and i + 1 < len(lines):
            f = re.search(r"(\d+) bytes stack frame", lines[i + 1])
            if f:
                frames[demangle_short(m.group(1))] = max(frames.get(demangle_short(m.group(1)), 0), int(f.group(1)))
        m = re.search(r"(\d+) bytes cumulative stack size", l)
        if m and cur_entry:
            entries[cur_entry] = int(m.group(1))
    return frames, entries


def compile_log(src, extra, save=None):
    with tempfile.TemporaryDirectory(prefix="stackbudget-") as d:
        out = os.path.join(d, "a.out")
        cmd = [NVCC] + FLAGS + extra + ["-o", out, src]
        r = subprocess.run(cmd, cwd=CSRC, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
            sys.exit(2)
        if save:
            os.makedirs(save, exist_ok=True)
            p = os.path.join(save, "ptxas_%s_%s.log" % (os.path.splitext(src)[0], ARCH))
            open(p, "w").write(r.stdout + r.stderr)
            print("ptxas log: " + p)
        return r.stdout + r.stderr


def report(tag, frames, entries, base):
    bad = []
    for e, lim in LIMITS_ENTRY.items():
        if e in entries:
            v = entries[e]
            print("%-12s %-14s cumulative stack %5d B (limit %d)%s" % (tag, e, v, lim, "  OVER" if v > lim else ""))
            if v > lim:
                bad.append("%s cumulative %d > %d" % (e, v, lim))
    for f, lim in LIMITS_FRAME.items():
        v = frames.get(f, 0)
        print("%-12s %-14s frame %5d B (limit %d)%s" % (tag, f, v, lim, "  OVER" if v > lim else ""))
        if v > lim:
            bad.append("%s frame %d > %d" % (f, v, lim))
    grew = sorted(((f, v, base.get(f)) for f, v in frames.items() if base and v > base.get(f, 0) and v >= 64), key=lambda x: -x[1])
    if grew:
        print("frames that grew against the baseline (>= 64 B):")
        print("  %-32s %8s %8s" % ("function", "now", "baseline"))
        for f, v, b in grew[:40]:
            print("  %-32s %8d %8s" % (f, v, "-" if b is None else b))
    top = sorted(frames.items(), key=lambda x: -x[1])[:12]
    print("largest frames: " + ", ".join("%s %d" % t for t in top))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="existing ptxas -v log of sh_gpu_test.cu")
    ap.add_argument("--agentd", action="store_true", help="also compile agentd.cu (-c) with -Xptxas -v")
    ap.add_argument("--agentd-log", help="existing ptxas -v log of agentd.cu")
    ap.add_argument("--write-baseline", metavar="LOG")
    ap.add_argument("--save-logs", metavar="DIR", help="keep the ptxas logs this run compiles")
    a = ap.parse_args()
    if a.write_baseline:
        frames, entries = parse(open(a.write_baseline).read())
        json.dump({"frames": frames, "entries": entries}, open(BASELINE, "w"), indent=0, sort_keys=True)
        print("baseline: %d frames, entries %s -> %s" % (len(frames), entries, BASELINE))
        return 0
    base = json.load(open(BASELINE))["frames"] if os.path.exists(BASELINE) else {}
    print("ARCH %s, limits %s" % (ARCH, LIMITS_ENTRY))
    log = open(a.log).read() if a.log else compile_log("sh_gpu_test.cu", [], a.save_logs)
    frames, entries = parse(log)
    if "k_cases" not in entries:
        print("no k_cases entry in the log (not a -Xptxas -v build of sh_gpu_test.cu?)"); return 2
    bad = report("sh_gpu_test", frames, entries, base)
    if a.agentd or a.agentd_log:
        alog = open(a.agentd_log).read() if a.agentd_log else compile_log("agentd.cu", ["-Xcompiler", "-fPIC", "-c"], a.save_logs)
        af, ae = parse(alog)
        if "agd_kernel" not in ae:
            print("no agd_kernel entry in the agentd log"); return 2
        bad += report("agentd", af, ae, base)
    if bad:
        print("STACK BUDGET EXCEEDED: " + "; ".join(bad))
        return 1
    print("stack budget OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
