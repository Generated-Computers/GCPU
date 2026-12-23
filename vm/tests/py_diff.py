"""Differential test of python3 calls forked from the zygote snapshot (rvvm CPU tier, workspace in the agent VFS
layout) against a native CPython 3.12 build, on the repos of bench/agentic: each repo's visible test command.
Also merges the per-instruction profiles of all calls (--profile-out), the input of the pyvm JIT's hot set.

usage: python3 vm/tests/py_diff.py [--only 01,02] [--profile OUT] [--jobs 32]
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VM = os.path.dirname(HERE)
TASKS = os.path.join(os.path.dirname(VM), "bench", "agentic", "tasks")
PYRV = os.environ.get("PYRV", "/opt/gcpu-data/pyrv")
SNAP = os.path.join(PYRV, "agentd", "python.snap")
HOSTPY = os.path.join(PYRV, "build", "host-inst", "bin", "python3.12")
RVVM = os.environ.get("RVVM") or os.path.join(VM, "build", "rvvm")


def norm(t):
    t = re.sub(r"(Ran \d+ tests?) in [0-9.]+s", r"\1 in Ts", t)
    return t.strip()


def run_one(name, prof_dir):
    repo = os.path.join(TASKS, name, "repo")
    if not os.path.isdir(os.path.join(repo, "tests")):
        return None
    argv = ["python3", "-m", "unittest", "discover", "-s", "tests", "-q"]
    prof = os.path.join(prof_dir, name + ".prof") if prof_dir else None
    cmd = [RVVM, "run", "--tier", "cpu", "--print", "--from-snapshot", SNAP, "--ws", repo, "--cwd", "/workspace",
           "--budget", "2000000000"] + (["--profile-out", prof] if prof else []) + ["--"] + argv
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    out = r.stdout.decode(errors="replace")
    m = re.search(r"--- stdout \((\d+) bytes\)\n(.*)--- stderr \((\d+) bytes\)\n(.*?)(?=\n--- overlay|\n\{\"tier\")", out, re.S)
    hart = re.search(r"\[hart 0\] status=(\w+) exit=(\d+) icount=(\d+)", out)
    summ = json.loads(out.strip().splitlines()[-1])
    gpu = dict(stdout=m.group(2) if m else "", stderr=m.group(4) if m else out[-2000:], exit=int(hart.group(2)) if hart else -1,
               status=hart.group(1) if hart else "?", seconds=summ["seconds"])
    snap_ic = None
    d = os.path.realpath(tempfile.mkdtemp(prefix="pydiff_"))   # (the child's getcwd() is the real path)
    ws = os.path.join(d, "workspace")
    shutil.copytree(repo, ws)
    h = subprocess.run([HOSTPY] + argv[1:], cwd=ws, capture_output=True, env=dict(PATH="/usr/bin:/bin", HOME=ws, LANG="C.UTF-8"))
    shutil.rmtree(d)
    host = dict(stdout=h.stdout.decode(errors="replace").replace(ws, "/workspace"),
                stderr=h.stderr.decode(errors="replace").replace(ws, "/workspace"), exit=h.returncode)
    same = norm(gpu["stdout"]) == norm(host["stdout"]) and norm(gpu["stderr"]) == norm(host["stderr"]) and gpu["exit"] == host["exit"]
    return dict(task=name, same=same, gpu_exit=gpu["exit"], host_exit=host["exit"], status=gpu["status"],
                instr=summ["total_instr"], cpu_s=gpu["seconds"], gpu_err=gpu["stderr"][-600:], host_err=host["stderr"][-600:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--profile", default=None, help="merged profile output")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = sorted(os.listdir(TASKS))
    if a.only:
        keep = a.only.split(",")
        names = [n for n in names if any(n.startswith(k) for k in keep)]
    prof_dir = tempfile.mkdtemp(prefix="pydiff_prof_") if a.profile else None
    res = []
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda n: run_one(n, prof_dir), names):
            if r is None:
                continue
            res.append(r)
            print("%-34s %s exit gpu=%d host=%d %s %.0f M instr" % (r["task"], "same" if r["same"] else "DIFF", r["gpu_exit"],
                                                                 r["host_exit"], r["status"], r["instr"] / 1e6), flush=True)
            if not r["same"]:
                print("  gpu: " + r["gpu_err"][-300:].replace("\n", "\n       "))
                print("  host: " + r["host_err"][-300:].replace("\n", "\n       "))
    n = len(res)
    print("%d / %d identical (stdout, stderr, exit status)" % (sum(r["same"] for r in res), n))
    if a.profile:
        tot = None
        for f in os.listdir(prof_dir):
            d = open(os.path.join(prof_dir, f), "rb").read()
            v = struct.unpack("<%dQ" % (len(d) // 8), d)
            tot = list(v) if tot is None else [x + y for x, y in zip(tot, v)]
        open(a.profile, "wb").write(struct.pack("<%dQ" % len(tot), *tot))
        shutil.rmtree(prof_dir)
        print("merged profile:", a.profile)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
