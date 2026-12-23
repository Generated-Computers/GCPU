"""Differential test of native CPython on the GPU (vm/native, npy_run) against host CPython 3.12, on the repos of
bench/agentic: each repo's visible test command, like vm/tests/py_diff.py (same command, same normalisation).
All calls go through one npy_run process (INIT once, snapshot restored before every call).

usage: python3 vm/native/npy_diff.py --cubin python.cubin [--gpu 3] [--only 01,02] [--out res.json] [--usr DIR] [--stack 262144]
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))
from py_diff import TASKS, HOSTPY, norm  # noqa: E402

NPY = os.environ.get("NPY", "/opt/gcpu-data/npy")
ARGV = ["python3", "-m", "unittest", "discover", "-s", "tests", "-q"]


def host_run(repo):
    d = os.path.realpath(tempfile.mkdtemp(prefix="npydiff_"))   # (the child's getcwd() is the real path)
    ws = os.path.join(d, "workspace")
    shutil.copytree(repo, ws)
    h = subprocess.run([HOSTPY] + ARGV[1:], cwd=ws, capture_output=True, env=dict(PATH="/usr/bin:/bin", HOME=ws, LANG="C.UTF-8"))
    shutil.rmtree(d)
    return dict(stdout=h.stdout.decode(errors="replace").replace(ws, "/workspace"),
                stderr=h.stderr.decode(errors="replace").replace(ws, "/workspace"), exit=h.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--only", default="")
    ap.add_argument("--usr", default=NPY + "/fsroot/usr")
    ap.add_argument("--stack", default="262144")
    ap.add_argument("--ram", default="256")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    names = sorted(n for n in os.listdir(TASKS) if os.path.isdir(os.path.join(TASKS, n, "repo", "tests")))
    if a.only:
        names = [n for n in names if n.split("_")[0] in a.only.split(",")]
    with tempfile.NamedTemporaryFile("w", suffix=".batch", delete=False) as bf:
        for n in names:
            bf.write("%s\t/workspace\t%s\n" % (os.path.join(TASKS, n, "repo"), "\x1f".join(ARGV)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
    r = subprocess.run([os.environ.get("NPY_RUN", NPY + "/bin/npy_run"), "--cubin", a.cubin, "--usr", a.usr, "--stack", a.stack, "--ram", a.ram,
                        "--batch", bf.name], capture_output=True, env=env, timeout=7200)
    os.unlink(bf.name)
    sys.stderr.write(r.stderr.decode(errors="replace")[-3000:])
    gpu = [json.loads(x) for x in r.stdout.decode().splitlines() if x.startswith("{")]
    with cf.ThreadPoolExecutor(16) as ex:
        hosts = list(ex.map(lambda n: host_run(os.path.join(TASKS, n, "repo")), names))
    res, same = [], 0
    for i, n in enumerate(names):
        h = hosts[i]
        g = gpu[i] if i < len(gpu) else dict(stdout="", stderr="(no result: npy_run died)", exit=-1, seconds=0, state=-1)
        ok = norm(g["stdout"]) == norm(h["stdout"]) and norm(g["stderr"]) == norm(h["stderr"]) and g["exit"] == h["exit"]
        same += ok
        res.append(dict(task=n, same=ok, gpu_exit=g["exit"], host_exit=h["exit"], state=g.get("state"), seconds=g.get("seconds"),
                        kernel_s=g.get("kernel_s"), gpu_err=g["stderr"][-600:], host_err=h["stderr"][-600:]))
        print("%-34s %s exit %s/%s %.3f s" % (n, "same" if ok else "DIFF", g["exit"], h["exit"], g.get("seconds") or 0))
    secs = sorted(x["seconds"] or 0 for x in res)
    print("identical: %d / %d; per call: median %.3f s, mean %.3f s, max %.3f s" % (same, len(res), secs[len(secs) // 2],
                                                                                  sum(secs) / max(1, len(secs)), secs[-1]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
