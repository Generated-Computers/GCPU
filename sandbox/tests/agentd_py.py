"""python3 on the GPU inside agentd (pyvm), GPU-only mode, against the fake engine of agentd_fake.py.

agentd boots with AGENTD_GPU_ONLY=1 and AGENTD_PYTHON=<zygote snapshot>; a scripted task runs python3 the ways the
agentic benchmark's agents do (unittest through a pipe, -c, a heredoc on stdin, a script with arguments that writes
files and fails, a module of the workspace) and one program the GPU does not have. Each command's output is
compared with the same command run by bash + a native CPython 3.12 on a host copy of the same workspace (paths
rewritten from the temp dir to /workspace); the final workspace export must equal the host's files.

usage: venv-vllm032/bin/python agentd_py.py TOKENIZER_DIR --gpu N [--python SNAP] [--host-python PY] [--lib SO]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SBX, "py"))
sys.path.insert(0, HERE)
PYRV = "/opt/gcpu-data/pyrv"

REPO = {
    "statkit/__init__.py": b"from .core import mean, median, mode\n",
    "statkit/core.py": b"from collections import Counter\n\n\ndef mean(v):\n    v = list(v)\n    return sum(v) / len(v)\n\n\n"
                       b"def median(v):\n    v = sorted(v)\n    m = len(v) // 2\n    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2\n\n\n"
                       b"def mode(v):\n    c = Counter(v)\n    b = max(c.values())\n    return min(x for x, n in c.items() if n == b)\n",
    "tests/test_core.py": b"import unittest\nfrom statkit import mean, median, mode\n\n\nclass T(unittest.TestCase):\n"
                          b"    def test_mean(self):\n        self.assertEqual(mean([1, 2, 3, 4]), 2.5)\n\n"
                          b"    def test_median(self):\n        self.assertEqual(median([3, 1, 2]), 2)\n\n"
                          b"    def test_mode_fails(self):\n        self.assertEqual(mode([3, 1, 3, 2]), 1)\n",
    "tool.py": b"import sys, json\nprint('argv', sys.argv[1:])\nopen('report.json', 'w').write(json.dumps({'n': len(sys.argv)}))\n"
               b"import os\nos.remove('old.txt')\nos.makedirs('out/deep', exist_ok=True)\nopen('out/deep/x.txt', 'w').write('x' * 5000)\n"
               b"raise SystemExit('tool: done with ' + sys.argv[1])\n",
    "old.txt": b"to be deleted\n",
    "data.csv": b"name,score\nann,3\nbob,5\n",
}
COMMANDS = [
    "cd /workspace && python3 -m unittest discover -s tests 2>&1 | tail -15",
    "python3 -c \"import statkit, sys; print(statkit.median([5, 1, 9, 3]), sys.argv)\"; echo rc=$?",
    "cd /workspace && python3 - <<'EOF'\nimport csv\nrows = list(csv.DictReader(open('data.csv')))\nprint(sum(int(r['score']) for r in rows))\n"
    "print(undefined_name)\nEOF\necho rc=$?",
    "python3 tool.py alpha beta; echo rc=$?; cat report.json; ls out/deep; test -e old.txt || echo gone",
    "python3 -c 'import threading; t = threading.Thread(target=print); t.start()' 2>&1 | tail -1",
    "python3 --version && python3 -c 'import sys; sys.exit(3)'; echo rc=$?",
    "curl -s https://example.com | head -1",
]


def norm(t):
    """unittest prints wall time; the GPU's clock is virtual (10 ns per instruction)"""
    return re.sub(r"(Ran \d+ tests?) in [0-9.]+s", r"\1 in Ts", t).strip()


def host_run(cmds, host_py):
    """The oracle: each command with bash and a native CPython 3.12 (as python3) on a host copy of the workspace."""
    d = os.path.realpath(tempfile.mkdtemp(prefix="agentd_py_"))   # (the child's getcwd() is the real path)
    ws = os.path.join(d, "workspace")
    os.makedirs(ws)
    for p, b in REPO.items():
        os.makedirs(os.path.dirname(os.path.join(ws, p)) or ws, exist_ok=True)
        open(os.path.join(ws, p), "wb").write(b)
    bindir = os.path.join(d, "bin")
    os.makedirs(bindir)
    for nm in ("python3", "python"):
        os.symlink(host_py, os.path.join(bindir, nm))
    outs = []
    for c in cmds:
        c2 = c.replace("/workspace", ws)
        r = subprocess.run(["/bin/bash", "-c", "exec 2>&1; cd %s; %s" % (ws, c2)], capture_output=True,
                           env=dict(PATH=bindir + ":/usr/bin:/bin", HOME=ws, LANG="C.UTF-8", PYTHONHASHSEED="0"))
        outs.append((r.stdout.decode(errors="replace").replace(ws, "/workspace"), r.returncode))
    files = {}
    for root, dirs, fs in os.walk(ws):
        for f in fs:
            p = os.path.relpath(os.path.join(root, f), ws)
            if "__pycache__" not in p:
                files[p] = open(os.path.join(root, f), "rb").read()
    shutil.rmtree(d)
    return outs, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--python", default=os.path.join(PYRV, "agentd", "python.snap"))
    ap.add_argument("--host-python", default=os.path.join(PYRV, "build", "host-inst", "bin", "python3.12"))
    ap.add_argument("--lib", default=None)
    ap.add_argument("--cubin", default=None, help="JIT-compiled pyvm kernel (AGENTD_PY_CUBIN)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ["AGENTD_GPU_ONLY"] = "1"
    os.environ["AGENTD_PYTHON"] = a.python
    if a.lib:
        os.environ["GCPU_AGENTD_LIB"] = a.lib
    if a.cubin:
        os.environ["AGENTD_PY_CUBIN"] = a.cubin
    import ctypes
    import agentd_host
    from agentd_fake import FakeEngine
    from transformers import AutoTokenizer
    if a.lib:
        agentd_host.LIB = a.lib
    tok = AutoTokenizer.from_pretrained(a.tokdir)
    sbxt = os.path.join(SBX, "data", "qwen4.sbxt")

    def call(fn, **params):
        body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in params.items())
        return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (fn, body)

    turns = [call("bash", command=c) for c in COMMANDS] + ["Done."]
    turn_ids = [tok(t + "<|im_end|>", add_special_tokens=False)["input_ids"] for t in turns]
    want, want_files = host_run(COMMANDS, a.host_python)

    eng = FakeEngine("agentd_py_engine")
    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    t_boot = time.time()
    lane = L.agentd_start(eng.ptr, b"agentd_py", sbxt.encode(), 2, 0, 4096, 32 << 20, 32 << 20, 32768, ctypes.byref(h))
    assert lane >= 0, "agentd_start failed"
    print("agentd started in %.1f s (no jail worker: GPU-only)" % (time.time() - t_boot))
    cl = agentd_host.Client("agentd_py")
    assert cl.r.g32("gpu_only") == 1, "agentd is not in GPU-only mode"
    prefix = tok("<|im_start|>system\nYou are a coding agent.<|im_end|>\n", add_special_tokens=False)["input_ids"]
    prompt = prefix + tok("<|im_start|>user\nrun the tests<|im_end|>\n<|im_start|>assistant\n<think></think>",
                          add_special_tokens=False)["input_ids"]
    cl.submit(21, prompt, REPO, profile="offline", max_new=512, prefix_len=len(prefix))   # profile is overridden: GPU-only
    turn, t0, ok = 0, time.time(), True
    t_turn = time.time()
    while time.time() - t0 < 900:
        r = eng.lane_req(lane)
        if r is None:
            time.sleep(0.001)
            continue
        if r["type"] == 3:
            dt = time.time() - t_turn
            txt = tok.decode(r["tokens"])
            body = txt.split("<|im_start|>tool\n", 1)[-1].rsplit("\n<|im_end|>", 1)[0]
            w, wrc = want[turn - 1]
            if COMMANDS[turn - 1].startswith("curl"):     # no network on a GPU-only system
                same = "not available on this GPU system" in body
                w = "(an error: not available on this GPU system: network access)"
            elif "threading" in COMMANDS[turn - 1]:     # no threads on the GPU: a clear error instead
                same = "threads are not available on this GPU system" in body
                w = "(an error: threads are not available on this GPU system)"
            else:
                same = norm(body) == norm(w)
            ok &= same
            print("=== call %d (%.2f s on the GPU) %s\n$ %s\n%s" % (turn, dt, "== host" if same else "!= host",
                                                                     COMMANDS[turn - 1][:120], body[:1500]))
            if not same:
                print("--- host:\n" + w[:1500])
        elif r["type"] == 2:
            break
        if turn < len(turn_ids):
            eng.emit(lane, r["req_id"], turn_ids[turn], 1 | 2 | 32)
            turn += 1
            t_turn = time.time()
    evs = cl.events()
    for _ in range(100):
        if any(e["kind"] == "WSDONE" for e in evs):
            break
        time.sleep(0.1)
        evs += cl.events()
    ex = agentd_host.WorkspaceExport()
    for e in evs:
        if e["task"] == 21 and e["sub"] is None:
            ex.feed(e)
    got = {k: v for k, v in ex.files.items() if "__pycache__" not in k}
    exp = {k: v for k, v in want_files.items() if REPO.get(k) != v}
    exp_del = sorted(k for k in REPO if k not in want_files)
    export_ok = got == exp and sorted(ex.deleted) == exp_del
    ok &= export_ok
    print("export:", sorted(got), "deleted", sorted(ex.deleted), "== host" if export_ok else "!= host (want %s, deleted %s)" % (sorted(exp), exp_del))
    pc = [(e["call"], e["place"], e["verdict"], e["exit"]) for e in evs if e["kind"] == "RESULT"]
    print("placements:", pc)
    st = cl.r.stats()
    print("pyvm: %d calls, %.1f M instructions, %.2f s on the GPU (%.1f M instr/s)" % (
        st["py_calls"], st["py_instr"] / 1e6, st["py_ns"] / 1e9, st["py_instr"] / max(st["py_ns"], 1) * 1e3))
    cl.r.stop()
    time.sleep(0.5)
    print("agentd stream status:", L.agentd_query(h))
    os.unlink(eng.path)
    os.unlink("/dev/shm/agentd_py")
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
