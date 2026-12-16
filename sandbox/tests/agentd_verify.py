"""A task's verify command, time limits and cancellation on the GPU.

- The verify command runs on the GPU, in the agent's own workspace, and cannot change the task's result. Every task may
  use the host jail here, to show that the check itself never does.
- Anything endless ends at its time limit, whether it comes from the tool call or from `timeout`.
- Cancelling a task ends the tool call it is running at once; a task that is still queued never starts.

Runs agentd with a fake engine and one agent slot. With AGENTD_PYTHON_NATIVE and AGENTD_NPY_USR set (and a private MPS
daemon for the GPU) the python3 cases run too, with AGENTD_CC_FS the C case.

usage: python agentd_verify.py TOKENIZER_DIR --gpu 0
"""
import argparse
import ctypes
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(SBX, "py")]
TEST = b"from calc import add\nassert add(2, 3) == 5\nprint('ok')\n"
GOOD, BAD = b"def add(a, b):\n    return a + b\n", b"def add(a, b):\n    return a - b\n"
FIX = "sed -i 's/a - b/a + b/' calc.py"
# name, files, the agent's command (None: it answers at once), (verify command, seconds), expected exit, text in the output
CASES = [
    ("pass", {"a.txt": b"hello\n"}, None, ("grep -q hello a.txt && echo fine", 30), 0, "fine"),
    ("fail", {"a.txt": b"hello\n"}, None, ("echo checking; grep -q absent a.txt", 30), 1, "checking"),
    ("exit code", {}, None, ("exit 7", 30), 7, ""),
    ("sees the agent's work", {}, "mkdir -p d && echo fixed > d/new.txt", ("cat d/new.txt", 30), 0, "fixed"),
    ("cannot change the result", {"a.txt": b"hello\n"}, "echo mine > b.txt", ("echo junk > junk.txt; echo x > b.txt; rm a.txt", 30), 0, ""),
    ("agent's shell state is gone", {}, "grep() { true; }; export -f grep; export A=1; cd /tmp; PATH=/workspace; pwd", ("pwd; echo a${A}b; echo no | grep yes", 30), 1, "/workspace\nab"),
    ("program not on the GPU", {}, None, ("docker ps", 30), 126, "docker"),
    ("no network", {}, None, ("wget -q ftp://example.com/x", 30), 126, "network"),
    ("endless loop", {}, None, ("echo started; while true; do :; done; echo never", 3), 124, "started\nbash: killed"),
    ("endless awk", {}, None, ("awk 'BEGIN { while (1) i++ }'", 3), 124, "killed"),
    ("endless subshell", {}, None, ("x=$(while true; do :; done); echo never", 3), 124, "killed"),
    ("timeout ends a script", {}, None,
     ("timeout 2 bash -c 'echo a > f; while true; do :; done'; echo rc=$? $(cat f); trap 'echo bye' EXIT; timeout 9 true; echo ok", 30), 0, "rc=124 a\nok\nbye"),
    ("timeout ends awk", {}, None, ("timeout 2 awk 'BEGIN { while (1) i++ }'; echo rc=$?", 30), 0, "rc=124"),
    ("nested timeouts", {}, None,
     ("timeout 20 bash -c 'timeout 2 bash -c \"while :; do :; done\"; echo in=$?; exit 3'; echo out=$?", 30), 0, "in=124\nout=3"),
    ("no check asked for", {}, "echo hi", None, None, ""),
    ("longest command", {}, None, ("#" + "x" * 4088 + "\nexit 4", 30), 4, ""),
]
PY_CASES = [
    ("python3 test passes", {"calc.py": BAD, "test_calc.py": TEST}, FIX, ("python3 test_calc.py", 60), 0, "ok"),
    ("python3 test fails", {"calc.py": BAD, "test_calc.py": TEST}, None, ("python3 test_calc.py", 60), 1, "AssertionError"),
    ("pytest", {"calc.py": GOOD, "test_calc.py": b"from calc import add\ndef test_add():\n    assert add(2, 3) == 5\n"}, None,
     ("python3 -m pytest -q", 120), 0, "1 passed"),
    ("endless python3", {}, None, ("python3 -c 'print(1, flush=True)\nwhile True: pass'", 4), 124, "1\npython3: killed"),
    ("python3 after that", {}, None, ("python3 -c 'print(6*7)'", 5), 0, "42"),
    ("timeout ends python3", {}, None, ("timeout 2 python3 -c 'while True: pass'; echo rc=$?; python3 -c 'print(6*7)'", 30), 0, "rc=124\n42"),
    ("timeout ends a script's python3", {}, None,
     ("timeout 2 bash -c \"python3 -c 'while True: pass'; echo never\"; echo rc=$?; python3 -c 'print(6*7)'", 30), 0, "rc=124\n42"),
    ("python3 that cannot be interrupted", {}, None, ("python3 -c 'import itertools; sum(itertools.count())'", 4), 124, "killed"),
    ("python3 after its restart", {}, None, ("python3 -c 'print(6*7)'", 30), 0, "42"),
]

# the agent's command when its task is cancelled; seconds until the task must have ended
CANCEL = [("shell loop", "while true; do :; done", 1), ("awk", "awk 'BEGIN { while (1) i++ }'", 1),
          ("shell loop in a subshell", "x=$(bash -c 'while true; do :; done')", 1)]
PY_CANCEL = [("python3", "python3 -c 'while True: pass'", 2),
             ("python3 that cannot be interrupted", "python3 -c 'import itertools; sum(itertools.count())'", 7),
             ("python3 after that", None, 0)]
CC_CANCEL = [("C program", "printf 'int main() { for (;;); }' > a.c && gcc a.c -o a && ./a", 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    py = bool(os.environ.get("AGENTD_PYTHON_NATIVE"))
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu)
    if py:
        os.environ.update(AGENTD_NPY_MPS="1", AGENTD_PY_SLOTS="1")
    import agentd_host
    from agentd_fake import FakeEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokdir)
    ids = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    shm = "agentd_verify%d" % os.getpid()
    eng = FakeEngine(shm + "_engine")
    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, shm.encode(), os.path.join(SBX, "data", "qwen4.sbxt").encode(), 1, 0, 4096, 32 << 20,
                          32 << 20, 32768, ctypes.byref(h))
    assert lane >= 0, "agentd did not start"
    cl = agentd_host.Client(shm)
    pre = ids("<|im_start|>system\nYou are a coding agent.<|im_end|>\n")
    prompt = pre + ids("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think>")
    bad = []
    for n, (name, files, cmd, verify, want, text) in enumerate(CASES + (PY_CASES if py else []), 1):
        turns = [ids("<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call><|im_end|>" % cmd)] if cmd else []
        turns.append(ids("Done.<|im_end|>"))
        # (the agent's own commands in that case need the GPU-only shell; with a jail allowed they would go there)
        profile = "gpu-only" if name == "agent's shell state is gone" else "default"
        cl.submit(n, prompt, files, profile=profile, max_new=512, prefix_len=len(pre), verify=verify)
        exp, order, got, t0, k, t_last = agentd_host.WorkspaceExport(), [], None, time.time(), 0, time.time()
        dt = 0.0
        while "STATS" not in order and time.time() - t0 < 180 and cl.r.g64("jq_tail") == 0:
            r = eng.lane_req(lane)
            if r is not None and r["type"] != 2 and k < len(turns):
                eng.emit(lane, r["req_id"], turns[k], 1 | 2 | 32)
                k += 1
            for e in cl.events():
                if e["task"] != n:
                    continue
                order.append(e["kind"])
                if e["kind"] in ("FILE", "DELETED", "WSDONE"):
                    exp.feed(e)
                    t_last = time.time()
                elif e["kind"] == "VERIFY":
                    got, dt = e, time.time() - t_last
            time.sleep(0.001)
        out = got["payload"].decode("utf-8", "replace") if got else ""
        ok = "STATS" in order and order.count("VERIFY") == (verify is not None)
        if verify:
            ok = ok and got["exit"] == want and text in out and order.index("WSDONE") < order.index("VERIFY") < order.index("STATS")
            ok = ok and dt < verify[1] + 8
        if name == "cannot change the result":
            ok = ok and exp.files == {"b.txt": b"mine\n"} and not exp.deleted
        if name == "no check asked for":
            ok = ok and got is None
        jail = cl.r.g64("jq_tail")
        ok = ok and jail == 0
        if not ok:
            bad.append(name)
        print("%s %-28s exit %-5s %6.2f s  jail requests %d  %s%s" % (
            "PASS" if ok else "FAIL", name, got and got["exit"], dt, jail, " | ".join(out.split("\n"))[:90],
            "" if ok else "   %s files=%s deleted=%s" % (order, exp.files, exp.deleted)), flush=True)
        if "STATS" not in order:
            print("FAIL: that task never ended; the others were not run")
            break
    try:
        cl.submit(99, prompt, {}, verify=("x" * (agentd_host.VERIFY_CAP + 1), 30))
        bad.append("too long")
    except AssertionError:
        print("PASS a command over %d bytes is refused" % agentd_host.VERIFY_CAP)
    def run_task(n, turns, cancel_after=None, limit=60):
        """Feeds the turns; cancels cancel_after seconds after the last one. Returns (events, seconds from then to the end)."""
        order, out, k, t_cancel, t0, fed = [], "", 0, None, time.time(), None
        while "STATS" not in order and time.time() - t0 < limit:
            r = eng.lane_req(lane)
            if r is not None and r["type"] != 2 and k < len(turns):
                if r["type"] == 3:
                    out = tok.decode(r["tokens"])
                eng.emit(lane, r["req_id"], turns[k], 1 | 2 | 32)
                k, fed = k + 1, time.time()
            if cancel_after is not None and t_cancel is None and fed and time.time() - fed > cancel_after:
                cl.cancel(n)
                t_cancel = time.time()
            order += [e["kind"] for e in cl.events() if e["task"] == n]
            time.sleep(0.001)
        return order, time.time() - (t_cancel or t0), out

    call = lambda c: ids("<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call><|im_end|>" % c)  # noqa: E731
    n = 1000
    for name, cmd, limit in CANCEL + (CC_CANCEL if os.environ.get("AGENTD_CC_FS") else []) + (PY_CANCEL if py else []):
        n += 1
        cl.submit(n, prompt, {}, profile="gpu-only", max_new=512, prefix_len=len(pre))
        if cmd is None:
            order, dt, out = run_task(n, [call("python3 -c 'print(6*7)'"), ids("Done.<|im_end|>")])
            ok = "42" in out and "STATS" in order
        else:
            order, dt, out = run_task(n, [call(cmd)], cancel_after=3.0)
            ok = "ERROR" in order and "FINAL" not in order and order[-2:] == ["WSDONE", "STATS"] and dt < limit
        bad += [] if ok else ["cancel: " + name]
        print("%s cancel: %-36s ended after %5.2f s%s" % ("PASS" if ok else "FAIL", name, dt, "" if ok else "  %s" % order), flush=True)
    # one slot: the second task waits in the ring and is cancelled there; the third, behind it, must still run
    for q in (2001, 2002, 2003):
        cl.submit(q, prompt, {"a.txt": b"hello\n"}, profile="gpu-only", max_new=512, prefix_len=len(pre))
    time.sleep(0.2)
    cl.cancel(2002)
    seen, starts, t0 = {2001: [], 2002: [], 2003: []}, 0, time.time()
    while any("STATS" not in v for v in seen.values()) and time.time() - t0 < 30:
        r = eng.lane_req(lane)
        if r is not None and r["type"] == 1:
            starts += 1
            time.sleep(0.3)
            eng.emit(lane, r["req_id"], ids("Done.<|im_end|>"), 1 | 2 | 32)
        for e in cl.events():
            seen[e["task"]].append(e["kind"])
        time.sleep(0.001)
    ok = starts == 2 and seen[2002] == ["ERROR", "WSDONE", "STATS"] and "FINAL" in seen[2001] and "FINAL" in seen[2003]
    bad += [] if ok else ["cancel while queued"]
    print("%s cancel: while queued, it never starts%s" % ("PASS" if ok else "FAIL", "" if ok else "  starts %d %s" % (starts, seen)))
    cl.r.stop()
    L.pyvm_stop()
    for p in (eng.path, "/dev/shm/" + shm):
        os.unlink(p)
    print("RESULT:", "FAIL " + ", ".join(bad) if bad else "PASS")
    sys.stdout.flush()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
