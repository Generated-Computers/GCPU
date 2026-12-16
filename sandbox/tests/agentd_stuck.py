"""python3 calls that never end: each must be stopped, and python3 must still work afterwards.

Runs agentd (fake engine, GPU-only, native python3 in its MPS process) with ONE python3 slot, a 5 s GPU budget and a 20 s
wall-clock limit per call. After every stuck program a small one must succeed: with a single slot, a call that cannot be
stopped would take python3 away for good. At the end the server must shut down within seconds.

Start a private MPS daemon for the GPU first (bench/agentic/run_mps_shard.sh shows how), then:
usage: AGENTD_PYTHON_NATIVE=... AGENTD_NPY_USR=... python agentd_stuck.py TOKENIZER_DIR --gpu 0 [--only NAME,...]
"""
import argparse
import ctypes
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(SBX, "py")]
STUCK = {
    "loop": "while True: pass",
    "catch_all": "while True:\n    try:\n        while True: pass\n    except BaseException: pass",
    "regex": "import re; re.match(r'(a+)+$', 'a' * 40 + 'b')",
    "bignum": "print(len(str(7 ** (10 ** 8))))",
    "c_iterator": "print(sum(range(10 ** 12)))",
    "c_infinite": "import itertools; print(sum(itertools.count()))",
    "c_compare": "import itertools; print(5 in itertools.count(6))",
    "nested": "import subprocess, sys; subprocess.run([sys.executable, '-c', 'while True: pass'])",
    "nested_c": "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import itertools; sum(itertools.count())'])",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--only")
    a = ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu, AGENTD_GPU_ONLY="1", AGENTD_NPY_MPS="1", AGENTD_PY_SLOTS="1",
                      AGENTD_PY_BUDGET="30000000", AGENTD_CALL_DEADLINE_S="20")
    import agentd_host
    from agentd_fake import FakeEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokdir)
    ids = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    names = [n for n in STUCK if not a.only or n in a.only.split(",")]
    cmds = [("ok", "python3 -c 'print(6*7)'")]
    for n in names:
        cmds += [(n, "python3 - <<'EOF'\n%s\nEOF\necho rc=$?" % STUCK[n]), ("ok", "python3 -c 'print(6*7)'")]
    turns = [ids("<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call><|im_end|>" % c)
             for _, c in cmds] + [ids("Done.<|im_end|>")]
    eng = FakeEngine("agentd_stuck_engine")
    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, b"agentd_stuck", os.path.join(SBX, "data", "qwen4.sbxt").encode(), 1, 0, 4096, 32 << 20,
                          32 << 20, 32768, ctypes.byref(h))
    assert lane >= 0 and L.pyvm_enabled(), "agentd or python3 did not start"
    cl = agentd_host.Client("agentd_stuck")
    pre = ids("<|im_start|>system\nYou are a coding agent.<|im_end|>\n")
    cl.submit(7, pre + ids("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think>"), {}, profile="gpu-only",
              max_new=512, prefix_len=len(pre))
    turn, bad, t_turn, t0 = 0, [], time.time(), time.time()
    while time.time() - t0 < 60 + 60 * len(cmds):
        r = eng.lane_req(lane)
        if r is None:
            time.sleep(0.001)
            continue
        if r["type"] == 3:
            name, dt = cmds[turn - 1][0], time.time() - t_turn
            body = tok.decode(r["tokens"]).split("<|im_start|>tool\n", 1)[-1].rsplit("\n<|im_end|>", 1)[0].strip()
            # after a call that had to be ended with its worker, the next one waits for the new worker (about 8 s)
            good = body == "42" and dt < 15 if name == "ok" else "killed" in body and dt < 30
            if not good:
                bad.append("%s (after %s)" % (name, cmds[turn - 2][0]) if name == "ok" and turn > 1 else name)
            print("%s %-10s %5.1f s  %s" % ("PASS" if good else "FAIL", name, dt, " | ".join(body.splitlines())[:150]), flush=True)
        elif r["type"] == 2:
            break
        if turn < len(turns):
            eng.emit(lane, r["req_id"], turns[turn], 1 | 2 | 32)
            turn += 1
            t_turn = time.time()
    cl.r.stop()
    t1 = time.time()
    L.pyvm_stop()
    dt = time.time() - t1
    print("%s shutdown   %5.1f s" % ("PASS" if dt < 15 else "FAIL", dt))
    for p in (eng.path, "/dev/shm/agentd_stuck"):
        os.unlink(p)
    ok = not bad and turn == len(turns) and dt < 15
    print("RESULT:", "PASS" if ok else "FAIL " + ", ".join(bad))
    sys.stdout.flush()
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
