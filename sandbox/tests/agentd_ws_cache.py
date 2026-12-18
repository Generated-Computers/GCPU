"""python3 must always see the workspace as it is now (agentd under MPS keeps python3's copy of it when nothing changed).

The workspace's clock and sizes come back with other contents in a new task of the same agent and after a command
is rolled back, so they alone do not tell that it is unchanged. Each case writes a file of the same size with other
contents and checks what python3 reads. Same setup and usage as agentd_crash.py.
"""
import argparse
import ctypes
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(SBX, "py")]
# (name, [bash commands of one task], what the last one must print)
TASKS = [("first task", ["printf 'print(1)' > m.py && python3 m.py"], "1"),
         ("next task, same agent", ["printf 'print(2)' > m.py && python3 m.py"], "2"),
         ("again", ["printf 'print(3)' > m.py && python3 m.py"], "3"),
         ("unchanged", ["printf 'print(4)' > m.py && python3 m.py && python3 m.py"], "4\n4"),
         ("after a rollback", ["printf 5 > v.txt && python3 -c 'print(open(\"v.txt\").read())' && set",
                               "printf 6 > v.txt && python3 -c 'print(open(\"v.txt\").read())'"], "6"),
         ("edited", ["printf 'print(7)' > m.py && python3 m.py && printf 'print(8)' > m.py && python3 m.py"], "7\n8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu, AGENTD_GPU_ONLY="1", AGENTD_NPY_MPS="1", AGENTD_PY_SLOTS="1", AGENTD_CALL_DEADLINE_S="60")
    import agentd_host
    from agentd_fake import FakeEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokdir)
    ids = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    shm = "agentd_ws_cache%d" % os.getpid()
    eng = FakeEngine(shm + "_engine")
    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, shm.encode(), os.path.join(SBX, "data", "qwen4.sbxt").encode(), 1, 0, 4096, 32 << 20,
                          32 << 20, 32768, ctypes.byref(h))
    assert lane >= 0 and L.pyvm_enabled(), "agentd or python3 did not start"
    cl = agentd_host.Client(shm)
    pre = ids("<|im_start|>system\nYou are a coding agent.<|im_end|>\n")
    prompt = pre + ids("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think>")
    call = lambda c: ids("<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call><|im_end|>" % c)  # noqa: E731
    bad, n = [], 0
    for r in range(a.rounds):
        for name, cmds, want in TASKS:
            n += 1
            cl.submit(n, prompt, {}, profile="gpu-only", max_new=512, prefix_len=len(pre))
            turns = [call(c) for c in cmds] + [ids("Done.<|im_end|>")]
            k, body, t0, kinds = 0, None, time.time(), []
            while "STATS" not in kinds and time.time() - t0 < 90:
                q = eng.lane_req(lane)
                if q is not None and q["type"] != 2 and k < len(turns):
                    if q["type"] == 3:
                        body = tok.decode(q["tokens"]).split("<|im_start|>tool\n", 1)[-1].rsplit("\n<|im_end|>", 1)[0].strip()
                    eng.emit(lane, q["req_id"], turns[k], 1 | 2 | 32)
                    k += 1
                kinds += [e["kind"] for e in cl.events() if e["task"] == n]
                time.sleep(0.001)
            ok = body == want
            if not ok:
                bad.append(name)
            print("%s %-22s %s" % ("PASS" if ok else "FAIL", name, repr(body)[:160] + ("" if ok else "  (want %r)" % want)), flush=True)
    print("RESULT:", "PASS" if not bad else "FAIL " + ", ".join(bad))
    sys.stdout.flush()
    for p in (eng.path, "/dev/shm/" + shm):
        os.unlink(p)
    cl.r.stop()
    L.pyvm_stop()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
