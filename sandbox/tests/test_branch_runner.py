"""End-to-end GPU test of K-way batched execution-verified branching (branch_runner.py + agentd temperature/seed).

Runs 4 concurrent agent branches on agentd + FakeEngine (GPU-only):
  - Branch 0 (temp=0.0, greedy): writes a broken fix (bug=MAYBE) -> fails verify_fn
  - Branch 1 (temp=0.4, seed=1001): slow multi-turn branch -> cancelled as soon as Branch 2 wins
  - Branch 2 (temp=0.5, seed=1002): writes the valid fix (bug=NO) -> passes verify_fn and wins!
  - Branch 3 (temp=0.6, seed=1003): slow multi-turn branch -> cancelled as soon as Branch 2 wins
Verifies:
  1. agentd propagates packed (temperature, seed) into engine SUBMIT/RESUME records (GcpuReq hdr[8], hdr[9]).
  2. All 4 branches execute concurrently on the GPU.
  3. Winner is Branch 2 (the valid fix) and the slow branches are cancelled early.
"""
import argparse
import ctypes
import os
import struct
import sys
import threading
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SBX, "py"))
sys.path.insert(0, HERE)


def call_xml(fn, **params):
    body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in params.items())
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (fn, body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--lib", default=None)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ["AGENTD_GPU_ONLY"] = "1"
    import agentd_host
    from agentd_fake import FakeEngine
    from branch_runner import run_branches
    from transformers import AutoTokenizer

    if a.lib:
        agentd_host.LIB = a.lib
    tok = AutoTokenizer.from_pretrained(a.tokdir)
    sbxt = os.path.join(SBX, "data", "qwen4.sbxt")
    eng_name = "branch_test_eng_%d" % os.getpid()
    agd_name = "branch_test_agd_%d" % os.getpid()
    eng = FakeEngine(eng_name)
    seen_samples = []
    rid_to_branch = {}

    def enc(s):
        return tok(s + "<|im_end|>", add_special_tokens=False)["input_ids"]

    TOK_FINAL, TOK_EOS, TOK_CANCELLED, TOK_PARKED = 1, 2, 8, 32
    bad_edit = enc(call_xml("bash", command="sed -i 's/bug=YES/bug=MAYBE/' config.ini"))
    good_edit = enc(call_xml("bash", command="sed -i 's/bug=YES/bug=NO/' config.ini"))
    noop_cmd = enc(call_xml("bash", command="cat config.ini"))
    done_turn = enc("Done.")

    stop_flag = threading.Event()

    def poll_req_with_sample(lane):
        tail, = struct.unpack_from("<Q", eng.mm, 128 + 16 * lane)
        head, = struct.unpack_from("<Q", eng.mm, 1152 + 16 * lane)
        if head >= tail:
            return None
        off = eng.req_off + (lane * eng.REQ_CAP + head % eng.REQ_CAP) * eng.rec_bytes
        w = np.frombuffer(eng.mm, np.uint32, 32, off)
        temp, = struct.unpack("<f", struct.pack("<I", int(w[8])))
        seed = int(w[9])
        r = eng.lane_req(lane)
        r["temperature"] = round(temp, 3)
        r["seed"] = seed
        return r

    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    L.agentd_query.argtypes = [ctypes.c_void_p]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, agd_name.encode(), sbxt.encode(), 8, 0, 4096, 8 << 20, 16 << 20, 32768, ctypes.byref(h))
    assert lane >= 0, "agentd_start failed"

    def drive():
        while not stop_flag.is_set():
            r = poll_req_with_sample(lane)
            if r is None:
                time.sleep(0.002)
                continue
            rid = r["req_id"]
            if r["type"] == 1:  # SUBMIT
                b = len(seen_samples)
                seen_samples.append((b, r["temperature"], r["seed"]))
                rid_to_branch[rid] = b
                if b == 0:
                    eng.emit(lane, rid, bad_edit, TOK_FINAL | TOK_EOS | TOK_PARKED)
                elif b == 2:
                    eng.emit(lane, rid, good_edit, TOK_FINAL | TOK_EOS | TOK_PARKED)
                else:
                    eng.emit(lane, rid, noop_cmd, TOK_FINAL | TOK_EOS | TOK_PARKED)
            elif r["type"] == 3:  # RESUME
                b = rid_to_branch.get(rid, 1)
                if b in (0, 2):
                    eng.emit(lane, rid, done_turn, TOK_FINAL | TOK_EOS | TOK_PARKED)
                else:
                    time.sleep(0.08)
                    eng.emit(lane, rid, noop_cmd, TOK_FINAL | TOK_EOS | TOK_PARKED)
            elif r["type"] == 2:  # CANCEL
                eng.emit(lane, rid, [0], TOK_FINAL | TOK_CANCELLED)

    th = threading.Thread(target=drive, daemon=True)
    th.start()

    client = agentd_host.Client(agd_name)
    prompt = tok("<|im_start|>user\nfix config.ini<|im_end|>\n<|im_start|>assistant\n<think></think>", add_special_tokens=False)["input_ids"]
    base_files = {"config.ini": b"version=1\nbug=YES\n"}

    def verify_fn(files, deleted, final_text):
        return b"bug=NO" in files.get("config.ini", b"")

    try:
        res = run_branches(client, 100, prompt, base_files, k=4, profile="gpu-only",
                           verify_fn=verify_fn, timeout_s=30.0)
    finally:
        stop_flag.set()
        client.r.stop()
        time.sleep(0.3)
        st_q = L.agentd_query(h)
        eng.mm.close()
        try:
            os.unlink(eng.path)
            os.unlink("/dev/shm/" + agd_name)
        except OSError:
            pass
        print("agentd stream status:", st_q)

    print("seen_samples (branch, temp, seed):", seen_samples)
    print("branch_runner result:", res)
    assert len(seen_samples) == 4, seen_samples
    assert seen_samples[0] == (0, 0.0, 0), seen_samples
    assert seen_samples[1][1] == 0.4 and seen_samples[1][2] == 1001, seen_samples
    assert seen_samples[2][1] == 0.5 and seen_samples[2][2] == 1002, seen_samples
    assert seen_samples[3][1] == 0.6 and seen_samples[3][2] == 1003, seen_samples
    assert res["passed"] and res["winner_branch"] == 2, res
    assert res["branches_cancelled"] == 2, res
    assert b"bug=NO" in res["changed_files"].get("config.ini", b""), res
    print("PASS: K-way branching + GPU sampling + early cancellation verified end-to-end!")


if __name__ == "__main__":
    main()
