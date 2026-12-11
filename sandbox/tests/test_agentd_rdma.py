"""End-to-end live RDMA test for agentd-rdma + RdmaAgentClient (0.00 s server CPU).

Boots a FakeEngine + real agentd kernel on GPU, launches sandbox/csrc/agentd-rdma on the RDMA NIC,
connects RdmaAgentClient.from_endpoint(), SIGSTOPs agentd-rdma, and runs:
  1. Single agent task (GPU bash edit + workspace export + FINAL + STATS) over one-sided RDMA.
  2. K=4 batched branching (branch_runner.run_branches) over the same SIGSTOPped RDMA link, including early cancel().
Verifies 0.000 s CPU delta on agentd-rdma while SIGSTOPped.
"""
import argparse
import ctypes
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SBX, "py"))
sys.path.insert(0, HERE)


def cpu_s(pid):
    st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(st[11]) + int(st[12])) / os.sysconf("SC_CLK_TCK")


def call_xml(fn, **params):
    body = "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in params.items())
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (fn, body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--dev", default=None)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ["AGENTD_GPU_ONLY"] = "1"

    import agentd_host
    from agentd_fake import FakeEngine
    from agentd_rdma import RdmaAgentClient
    from branch_runner import run_branches
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokdir)
    sbxt = os.path.join(SBX, "data", "qwen4.sbxt")
    eng_name = f"agd_rdma_eng_{os.getpid()}"
    agd_name = f"agd_rdma_agd_{os.getpid()}"
    eng = FakeEngine(eng_name)

    def enc(s):
        return tok(s + "<|im_end|>", add_special_tokens=False)["input_ids"]

    TOK_FINAL, TOK_EOS, TOK_CANCELLED, TOK_PARKED = 1, 2, 8, 32
    bad_edit = enc(call_xml("bash", command="sed -i 's/bug=YES/bug=MAYBE/' config.ini"))
    good_edit = enc(call_xml("bash", command="sed -i 's/bug=YES/bug=NO/' config.ini"))
    noop_cmd = enc(call_xml("bash", command="cat config.ini"))
    done_turn = enc("Fixed over RDMA.")

    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, agd_name.encode(), sbxt.encode(), 8, 0, 4096, 8 << 20, 16 << 20, 32768, ctypes.byref(h))
    assert lane >= 0, "agentd_start failed"

    stop_flag = threading.Event()
    mode = {"n": 0, "branch_map": {}}

    def drive():
        while not stop_flag.is_set():
            r = eng.lane_req(lane)
            if r is None:
                time.sleep(0.002)
                continue
            rid = r["req_id"]
            if r["type"] == 1:  # SUBMIT
                idx = mode["n"]
                mode["n"] += 1
                mode["branch_map"][rid] = idx
                if idx == 0:  # Test 1: single task
                    eng.emit(lane, rid, good_edit, TOK_FINAL | TOK_EOS | TOK_PARKED)
                else:  # Test 2: 4-way branching (idx 1..4 -> branch 0..3; branch 2 wins)
                    b = idx - 1
                    if b == 0:
                        eng.emit(lane, rid, bad_edit, TOK_FINAL | TOK_EOS | TOK_PARKED)
                    elif b == 2:
                        eng.emit(lane, rid, good_edit, TOK_FINAL | TOK_EOS | TOK_PARKED)
                    else:
                        eng.emit(lane, rid, noop_cmd, TOK_FINAL | TOK_EOS | TOK_PARKED)
            elif r["type"] == 3:  # RESUME
                idx = mode["branch_map"].get(rid, 0)
                if idx in (0, 1, 3):
                    eng.emit(lane, rid, done_turn, TOK_FINAL | TOK_EOS | TOK_PARKED)
                else:
                    time.sleep(0.08)
                    eng.emit(lane, rid, noop_cmd, TOK_FINAL | TOK_EOS | TOK_PARKED)
            elif r["type"] == 2:  # CANCEL
                eng.emit(lane, rid, [0], TOK_FINAL | TOK_CANCELLED)

    th = threading.Thread(target=drive, daemon=True)
    th.start()

    # Wait for agentd to mark ready
    _local_reg = agentd_host.Region(agd_name)

    rdma_bin = os.path.join(SBX, "csrc", "agentd-rdma")
    cmd = [rdma_bin, "--shm", agd_name]
    if a.dev:
        cmd += ["--dev", a.dev]
    srv = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
    try:
        line = srv.stderr.readline().strip()
        print("SERVER:", line, flush=True)
        assert "AGENTD_RDMA_READY" in line, f"agentd-rdma failed: {line}"
        ep = f"/dev/shm/{agd_name}.rdma"
        client = RdmaAgentClient.from_endpoint(ep)

        # Freeze agentd-rdma completely! Everything below runs at 0.000 s agentd-rdma CPU.
        os.kill(srv.pid, signal.SIGSTOP)
        time.sleep(0.05)
        cpu0 = cpu_s(srv.pid)

        prompt = tok("<|im_start|>user\nfix config.ini<|im_end|>\n<|im_start|>assistant\n<think></think>",
                     add_special_tokens=False)["input_ids"]
        base_files = {"config.ini": b"mode=prod\nbug=YES\n"}

        # Test 1: Single task over one-sided RDMA
        t0 = time.monotonic()
        client.submit(100, prompt, base_files, profile="gpu-only", max_new=128)
        exp = agentd_host.WorkspaceExport()
        got_final = ""
        got_stats = False
        while not got_stats and time.monotonic() - t0 < 20.0:
            evs = client.events()
            for e in evs:
                if e["kind"] in ("FILE", "DELETED", "WSDONE"):
                    exp.feed(e)
                elif e["kind"] == "FINAL":
                    got_final = e["payload"].decode("utf-8", "replace")
                elif e["kind"] == "STATS":
                    got_stats = True
            if not evs:
                time.sleep(0.005)
        assert got_stats, "single RDMA task timed out"
        assert exp.files.get("config.ini") == b"mode=prod\nbug=NO\n", f"unexpected export: {exp.files}"
        print(f"TEST 1 (single task over SIGSTOPped RDMA): PASS in {time.monotonic() - t0:.3f}s  final={got_final!r}")

        # Test 2: K=4 batched branching over the exact same SIGSTOPped RDMA link
        def verify(merged, deleted, final_text):
            return merged.get("config.ini") == b"mode=prod\nbug=NO\n"

        res = run_branches(client, 200, prompt, base_files, k=4, profile="gpu-only", max_new=128,
                           verify_fn=verify, timeout_s=20.0, poll_s=0.005)
        print("TEST 2 (K=4 branch_runner over SIGSTOPped RDMA):", res)
        assert res["passed"] and res["winner_branch"] == 2
        assert res["changed_files"].get("config.ini") == b"mode=prod\nbug=NO\n"
        assert res["branches_cancelled"] >= 1

        st = client.stats()
        ct = client.counters()
        cpu1 = cpu_s(srv.pid)
        delta_cpu = cpu1 - cpu0
        print(f"RDMA stats={st['tasks_done']} tasks_done  counters={ct}  agentd-rdma CPU delta={delta_cpu:.4f}s")
        assert delta_cpu == 0.0, f"expected 0.000s server CPU while SIGSTOPped, got {delta_cpu}"
        assert st["tasks_done"] == 5
        client.close()
        print("ALL RDMA AGENTD TESTS PASSED!")
    finally:
        stop_flag.set()
        try:
            os.kill(srv.pid, signal.SIGCONT)
            srv.terminate()
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        _local_reg.stop()
        time.sleep(0.2)
        eng.mm.close()
        for f in (f"/dev/shm/{eng_name}", f"/dev/shm/{agd_name}", f"/dev/shm/{agd_name}.rdma"):
            try:
                os.unlink(f)
            except OSError:
                pass


if __name__ == "__main__":
    main()
