"""Mechanism tests of the client lanes and the RDMA transport (step 4). The boot process is SIGSTOPped throughout;
gcpu-rdma runs (it handles connects and disconnects) except in the last test, where it is frozen too.

    python tests/rdma_mech.py --model PATH --gpu 2

1. Handshake: a wrong secret is refused; with every lane taken the next client is refused; a client that
   disconnects frees its lane and a new client gets it and is served.
2. Isolation: the NIC refuses an RDMA READ just past the client's own token ring (another lane's) and a WRITE to the
   read-only control page.
3. Backpressure per lane: a client that stops reading fills its own token ring; its requests pause (no tokens
   lost: all arrive in order once it reads again) while another client's requests are served normally.
4. Record landing: a request whose tail is published before its record bytes land is waited for and served; a
   tail whose record never lands is rejected (BAD_RECORD) after record_wait_us, and the lane keeps working.
5. Freeze: with both server processes stopped, a connected RDMA client is served (0 CPU ticks on the server).
"""
import argparse
import json
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from gcpu_core import abi  # noqa: E402
from gcpu_core.rdma import RdmaClient, read_endpoint  # noqa: E402
from smoke import boot, cpu_ticks, start_rdma, stop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gpu", default="2")
ap.add_argument("--tag", default="rdma_mech")
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
logdir = os.path.join(ROOT, "..", "logs", os.environ.get("GCPU_LOGDIR", "step4"))
results, ok_all = {}, True
prompt = lambda n, salt: [1000 + (salt * 7919 + i * 31) % 20000 for i in range(n)]  # noqa: E731


def check(name, cond, **info):
    global ok_all
    ok_all &= bool(cond)
    results[name] = dict(ok=bool(cond), **info)
    print(("PASS " if cond else "FAIL ") + name, json.dumps(info), flush=True)


def collect(c, want, timeout=60):
    out, t0, pending = {r: [] for r in want}, time.time(), set(want)
    while pending:
        for rid, idx, tok, fl in c.poll():
            if rid in out:
                out[rid].append((idx, tok, fl))
                if fl & abi.TOK_FINAL:
                    pending.discard(rid)
        if time.time() - t0 > timeout:
            raise TimeoutError(f"pending {pending}")
        time.sleep(0.0002)
    return out


shm = f"gcpu_{a.tag}"
LANES, TOKCAP = 4, 512
p, ready = boot(a.model, a.gpu, shm, ["--slots", "16", "--max-model-len", "2048", "--lanes", str(LANES), "--tok-cap",
                                      str(TOKCAP), "--req-cap", "8"], os.path.join(logdir, f"{shm}_boot.log"))
rp, rready = start_rdma(shm, os.path.join(logdir, f"{shm}_rdma.log"), boot_p=p)
os.kill(p.pid, signal.SIGSTOP)
ep = read_endpoint(f"/dev/shm/{shm}.rdma")
connect = lambda: RdmaClient(ep["addr"], ep["port"], ep["secret"])  # noqa: E731
try:
    # ---- 1. handshake ---------------------------------------------------------------------------------------
    try:
        RdmaClient(ep["addr"], ep["port"], "00" * 32)
        check("wrong_secret_refused", False)
    except ConnectionError as e:
        check("wrong_secret_refused", "wrong secret" in str(e), error=str(e))
    cs = [connect() for _ in range(LANES)]
    try:
        connect()
        check("lanes_exhausted_refused", False)
    except ConnectionError as e:
        check("lanes_exhausted_refused", "no free lane" in str(e) and len({c.lane for c in cs}) == LANES,
              lanes=[c.lane for c in cs], error=str(e))
    freed = cs[1].lane
    cs[1].close()
    t0 = time.time()
    while True:                                                       # the server frees the lane on disconnect
        try:
            n = connect()
            break
        except ConnectionError:
            if time.time() - t0 > 5:
                raise
            time.sleep(0.05)
    n.submit(1, prompt(20, 1), 8)
    r = collect(n, [1])[1]
    check("lane_reused_after_disconnect", n.lane == freed and len(r) == 8 and r[-1][2] & abi.TOK_FINAL,
          lane=n.lane, freed=freed, tokens=len(r))
    for c in [cs[0], cs[2], cs[3], n]:
        c.close()
    time.sleep(0.3)

    # ---- 2. isolation: the NIC enforces the lane's memory regions ------------------------------------------------
    x = connect()
    rm = x.remote()
    own = x.raw(False, rm["tok"][0], rm["tok"][1], 64)
    beyond = x.raw(False, rm["tok"][0] + 32 * TOKCAP, rm["tok"][1], 64)  # the next lane's token ring
    x.close()
    y = connect()
    rm = y.remote()
    w_ctrl = y.raw(True, rm["ctrl"][0] + abi.OFF["stop"], rm["ctrl"][1], 4)  # stop the engine? read-only page
    y.close()
    check("nic_refuses_other_lane", own is None and beyond is not None, own_ring=own, next_lane=beyond)
    check("nic_refuses_ctrl_write", w_ctrl is not None, error=w_ctrl)
    time.sleep(0.3)

    # ---- 3. backpressure is per lane ---------------------------------------------------------------------------
    slow, fast = connect(), connect()
    st0 = slow.stats()
    for rid in (10, 11):
        slow.submit(rid, prompt(16, rid), 600)                          # 1200 tokens > its ring: it will fill
    t0 = time.time()
    while slow.stats()["backpressure_waits"] == st0["backpressure_waits"]:
        if time.time() - t0 > 30:
            raise TimeoutError("the slow lane never filled")
        time.sleep(0.01)
    t1 = time.perf_counter()
    for rid in range(20, 24):
        fast.submit(rid, prompt(30, rid), 32)
    rf = collect(fast, list(range(20, 24)), timeout=30)
    t_fast = time.perf_counter() - t1
    held = slow.stats()["backpressure_waits"] - st0["backpressure_waits"]
    rs = collect(slow, [10, 11], timeout=60)
    ordered = all([q[0] for q in rs[rid]] == list(range(600)) and rs[rid][-1][2] & abi.TOK_FINAL for rid in (10, 11))
    check("full_lane_does_not_block_others", all(len(v) == 32 for v in rf.values()) and t_fast < 5,
          fast_s=round(t_fast, 3), held_iterations=held)
    check("full_lane_loses_nothing", ordered, tokens={rid: len(v) for rid, v in rs.items()})
    slow.close(); fast.close()
    time.sleep(0.3)

    # ---- 4. record landing (local client, low level) ----------------------------------------------------------
    loc = abi.Client(shm)
    g = loc.geom
    w0 = loc.stats()["record_waits"]

    def put_record(rec, tail):
        off = (loc.req_base + (tail % g["req_cap"]) * g["req_rec_bytes"]) // 4
        loc.u32[off: off + len(rec)] = rec

    tail = loc.req_tail
    rec = abi.build_record(abi.header(abi.REQ_SUBMIT, 30, 20, 8), prompt(20, 30), tail)
    loc.u64[loc._li] = tail + 1                                          # the tail first ...
    time.sleep(0.0005)
    put_record(rec, tail)                                               # ... the record bytes 0.5 ms later
    loc.req_tail = tail + 1
    r = collect(loc, [30])[30]
    w1 = loc.stats()["record_waits"]
    check("late_record_waited_for", len(r) == 8 and not r[-1][2] & abi.TOK_REJECTED and w1 > w0,
          tokens=len(r), record_waits=w1 - w0)
    tail = loc.req_tail
    put_record(abi.build_record(abi.header(abi.REQ_SUBMIT, 31, 20, 8), prompt(20, 31), tail + 7)[:40], tail)  # wrong lap
    t0 = time.perf_counter()
    loc.u64[loc._li] = tail + 1                                          # a tail whose record never lands
    loc.req_tail = tail + 1
    bad = []
    while not bad and time.perf_counter() - t0 < 5:
        bad = [q for q in loc.poll() if q[3] & abi.TOK_REJECTED]
        time.sleep(0.0002)
    t_rej = time.perf_counter() - t0
    loc.submit(32, prompt(20, 32), 8)
    r = collect(loc, [32])[32]
    check("missing_record_rejected_then_lane_works", bool(bad) and bad[0][2] == abi.REJECT_BAD_RECORD and len(r) == 8,
          reject_after_ms=round(1e3 * t_rej, 2), record=bad[:1])
    loc.close()

    # ---- 5. both server processes frozen ----------------------------------------------------------------------
    c = connect()
    os.kill(rp.pid, signal.SIGSTOP)
    time.sleep(0.1)
    t0 = {q: cpu_ticks(q) for q in (p.pid, rp.pid)}
    for rid in range(40, 48):
        c.submit(rid, prompt(100, rid), 16)
    r = collect(c, list(range(40, 48)))
    t1 = {q: cpu_ticks(q) for q in (p.pid, rp.pid)}
    states = [open(f"/proc/{q}/stat").read().rsplit(")", 1)[1].split()[0] for q in (p.pid, rp.pid)]
    check("served_with_servers_frozen", all(len(v) == 16 for v in r.values()) and states == ["T", "T"] and t0 == t1,
          states=states, cpu_ticks={k: t1[k] - t0[k] for k in t0})
    os.kill(rp.pid, signal.SIGCONT)
    c.close()
finally:
    os.kill(p.pid, signal.SIGCONT)
    try:
        os.kill(rp.pid, signal.SIGCONT)
    except ProcessLookupError:
        pass
    stop(p, shm)
    rp.wait(timeout=30)
json.dump(dict(ok=ok_all, results=results), open(os.path.join(logdir, f"{a.tag}.json"), "w"), indent=1)
print("ALL PASS" if ok_all else "SOME FAILED")
