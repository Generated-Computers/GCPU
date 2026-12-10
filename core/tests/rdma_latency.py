"""What the transport adds: the same tiny requests through /dev/shm and over RDMA (boot process and gcpu-rdma
SIGSTOPped). Per request: duration of the submit call, submit -> first token, and the duration of an idle poll.

    python tests/rdma_latency.py --model PATH --gpu 6 [--n 300]
"""
import argparse
import json
import os
import signal
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from gcpu_core import abi  # noqa: E402
from gcpu_core.rdma import RdmaClient  # noqa: E402
from smoke import boot, start_rdma, stop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gpu", default="6")
ap.add_argument("--n", type=int, default=300)
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
logdir = os.path.join(ROOT, "..", "logs", "step4")
shm = "gcpu_rdmalat"
p, ready = boot(a.model, a.gpu, shm, ["--slots", "8", "--max-model-len", "1024", "--coalesce-us", "0", "--idle-poll-us", "20"],
                os.path.join(logdir, f"{shm}_boot.log"))
rp, _ = start_rdma(shm, os.path.join(logdir, f"{shm}_rdma.log"), boot_p=p)
q = lambda xs, f: round(1e6 * sorted(xs)[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))], 1)  # noqa: E731


def measure(c, base):
    sub, first, idle = [], [], []
    for i in range(a.n + 20):
        rid = base + i
        t0 = time.perf_counter()
        c.submit(rid, [1000 + i % 500, 2000, 3000, 4000], 1)
        t1 = time.perf_counter()
        while True:
            recs = c.poll()
            if any(r[0] == rid and r[3] & abi.TOK_FINAL for r in recs):
                break
        t2 = time.perf_counter()
        t3 = time.perf_counter(); c.poll(); t4 = time.perf_counter()
        if i >= 20:                                   # warmup
            sub.append(t1 - t0); first.append(t2 - t0); idle.append(t4 - t3)
    return dict(submit_call_us=dict(p50=q(sub, .5), p99=q(sub, .99)), submit_to_token_us=dict(p50=q(first, .5), p99=q(first, .99)),
                idle_poll_us=dict(p50=q(idle, .5), p99=q(idle, .99)))


out = {}
try:
    local, remote = abi.Client(shm), RdmaClient.from_endpoint(f"/dev/shm/{shm}.rdma")
    for pid in (p.pid, rp.pid):
        os.kill(pid, signal.SIGSTOP)
    for rnd in range(2):                              # interleave, twice
        out[f"shm_{rnd}"] = measure(local, 1_000_000 * (2 * rnd + 1))
        out[f"rdma_{rnd}"] = measure(remote, 1_000_000 * (2 * rnd + 2))
        print(json.dumps({k: v for k, v in out.items() if k.endswith(str(rnd))}), flush=True)
    out["rdma_counters"] = remote.counters()
    local.close(); remote.close()
finally:
    for pid in (p.pid, rp.pid):
        os.kill(pid, signal.SIGCONT)
    stop(p, shm)
    rp.wait(timeout=30)
json.dump(out, open(os.path.join(logdir, "rdma_latency.json"), "w"), indent=1)
