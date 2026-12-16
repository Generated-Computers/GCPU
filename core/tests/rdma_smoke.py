"""RDMA transport smoke test: the same prompts over shared memory and over RDMA give the same tokens, with the
boot process and the RDMA server both SIGSTOPped (no server CPU) during the RDMA run.

    python tests/rdma_smoke.py --model PATH --gpu 2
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
from gcpu_core.rdma import RdmaClient  # noqa: E402
from smoke import boot, cpu_ticks, start_rdma, stop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gpu", default="2")
ap.add_argument("--shm", default="gcpu_rdmasmoke")
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
logdir = os.path.join(ROOT, "..", "logs", "step4")
os.makedirs(logdir, exist_ok=True)
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(a.model)
prompts = ["What is a GPU warp?", "Write a haiku about rain.", "List three prime numbers.",
           "Explain KV cache in one sentence.", "Name the largest planet.", "Translate 'good morning' to French."]
reqs = []
for i, q in enumerate(prompts):
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_dict=False, enable_thinking=False)
    reqs.append((i + 1, ids, 48, {"eos": [tok.eos_token_id]}))

p, ready = boot(a.model, a.gpu, a.shm, ["--slots", "16", "--max-model-len", "2048"], os.path.join(logdir, f"{a.shm}_boot.log"))
rp, rready = start_rdma(a.shm, os.path.join(logdir, f"{a.shm}_rdma.log"), boot_p=p)
print("RDMA", json.dumps(rready), flush=True)
out = {}
try:
    local = abi.Client(a.shm)
    res_shm = abi.run_requests(local, reqs, timeout_s=120)
    local.close()
    rc = RdmaClient.from_endpoint(f"/dev/shm/{a.shm}.rdma")
    print("rdma lane", rc.lane, "geom", {k: rc.geom[k] for k in ("nlanes", "req_cap", "tok_cap", "max_prompt")})
    os.kill(p.pid, signal.SIGSTOP); os.kill(rp.pid, signal.SIGSTOP)
    time.sleep(0.1)
    t0 = {pid: cpu_ticks(pid) for pid in (p.pid, rp.pid)}            # measured while stopped
    res = {}
    for rnd in range(3):                       # repeat: the same results every round, lanes reused correctly
        reqs_r = [(rid + 100 * (rnd + 1), ids, mx, kw) for rid, ids, mx, kw in reqs]
        t1 = time.perf_counter()
        r = abi.run_requests(rc, reqs_r, timeout_s=120)
        res[rnd] = {rid % 100: v["tokens"] for rid, v in r.items()}
        print(f"round {rnd}: {time.perf_counter() - t1:.3f} s", flush=True)
    st = rc.stats()
    frozen = all(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] == "T" for pid in (p.pid, rp.pid))
    t1 = {pid: cpu_ticks(pid) for pid in (p.pid, rp.pid)}
    os.kill(rp.pid, signal.SIGCONT); os.kill(p.pid, signal.SIGCONT)
    same = all(res[rnd][rid] == res_shm[rid]["tokens"] for rnd in res for rid in res_shm)
    out = dict(same_tokens_as_shm=same, rounds=len(res), requests=len(reqs), server_cpu_ticks_while_frozen=
               {"boot": t1[p.pid] - t0[p.pid], "rdma": t1[rp.pid] - t0[rp.pid]}, frozen=frozen,
               rdma_counters=rc.counters(), engine=dict((k, st[k]) for k in ("admitted", "finished", "rejected", "record_waits")))
    for rid in sorted(res_shm)[:3]:
        print(rid, repr(tok.decode(res[2][rid])[:80]))
    rc.close()
    time.sleep(0.2)
finally:
    st, rcode, o = stop(p, a.shm)
    rp.wait(timeout=10)
print(json.dumps(out))
json.dump(out, open(os.path.join(logdir, "rdma_smoke.json"), "w"), indent=1)
print("PASS" if out.get("same_tokens_as_shm") and out["frozen"] and sum(out["server_cpu_ticks_while_frozen"].values()) == 0 else "FAIL")
