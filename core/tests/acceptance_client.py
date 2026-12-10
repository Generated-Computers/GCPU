"""One client process for the acceptance test. Uses only numpy + mmap (no CUDA); GCPU_TRANSPORT=rdma: libibverbs.

    python acceptance_client.py SHM requests.json out.json [extra]
Submits its requests with staggered arrival times (req["delay_s"]) while reading tokens. With "extra",
also checks cancellation (a long request cancelled after 5 tokens) and rejection of a corrupt record.
"""
import json
import os
import sys
import time

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from gcpu_core import abi  # noqa: E402

shm, req_path, out_path = sys.argv[1:4]
extra = len(sys.argv) > 4 and sys.argv[4] == "extra"
reqs = sorted(json.load(open(req_path)), key=lambda r: r["delay_s"])
if os.environ.get("GCPU_TRANSPORT") == "rdma":          # over the NIC, through gcpu-rdma
    from gcpu_core.rdma import RdmaClient  # noqa: E402
    c = RdmaClient.from_endpoint(f"/dev/shm/{shm}.rdma")
else:
    c = abi.Client(shm)
res, pending, nxt = {}, set(), 0
t0 = time.perf_counter()
CANCEL_ID, BAD_ID = 10_000_001, 10_000_002
if extra:
    c.submit(CANCEL_ID, reqs[0]["tokens"], 1000, eos=[])
    res[CANCEL_ID] = {"tokens": [], "flags": 0}
    pending.add(CANCEL_ID)
    real = abi.check_words
    abi.check_words = lambda w: (real(w) ^ 1) if len(w) > 5 else real(w)    # corrupt the request checksum
    c.submit(BAD_ID, [1, 2, 3], 4)
    abi.check_words = real
    res[BAD_ID] = {"tokens": [], "flags": 0}
    pending.add(BAD_ID)
cancelled = False
while nxt < len(reqs) or pending:
    now = time.perf_counter() - t0
    while nxt < len(reqs) and reqs[nxt]["delay_s"] <= now:
        r = reqs[nxt]
        c.submit(r["id"], r["tokens"], r["max_new"], eos=r["eos"], temperature=r.get("temperature", 0.0), seed=r["id"])
        res[r["id"]] = {"tokens": [], "flags": 0, "t_submit": time.perf_counter(), "t_first": None, "t_done": None}
        pending.add(r["id"])
        nxt += 1
    recs = c.poll()
    tnow = time.perf_counter()
    for rid, idx, tok, fl in recs:
        if rid not in res:
            continue
        r = res[rid]
        if not fl & (abi.TOK_CANCELLED | abi.TOK_REJECTED):
            assert idx == len(r["tokens"]), (rid, idx, len(r["tokens"]))
            r["tokens"].append(tok)
            if r.get("t_first") is None:
                r["t_first"] = tnow
        else:
            r["reason"] = tok
        if fl & abi.TOK_FINAL:
            r["flags"], r["t_done"] = fl, tnow
            pending.discard(rid)
    if extra and not cancelled and len(res[CANCEL_ID]["tokens"]) >= 5:
        c.cancel(CANCEL_ID)
        cancelled = True
    if not recs:
        time.sleep(0.0005)
    if time.perf_counter() - t0 > 1800:
        raise TimeoutError(f"pending {sorted(pending)[:10]}")
json.dump({"results": res, "wall_s": time.perf_counter() - t0, "stats": c.stats()}, open(out_path, "w"))
c.close()
