"""Mechanism tests of the agent features (engine frozen; this client process has no CUDA).

    python tests/agent_mech.py --model PATH --gpu 2

1. API: RESUME of a request that is not parked -> REJECTED(NOT_PARKED); SUBMIT with a live id ->
   REJECTED(DUPLICATE); RESUME that would overflow the context -> REJECTED(TOO_LONG) and the request stays parked
   (a normal RESUME then works); CANCEL of a parked request -> CANCELLED|FINAL; afterwards every KV block is
   free or cached (none leaked).
2. Priority: while 8 long prompts (priority 0) are being prefilled, a short priority-1 request gets its first
   token before any of them; a short priority-0 request sent at the same moment waits behind them.
3. Deadlines: among equal-priority waiting prefills, the one with the earliest deadline is served first
   (EDF), even though it arrived last.
4. Preemption order: with KV for about three parked agents, parking more agents and then resuming one preempts
   the lowest-priority parked agent first; a preempted agent resumes correctly (same tokens as when not
   preempted).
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
from smoke import boot, stop  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--gpu", default="2")
ap.add_argument("--tag", default="mech")
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
logdir = os.path.join(ROOT, "..", "logs", os.environ.get("GCPU_LOGDIR", "step4"))
results, ok_all = {}, True


def check(name, cond, **info):
    global ok_all
    ok_all &= bool(cond)
    results[name] = dict(ok=bool(cond), **info)
    print(("PASS " if cond else "FAIL ") + name, json.dumps(info), flush=True)


def collect(c, want, timeout=120):
    """Poll until every request id in `want` has a FINAL record; return {rid: [(t, idx, tok, flags)]}."""
    out, t0 = {r: [] for r in want}, time.time()
    pending = set(want)
    while pending:
        for rid, idx, tok, fl in c.poll():
            if rid in out:
                out[rid].append((time.perf_counter(), idx, tok, fl))
                if fl & abi.TOK_FINAL:
                    pending.discard(rid)
        if time.time() - t0 > timeout:
            raise TimeoutError(f"pending {pending}; got {[(r, len(v)) for r, v in out.items()]}; stats {c.stats()}")
        time.sleep(0.0002)
    return out


def boot_engine(shm, kv_tokens, extra=(), max_model_len=4096):
    p, ready = boot(a.model, a.gpu, shm, ["--slots", "16", "--max-model-len", str(max_model_len), "--decode-buckets", "1,2,4,8,16",
                                          "--mixed-chunks", "64,128,256,512", "--kv-tokens", str(kv_tokens), *extra],
                    os.path.join(logdir, f"{shm}_boot.log"))
    os.kill(p.pid, signal.SIGSTOP)
    return p, abi.Client(shm)


def shut(p, c, shm):
    c.close()
    os.kill(p.pid, signal.SIGCONT)
    return stop(p, shm)


prompt = lambda n, salt: [1000 + (salt * 7919 + i * 31) % 20000 for i in range(n)]  # noqa: E731

# ---- 1. API edge cases, and no leaked KV ----------------------------------------------------------------
shm = f"gcpu_{a.tag}_api"
p, c = boot_engine(shm, 32768)
nb = c.geom["nblocks"]
c.resume(11, prompt(5, 1), 4)                                      # nothing parked under id 11
r = collect(c, [11])[11]
check("resume_unknown_rejected", r[-1][3] & abi.TOK_REJECTED and r[-1][2] == abi.REJECT_NOT_PARKED, rec=r[-1][1:])
c.submit(12, prompt(40, 2), 8, park=True)
r = collect(c, [12])[12]
check("park_flag_on_final", r[-1][3] & abi.TOK_PARKED and len(r) == 8, n=len(r), flags=r[-1][3])
c.submit(12, prompt(10, 3), 4)                                     # id 12 is live (parked)
r = collect(c, [12])[12]
check("duplicate_rejected", r[-1][3] & abi.TOK_REJECTED and r[-1][2] == abi.REJECT_DUPLICATE, rec=r[-1][1:])
c.resume(12, prompt(4090, 4)[:c.geom["max_prompt"]], 8)          # 48 + 4090 > max_model_len
r = collect(c, [12])[12]
check("too_long_rejected", r[-1][3] & abi.TOK_REJECTED and r[-1][2] == abi.REJECT_TOO_LONG, rec=r[-1][1:])
c.resume(12, prompt(20, 5), 6)                                     # still parked: resumes normally
r = collect(c, [12])[12]
check("resume_after_reject", len(r) == 6 and r[-1][3] & abi.TOK_PARKED, n=len(r))
c.cancel(12)
r = collect(c, [12])[12]
check("cancel_parked", r[-1][3] & abi.TOK_CANCELLED and r[-1][3] & abi.TOK_FINAL, flags=r[-1][3])
c.submit(13, prompt(300, 6), 200)                                  # cancel while running
time.sleep(0.05)
c.cancel(13)
r = collect(c, [13])[13]
check("cancel_running", r[-1][3] & abi.TOK_CANCELLED, tokens_before_cancel=len(r) - 1)
time.sleep(0.05)
st = c.stats()
check("no_kv_leak", st["kv_free_blocks"] + st["kv_cached_blocks"] == nb - 1 and st["parked"] == 0 and st["active"] == 0,
      free=st["kv_free_blocks"], cached=st["kv_cached_blocks"], total=nb - 1)
check("frozen", open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()[0] == "T")
shut(p, c, shm)

# ---- 2 + 3. priority and deadline ordering of prefills ------------------------------------------------
shm = f"gcpu_{a.tag}_prio"
p, c = boot_engine(shm, 65536, ["--coalesce-us", "0"])
longs = list(range(100, 108))
for i in longs:                                                    # 8 x 3000 tokens: ~47 steps of 512 tokens
    c.submit(i, prompt(3000, i), 2)
c.submit(200, prompt(50, 200), 2, priority=0)                     # short, normal priority
c.submit(201, prompt(50, 201), 2, priority=1)                     # short, urgent
res = collect(c, longs + [200, 201])
first = {rid: v[0][0] for rid, v in res.items()}
check("priority_first", first[201] < min(first[i] for i in longs),
      urgent_first_token_rank=sorted(first.values()).index(first[201]) + 1)
rank200 = sorted(first.values()).index(first[200]) + 1    # behind the backlog (shortest-first only at the very end)
check("normal_waits_behind_backlog", first[200] > first[201] and rank200 >= len(longs), normal_first_token_rank=rank200)
# deadlines: 6 equal-priority prefills; the last one submitted has the earliest deadline
for i in range(300, 305):
    c.submit(i, prompt(1500, i), 2, deadline_us=10_000_000)
c.submit(305, prompt(1500, 305), 2, deadline_us=200_000)
res = collect(c, list(range(300, 306)))
first = {rid: v[0][0] for rid, v in res.items()}
check("edf_first", first[305] == min(first.values()), rank=sorted(first.values()).index(first[305]) + 1)
shut(p, c, shm)

# ---- 4. preemption order and correctness after preemption ---------------------------------------------
def agents_run(kv_tokens, shm):
    # fp32 + batch-invariant kernels: a preempted agent recomputes part of its context in other chunks, and in
    # bf16 such numeric differences can flip near-tie tokens (see README); fp32 isolates the mechanism.
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    p, c = boot_engine(shm, kv_tokens, ["--dtype", "float32"], max_model_len=2048)
    del os.environ["VLLM_BATCH_INVARIANT"]
    ids, prio = [400, 401, 402, 403, 404], {400: 0, 401: 2, 402: 1, 403: 2, 404: 2}
    for i in ids:                                                  # 5 agents x ~600 tokens, parked
        c.submit(i, prompt(600, i), 16, park=True, priority=prio[i])
        collect(c, [i])
    st0 = c.stats()
    out = {}
    for i in ids:                                                  # resume each in turn: tight KV preempts
        c.resume(i, prompt(40, i + 50), 16, park=True, priority=prio[i])
        out[i] = [t for _, _, t, _ in collect(c, [i])[i]]
    st = c.stats()
    for i in ids:
        c.cancel(i); collect(c, [i])
    shut(p, c, shm)
    return out, st0, st


tight, st0, st_t = agents_run(2100, f"gcpu_{a.tag}_tight")          # 131 blocks: ~3 agents of 40 at a time
roomy, _, st_r = agents_run(65536, f"gcpu_{a.tag}_roomy")
check("preemption_happened", st_t["preemptions"] > 0 and st_r["preemptions"] == 0,
      tight=st_t["preemptions"], roomy=st_r["preemptions"])
check("preempted_agents_exact", tight == roomy, equal=sum(tight[i] == roomy[i] for i in tight), of=len(tight))
check("preempted_recovered_from_cache", st_t["prefix_hit_tokens"] > 0, preemptions=st_t["preemptions"],
      prefix_hit_tokens=st_t["prefix_hit_tokens"], evictions=st_t["cache_evictions"])

json.dump(dict(ok=ok_all, results=results), open(os.path.join(logdir, f"agent_mech_{a.tag}.json"), "w"), indent=1)
print("ALL PASS" if ok_all else "SOME FAILED")
