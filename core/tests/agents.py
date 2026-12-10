"""Agent workload: gcpu's own PFM26 mixed-agent corpus, run against gcpu (park/resume) or vLLM (AsyncLLM).

    python tests/agents.py --engine gcpu|vllm --model PATH --gpu 2 [--cases 8x2048,16x8192,8x15900,32x4096]
                           [--repetitions 2] [--turns 3] [--decode 64] [--kv-blocks 24576] [--tag NAME]

The workload is the one gcpu's PFM23/25/26 benchmarks used (tools/benchmark_pfm20_agentic_splice.py
build_workload): per case, ACTORS agents with CONTEXT-token prompts (BOS + repeated engineering-agent text with
the actor's id); a base turn of one token; then TURNS tool turns. In each turn every agent gets a tool result of
31/63/127 tokens after a random 1-500 ms tool latency and generates DECODE tokens (greedy, EOS ignored). Agents
are served in waves of 8 ordered by tool latency; a wave's results are submitted when due and the next wave starts
when the whole wave has finished. Each case runs REPETITIONS times with identical inputs.

Difference from the original harness: there, vLLM was stepped by the harness thread, which slept until each
later arrival of a wave before stepping, so early arrivals waited. Here both engines run on their own while the
client waits: gcpu on the GPU, vLLM as AsyncLLM (vllm serve's engine: EngineCore in its own process).

gcpu: an agent is one request. The base turn is submit(prompt, park=True); a tool turn is resume(tool tokens) on
the parked request, so its KV stays on the GPU; the case ends with cancel(). vLLM: each turn is a new request with
the full history (prompt + outputs + tool results) and automatic prefix caching, the usual way to serve agents.

Metrics (as the PFM reports): resume TTFT (tool result available -> first token seen by the client), ITL,
aggregate throughput = generated tokens / inference time (base + each wave from its first arrival to its end),
complete workflow time (including tool latencies), host CPU of the engine's processes, and outputs per agent.
"""
import argparse
import asyncio
import json
import math
import os
import random
import signal
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

BASE_TEXT = ("You are an engineering agent investigating a production incident. "
             "Preserve relevant evidence, reason about constraints, and continue from "
             "tool results without discarding the established conversation. ")
TOOL_TEXT = ("Tool result: the retrieval service returned logs, source fragments, and "
             "structured metadata. Reconcile this evidence with the active plan and "
             "select the next concrete action. ")


# ---- the PFM workload (same construction and seeds as gcpu's benchmark) --------------------------------
def exact_tokens(tok, text, length, bos):
    body = tok(text, add_special_tokens=False).input_ids
    prefix = [tok.bos_token_id] if bos and tok.bos_token_id is not None else []
    req = length - len(prefix)
    return prefix + (body * math.ceil(req / len(body)))[:req]


def build_workload(tok, actors, context, turns, min_ms=1.0, max_ms=500.0, deadline_ms=250.0, seed_salt=0):
    name = f"agents_{actors}_context_{context}"
    prompts = [exact_tokens(tok, BASE_TEXT + f"Case {name}; actor {a}; ", context, bos=True) for a in range(1, actors + 1)]
    rng = random.Random(0x50464D20 ^ actors ^ context ^ seed_salt)
    lengths = (31, 63, 127)
    tools, delays, deadlines = [], [], []
    for t in range(turns):
        tools.append([exact_tokens(tok, TOOL_TEXT + f"Case {name}; turn {t}; actor {a}; record_id={a * 1009 + t * 65537}.",
                                   lengths[(a + t) % 3], bos=False) for a in range(1, actors + 1)])
        delays.append([rng.uniform(min_ms, max_ms) for _ in range(actors)])
        deadlines.append([deadline_ms * (0.75 + 0.25 * ((a + t) % 3)) for a in range(1, actors + 1)])
    return dict(name=name, actors=actors, context=context, prompts=prompts, tools=tools, delays=delays,
                deadlines=deadlines)


def waves(wl, turn, size):
    order = sorted(range(wl["actors"]), key=lambda a: (wl["delays"][turn][a], a))
    return [order[i:i + size] for i in range(0, len(order), size)]


def summarize(v):
    if not v:
        return None
    s = sorted(v)
    rank = lambda f: s[max(0, math.ceil(f * len(s)) - 1)]  # noqa: E731  nearest rank, as the PFM reports
    return dict(count=len(s), p50=statistics.median(s), mean=statistics.fmean(s), p95=rank(0.95), p99=rank(0.99),
                max=s[-1])


def proc_cpu_s(pids):
    import psutil
    tot = 0.0
    for pid in pids:
        try:
            p = psutil.Process(pid)
            for q in [p] + p.children(recursive=True):
                try:
                    t = q.cpu_times(); tot += t.user + t.system
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass
    return tot


# ---- engines ----------------------------------------------------------------------------------------------
class GcpuEngine:
    """Client of a booted gcpu engine (this process needs no CUDA). A poller thread reads the token ring and
    timestamps each record when it is first seen."""

    def __init__(self, shm, boot_pid, rdma_pid=None):
        from gcpu_core import abi
        if rdma_pid:                                     # over the NIC: one-sided RDMA through gcpu-rdma
            from gcpu_core.rdma import RdmaClient
            self.c = RdmaClient.from_endpoint(f"/dev/shm/{shm}.rdma")
        else:
            self.c = abi.Client(shm)
        self.abi, self.boot_pid, self.rdma_pid = abi, boot_pid, rdma_pid
        self.waiters, self.lock, self.stop = {}, threading.Lock(), False
        self.loop = asyncio.get_running_loop()
        self.th = threading.Thread(target=self._poll, daemon=True)
        self.th.start()

    def _poll(self):
        while not self.stop:
            recs = self.c.poll()
            if not recs:
                time.sleep(0.00005)
                continue
            now = time.perf_counter()
            with self.lock:
                for rid, idx, tok, fl in recs:
                    w = self.waiters.get(rid)
                    if w is not None:
                        w["recs"].append((now, idx, tok, fl))
                        if fl & self.abi.TOK_FINAL:
                            self.loop.call_soon_threadsafe(w["done"].set)

    async def turn(self, key, prompt_or_tools, history, max_new, first, deadline_ms):
        rid = key
        w = dict(recs=[], done=asyncio.Event())
        with self.lock:
            self.waiters[rid] = w
        kw = dict(park=True, eos=[], deadline_us=int(deadline_ms * 1000))
        if first:
            self.c.submit(rid, prompt_or_tools, max_new, **kw)
        else:
            self.c.resume(rid, prompt_or_tools, max_new, **kw)
        await w["done"].wait()
        with self.lock:
            del self.waiters[rid]
        recs = w["recs"]
        bad = [r for r in recs if r[3] & (self.abi.TOK_CANCELLED | self.abi.TOK_REJECTED)]
        if bad:
            raise RuntimeError(f"request {rid}: {bad[0]}")
        if [r[1] for r in recs] != list(range(len(recs))):
            raise RuntimeError(f"request {rid}: token indices out of order")
        return [r[2] for r in recs], [r[0] for r in recs]

    async def close(self, key):
        w = dict(recs=[], done=asyncio.Event())
        with self.lock:
            self.waiters[key] = w
        self.c.cancel(key)
        await w["done"].wait()
        with self.lock:
            del self.waiters[key]

    def cpu_pids(self):
        return [self.boot_pid] + ([self.rdma_pid] if self.rdma_pid else [])

    def stats(self):
        return self.c.stats()

    def shutdown(self):
        self.stop = True
        self.th.join()
        self.c.close()


class VllmEngine:
    """vLLM's AsyncLLM (the engine behind `vllm serve`, without HTTP): EngineCore runs in its own process.
    Each turn is a new request with the whole history; automatic prefix caching reuses cached blocks."""

    def __init__(self, a):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        kw = dict(model=a.model, dtype=a.dtype, max_model_len=a.max_model_len, max_num_seqs=a.max_seqs,
                  max_num_batched_tokens=a.max_batched_tokens, enable_prefix_caching=True, seed=0,
                  gpu_memory_utilization=a.gpu_mem_util, disable_log_stats=True)
        if a.kv_blocks:
            kw["num_gpu_blocks_override"] = a.kv_blocks
        if os.environ.get("VLLM_BATCH_INVARIANT") == "1":
            kw["attention_backend"] = "FLASH_ATTN" if a.dtype in ("bfloat16", "float16") else "TRITON_ATTN"
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        self.SP, self.DELTA = SamplingParams, RequestOutputKind.DELTA

    async def turn(self, key, prompt_or_tools, history, max_new, first, deadline_ms):
        from vllm.inputs import TokensPrompt
        sp = self.SP(temperature=0.0, max_tokens=max_new, ignore_eos=True, detokenize=False, output_kind=self.DELTA)
        toks, times = [], []
        self._n = getattr(self, "_n", 0) + 1
        async for out in self.llm.generate(TokensPrompt(prompt_token_ids=list(history)), sp, f"r{key}-{self._n}"):
            now = time.perf_counter()
            new = out.outputs[0].token_ids
            toks.extend(new); times.extend([now] * len(new))
        return toks, times

    async def close(self, key):
        return None

    def cpu_pids(self):
        import psutil
        return [p.pid for p in psutil.Process(os.getpid()).children(recursive=True)]

    def stats(self):
        return {}

    def shutdown(self):
        self.llm.shutdown()


# ---- one case x repetition -----------------------------------------------------------------------------
async def run_case(eng, wl, rep, case_idx, a):
    A = wl["actors"]
    key = lambda actor: (case_idx << 40) | (rep << 32) | (actor + 1)  # noqa: E731
    hist = [list(p) for p in wl["prompts"]]
    gen = [[] for _ in range(A)]
    samples, itl = [], []
    t_wf = time.perf_counter()
    # base turn: every agent reads its context and produces one token
    t0 = time.perf_counter()
    res = await asyncio.gather(*[eng.turn(key(i), wl["prompts"][i], hist[i], 1, True, 0) for i in range(A)])
    base_s = time.perf_counter() - t0
    infer_s = base_s
    for i, (toks, _) in enumerate(res):
        gen[i] += toks; hist[i] += toks
    for turn in range(a.turns):
        t_turn = time.perf_counter()
        for w_idx, wave in enumerate(waves(wl, turn, a.wave_size)):
            tasks, arrivals = [], {}
            for i in wave:
                due = t_turn + wl["delays"][turn][i] / 1000
                if due > time.perf_counter():
                    await asyncio.sleep(due - time.perf_counter())
                tools = wl["tools"][turn][i]
                hist[i] += tools
                arrivals[i] = time.perf_counter()
                tasks.append(asyncio.ensure_future(
                    eng.turn(key(i), tools, list(hist[i]), a.decode, False, wl["deadlines"][turn][i])))
            t_w0 = min(arrivals.values())
            res = await asyncio.gather(*tasks)
            infer_s += time.perf_counter() - t_w0
            for i, (toks, times) in zip(wave, res):
                if len(toks) != a.decode:
                    raise RuntimeError(f"actor {i} turn {turn}: {len(toks)} tokens")
                gen[i] += toks; hist[i] += toks
                itl += [(y - x) * 1000 for x, y in zip(times, times[1:])]
                samples.append(dict(turn=turn, wave=w_idx, actor=i, resume_ttft_ms=(times[0] - arrivals[i]) * 1000,
                                    context=len(hist[i]) - a.decode, tool_ms=wl["delays"][turn][i],
                                    deadline_ms=wl["deadlines"][turn][i]))
    await asyncio.gather(*[eng.close(key(i)) for i in range(A)])
    wf_s = time.perf_counter() - t_wf
    total = sum(len(g) for g in gen)
    ttft = [s["resume_ttft_ms"] for s in samples]
    return dict(name=f"{wl['name']}-repeat-{rep}", base_case=wl["name"], repetition=rep, actors=A,
                context=wl["context"], generated_tokens=total, base_ms=base_s * 1000, inference_s=infer_s,
                aggregate_tps=total / infer_s, workflow_s=wf_s, workflow_tps=total / wf_s,
                resume_ttft_ms=summarize(ttft), itl_ms=summarize(itl), deadline_misses=sum(
                    s["resume_ttft_ms"] > s["deadline_ms"] for s in samples),
                outputs=gen, samples=samples, itl_raw=itl)


async def main_async(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    cases = [tuple(int(x) for x in c.lower().split("x")) for c in a.cases.split(",")]
    wls = [build_workload(tok, A, C, a.turns, seed_salt=a.seed) for A, C in cases]
    boot_p, ready, rdma_p = None, None, None
    if a.engine == "gcpu":
        from smoke import boot
        shm = f"gcpu_agents_{a.tag}"
        dec = ",".join(str(b) for b in [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64] if b <= a.max_seqs)
        extra = ["--adapter", "vllm", "--dtype", a.dtype, "--slots", str(a.max_seqs), "--max-model-len",
                 str(a.max_model_len), "--decode-buckets", dec, "--mixed-chunks", a.mixed_chunks]
        if a.kv_blocks:
            extra += ["--kv-tokens", str(a.kv_blocks * 16)]
        if a.no_prefix_cache:
            extra += ["--no-prefix-cache"]
        extra += ["--coalesce-us", str(a.coalesce_us)]
        boot_p, ready = boot(a.model, a.gpu, shm, extra, os.path.join(a.logdir, f"agents_{a.tag}_gcpu_boot.log"))
        print(json.dumps(ready), flush=True)
        if a.transport == "rdma":
            from smoke import start_rdma
            rdma_p, rready = start_rdma(shm, os.path.join(a.logdir, f"agents_{a.tag}_gcpu_rdma.log"), boot_p=boot_p)
            ready = dict(ready, rdma=rready)
            print(json.dumps(rready), flush=True)
        eng = GcpuEngine(shm, boot_p.pid, rdma_p.pid if rdma_p else None)
        if not a.no_freeze:                              # from here on no host code of the engine can run
            for pid in eng.cpu_pids():
                os.kill(pid, signal.SIGSTOP)
    else:
        eng = VllmEngine(a)
    out = dict(engine=a.engine, model=a.model, dtype=a.dtype, boot=ready, config=vars(a), cases=[])
    try:
        if a.warmup:                                     # untimed: compile paths, first allocations
            wl = build_workload(tok, 4, 512, 1, seed_salt=0xBEEF)
            await run_case(eng, wl, 9, 63, argparse.Namespace(**{**vars(a), "turns": 1}))
        cpu0 = proc_cpu_s(eng.cpu_pids())
        own0 = time.process_time()
        for ci, wl in enumerate(wls):
            for rep in range(1, a.repetitions + 1):
                r = await run_case(eng, wl, rep, ci, a)
                print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                                  if k not in ("outputs", "samples", "itl_raw", "resume_ttft_ms", "itl_ms")}
                                 | {"ttft_p50": round(r["resume_ttft_ms"]["p50"], 1),
                                    "ttft_p95": round(r["resume_ttft_ms"]["p95"], 1),
                                    "itl_p50": round(r["itl_ms"]["p50"], 2)}), flush=True)
                out["cases"].append(r)
        out["engine_host_cpu_s"] = round(proc_cpu_s(eng.cpu_pids()) - cpu0, 3)
        out["client_process_cpu_s"] = round(time.process_time() - own0, 3)
        out["engine_stats"] = eng.stats()
        if boot_p is not None:
            out["boot_state"] = open(f"/proc/{boot_p.pid}/stat").read().rsplit(")", 1)[1].split()[0]
            if rdma_p is not None:
                out["rdma_state"] = open(f"/proc/{rdma_p.pid}/stat").read().rsplit(")", 1)[1].split()[0]
                out["rdma_counters"] = eng.c.counters()
    finally:
        if boot_p is not None:
            for pid in eng.cpu_pids():
                os.kill(pid, signal.SIGCONT)
        eng.shutdown()
        if boot_p is not None:
            from smoke import stop
            stop(boot_p, f"gcpu_agents_{a.tag}")
            if rdma_p is not None:
                rdma_p.wait(timeout=30)
    C = out["cases"]
    tot, inf, wf = sum(c["generated_tokens"] for c in C), sum(c["inference_s"] for c in C), sum(c["workflow_s"] for c in C)
    out["overall"] = dict(generated_tokens=tot, weighted_tps=tot / inf, inference_s=inf, workflow_s=wf,
                          resume_ttft_ms=summarize([s["resume_ttft_ms"] for c in C for s in c["samples"]]),
                          itl_ms=summarize([x for c in C for x in c["itl_raw"]]),
                          deadline_misses=sum(c["deadline_misses"] for c in C),
                          resumes=sum(len(c["samples"]) for c in C))
    for c in C:
        del c["itl_raw"]
    print(json.dumps({k: out[k] for k in ("overall", "engine_host_cpu_s", "client_process_cpu_s")}), flush=True)
    path = os.path.join(a.logdir, f"agents_{a.tag}_{a.engine}.json")
    json.dump(out, open(path, "w"))
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gcpu", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--cases", default="8x2048,16x8192,8x15900,32x4096")
    ap.add_argument("--repetitions", type=int, default=2)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--wave-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--max-batched-tokens", type=int, default=8192, help="vLLM token budget per step")
    ap.add_argument("--mixed-chunks", default="32,64,96,128,160,192,256,320,384,448,512,640,768,896,1024,1280,1536,2048,3072,4096,6144,8192",
                    help="gcpu mixed graphs; the largest is the per-step token budget")
    ap.add_argument("--kv-blocks", type=int, default=0, help="KV blocks of 16 tokens for both engines (0: default)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.9)
    ap.add_argument("--no-prefix-cache", action="store_true", help="gcpu: disable its prefix cache")
    ap.add_argument("--no-freeze", action="store_true", help="gcpu: do not SIGSTOP the boot process")
    ap.add_argument("--transport", choices=["shm", "rdma"], default="shm",
                    help="gcpu: the client reaches the engine through /dev/shm or over the NIC (gcpu-rdma)")
    ap.add_argument("--coalesce-us", type=int, default=1000, help="gcpu: arrival coalescing window of an idle engine")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tag", default="pfm26")
    ap.add_argument("--logdir", default=os.path.join(ROOT, "..", "logs", "step3"))
    a = ap.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    if a.engine == "vllm":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    asyncio.run(main_async(a))
