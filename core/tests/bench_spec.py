"""Speculative decoding on realistic text tasks: gcpu (n-gram drafts proposed on the GPU) vs vLLM (its n-gram
proposer), the same token prompts, greedy, natural EOS, fixed concurrency.

    python tests/bench_spec.py --engine gcpu --model PATH --gpu 2,3,4,5 --tp 4 [--spec 4] --tag x
    python tests/bench_spec.py --engine vllm --model PATH --gpu 2,3,4,5 --tp 4 [--spec 4] --tag x

Workloads (chat template, thinking off):
  chat       open questions (little to copy from the prompt)
  summarize  key facts of a ~1,500-token technical document (some copying)
  edit       a small change to a ~800-token Python file, answered with the whole file (mostly copying)
Per workload and concurrency c: c streams, each sending its next request when the previous one finishes, until
the level's requests are done. Reports per-request decode speed (tokens after the first / their time), TTFT,
aggregate tokens/s, and the share of draft tokens accepted. gcpu's boot processes are SIGSTOPped throughout.
"""
import argparse
import asyncio
import json
import os
import signal
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GCPU = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

QUESTIONS = [
    "What is a GPU warp?", "Explain the KV cache of a transformer in two sentences.", "What causes the seasons on Earth?",
    "Give me a Python function that reverses a linked list.", "Why is the sky blue?", "Describe the water cycle step by step.",
    "What are the main differences between TCP and UDP?", "Explain recursion to a ten-year-old.",
    "What is the derivative of x^3 * sin(x)? Show the steps.", "Name five programming languages and one strength of each.",
    "How does a hash table handle collisions?", "Explain what a mutex is and when to use one.",
    "Write a short story about a robot learning to paint.", "What is the difference between a process and a thread?",
    "How does public-key cryptography work, in simple terms?", "Explain gradient descent with an analogy.",
    "What are the pros and cons of microservices?", "How do vaccines train the immune system?",
    "Explain the CAP theorem with an example.", "What is a closure in JavaScript? Give an example.",
    "Describe how a CPU cache hierarchy works.", "Why do we use virtual memory?",
    "Write a SQL query that finds the second highest salary in a table.", "Explain the difference between RAID 0, 1 and 5.",
    "What is the purpose of a load balancer?", "Explain Big-O notation with three examples.",
    "How does garbage collection work in Java?", "What is the role of mitochondria in a cell?",
    "Explain how DNS resolves a domain name.", "What is backpropagation?", "Explain eventual consistency.",
    "Give three tips for writing readable code and explain each.",
]
SUMMARIZE = ("Summarize the document above as a bulleted list of its key facts. Quote the important numbers and "
             "names exactly as they appear in the document.")
EDITS = [
    "Add a one-line docstring to every function and method that does not have one. Reply with the complete updated file only.",
    "Add Python type hints to every function signature. Reply with the complete updated file only.",
    "Rename every local variable called `c` to `client`. Reply with the complete updated file only.",
    "Add a comment above every `import` line saying what the module is used for. Reply with the complete updated file only.",
]


def build(tok, n_each, max_len):
    docs, codes = [], []
    for f in ["REPORT.md", "SIMPLIFY_PLAN.md", "core/README.md", "BORROW_FROM_LLMASM.md"]:
        path = os.path.join(GCPU, f)
        if os.path.exists(path):
            t = open(path).read()
            docs += [t[i:i + 6000] for i in range(0, len(t) - 6000, 6000)]
    for f in ["core/gcpu_core/text.py", "core/gcpu_core/rdma.py", "core/gcpu_core/engine.py", "core/gcpu_core/boot.py",
              "core/gcpu_core/adapters/common.py", "core/tests/smoke.py", "core/tests/rdma_latency.py"]:
        t = open(os.path.join(GCPU, f)).read()
        codes += [t[i:i + 3000] for i in range(0, len(t) - 1500, 3000)]

    def enc(msg):
        kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
        return tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, return_dict=False, **kw)

    out = {"chat": [enc(q) for q in QUESTIONS[:n_each]],
           "summarize": [enc(f"Document:\n\n{d}\n\n{SUMMARIZE}") for d in docs[:n_each]],
           "edit": [enc(f"File:\n```python\n{c}\n```\n\n{EDITS[i % len(EDITS)]}") for i, c in enumerate(codes[:n_each])]}
    return {k: [t for t in v if len(t) < max_len // 2] for k, v in out.items()}


def summarize(res, wall, stats=None):
    dec = [(r["n"] - 1) / (r["last"] - r["first"]) for r in res if r["n"] > 1 and r["last"] > r["first"]]
    ttft = [r["first"] - r["t0"] for r in res]
    n = sum(r["n"] for r in res)
    out = dict(requests=len(res), tokens=n, mean_tokens=round(n / len(res), 1), agg_tok_s=round(n / wall, 1),
               decode_tok_s_p50=round(statistics.median(dec), 1), decode_tok_s_mean=round(statistics.fmean(dec), 1),
               ttft_ms_p50=round(1e3 * statistics.median(ttft), 1))
    if stats:
        d, acc = stats.get("draft_tokens", 0), stats.get("accepted_tokens", 0)
        steps = stats.get("verify_steps", 0) + stats.get("decode_steps", 0) + stats.get("mixed_steps", 0)
        out.update(drafts=d, accepted=acc, acceptance=round(acc / d, 3) if d else None,
                   verify_steps=stats.get("verify_steps", 0), decode_steps=stats.get("decode_steps", 0),
                   tp_wait_us_per_step=round(stats.get("tp_wait_ns", 0) / 1e3 / max(steps, 1), 1),
                   sched_us_per_step=round(stats.get("sched_busy_ns", 0) / 1e3 / max(steps, 1), 1),
                   step_ms=round(stats.get("step_ns", 0) / 1e6 / max(steps, 1), 3),
                   draft_ms=round(stats.get("draft_ns", 0) / 1e6 / max(stats.get("verify_steps", 0), 1), 3))
    return out


# ---- gcpu ----------------------------------------------------------------------------------------------------
def run_gcpu(a, work):
    from gcpu_core import abi
    from smoke import boot, stop
    shm = f"gcpu_spec_{a.tag}"
    extra = ["--tp", str(a.tp), "--slots", "32", "--max-model-len", str(a.max_model_len),
             "--decode-buckets", "1,2,4,8,16,24,32", "--mixed-chunks", "256,512,1024,2048"]
    if a.spec and a.draft:
        extra += ["--spec-draft", a.draft, "--spec-k", str(a.spec)]
    elif a.spec:
        extra += ["--spec-ngram", str(a.spec), "--spec-n", a.spec_n]
    p, ready = boot(a.model, a.gpu, shm, extra + a.boot_extra.split(), os.path.join(a.logdir, f"spec_{a.tag}_boot.log"))
    pids = [p.pid] + ready.get("follower_pids", [])
    for q in pids:
        os.kill(q, signal.SIGSTOP)
    time.sleep(0.2)
    c = abi.Client(shm)
    rid = [1]
    out = dict(engine="gcpu", boot=ready, levels=[])

    def level(reqs, conc):
        pend, live, res = list(reqs), {}, []
        st0 = c.stats()
        t_start = time.perf_counter()
        while pend or live:
            while pend and len(live) < conc:
                r = pend.pop(0)
                rid[0] += 1
                c.submit(rid[0], r, a.max_new, eos=a.eos)
                live[rid[0]] = dict(t0=time.perf_counter(), first=None, last=None, n=0)
            recs = c.poll()
            now = time.perf_counter()
            for q, idx, tok, fl in recs:
                L = live.get(q)
                if L is None:
                    continue
                if L["first"] is None:
                    L["first"] = now
                L["n"] += 1; L["last"] = now
                if fl & abi.TOK_FINAL:
                    res.append(live.pop(q))
            if not recs:
                time.sleep(0.0001)
        wall = time.perf_counter() - t_start
        st1 = c.stats()
        return summarize(res, wall, {k: st1[k] - st0[k] for k in st1})

    try:
        level(work["chat"][:2], 1)                        # warm-up
        for wl, reqs in work.items():
            for conc in a.levels:
                r = level(reqs[:a.per_level * conc], conc)
                r.update(workload=wl, concurrency=conc)
                out["levels"].append(r)
                print(json.dumps(r), flush=True)
        out["states"] = [open(f"/proc/{q}/stat").read().rsplit(")", 1)[1].split()[0] for q in pids]
    finally:
        c.close()
        for q in pids:
            os.kill(q, signal.SIGCONT)
        stop(p, shm)
    return out


# ---- vLLM ----------------------------------------------------------------------------------------------------
def run_vllm(a, work):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, max_num_seqs=32, seed=0,
              tensor_parallel_size=a.tp, gpu_memory_utilization=a.gpu_mem, disable_log_stats=True)
    if a.spec and a.draft:
        kw["speculative_config"] = {"method": "eagle3", "model": a.draft, "num_speculative_tokens": a.spec}
    elif a.spec:
        lo, hi = (int(x) for x in a.spec_n.split(","))
        kw["speculative_config"] = {"method": "ngram", "num_speculative_tokens": a.spec, "prompt_lookup_min": lo,
                                    "prompt_lookup_max": hi}
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**kw))
    out = dict(engine="vllm", levels=[])
    n = [0]

    async def one(r, sem, res):
        async with sem:
            sp = SamplingParams(temperature=0.0, max_tokens=a.max_new, stop_token_ids=a.eos, detokenize=False,
                                output_kind=RequestOutputKind.DELTA)
            L = dict(t0=time.perf_counter(), first=None, last=None, n=0)
            n[0] += 1
            async for o in llm.generate(TokensPrompt(prompt_token_ids=list(r)), sp, f"q{n[0]}"):
                now = time.perf_counter()
                k = len(o.outputs[0].token_ids)
                if k:
                    if L["first"] is None:
                        L["first"] = now
                    L["n"] += k; L["last"] = now
            res.append(L)

    async def level(reqs, conc):
        sem, res = asyncio.Semaphore(conc), []
        t0 = time.perf_counter()
        await asyncio.gather(*(one(r, sem, res) for r in reqs))
        return summarize(res, time.perf_counter() - t0)

    async def main():
        await level(work["chat"][:2], 1)
        for wl, reqs in work.items():
            for conc in a.levels:
                r = await level(reqs[:a.per_level * conc], conc)
                r.update(workload=wl, concurrency=conc)
                out["levels"].append(r)
                print(json.dumps(r), flush=True)

    try:
        asyncio.run(main())
    finally:
        llm.shutdown()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gcpu", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="2,3,4,5")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--spec", type=int, default=0, help="draft tokens per step (0 = no speculation)")
    ap.add_argument("--spec-n", default="2,4")
    ap.add_argument("--draft", default=None, help="EAGLE-3 draft model (instead of n-gram drafts)")
    ap.add_argument("--levels", default="1,4,16")
    ap.add_argument("--per-level", type=int, default=2, help="requests per stream at each level")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--boot-extra", default="")
    ap.add_argument("--tag", default="spec")
    a = ap.parse_args()
    a.levels = [int(x) for x in a.levels.split(",")]
    a.logdir = os.path.join(GCPU, "logs", os.environ.get("GCPU_LOGDIR", "qwen32b"))
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(a.model)
    e = GenerationConfig.from_pretrained(a.model).eos_token_id
    a.eos = [e] if isinstance(e, int) else list(e)
    work = build(tok, 32, a.max_model_len)
    print(json.dumps({k: [len(v), round(statistics.fmean(len(t) for t in v))] for k, v in work.items()}), flush=True)
    if a.engine == "vllm":
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
        out = run_vllm(a, work)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        out = run_gcpu(a, work)
    out.update(model=a.model, tp=a.tp, spec=a.spec, spec_n=a.spec_n, max_new=a.max_new)
    json.dump(out, open(os.path.join(a.logdir, f"spec_{a.tag}_{a.engine}.json"), "w"), indent=1)
