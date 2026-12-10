"""Throughput: gcpu (vLLM adapter, boot process frozen) vs vLLM's own engine, same GPU model and weights.

    python bench_throughput.py --engine gcpu|vllm --model PATH --gpu 2 [--batches 1,8,16,32,64] [--prompt-len 128] [--gen-len 256]

Workload per batch size B: B requests submitted at once, random prompt tokens of --prompt-len, exactly --gen-len
output tokens each (EOS ignored), greedy. Reports end-to-end output tok/s (first submit -> last token), steady
decode tok/s (after every request has its first token), TTFT, and host CPU seconds used by the engine's own
processes during the measured runs (gcpu: the boot process, SIGSTOPped; vLLM: the LLM process + EngineCore).
vLLM runs with its defaults (torch.compile + its own CUDA graphs, chunked prefill); detokenization is off for both.
"""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def make_prompts(B, P, seed):
    rnd = random.Random(seed)
    return [[rnd.randrange(1000, 30000) for _ in range(P)] for _ in range(B)]


def proc_cpu_s(pid):
    """CPU seconds (user + system) of a process and all its descendants."""
    import psutil
    try:
        p = psutil.Process(pid)
        procs = [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0.0
    tot = 0.0
    for q in procs:
        try:
            t = q.cpu_times()
            tot += t.user + t.system
        except psutil.NoSuchProcess:
            pass
    return tot


def summarize(B, G, t0, firsts, lasts):
    t_end = max(lasts)
    t_all_first = max(firsts)
    steady_tokens = sum(G - 1 for _ in range(B))   # tokens produced after each request's first one
    return dict(batch=B, e2e_tok_s=round(B * G / (t_end - t0), 1),
                steady_decode_tok_s=round(steady_tokens / max(t_end - t_all_first, 1e-9), 1) if B > 0 else None,
                ttft_ms_p50=round(1000 * sorted(f - t0 for f in firsts)[B // 2], 1),
                ttft_ms_max=round(1000 * (t_all_first - t0), 1), wall_s=round(t_end - t0, 3))


def run_gcpu(a, batches):
    from smoke import boot, stop
    from gcpu_core import abi
    dec = "1,2,4,8,16,24,32,40,48,56,64"
    shm = f"gcpu_bench_{a.tag}"
    p, ready = boot(a.model, a.gpu, shm, ["--adapter", a.adapter, "--dtype", a.dtype, "--slots", str(max(batches)),
                                          "--max-model-len", str(a.max_model_len), "--decode-buckets", dec,
                                          "--mixed-chunks", a.mixed_chunks, "--tp", str(a.tp)]
                    + (["--no-prefix-cache"] if a.no_prefix_cache else []) + (a.boot_extra.split() if a.boot_extra else []),
                    os.path.join(a.logdir, f"bench_{a.tag}_gcpu_boot.log"))
    pids = [p.pid] + ready.get("follower_pids", [])
    for q in pids:
        os.kill(q, signal.SIGSTOP)                       # nothing of the engine's host code can run from here on
    c = abi.Client(shm)
    res = []
    try:
        for rep, B in [("warmup", max(batches))] + [("run", b) for b in batches]:
            prompts = make_prompts(B, a.prompt_len, seed=B)
            cpu0 = sum(proc_cpu_s(q) for q in pids)
            base = 1_000_000 * (len(res) + 1) + (500_000 if rep == "warmup" else 0)
            t0 = time.perf_counter()
            for i, pr in enumerate(prompts):
                c.submit(base + i, pr, a.gen_len, eos=[])
            firsts, lasts, n = {}, {}, {}
            while len(lasts) < B:
                recs = c.poll()
                now = time.perf_counter()
                for rid, idx, tok, fl in recs:
                    firsts.setdefault(rid, now)
                    n[rid] = n.get(rid, 0) + 1
                    if fl & abi.TOK_FINAL:
                        lasts[rid] = now
                if not recs:
                    time.sleep(0.0002)
            assert all(v == a.gen_len for v in n.values()), n
            if rep == "run":
                r = summarize(B, a.gen_len, t0, list(firsts.values()), list(lasts.values()))
                r["engine_host_cpu_s"] = round(sum(proc_cpu_s(q) for q in pids) - cpu0, 3)
                r["boot_state"] = "".join(open(f"/proc/{q}/stat").read().rsplit(")", 1)[1].split()[0] for q in pids)
                res.append(r)
                print(json.dumps(r), flush=True)
        stats = c.stats()
    finally:
        c.close()
        for q in pids:
            os.kill(q, signal.SIGCONT)
        stop(p, shm)
    return dict(engine="gcpu", boot=ready, results=res, engine_stats=stats)


def run_vllm(a, batches):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = {}
    if os.path.isdir(os.path.join(a.model, "tokenizer-compat")):      # Qwen4 config view (see QWEN4_PLAN.md)
        kw = dict(tokenizer=os.path.join(a.model, "tokenizer-compat"), limit_mm_per_prompt={"image": 0, "video": 0})
    if a.vllm_mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.vllm_mtp}
    llm = LLM(model=a.model, dtype=a.dtype, max_model_len=a.max_model_len, max_num_seqs=max(batches),
              enable_prefix_caching=False, seed=0, gpu_memory_utilization=a.gpu_mem, tensor_parallel_size=a.tp, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=a.gen_len, ignore_eos=True, detokenize=False)
    res = []
    for rep, B in [("warmup", max(batches))] + [("run", b) for b in batches]:
        prompts = [TokensPrompt(prompt_token_ids=t) for t in make_prompts(B, a.prompt_len, seed=B)]
        if rep == "run":   # prefill alone (one output token each): time until the whole batch has its first token
            tp = time.perf_counter()
            llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False),
                         use_tqdm=False)
            t_prefill = time.perf_counter() - tp
        cpu0 = proc_cpu_s(os.getpid())
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        t1 = time.perf_counter()
        assert all(len(o.outputs[0].token_ids) == a.gen_len for o in outs)
        if rep == "run":
            r = dict(batch=B, e2e_tok_s=round(B * a.gen_len / (t1 - t0), 1), wall_s=round(t1 - t0, 3),
                     engine_host_cpu_s=round(proc_cpu_s(os.getpid()) - cpu0, 3),
                     ttft_ms_max=round(1000 * t_prefill, 1),   # separate prefill-only run of the same batch
                     steady_decode_tok_s=round(B * (a.gen_len - 1) / max(t1 - t0 - t_prefill, 1e-9), 1))
            res.append(r)
            print(json.dumps(r), flush=True)
    return dict(engine="vllm", results=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gcpu", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batches", default="1,8,16,32,64")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--mixed-chunks", default="128,256,512,1024,2048,4096,8192",
                    help="gcpu mixed graphs; the largest is the per-step token budget (vLLM offline uses 8192 here)")
    ap.add_argument("--tag", default="bench")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (--gpu then lists that many GPUs)")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--boot-extra", default="", help="extra gcpu boot arguments")
    ap.add_argument("--adapter", default="vllm", help="gcpu adapter: vllm, or vllm32 (hybrid models, vLLM 0.32)")
    ap.add_argument("--vllm-mtp", type=int, default=0, help="vLLM: MTP speculation with this many tokens")
    ap.add_argument("--no-prefix-cache", action="store_true", help="gcpu: no prefix cache (vLLM runs without one here)")
    a = ap.parse_args()
    a.logdir = os.path.join(ROOT, "..", "logs", os.environ.get("GCPU_LOGDIR", "step4"))
    os.makedirs(a.logdir, exist_ok=True)
    batches = [int(x) for x in a.batches.split(",")]
    if a.engine == "vllm":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        out = run_vllm(a, batches)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""             # the gcpu client side needs no GPU
        out = run_gcpu(a, batches)
    out.update(model=a.model, dtype=a.dtype, prompt_len=a.prompt_len, gen_len=a.gen_len)
    json.dump(out, open(os.path.join(a.logdir, f"{a.tag}_{a.engine}.json"), "w"), indent=1)
