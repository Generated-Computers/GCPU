"""Acceptance test for gcpu-core: tokens vs the library's own generate, freeze test, concurrency.

    python acceptance.py --model PATH --adapter vllm --dtype bfloat16 --batch-invariant --gpu 2 --tag qwen06

1. Reference tokens from the library's own greedy generate in a separate process: vLLM's LLM.generate
   (--ref vllm, all requests at once) or HF generate (--ref hf, batch 1).
2. Boot the engine (boot.py) and wait for READY.
3. Freeze: SIGSTOP the boot process. From here on no engine host code can run.
4. K client processes (no CUDA) submit all requests with staggered arrivals and read tokens; client 0
   also cancels a request mid-generation and sends a corrupt record.
5. The boot process stays stopped ('T') with unchanged CPU time for the whole run.
6. Compare tokens per request with the reference; resume the boot process and stop the engine.
"""
import argparse
import hashlib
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
from gcpu_core import abi  # noqa: E402
from smoke import boot  # noqa: E402

PY = sys.executable
QUESTIONS = [
    "What is a GPU warp?", "Write a haiku about rain.", "List three prime numbers and explain why they are prime.",
    "Explain the KV cache of a transformer in two sentences.", "Write a short story about a robot learning to paint.",
    "What causes the seasons on Earth?", "Give me a Python function that reverses a linked list.",
    "Translate 'good morning, how are you?' into French, German and Spanish.", "Why is the sky blue?",
    "Describe the water cycle step by step.", "What are the main differences between TCP and UDP?",
    "Write a limerick about a cat who loves cheese.", "Explain recursion to a ten-year-old.",
    "Summarize the plot of Romeo and Juliet in one paragraph.", "What is the derivative of x^3 * sin(x)?",
    "Name five programming languages and one strength of each.",
]


def proc_stat(pid):
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return parts[0], int(parts[11]) + int(parts[12])          # state, utime + stime (clock ticks)


def build_requests(tok, eos, n, max_model_len, seed=0):
    rnd = random.Random(seed)
    # any long text will do, but one that is never edited: runs can only be compared if their prompts are the same
    text = open(os.path.join(ROOT, "..", "LICENSE")).read()
    has_chat = getattr(tok, "chat_template", None) is not None

    def enc(msg):
        if has_chat:
            kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
            ids = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, **kw)
            return list(ids["input_ids"] if hasattr(ids, "keys") else ids)     # transformers >= 5 returns a dict
        return tok(msg).input_ids

    reqs = []
    for i in range(n):
        if i % 5 == 4:                                          # long prompt: several prefill chunks
            start = rnd.randrange(0, len(text) - 4000)
            body = text[start: start + rnd.choice([800, 1600, 2400, 3200])]
            msg = "Summarize the following notes in three bullet points:\n\n" + body
        else:
            msg = QUESTIONS[i % len(QUESTIONS)]
        ids = enc(msg)
        mx = rnd.choice([8, 32, 64, 128, 200, 256])
        mx = min(mx, max_model_len + 1 - len(ids))
        reqs.append({"id": i + 1, "tokens": ids, "max_new": mx, "eos": eos,
                     "delay_s": 0.0 if i % 2 == 0 else round(rnd.uniform(0.0, 2.0), 3)})
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--adapter", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--ref", default=None, choices=["vllm", "hf"], help="reference engine (default: the adapter's)")
    ap.add_argument("--batch-invariant", action="store_true", help="VLLM_BATCH_INVARIANT=1 for reference and engine")
    ap.add_argument("--ref-gpu", default=None, help="GPU for the reference (default: --gpu)")
    ap.add_argument("--ref-max-num-seqs", type=int, default=1,
                    help="vllm reference batch limit: 1 = each request on its own (the per-request ground truth)")
    ap.add_argument("--logdir", default="step2")
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--nreq", type=int, default=64)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--decode-buckets", default="1,2,4,8,16,24,32")
    ap.add_argument("--mixed-chunks", default="128,512,2048")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel: --gpu (and --ref-gpu) list that many GPUs")
    ap.add_argument("--max-prompt-tokens", type=int, default=None, help="drop requests with longer prompts")
    ap.add_argument("--boot-extra", default="", help="extra gcpu boot arguments, e.g. '--spec-ngram 4'")
    ap.add_argument("--transport", choices=["shm", "rdma"], default="shm",
                    help="clients reach the engine through /dev/shm or over the NIC (gcpu-rdma, also SIGSTOPped)")
    a = ap.parse_args()
    a.ref = a.ref or a.adapter
    from transformers import AutoTokenizer, GenerationConfig
    logs = os.path.join(ROOT, "..", "logs", a.logdir)
    os.makedirs(logs, exist_ok=True)
    P = lambda name: os.path.join(logs, f"{a.tag}_{name}")  # noqa: E731

    tok = AutoTokenizer.from_pretrained(a.model)
    try:
        e = GenerationConfig.from_pretrained(a.model).eos_token_id
    except Exception:
        e = tok.eos_token_id
    eos = [e] if isinstance(e, int) else list(e or [])
    reqs = build_requests(tok, eos, a.nreq, a.max_model_len)
    if a.max_prompt_tokens:
        reqs = [r for r in reqs if len(r["tokens"]) <= a.max_prompt_tokens]
    json.dump(reqs, open(P("reqs.json"), "w"))
    key_parts = (["deterministic compile"] if a.batch_invariant else []) + [a.model, a.dtype, reqs] + ([a.ref, a.batch_invariant, a.max_model_len, a.ref_max_num_seqs] if a.ref != "hf" else [])
    if a.tp > 1:
        key_parts.append(["tp", a.tp])
    key = hashlib.sha1(json.dumps(key_parts).encode()).hexdigest()[:12]
    ref_path = os.path.join(logs, f"ref_{a.ref}_{key}.json")
    base_env = dict(os.environ, PYTHONPATH=ROOT)
    if a.batch_invariant:
        base_env["VLLM_BATCH_INVARIANT"] = "1"
        # The reference and the engine compile the model separately. By default the compiler times several matmul kernels
        # and keeps the fastest; those round differently, so two compilations can give different tokens, even for the same
        # engine. Choose without timing, and keep these builds apart from caches that were tuned. (Not for older vLLM: its
        # PyTorch raises an error in this mode.)
        from importlib.metadata import version
        if tuple(int(x) for x in version("vllm").split("+")[0].split(".")[:2] if x.isdigit()) >= (0, 32):
            base_env.update(TORCHINDUCTOR_DETERMINISTIC="1", VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE="0")
            for k in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR"):
                base_env[k] = os.path.join(os.path.abspath(logs), "compile_cache", k.lower())
    env_ref = dict(base_env, CUDA_VISIBLE_DEVICES=a.ref_gpu or a.gpu)
    if not os.path.exists(ref_path):
        print(f"reference: {a.ref} generate ...", flush=True)
        cmd = [PY, os.path.join(HERE, f"ref_{a.ref}.py"), a.model, a.dtype, P("reqs.json"), ref_path]
        if a.ref == "vllm":
            cmd += ["--max-model-len", str(a.max_model_len), "--max-num-seqs", str(a.ref_max_num_seqs), "--tp", str(a.tp)]
        r = subprocess.run(cmd, env=env_ref, capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:]); sys.exit(1)
        print(r.stdout.strip().splitlines()[-1], flush=True)
    ref = json.load(open(ref_path))

    shm = f"gcpu_{a.tag}"
    os.environ.update({k: v for k, v in base_env.items() if k.startswith(("VLLM_", "TORCHINDUCTOR_"))})
    boot_proc, ready = boot(a.model, a.gpu, shm, ["--adapter", a.adapter, "--dtype", a.dtype, "--slots", str(a.slots),
                                                  "--max-model-len", str(a.max_model_len),
                                                  "--decode-buckets", a.decode_buckets,
                                                  "--mixed-chunks", a.mixed_chunks, "--tp", str(a.tp)] + a.boot_extra.split(),
                            P("boot.log"))
    print("boot:", json.dumps(ready), flush=True)
    rdma_proc = None
    if a.transport == "rdma":
        from smoke import start_rdma
        rdma_proc, rready = start_rdma(shm, P("rdma.log"), boot_p=boot_proc)
        ready = dict(ready, rdma=rready)
        print("rdma:", json.dumps(rready), flush=True)

    # ---- freeze: from here on the boot process (the engine's only host code) cannot run; gcpu-rdma is frozen too
    # once every client has connected (it answers handshakes only) ----
    followers = ready.get("follower_pids", [])
    server = [boot_proc.pid] + followers + ([rdma_proc.pid] if rdma_proc else [])
    for pid in [boot_proc.pid] + followers:
        os.kill(pid, signal.SIGSTOP)
    time.sleep(0.2)
    st0, cpu0 = proc_stat(boot_proc.pid)
    fcpu0 = [proc_stat(q)[1] for q in followers]
    rcpu0 = 0
    assert st0 == "T", st0
    shares = [reqs[i::a.clients] for i in range(a.clients)]
    env_cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=ROOT, GCPU_TRANSPORT=a.transport)
    clients = []
    for i, sh in enumerate(shares):
        json.dump(sh, open(P(f"client{i}_reqs.json"), "w"))
        clients.append(subprocess.Popen([PY, os.path.join(HERE, "acceptance_client.py"), shm, P(f"client{i}_reqs.json"),
                                         P(f"client{i}_out.json")] + (["extra"] if i == 0 else []), env=env_cpu))
    if rdma_proc:
        import numpy as np
        u64 = np.memmap(f"/dev/shm/{shm}", dtype=np.uint64, mode="r", shape=(512,))
        heads = lambda: [int(u64[(abi.OFF["lane_in"] + 16 * l) // 8 + 1]) for l in range(16)]  # noqa: E731
        t_c = time.time()
        while sum(h != abi.CLIENT_OFF for h in heads()) < a.clients:
            if time.time() - t_c > 60 or any(c.poll() is not None for c in clients):
                raise RuntimeError("RDMA clients did not all connect")
            time.sleep(0.01)
        os.kill(rdma_proc.pid, signal.SIGSTOP)
        time.sleep(0.05)
        rcpu0 = proc_stat(rdma_proc.pid)[1]
    states = set()
    t0 = time.time()
    while any(c.poll() is None for c in clients):
        states.update(proc_stat(q)[0] for q in [boot_proc.pid] + followers)
        time.sleep(0.05)
    wall = time.time() - t0
    st1, cpu1 = proc_stat(boot_proc.pid)
    fcpu1 = [proc_stat(q)[1] for q in followers]
    rcpu1 = proc_stat(rdma_proc.pid)[1] if rdma_proc else 0
    states.add(st1)
    rcs = [c.returncode for c in clients]

    # ---- compare ----
    results, extra = {}, {}
    for i in range(a.clients):
        out = json.load(open(P(f"client{i}_out.json")))
        for rid, r in out["results"].items():
            (extra if int(rid) > 10_000_000 else results)[int(rid)] = r
        if i == 0:
            stats = out["stats"]
    exact, diverged = 0, []
    for r in reqs:
        got, want = results[r["id"]]["tokens"], ref["refs"][str(r["id"])]["tokens"]
        if got == want:
            exact += 1
        else:
            d = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            m = ref["refs"][str(r["id"])]["margins"]
            diverged.append({"id": r["id"], "first_diff": d, "len_got": len(got), "len_ref": len(want),
                             "ref_top2_margin_at_diff": round(m[d], 5) if d < len(m) and m[d] is not None else None})
    gen = sum(len(results[r["id"]]["tokens"]) for r in reqs)
    t_first = min(results[r["id"]]["t_submit"] for r in reqs)
    t_last = max(results[r["id"]]["t_done"] for r in reqs)
    ttft = sorted(results[r["id"]]["t_first"] - results[r["id"]]["t_submit"] for r in reqs)
    canc, bad = extra.get(10_000_001, {}), extra.get(10_000_002, {})

    # ---- resume the server processes and stop the engine ----
    for pid in server:
        os.kill(pid, signal.SIGCONT)
    c = abi.Client(shm)
    final_stats = c.stats()
    c.stop_engine(); c.close()
    try:
        rest = boot_proc.communicate(timeout=120)[0]
    except subprocess.TimeoutExpired:
        boot_proc.kill(); rest = "timeout"
    if rdma_proc:
        rdma_proc.wait(timeout=30)
    report = {
        "model": a.model, "dtype": a.dtype, "adapter": a.adapter, "reference": a.ref,
        "batch_invariant": a.batch_invariant, "boot": ready,
        "requests": len(reqs), "client_processes": a.clients, "client_rcs": rcs,
        "prompt_tokens_min_max": [min(len(r["tokens"]) for r in reqs), max(len(r["tokens"]) for r in reqs)],
        "exact_match_vs_reference": f"{exact}/{len(reqs)}", "diverged": diverged,
        "freeze": {"boot_pid": boot_proc.pid, "boot_states_seen": sorted(states),
                   "boot_cpu_ticks_during_run": cpu1 - cpu0, "client_wall_s": round(wall, 2),
                   "tp": a.tp, "follower_pids": followers,
                   "follower_cpu_ticks_during_run": [y - x for x, y in zip(fcpu0, fcpu1)],
                   "transport": a.transport, "rdma_cpu_ticks_during_run": rcpu1 - rcpu0 if rdma_proc else None},
        "generated_tokens": gen, "serve_window_s": round(t_last - t_first, 2),
        "aggregate_tok_s": round(gen / (t_last - t_first), 1),
        "ttft_p50_ms": round(1000 * ttft[len(ttft) // 2], 1), "ttft_p90_ms": round(1000 * ttft[int(len(ttft) * 0.9)], 1),
        "reference_tok_s": round(ref["tokens"] / ref["seconds"], 1),
        "cancel_test": {"tokens_before_cancel": len(canc.get("tokens", [])), "flags": canc.get("flags"),
                        "ok": bool(canc.get("flags", 0) & abi.TOK_CANCELLED)},
        "corrupt_record_test": {"flags": bad.get("flags"), "reason": bad.get("reason"),
                                "ok": bool(bad.get("flags", 0) & abi.TOK_REJECTED)},
        "engine_stats": final_stats, "boot_exit": boot_proc.returncode, "boot_tail": (rest or "").strip()[-200:],
    }
    json.dump(report, open(P("report.json"), "w"), indent=1)
    short = {k: report[k] for k in ("exact_match_vs_reference", "aggregate_tok_s", "ttft_p50_ms", "ttft_p90_ms",
                                    "reference_tok_s", "cancel_test", "corrupt_record_test", "freeze")}
    short["diverged_first"] = diverged[:8]
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
