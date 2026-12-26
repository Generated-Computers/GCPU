"""Hybrid models, a burst of prompts: greedy outputs of the 64 chat prompts of bench_chat_tps.py, all submitted at once
and 8 of them alone, saved per prompt, from gcpu or from vLLM's own engine; --compare reports, per mode, how many
first tokens agree and the mean common prefix. A burst prefills many prompts of different lengths in one PREFILL step
(padding rows); greedy decoding of Qwen4 is not reproducible across batch shapes, so whole outputs differ, but the
first tokens must all agree and the common prefix must be as long as with GCPU_PREFILL_PAD=0 (exact rows).

    python tests/qwen4_burst.py --engine gcpu --model VIEW --gpu 0 --out g.json [--boot-extra "..."]
    python tests/qwen4_burst.py --engine vllm --model VIEW --gpu 1 --out v.json
    python tests/qwen4_burst.py --compare g.json v.json
"""
import argparse, json, os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)


def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def compare(fa, fb):
    A, B = json.load(open(fa)), json.load(open(fb))
    for mode in ("burst", "alone"):
        ks = sorted(set(A[mode]) & set(B[mode]), key=int)
        pre = [common(A[mode][k], B[mode][k]) for k in ks]
        full = sum(1 for k, p in zip(ks, pre) if p == len(A[mode][k]) == len(B[mode][k]))
        first = sum(1 for k in ks if A[mode][k][:1] == B[mode][k][:1])
        print(f"{mode}: {len(ks)} prompts, first token equal {first}, whole output equal {full}, "
              f"mean common prefix {sum(pre) / max(1, len(pre)):.1f} of {sum(len(A[mode][k]) for k in ks) / max(1, len(ks)):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gcpu", "vllm"]); ap.add_argument("--model")
    ap.add_argument("--gpu", default="0"); ap.add_argument("--out"); ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--mtp", type=int, default=3); ap.add_argument("--boot-extra", default="")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    from transformers import AutoTokenizer
    from bench_chat_tps import prompts
    tk = os.path.join(a.model, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tk if os.path.isdir(tk) else a.model)
    cfgj = json.load(open(os.path.join(a.model, "config.json")))
    e = cfgj.get("text_config", cfgj).get("eos_token_id")
    eos = sorted({tok.eos_token_id} | ({e} if isinstance(e, int) else set(e or [])))
    P = prompts(tok, 64)
    out = dict(burst={}, alone={})
    if a.engine == "vllm":
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        kw = dict(model=a.model, tokenizer=tk if os.path.isdir(tk) else a.model, max_model_len=4096,
                  gpu_memory_utilization=0.85, max_num_seqs=64, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
        if a.mtp:
            kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.mtp}
        llm = LLM(**kw)
        sp = SamplingParams(temperature=0, max_tokens=a.max_new, stop_token_ids=eos)
        gen = lambda xs: [list(o.outputs[0].token_ids) for o in
                          llm.generate([TokensPrompt(prompt_token_ids=x) for x in xs], sp, use_tqdm=False)]
        gen(prompts(tok, 8, offset=17))
        for i, t in enumerate(gen(P)):
            out["burst"][str(i)] = t
        for i in range(8):
            out["alone"][str(i)] = gen([P[i]])[0]
    else:
        from smoke import boot
        from gcpu_core import abi
        shm = "gcpu_burst_" + str(os.getpid())
        extra = ["--adapter", "vllm32", "--dtype", "bfloat16", "--slots", "64", "--max-model-len", "4096",
                 "--decode-buckets", "1,2,4,8,16,32,64", "--gpu-mem", "0.85"] + \
                (["--spec-mtp", str(a.mtp)] if a.mtp else []) + a.boot_extra.split()
        p, ready = boot(a.model, a.gpu, shm, extra, a.out + ".boot.log")
        out["boot"] = {k: ready.get(k) for k in ("merged_copies", "graph_ms")}
        freeze = "--debug-steps" not in a.boot_extra      # debug steps: the boot process drives the loop
        if freeze:
            os.kill(p.pid, signal.SIGSTOP)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        c = abi.Client(shm)
        rid = [0]

        def gen(xs):
            live = {}
            for x in xs:
                rid[0] += 1; c.submit(rid[0], x, a.max_new, eos=eos); live[rid[0]] = [[], False]
            done = 0
            while done < len(live):
                for r, idx, t, fl in c.poll():
                    live[r][0].append(t)
                    if fl & abi.TOK_FINAL:
                        live[r][1] = True; done += 1
                time.sleep(0.0002)
            return [v[0] for v in live.values()]
        try:
            gen(prompts(tok, 8, offset=17))
            for i, t in enumerate(gen(P)):
                out["burst"][str(i)] = t
            for i in range(8):
                out["alone"][str(i)] = gen([P[i]])[0]
            st = c.stats()
            out["stats"] = {k: st[k] for k in ("mixed_steps", "decode_steps", "verify_steps", "prefill_tokens") if k in st}
        finally:
            if freeze:
                os.kill(p.pid, signal.SIGCONT)
            c.close(); p.kill()
            for f in (shm, shm + ".info.json"):
                try: os.unlink("/dev/shm/" + f)
                except OSError: pass
    json.dump(out, open(a.out, "w"))
    print(json.dumps(out.get("stats", {})))


if __name__ == "__main__":
    main()
