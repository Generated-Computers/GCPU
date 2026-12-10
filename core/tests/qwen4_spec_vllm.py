"""vLLM 0.32 counterpart of tests/qwen4_spec.py: the same prompts one at a time, greedy, with and without MTP.

    CUDA_VISIBLE_DEVICES=6 venv-vllm032/bin/python tests/qwen4_spec_vllm.py VIEW [--mtp 3] [--max-new 256] [--tp 1]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "proto"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("view"); ap.add_argument("--mtp", type=int, default=0); ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=256); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from q4proto import PROMPTS, encode_chat
    from qwen4_spec import EXTRA
    kw = dict(model=a.view, tokenizer=f"{a.view}/tokenizer-compat", tensor_parallel_size=a.tp, max_model_len=4096,
              gpu_memory_utilization=0.85, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
    if a.mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.mtp}
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    qs = [(f"chat{i}", q) for i, q in enumerate(PROMPTS)] + EXTRA
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new)
    llm.generate([TokensPrompt(prompt_token_ids=encode_chat(tok, qs[0][1]))], sp, use_tqdm=False)   # warm-up
    res = {}
    for name, q in qs:
        pr = encode_chat(tok, q)
        t = time.time()
        o = llm.generate([TokensPrompt(prompt_token_ids=pr)], sp, use_tqdm=False)[0]
        dt = time.time() - t
        toks = list(o.outputs[0].token_ids)
        res[name] = dict(tokens=toks, n=len(toks), tok_s=round(len(toks) / dt, 1))
        print(f"vllm mtp={a.mtp} {name}: {len(toks)} tok, {res[name]['tok_s']} tok/s (incl. prefill): "
              f"{tok.decode(toks)[:90]!r}", flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs", "qwen4", f"spec_vllm_mtp{a.mtp}_tp{a.tp}{a.tag}.json")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
