"""vLLM 0.32 baseline for Qwen4-35B-A3B (Qwen4Exp view): batch decode speed with random-token prompts, and
chat-task decode speed per stream with and without MTP speculation.

    CUDA_VISIBLE_DEVICES=... venv-vllm032/bin/python tests/qwen4_vllm_bench.py VIEW TP [--mtp K] [--tag x]
"""
import argparse, json, os, random, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("view"); ap.add_argument("tp", type=int)
    ap.add_argument("--mtp", type=int, default=0)
    ap.add_argument("--tag", default="vllm")
    ap.add_argument("--batches", default="1,8,16,32,64")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = dict(model=a.view, tokenizer=f"{a.view}/tokenizer-compat", tensor_parallel_size=a.tp, max_model_len=4096,
              gpu_memory_utilization=0.88, max_num_seqs=64, seed=0, limit_mm_per_prompt={"image": 0, "video": 0})
    if a.mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.mtp}
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    res = dict(tag=a.tag, tp=a.tp, mtp=a.mtp, batch=[], chat=[])
    rnd = random.Random(0)
    sp = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True, detokenize=False)
    warm = [TokensPrompt(prompt_token_ids=[rnd.randrange(1000, 30000) for _ in range(128)]) for _ in range(8)]
    llm.generate(warm, sp, use_tqdm=False)
    for B in [int(x) for x in a.batches.split(",")]:
        ps = [TokensPrompt(prompt_token_ids=[rnd.randrange(1000, 30000) for _ in range(128)]) for _ in range(B)]
        t = time.time(); o = llm.generate(ps, sp, use_tqdm=False); dt = time.time() - t
        r = dict(batch=B, tok_s=round(B * 256 / dt, 1), wall_s=round(dt, 2)); res["batch"].append(r); print(json.dumps(r), flush=True)
    qs = ["Explain the KV cache of a transformer in detail.", "Write a Python class for an LRU cache with tests.",
          "Describe how DNS resolution works, step by step.", "Summarize the history of the transistor."]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False) for q in qs]
    for q, p in zip(qs, prompts):
        t = time.time(); o = llm.generate([p], SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)[0]
        dt = time.time() - t; n = len(o.outputs[0].token_ids)
        r = dict(q=q[:30], tokens=n, tok_s=round(n / dt, 1)); res["chat"].append(r); print(json.dumps(r), flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "qwen4",
                       f"vllm_bench_{a.tag}.json")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
