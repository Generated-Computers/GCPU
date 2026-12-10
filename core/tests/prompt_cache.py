"""Hybrid prompt cache (recurrent-state checkpoints): exactness and time to first token.

Boots the engine on a hybrid model (vllm32 adapter, e.g. Qwen4) with --prompt-cache, then:
  1. A cold: system + tools prompt + user turn 1, with ckpt = the system + tools prefix. Its prefill is cut at the
     prefix, whose state is checkpointed.
  2. A again: must take the prefix from the cache (prefix_hit_tokens grows by ~the prefix) and produce exactly the
     same greedy tokens as the cold run (the restored state equals the computed one).
  3. B: the same prefix + another user turn: a hit, and its output equals B computed cold on a second boot without
     the cache when --compare is given.
  4. A request without ckpt that starts with the prefix also hits (the checkpoint belongs to the prefix).
Reports time to first token cold vs warm.
usage: venv-vllm032/bin/python tests/prompt_cache.py --model FP8_VIEW --gpu 2 [--compare]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "sandbox", "py"))
from smoke import boot  # noqa: E402
from gcpu_core import abi  # noqa: E402
import tools_spec  # noqa: E402


def run(c, rid, ids, max_new, eos, ckpt=0):
    t0 = time.time()
    c.submit(rid, ids, max_new, eos=eos, ckpt=ckpt)
    toks, ttft = [], None
    while True:
        for r, idx, tok, fl in c.poll():
            if r != rid:
                continue
            if fl & (abi.TOK_REJECTED | abi.TOK_CANCELLED):
                return toks, ttft, "REJECTED" if fl & abi.TOK_REJECTED else "CANCELLED"
            if ttft is None:
                ttft = time.time() - t0
            if not fl & abi.TOK_EOS:
                toks.append(tok)
            if fl & abi.TOK_FINAL:
                return toks, ttft, "FINAL"
        if time.time() - t0 > 300:
            return toks, ttft, "TIMEOUT"
        time.sleep(0.0005)


def session(a, tok, prompts, cache, tag):
    shm = "gcpu_" + tag
    extra = ["--adapter", "vllm32", "--dtype", "bfloat16", "--slots", "4", "--max-model-len", "32768",
             "--decode-buckets", "1,2,4", "--gpu-mem", "0.80", "--spec-mtp", "3", "--prompt-cache", str(cache)]
    p, ready = boot(a.model, a.gpu, shm, extra, os.path.join(HERE, "..", "..", "sandbox", "results", tag + "_boot.log"))
    out = {}
    try:
        c = abi.Client(shm)
        eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        for name, ids, ckpt in prompts:
            h0 = c.stats()["prefix_hit_tokens"]
            toks, ttft, how = run(c, 7000 + len(out), ids, a.max_new, eos, ckpt=ckpt)
            out[name] = dict(status=how, ttft_s=round(ttft or -1, 4), hit_tokens=c.stats()["prefix_hit_tokens"] - h0,
                             prompt_tokens=len(ids), tokens=toks, block_size=c.geom["block_size"])
            print(name, json.dumps({k: v for k, v in out[name].items() if k != "tokens"}), repr(tok.decode(toks)[:80]), flush=True)
        c.close()
    finally:
        try:
            c = abi.Client(shm, wait_s=5)
            c.stop_engine(); c.close()
            p.wait(timeout=120)
        except Exception as ex:  # noqa: BLE001
            print("stop:", ex)
            p.kill()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--compare", action="store_true", help="also run B cold on a boot without the prompt cache")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat"))

    def ids_of(msgs, gen=True):
        x = tok.apply_chat_template(msgs, tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=gen,
                                    enable_thinking=False)
        return list(x["input_ids"] if hasattr(x, "keys") else x)

    sys_msg = {"role": "system", "content": tools_spec.SYSTEM}
    prefix = ids_of([sys_msg], gen=False)
    ua = ids_of([sys_msg, {"role": "user", "content": "List the Python files in the workspace and explain what each one does."}])
    ub = ids_of([sys_msg, {"role": "user", "content": "Write a haiku about GPUs, then count its syllables per line."}])
    assert ua[:len(prefix)] == prefix and ub[:len(prefix)] == prefix
    P = len(prefix)
    print("prefix (system + tools) tokens:", P, "| A:", len(ua), "B:", len(ub), flush=True)
    res = session(a, tok, [("A_cold", ua, P), ("A_warm", ua, P), ("B_warm", ub, P), ("B_nockpt", ub, 0)], 4, "pcache_on")
    rep = dict(prefix_tokens=P, runs={k: {kk: vv for kk, vv in v.items() if kk != "tokens"} for k, v in res.items()})
    rep["A_warm_equals_A_cold"] = res["A_warm"]["tokens"] == res["A_cold"]["tokens"]
    rep["B_nockpt_equals_B_warm"] = res["B_nockpt"]["tokens"] == res["B_warm"]["tokens"]
    bs = res["A_cold"]["block_size"]
    blk = P // bs * bs
    rep["block_size"] = bs
    rep["hits_ok"] = (res["A_cold"]["hit_tokens"] == 0 and all(res[k]["hit_tokens"] == blk for k in ("A_warm", "B_warm", "B_nockpt")))
    if a.compare:
        off = session(a, tok, [("B_nocache", ub, 0)], 0, "pcache_off")
        rep["B_nocache"] = {k: v for k, v in off["B_nocache"].items() if k != "tokens"}
        rep["B_warm_equals_B_nocache"] = off["B_nocache"]["tokens"] == res["B_warm"]["tokens"]
        n = min(len(off["B_nocache"]["tokens"]), len(res["B_warm"]["tokens"]))
        rep["B_common_prefix_tokens"] = next((i for i in range(n) if off["B_nocache"]["tokens"][i] != res["B_warm"]["tokens"][i]), n)
    rep["speedup_ttft_A"] = round(res["A_cold"]["ttft_s"] / max(res["A_warm"]["ttft_s"], 1e-6), 2)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
