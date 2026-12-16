"""Hybrid prompt cache: does restoring a cached prefix change the output more than the model's own variation?

Greedy decoding is not reproducible run to run on Qwen4-35B-A3B, so one cached run differing from one uncached run
proves nothing. This test repeats every prompt R times in four arms, changing one thing at a time:
  off, off2  no prompt cache (the second boot is the control: it shows what another GPU and boot change)
  cold       cache on, but every request misses: its prefill is split at the prefix and nothing is restored
  warm       cache on, every request hits: the prefix is restored instead of computed
cold and warm share a boot and alternate: every warm run restores a state that the cold run just before it computed.
(Restoring one saved state R times would count that state's own rounding R times.)
For each pair of arms it reports how often two runs agree within an arm and between arms, with a permutation test
(labels shuffled within each prompt) of "runs of different arms agree less than runs of the same arm".
Only cold vs warm is about restoring the state. off vs cold is the effect of splitting the prefill (other kernel
shapes, other rounding). Recall prompts ask for a random code that appears only inside the cached prefix.
Pass: no recall loss, cold never hits, warm always hits, and cold vs warm p > 0.05.
usage: python tests/prompt_cache_stat.py --model FP8_VIEW --gpus 2,3,4 [--reps 16] [--kv-block 64] [--out FILE]
"""
import argparse
import itertools
import json
import os
import random
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(os.path.dirname(HERE)), "sandbox", "py")]
from prompt_cache import run  # noqa: E402
from smoke import boot  # noqa: E402
from gcpu_core import abi  # noqa: E402
import tools_spec  # noqa: E402

ARMS = ["off", "off2", "cold", "warm"]
OPEN = ["Write a haiku about GPUs, then count its syllables per line.", "Explain what a page table is.",
        "List the Python files in the workspace and explain what each one does.", "Suggest three names for a cat."]


def session(a, tok, gpu, prompts, arm, logdir):
    """arm: off | off2 | on. Returns {arm: results}; "on" returns both cold and warm."""
    cache = 1 if arm == "on" else 0
    shm = "gcpu_pcstat_" + arm
    extra = ["--adapter", "vllm32", "--dtype", "bfloat16", "--slots", "4", "--max-model-len", "32768", "--decode-buckets",
             "1,2,4", "--gpu-mem", "0.80", "--spec-mtp", str(a.mtp), "--prompt-cache", str(cache), "--kv-block", str(a.kv_block)]
    p, _ = boot(a.model, gpu, shm, extra, os.path.join(logdir, arm + ".log"))
    names = ["cold", "warm"] if cache else [arm]
    res = {m: [dict(kind=k, code=c, runs=[], hits=[], ttft=[]) for k, c, _, _ in prompts] for m in names}
    # neighbours never share a prefix, so with one checkpoint slot the first request of each pair always misses
    q = len(prompts) // a.prefixes
    order = [(x * q + j, m) for _ in range(a.reps) for j in range(q) for x in range(a.prefixes) for m in names]
    try:
        c = abi.Client(shm)
        eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        for rid, (i, m) in enumerate(order, 7001):
            h0 = c.stats()["prefix_hit_tokens"]
            toks, ttft, how = run(c, rid, prompts[i][2], a.max_new, eos, ckpt=prompts[i][3] if cache else 0)
            assert how == "FINAL", how
            res[m][i]["runs"].append(toks); res[m][i]["ttft"].append(ttft)
            res[m][i]["hits"].append(c.stats()["prefix_hit_tokens"] - h0)
        c.close()
    finally:
        try:
            c = abi.Client(shm, wait_s=5); c.stop_engine(); c.close(); p.wait(timeout=120)
        except Exception as ex:  # noqa: BLE001
            print("stop:", ex); p.kill()
    return res


def agree(xs, ys=None):
    pairs = list(itertools.combinations(xs, 2)) if ys is None else list(itertools.product(xs, ys))
    return sum(x == y for x, y in pairs) / len(pairs)


def stat(groups):
    """mean over prompts of (within-side agreement - between-side agreement); 0 if the cache changes nothing."""
    return sum((agree(o) + agree(w)) / 2 - agree(o, w) for o, w in groups) / len(groups)


def perm(groups, n=5000, seed=1):
    rnd, obs, hi = random.Random(seed), stat(groups), 0
    for _ in range(n):
        g = []
        for o, w in groups:
            z = o + w; rnd.shuffle(z); g.append((z[:len(o)], z[len(o):]))
        hi += stat(g) >= obs - 1e-12
    return obs, (hi + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", default="2,3,4", help="one per boot (on, off, off2); fewer GPUs run the boots in turns")
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--prefixes", type=int, default=6)
    ap.add_argument("--kv-block", type=int, default=64)
    ap.add_argument("--mtp", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat"))

    def ids_of(msgs, gen):
        x = tok.apply_chat_template(msgs, tools=tools_spec.TOOLS, tokenize=True, add_generation_prompt=gen, enable_thinking=False)
        return list(x["input_ids"] if hasattr(x, "keys") else x)
    assert a.prefixes >= 2
    prompts, rnd = [], random.Random(a.seed)
    for i in range(a.prefixes):
        code = str(rnd.randrange(10**7, 10**8))
        # the code sits before the last full page, so a warm run can only know it from restored state and pages
        s = {"role": "system", "content": "Deployment code: %s.\n\n%s" % (code, tools_spec.SYSTEM)}
        pre = ids_of([s], False)
        for kind, q in [("recall", "What is the deployment code? Reply with the digits only.")] + [("open", q) for q in OPEN]:
            ids = ids_of([s, {"role": "user", "content": q}], True)
            assert ids[:len(pre)] == pre
            prompts.append((kind, code, ids, len(pre)))
    gp, out, logdir = a.gpus.split(","), {}, tempfile.mkdtemp(prefix="pcstat_")
    errs = []

    def go(gpu, arms):
        for arm in arms:
            try:
                out.update(session(a, tok, gpu, prompts, arm, logdir))
            except BaseException as ex:  # noqa: BLE001
                errs.append("%s: %r" % (arm, ex))
    ts = [threading.Thread(target=go, args=(g, ["on", "off", "off2"][i::len(gp)])) for i, g in enumerate(gp)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        sys.exit("\n".join(errs) + "\nlogs: " + logdir)
    hits = {arm: sorted({h for r in out[arm] for h in r["hits"]}) for arm in ARMS}
    right = {arm: sum(r["code"] in tok.decode(t) for r in out[arm] if r["kind"] == "recall" for t in r["runs"]) for arm in ARMS}
    rep = dict(prompts=len(prompts), reps=a.reps, prefix_tokens=prompts[0][3], hit_tokens=hits, recall_correct=right,
               recall_total=a.reps * a.prefixes)
    for x, y in (("off", "off2"), ("off", "cold"), ("off2", "cold"), ("cold", "warm")):
        rep[x + " vs " + y] = {}
        for name, f in (("first_token", lambda t: tuple(t[:1])), ("whole_output", tuple)):
            g = [([f(t) for t in o["runs"]], [f(t) for t in w["runs"]]) for o, w in zip(out[x], out[y])]
            d, pv = perm(g)
            mean = lambda v: round(sum(v) / len(v), 3)  # noqa: E731
            rep[x + " vs " + y][name] = dict(within=[mean([agree(o) for o, _ in g]), mean([agree(w) for _, w in g])],
                                             between=mean([agree(o, w) for o, w in g]), excess=round(d, 4), p=round(pv, 4))
    page = prompts[0][3] // a.kv_block * a.kv_block
    rep["PASS"] = (hits["off"] == hits["off2"] == hits["cold"] == [0] and hits["warm"][0] >= page - a.kv_block
                   and right["warm"] >= min(right["off"], right["off2"], right["cold"])
                   and all(v["p"] > 0.05 for v in rep["cold vs warm"].values()))
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(dict(report=rep, arms=out), open(a.out, "w"))


if __name__ == "__main__":
    main()
