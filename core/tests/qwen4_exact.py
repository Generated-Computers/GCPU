"""Exactness: gcpu (vllm32 adapter, boot frozen) vs vLLM's greedy reference (proto/q4ref.py), same prompts.
bf16 at TP=2 is deterministic in both engines, so tokens must match one for one.

    venv-vllm032/bin/python tests/qwen4_exact.py --model VIEW --ref logs/qwen4/ref_tp2_64.json --gpu 2,3 --tp 2
"""
import argparse, json, os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)


def run(c, abi, items, rid0, eos):
    """Submit all items at once; return {i: tokens}."""
    live = {}
    for i, r in items:
        c.submit(rid0 + i, r["prompt"], len(r["tokens"]), eos=eos)
        live[rid0 + i] = dict(i=i, toks=[], done=False)
    while not all(v["done"] for v in live.values()):
        for rid, idx, tk, fl in c.poll():
            live[rid]["toks"].append(tk)
            if fl & abi.TOK_FINAL:
                live[rid]["done"] = True
        time.sleep(0.0002)
    return {v["i"]: v["toks"] for v in live.values()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--gpu", default="2,3"); ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--tag", default="q4exact"); ap.add_argument("--boot-extra", default="")
    a = ap.parse_args()
    from smoke import boot, stop
    from gcpu_core import abi
    refs = json.load(open(a.ref))
    cfgj = json.load(open(os.path.join(a.model, "config.json")))
    e = cfgj.get("text_config", cfgj).get("eos_token_id")
    eos = sorted(set([e] if isinstance(e, int) else (e or [])))
    logdir = os.path.join(os.path.dirname(ROOT), "logs", "qwen4")
    shm = f"gcpu_{a.tag}"
    p, ready = boot(a.model, a.gpu, shm, ["--adapter", "vllm32", "--tp", str(a.tp), "--slots", "8", "--max-model-len", "4096",
                                          "--decode-buckets", "1,2,4,8"] + a.boot_extra.split(),
                    os.path.join(logdir, f"{a.tag}_boot.log"))
    pids = [p.pid] + ready.get("follower_pids", [])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out = dict(boot=ready, modes={})
    try:
        for q in pids:
            os.kill(q, signal.SIGSTOP)
        c = abi.Client(shm)
        modes = {"one-at-a-time": [[(i, r)] for i, r in enumerate(refs)], "together": [list(enumerate(refs))]}
        for m, batches in modes.items():
            got = {}
            for bi, batch in enumerate(batches):
                got.update(run(c, abi, batch, 10000 * (len(out["modes"]) + 1) + 100 * bi, eos))
            res = []
            for i, r in enumerate(refs):
                g, want = got[i], r["tokens"]
                n = min(len(g), len(want))
                first = next((k for k in range(n) if g[k] != want[k]), n if len(g) == len(want) else n)
                res.append(dict(i=i, match=first, of=len(want), got_len=len(g)))
            out["modes"][m] = res
            print(m, json.dumps(res), flush=True)
        c.close()
    finally:
        for q in pids:
            os.kill(q, signal.SIGCONT)
        stop(p, shm)
    json.dump(out, open(os.path.join(logdir, f"{a.tag}.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
