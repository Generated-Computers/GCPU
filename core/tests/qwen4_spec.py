"""Speculative decoding on the hybrid model: the same prompts with and without --spec-ngram K, one at a time,
boot frozen. Reports per-prompt speed, acceptance and how far the outputs agree with the run without speculation.

    venv-vllm032/bin/python tests/qwen4_spec.py --model VIEW --gpu 5 --k 0,3 [--max-new 256]
"""
import argparse, json, os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "proto"))

PASSAGE = ("The transistor is a semiconductor device used to amplify or switch electrical signals and power. It is one of "
           "the basic building blocks of modern electronics. It is composed of semiconductor material, usually with at "
           "least three terminals for connection to an electronic circuit. A voltage or current applied to one pair of "
           "the transistor's terminals controls the current through another pair of terminals. Because the controlled "
           "(output) power can be higher than the controlling (input) power, a transistor can amplify a signal.")
CODE = ("def bubble_sort(xs):\n    n = len(xs)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n"
        "            if xs[j] > xs[j + 1]:\n                xs[j], xs[j + 1] = xs[j + 1], xs[j]\n    return xs\n\n"
        "def main():\n    data = [5, 3, 8, 1, 9, 2]\n    print(bubble_sort(data))\n\nif __name__ == '__main__':\n    main()\n")
EXTRA = [("copy", "Repeat the following text exactly, word for word, and nothing else:\n\n" + PASSAGE),
         ("edit", "Rename the function bubble_sort to sort_list everywhere in this code and output the full code:\n\n" + CODE)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--gpu", default="5")
    ap.add_argument("--k", default="0,3"); ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--tag", default="q4spec"); ap.add_argument("--boot-extra", default="")
    ap.add_argument("--method", default="ngram", choices=["ngram", "mtp"])
    a = ap.parse_args()
    from smoke import boot, stop
    from gcpu_core import abi
    from transformers import AutoTokenizer
    from q4proto import PROMPTS, encode_chat
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat"))
    cfgj = json.load(open(os.path.join(a.model, "config.json")))
    e = cfgj.get("text_config", cfgj).get("eos_token_id")
    eos = sorted({tok.eos_token_id} | ({e} if isinstance(e, int) else set(e or [])))
    qs = [(f"chat{i}", q) for i, q in enumerate(PROMPTS)] + EXTRA
    prompts = [(name, encode_chat(tok, q)) for name, q in qs]
    logdir = os.path.join(os.path.dirname(ROOT), "logs", "qwen4")
    runs = {}
    for k in [int(x) for x in a.k.split(",")]:
        shm = f"gcpu_{a.tag}_k{k}"
        extra = ["--adapter", "vllm32", "--slots", "8", "--max-model-len", "4096", "--decode-buckets", "1,2,4,8"]
        if k:
            extra += ["--spec-mtp" if a.method == "mtp" else "--spec-ngram", str(k)]
        p, ready = boot(a.model, a.gpu, shm, extra + a.boot_extra.split(), os.path.join(logdir, f"{a.tag}_k{k}_boot.log"))
        pids = [p.pid] + ready.get("follower_pids", [])
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        res = {}
        try:
            for q in pids:
                os.kill(q, signal.SIGSTOP)
            c = abi.Client(shm)
            for i, (name, pr) in enumerate(prompts):
                st0 = c.stats()
                c.submit(100 + i, pr, a.max_new, eos=eos)
                toks, t0, t1, first = [], time.time(), None, None
                while t1 is None:
                    for rid, idx, tk, fl in c.poll():
                        if first is None: first = time.time()
                        toks.append(tk)
                        if fl & abi.TOK_FINAL: t1 = time.time()
                    time.sleep(0.0002)
                st1 = c.stats()
                d = {s: st1[s] - st0[s] for s in ("draft_tokens", "accepted_tokens", "verify_steps", "decode_steps")}
                res[name] = dict(tokens=toks, n=len(toks), tok_s=round((len(toks) - 1) / max(t1 - first, 1e-9), 1),
                                 ttft_ms=round(1e3 * (first - t0), 1), **d)
                print(f"k={k} {name}: {len(toks)} tok, {res[name]['tok_s']} tok/s, drafts {d['draft_tokens']} "
                      f"accepted {d['accepted_tokens']}, verify {d['verify_steps']} decode {d['decode_steps']}: "
                      f"{tok.decode(toks)[:100]!r}", flush=True)
            c.close()
        finally:
            for q in pids:
                os.kill(q, signal.SIGCONT)
            stop(p, shm)
        runs[k] = dict(boot={x: ready.get(x) for x in ("graph_ms", "load_s", "capture_s")}, res=res)
    ks = list(runs)
    if len(ks) > 1:
        base = runs[ks[0]]["res"]
        for k in ks[1:]:
            for name in base:
                b, s = base[name]["tokens"], runs[k]["res"][name]["tokens"]
                n = min(len(b), len(s))
                agree = next((j for j in range(n) if b[j] != s[j]), n)
                print(f"agree k={ks[0]} vs k={k} {name}: first {agree} of {len(b)}/{len(s)} tokens; speed "
                      f"{base[name]['tok_s']} -> {runs[k]['res'][name]['tok_s']} tok/s", flush=True)
    json.dump({str(k): v for k, v in runs.items()}, open(os.path.join(logdir, f"{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
