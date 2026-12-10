"""Park/resume on the hybrid model (with speculation: the resumed prompt starts after spec-decode steps, so the slot
is normalized by a one-token decode step before its continuing prefill). For each prompt: turn 1 parks after N
tokens; turn 2 resumes with appended tokens; a fresh request with the whole history must continue the same way.

    venv-vllm032/bin/python tests/qwen4_resume.py --model VIEW --gpu 5 [--boot-extra=--spec-mtp 3]
"""
import argparse, json, os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "proto"))


def collect(c, abi, rid):
    toks, flags = [], 0
    while True:
        for r, idx, tk, fl in c.poll():
            assert r == rid, (r, rid)
            toks.append(tk)
            if fl & abi.TOK_FINAL:
                return toks, fl
        time.sleep(0.0002)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--gpu", default="5")
    ap.add_argument("--tag", default="q4resume"); ap.add_argument("--boot-extra", default="")
    ap.add_argument("--n1", type=int, default=48); ap.add_argument("--n2", type=int, default=48)
    a = ap.parse_args()
    from smoke import boot, stop
    from gcpu_core import abi
    from transformers import AutoTokenizer
    from q4proto import PROMPTS, encode_chat
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat"))
    follow = tok.encode("\n\nNow say the same thing again in one short sentence, then list three keywords.",
                        add_special_tokens=False)
    logdir = os.path.join(os.path.dirname(ROOT), "logs", "qwen4")
    shm = f"gcpu_{a.tag}"
    p, ready = boot(a.model, a.gpu, shm, ["--adapter", "vllm32", "--slots", "8", "--max-model-len", "4096",
                                          "--decode-buckets", "1,2,4,8"] + a.boot_extra.split(),
                    os.path.join(logdir, f"{a.tag}_boot.log"))
    pids = [p.pid] + ready.get("follower_pids", [])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    res = []
    try:
        for q in pids:
            os.kill(q, signal.SIGSTOP)
        c = abi.Client(shm)
        for i, q in enumerate(PROMPTS):
            prompt = encode_chat(tok, q)
            rid = 500 + i
            c.submit(rid, prompt, a.n1, park=True)
            out1, fl1 = collect(c, abi, rid)
            assert fl1 & abi.TOK_PARKED, f"turn 1 not parked: flags {fl1}"
            st0 = c.stats()
            c.resume(rid, follow, a.n2, park=False)
            out2, _ = collect(c, abi, rid)
            st1 = c.stats()
            c.submit(900 + i, prompt + out1 + follow, a.n2)
            out3, _ = collect(c, abi, 900 + i)
            n = min(len(out2), len(out3))
            agree = next((j for j in range(n) if out2[j] != out3[j]), n)
            r = dict(i=i, turn1=len(out1), resumed=len(out2), fresh=len(out3), agree=agree,
                     verify_steps=st1["verify_steps"] - st0["verify_steps"], decode_steps=st1["decode_steps"] - st0["decode_steps"],
                     resumed_text=tok.decode(out2)[:80], fresh_text=tok.decode(out3)[:80])
            print(json.dumps(r, ensure_ascii=False), flush=True)
            r.update(context=prompt + out1 + follow, resumed_tokens=out2, fresh_tokens=out3)
            res.append(r)
        c.close()
    finally:
        for q in pids:
            os.kill(q, signal.SIGCONT)
        stop(p, shm)
    json.dump(res, open(os.path.join(logdir, f"{a.tag}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
