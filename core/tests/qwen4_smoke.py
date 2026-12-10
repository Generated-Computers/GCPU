"""Qwen4-35B-A3B on gcpu (vllm32 adapter): boot, freeze the boot process, chat prompts from a CPU-only client.

    venv-vllm032/bin/python tests/qwen4_smoke.py --model VIEW --gpu 6 [--tp 1] [--max-new 128] [--tag x]
"""
import argparse, json, os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "proto"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--gpu", default="6"); ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=128); ap.add_argument("--tag", default="q4smoke")
    ap.add_argument("--boot-extra", default="")
    ap.add_argument("--no-freeze", action="store_true")
    a = ap.parse_args()
    from smoke import boot, cpu_ticks, stop
    from gcpu_core import abi
    from transformers import AutoTokenizer
    from q4proto import PROMPTS, encode_chat
    tok = AutoTokenizer.from_pretrained(os.path.join(a.model, "tokenizer-compat"))
    cfgj = json.load(open(os.path.join(a.model, "config.json")))
    e = cfgj.get("text_config", cfgj).get("eos_token_id")
    eos = sorted({tok.eos_token_id} | ({e} if isinstance(e, int) else set(e or [])))
    logdir = os.path.join(os.path.dirname(ROOT), "logs", "qwen4")
    shm = f"gcpu_{a.tag}"
    p, ready = boot(a.model, a.gpu, shm, ["--adapter", "vllm32", "--tp", str(a.tp), "--slots", "8", "--max-model-len", "4096",
                                          "--decode-buckets", "1,2,4,8"] + a.boot_extra.split(),
                    os.path.join(logdir, f"{a.tag}_boot.log"))
    print(json.dumps({k: ready[k] for k in ("graph_ms", "load_s", "capture_s", "gpu_mem_gib", "kv_blocks")}), flush=True)
    pids = [p.pid] + ready.get("follower_pids", [])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out = {}
    try:
        if not a.no_freeze:
            for q in pids: os.kill(q, signal.SIGSTOP)
        time.sleep(0.2)
        t0c = {q: cpu_ticks(q) for q in pids}
        c = abi.Client(shm)
        prompts = [encode_chat(tok, q) for q in PROMPTS]
        for mode in (["together", "one-at-a-time"] if os.environ.get("Q4_TOGETHER_FIRST") else ["one-at-a-time", "together"]):
            res = {}
            batches = [[i] for i in range(len(prompts))] if mode == "one-at-a-time" else [list(range(len(prompts)))]
            t_all = time.time()
            for bidx, batch in enumerate(batches):
                for i in batch:
                    c.submit(1000 * (mode == "together") + i + 1, prompts[i], a.max_new, eos=eos)
                live = {1000 * (mode == "together") + i + 1: dict(i=i, toks=[], t0=time.time(), t1=None) for i in batch}
                while any(v["t1"] is None for v in live.values()):
                    for rid, idx, tk, fl in c.poll():
                        L = live[rid]
                        if not L["toks"]: L["first"] = time.time()
                        L["toks"].append(tk)
                        if fl & abi.TOK_FINAL: L["t1"] = time.time()
                    time.sleep(0.0002)
                for v in live.values():
                    res[v["i"]] = dict(tokens=v["toks"], ttft_ms=round(1e3 * (v["first"] - v["t0"]), 1),
                                       tok_s=round((len(v["toks"]) - 1) / max(v["t1"] - v["first"], 1e-9), 1))
            out[mode] = dict(wall_s=round(time.time() - t_all, 2), res=res)
            for i in sorted(res):
                r = res[i]
                print(f"{mode} Q{i}: {len(r['tokens'])} tok, ttft {r['ttft_ms']} ms, {r['tok_s']} tok/s: "
                      f"{tok.decode(r['tokens'])[:160]!r}", flush=True)
        t1c = {q: cpu_ticks(q) for q in pids}
        st = c.stats()
        out["stats"] = {k: st[k] for k in ("decode_steps", "mixed_steps", "prefill_tokens", "iters")}
        out["all_stats"] = st
        steps = max(1, st["decode_steps"] + st["mixed_steps"])
        out["per_step_us"] = {k: round(st[k] / steps / 1e3, 1) for k in
                              ("step_ns", "sample_ns", "sched_busy_ns", "sched_gpu_ns") if k in st}
        print(json.dumps(dict(per_step_us=out["per_step_us"])), flush=True)
        out["cpu_ticks"] = [t1c[q] - t0c[q] for q in pids]
        print(json.dumps(dict(stats=out["stats"], cpu_ticks=out["cpu_ticks"])), flush=True)
        c.close()
    finally:
        if not a.no_freeze:
            for q in pids: os.kill(q, signal.SIGCONT)
        stop(p, shm)
    json.dump(dict(boot=ready, **out), open(os.path.join(logdir, f"{a.tag}.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
