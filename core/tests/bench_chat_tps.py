"""Generation speed with real chat prompts: gcpu (boot process frozen) or vLLM's own engine, same model and settings.

Random-token prompts (bench_throughput.py) make speculative decoding accept almost nothing, so their numbers say little
about a chat or agent workload. Here every request is a chat prompt asking for a long answer (64 distinct topics, the
model's chat template, thinking off, greedy, up to --max-new tokens, stopping at the end-of-turn token). For each batch
size B, B requests are submitted at once; reported: output tokens/s over the whole batch (first submit -> last token),
mean tokens per request, time to first token. A warm-up batch runs first.

    python bench_chat_tps.py --engine gcpu --model VIEW --gpu 0 [--batches 1,8,32,64] [--max-new 512] [--mtp 3]
    python bench_chat_tps.py --engine vllm --model VIEW --gpu 1 [...]
"""
import argparse
import json
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

TOPICS = ["how a CPU cache hierarchy works", "the history of the printing press", "how vaccines train the immune system",
          "TCP congestion control", "the water cycle", "how compilers optimize loops", "the causes of World War I",
          "how solar panels generate electricity", "the rules of chess openings", "how databases use B-trees",
          "photosynthesis", "the design of the Roman aqueducts", "how GPS determines position", "garbage collection in "
          "Java", "the life cycle of stars", "how neural networks learn", "the French Revolution", "plate tectonics",
          "how public-key cryptography works", "the economics of inflation", "how jet engines work", "the human heart",
          "version control with git", "the Silk Road", "how batteries store energy", "Shakespeare's tragedies",
          "how search engines rank pages", "climate feedback loops", "the Unix philosophy", "how bridges carry loads",
          "the Apollo program", "how operating systems schedule processes", "the structure of DNA", "Renaissance art",
          "how MRI machines work", "supply and demand", "how airplanes fly", "the Industrial Revolution",
          "virtual memory and paging", "the theory of evolution", "how 3D printers work", "the Byzantine Empire",
          "how HTTP and TLS work together", "ocean currents", "how electric motors work", "the Cold War",
          "how a hash map is implemented", "volcanoes", "how recommendation systems work", "the Great Wall of China",
          "how blockchains reach consensus", "the nervous system", "functional programming", "the Ming dynasty",
          "how wind turbines work", "black holes", "how Kubernetes schedules containers", "the Maya civilization",
          "how lithium is mined and refined", "quantum computing basics", "how the stock market works", "glaciers",
          "how a GPU executes shaders", "the invention of the telephone"]


# greedy, or the model's recommended sampling (Qwen generation_config.json, what `vllm serve` applies by default)
SAMPLING = {"greedy": dict(gcpu=dict(temperature=0.0), vllm=dict(temperature=0.0)),
            "model": dict(gcpu=dict(temperature=1.0, top_k=20, top_p=0.95), vllm=dict(temperature=1.0, top_k=20, top_p=0.95))}


def prompts(tok, n, offset=0):
    out = []
    same = bool(os.environ.get("TPS_SAME"))           # every row the same prompt (acceptance must not depend on batch)
    for i in range(n):
        if same:
            i = 0
        q = "Write a detailed, well-structured explanation of %s, with examples. Use several paragraphs." % \
            TOPICS[(i + offset) % len(TOPICS)]
        ids = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False)
        out.append(list(ids["input_ids"] if hasattr(ids, "keys") else ids))
    return out


def run_gcpu(a, tok, eos):
    from smoke import boot
    from gcpu_core import abi
    shm = "gcpu_tps_" + a.tag
    extra = ["--adapter", a.adapter, "--dtype", "bfloat16", "--slots", str(max(a.batches)), "--max-model-len", "4096",
             "--decode-buckets", ",".join(str(b) for b in sorted({1, 2, 4, 8, 16, 32, 64, 128, 256} & set(range(1, max(a.batches) + 1)))),
             "--gpu-mem", str(a.gpu_mem)] + (["--spec-mtp", str(a.mtp)] if a.mtp else []) + a.boot_extra.split()
    os.makedirs(a.logdir, exist_ok=True)
    p, ready = boot(a.model, a.gpu, shm, extra, os.path.join(a.logdir, "tps_%s_boot.log" % a.tag))
    gm = ready.get("graph_ms", {})
    print(json.dumps(dict(graph_ms={k: v for k, v in gm.items() if k[0] in "xdu" or k in ("v1x4", "v8x4", "v32x4", "v64x4")})),
          flush=True)
    freeze = not os.environ.get("TPS_NO_FREEZE")      # profilers (nsys) collect through the boot process: keep it running
    if freeze:
        os.kill(p.pid, signal.SIGSTOP)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    c = abi.Client(shm)
    rid = [0]

    def batch(ids_list):
        st0 = c.stats()
        t0 = time.time(); live = {}
        for ids in ids_list:
            rid[0] += 1
            c.submit(rid[0], ids, a.max_new, eos=() if a.ignore_eos else eos, **SAMPLING[a.sampling]["gcpu"], seed=rid[0])
            live[rid[0]] = [0, None, None]
        done = 0
        while done < len(live):
            for r, idx, tk, fl in c.poll():
                L = live[r]; L[0] += 1
                if L[1] is None: L[1] = time.time()
                if fl & abi.TOK_FINAL: L[2] = time.time(); done += 1
            time.sleep(0.0002)
        st1 = c.stats()
        batch.last = {k: st1[k] - st0[k] for k in ("decode_steps", "mixed_steps", "verify_steps", "draft_tokens",
                                                   "accepted_tokens", "iters", "idle_iters", "verify_cap_sum", "verify_room_clamps",
                                                   "verify_nodraft_rows") if k in st1}
        if "pos_tried_0" in st1:                       # per draft position: accepted / tried (given the ones before)
            batch.last["pos_rate"] = [round((st1["pos_acc_%d" % j] - st0["pos_acc_%d" % j]) /
                                            max(1, st1["pos_tried_%d" % j] - st0["pos_tried_%d" % j]), 3) for j in range(a.mtp)]
            batch.last["pos_tried"] = [st1["pos_tried_%d" % j] - st0["pos_tried_%d" % j] for j in range(a.mtp)]
        if os.environ.get("TPS_TIMES"):                # the loop's own timers, per step (microseconds)
            n = max(1, sum(batch.last.get(k, 0) for k in ("decode_steps", "mixed_steps", "verify_steps")))
            for k in ("sched_busy_ns", "step_ns", "draft_ns", "sample_ns", "ph_book_ns", "ph_admit_ns", "ph_choose_ns",
                      "ph_write_ns", "ph_cache_ns", "ph_decide_ns", "ph_sel_ns"):
                if k in st1:
                    batch.last[k.replace("_ns", "_us")] = round((st1[k] - st0[k]) / n / 1000, 1)
        return t0, live
    try:
        return measure(a, tok, batch)
    finally:
        if freeze:
            os.kill(p.pid, signal.SIGCONT)
        c.close(); p.kill()
        for f in (shm, shm + ".info.json"):
            try: os.unlink("/dev/shm/" + f)
            except OSError: pass


def run_vllm(a, tok, eos):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = dict(model=a.model, tokenizer=a.tokenizer, max_model_len=4096, gpu_memory_utilization=a.gpu_mem,
              max_num_seqs=max(a.batches), seed=0, limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=False)
    if a.mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.mtp}
    llm = LLM(**kw)
    sp = SamplingParams(max_tokens=a.max_new, stop_token_ids=eos, seed=0, ignore_eos=a.ignore_eos, **SAMPLING[a.sampling]["vllm"])

    def spec():
        out = {}
        try:
            for m in llm.get_metrics():
                if "spec_decode" in m.name and getattr(m, "value", None) is not None:
                    out[m.name.replace("vllm:spec_decode_", "")] = m.value
        except Exception:  # noqa: BLE001 - metrics are optional
            pass
        return out

    def batch(ids_list):
        s0 = spec()
        t0 = time.time()
        outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids_list], sp, use_tqdm=False)
        t1 = time.time()
        s1 = spec()
        batch.last = {k: s1[k] - s0.get(k, 0) for k in s1 if isinstance(s1[k], (int, float))}
        live = {}
        for i, o in enumerate(outs):
            m = o.metrics
            first = getattr(m, "first_token_ts", None) if m is not None else None
            live[i] = [len(o.outputs[0].token_ids), None, t1]
        return t0, live
    return measure(a, tok, batch)


def measure(a, tok, batch):
    batch(prompts(tok, max(a.batches), offset=17))            # warm-up (other topics order)
    res = []
    for B in a.batches:
        # rounds of different prompts (round k: topics k*B..): one prompt's speed depends on how well its text is
        # drafted, and a different draft depth changes the numerics and so the text; more prompts, less noise
        R = a.rounds or max(2, 16 // B)
        ntok = wall = 0; firsts = []; eng = {}
        for k in range(R):
            t0, live = batch(prompts(tok, B, offset=k * B))
            t_end = max(v[2] for v in live.values())
            ntok += sum(v[0] for v in live.values()); wall += t_end - t0
            firsts += [v[1] - t0 for v in live.values() if v[1] is not None]
            for key, v in (getattr(batch, "last", None) or {}).items():   # counters summed; per-step times averaged
                if isinstance(v, (int, float)):
                    eng[key] = eng.get(key, 0) + (v / R if key.endswith("_us") else v)
                elif key == "pos_tried" or key == "pos_rate":
                    eng.setdefault(key, []).append(v)
        if "pos_tried" in eng:
            # per draft position over all rounds: accepted / tried
            tr = [sum(x[j] for x in eng["pos_tried"]) for j in range(len(eng["pos_tried"][0]))]
            ac = [sum(t * q for t, q in zip((x[j] for x in eng["pos_tried"]), (y[j] for y in eng["pos_rate"])))
                  for j in range(len(tr))]
            eng["pos_rate"] = [round(c / max(1, t), 3) for c, t in zip(ac, tr)]; eng["pos_tried"] = tr
        r = dict(batch=B, rounds=R, tok_s=round(ntok / wall, 1), tokens=ntok, mean_tokens=round(ntok / (B * R), 1),
                 wall_s=round(wall, 3), ttft_ms_max=round(1000 * max(firsts), 1) if firsts else None)
        if eng:
            r["engine"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in eng.items()}
        print(json.dumps(r), flush=True)
        res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["gcpu", "vllm"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="default: MODEL/tokenizer-compat if present, else MODEL")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batches", default="1,8,32,64")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--mtp", type=int, default=3)
    ap.add_argument("--sampling", choices=sorted(SAMPLING), default="greedy",
                    help="greedy, or model: temperature 1.0, top-k 20, top-p 0.95 (Qwen's generation_config)")
    ap.add_argument("--ignore-eos", action="store_true", help="exactly --max-new tokens per request (both engines)")
    ap.add_argument("--rounds", type=int, default=0, help="rounds of different prompts per batch size (0: max(2, 16 // B))")
    ap.add_argument("--adapter", default="vllm32")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--boot-extra", default="")
    ap.add_argument("--tag", default="tps")
    ap.add_argument("--logdir", default=os.path.join(os.path.dirname(ROOT), "logs", "tps"))
    a = ap.parse_args()
    a.batches = [int(x) for x in a.batches.split(",")]
    if a.tokenizer is None:
        tc = os.path.join(a.model, "tokenizer-compat")
        a.tokenizer = tc if os.path.isdir(tc) else a.model
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    eos = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} - {None})
    if a.engine == "vllm":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    res = (run_gcpu if a.engine == "gcpu" else run_vllm)(a, tok, eos)
    print(json.dumps(dict(engine=a.engine, model=a.model, mtp=a.mtp, results=res)))


if __name__ == "__main__":
    main()
