"""Exactness of gcpu's agent path: every turn gcpu served (base turn, then each resume after a tool result)
must equal vLLM's own batch-1 `generate` on the same full history.

    VLLM_BATCH_INVARIANT=1 python tests/agent_ref.py --run logs/step3/agents_TAG_gcpu.json --gpu 3

gcpu computed each turn from KV it kept across turns (parked requests), found in its prefix cache (repetitions,
preempted agents) or recomputed after preemption, inside dynamic batches. The reference recomputes the whole
history from scratch in a batch of one with prefix caching off. Both run vLLM's batch-invariant kernels, so the
tokens must be identical. Each turn is checked on gcpu's own history up to that turn (teacher forcing).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--gpu", default="3")
ap.add_argument("--gpu-mem-util", type=float, default=0.85)
a = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
run = json.load(open(a.run))
cfg = run["config"]

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

from agents import build_workload  # noqa: E402

tok = AutoTokenizer.from_pretrained(run["model"])
kw = dict(model=run["model"], dtype=run["dtype"], max_model_len=cfg["max_model_len"], max_num_seqs=1,
          enable_prefix_caching=False, seed=0, gpu_memory_utilization=a.gpu_mem_util)
if os.environ.get("VLLM_BATCH_INVARIANT") == "1":
    kw["attention_backend"] = "FLASH_ATTN" if run["dtype"] in ("bfloat16", "float16") else "TRITON_ATTN"
llm = LLM(**kw)

report, total, exact = [], 0, 0
cases = {f"agents_{A}_context_{C}": (A, C) for A, C in
         (tuple(int(x) for x in c.lower().split("x")) for c in cfg["cases"].split(","))}
for case in run["cases"]:
    A, C = cases[case["base_case"]]
    wl = build_workload(tok, A, C, cfg["turns"], seed_salt=cfg["seed"])
    prompts, maxes = [], []
    for i in range(A):
        out, hist = case["outputs"][i], list(wl["prompts"][i])
        prompts.append(list(hist)); maxes.append((i, -1, out[:1]))
        hist += out[:1]
        for t in range(cfg["turns"]):
            hist += wl["tools"][t][i]
            got = out[1 + t * cfg["decode"]: 1 + (t + 1) * cfg["decode"]]
            prompts.append(list(hist)); maxes.append((i, t, got))
            hist += got
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts],
                        [SamplingParams(temperature=0.0, max_tokens=len(m[2]), ignore_eos=True, detokenize=False)
                         for m in maxes], use_tqdm=False)
    bad = []
    for j, ((i, t, got), o) in enumerate(zip(maxes, outs)):
        ref = list(o.outputs[0].token_ids)
        total += 1
        if ref == got:
            exact += 1
        else:
            k = next(q for q in range(len(got)) if q >= len(ref) or ref[q] != got[q])
            bad.append(dict(actor=i, turn=t, first_diff=k, context=len(prompts[j])))
    report.append(dict(case=case["name"], turns=len(maxes), exact=len(maxes) - len(bad), mismatches=bad[:10]))
    print(json.dumps(report[-1]), flush=True)
res = dict(run=a.run, turns_total=total, turns_exact=exact, batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"),
           engine_stats=run.get("engine_stats"), cases=report)
print(json.dumps({k: v for k, v in res.items() if k != "cases" and k != "engine_stats"}))
json.dump(res, open(a.run.replace(".json", "_ref.json"), "w"), indent=1)
