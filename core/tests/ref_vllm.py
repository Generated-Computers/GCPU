"""Reference: vLLM's own offline engine (LLM.generate), greedy.

    python ref_vllm.py MODEL DTYPE requests.json out.json [--max-model-len N] [--max-num-seqs N]

requests.json: [{"id", "tokens", "max_new", "eos"}]. Writes {id: {"tokens", "margins"}} where margins[i] is the
gap between the top-2 log-probabilities at output step i (to tell real bugs from near-tie flips).
Set VLLM_BATCH_INVARIANT=1 in the environment for batch-invariant numerics.
"""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("dtype"); ap.add_argument("reqs"); ap.add_argument("out")
ap.add_argument("--max-model-len", type=int, default=2048)
ap.add_argument("--max-num-seqs", type=int, default=256)
ap.add_argument("--tp", type=int, default=1, help="tensor_parallel_size (CUDA_VISIBLE_DEVICES lists the GPUs)")
a = ap.parse_args()

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

import os  # noqa: E402
reqs = json.load(open(a.reqs))
kw = {}
if os.environ.get("VLLM_BATCH_INVARIANT") == "1":   # batch-invariant mode needs an explicit attention backend
    kw["attention_backend"] = "FLASH_ATTN" if a.dtype in ("bfloat16", "float16") else "TRITON_ATTN"
llm = LLM(model=a.model, dtype=a.dtype, max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
          enable_prefix_caching=False, seed=0, gpu_memory_utilization=0.85, tensor_parallel_size=a.tp, **kw)
params = [SamplingParams(temperature=0.0, max_tokens=r["max_new"], stop_token_ids=r["eos"] or None,
                         ignore_eos=not r["eos"], logprobs=2, detokenize=False) for r in reqs]
t0 = time.time()
outs = llm.generate([TokensPrompt(prompt_token_ids=r["tokens"]) for r in reqs], params, use_tqdm=False)
dt = time.time() - t0
res, ntok = {}, 0
for r, o in zip(reqs, outs):
    c = o.outputs[0]
    margins = []
    for lp in c.logprobs or []:
        v = sorted((x.logprob for x in lp.values()), reverse=True)
        margins.append(float(v[0] - v[1]) if len(v) > 1 else None)
    res[str(r["id"])] = {"tokens": list(c.token_ids), "margins": margins}
    ntok += len(c.token_ids)
json.dump({"refs": res, "seconds": dt, "tokens": ntok}, open(a.out, "w"))
print(json.dumps({"ref_requests": len(res), "ref_tokens": ntok, "ref_seconds": round(dt, 1),
                  "ref_tok_s": round(ntok / dt, 1)}))
