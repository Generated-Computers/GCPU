"""Reference: the library's own greedy generate, one request at a time (batch 1, standard HF attention).

    python ref_hf.py MODEL DTYPE requests.json out.json
requests.json: [{"id", "tokens", "max_new", "eos"}]. Writes {id: {"tokens", "margins"}} where margins[i] is the
gap between the top-2 logits at output step i (to tell real bugs from near-tie flips).
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM

model_path, dtype, req_path, out_path = sys.argv[1:5]
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype), attn_implementation="sdpa").cuda().eval()
reqs = json.load(open(req_path))
out, t0, ntok = {}, time.time(), 0
with torch.inference_mode():
    for r in reqs:
        ids = torch.tensor([r["tokens"]], device="cuda")
        g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=r["max_new"], do_sample=False,
                           temperature=None, top_p=None, top_k=None, eos_token_id=r["eos"] or None,
                           pad_token_id=(r["eos"] or [0])[0], output_scores=True, return_dict_in_generate=True)
        toks = g.sequences[0, ids.shape[1]:].tolist()
        margins = []
        for s in g.scores:
            t2 = torch.topk(s[0].float(), 2).values
            margins.append(float(t2[0] - t2[1]))
        out[str(r["id"])] = {"tokens": toks, "margins": margins}
        ntok += len(toks)
json.dump({"refs": out, "seconds": time.time() - t0, "tokens": ntok}, open(out_path, "w"))
print(json.dumps({"ref_requests": len(out), "ref_tokens": ntok, "ref_seconds": round(time.time() - t0, 1),
                  "ref_tok_s_sequential": round(ntok / (time.time() - t0), 1)}))
