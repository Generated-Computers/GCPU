"""Is a bf16 divergence a bug or rounding? Teacher-forced logit errors against an fp32 ground truth.

    python attn_parity.py MODEL reqs.json ref.json REQ_ID [REQ_ID ...]

For each request: feed prompt + the reference's own output tokens and compare the logits at every output step
from four paths: gcpu paged attention with FlashAttention (bf16), gcpu paged attention with the gather+SDPA
reference (bf16), HF's native SDPA path (bf16), and HF in fp32 (ground truth). gcpu paths run exactly as the
engine runs them: prefill in chunks through the paged KV, then one decode step per token.
"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from gcpu_core.adapters import hf as H  # noqa: E402
from gcpu_core.engine import GRAPH_DECODE, GRAPH_MIXED  # noqa: E402

model_path, req_path, ref_path = sys.argv[1:4]
ids = [int(x) for x in sys.argv[4:]]
reqs = {r["id"]: r for r in json.load(open(req_path))}
refs = json.load(open(ref_path))["refs"]
CHUNK = 512
ad = H.HFAdapter(model_path, "bfloat16", max_model_len=2048, nslots=2, max_rows=8, max_tokens=CHUNK)
ad.load()
BS = ad.block_size
b = ad.abi


@torch.inference_mode()
def gcpu_logits(prompt, outs, attn):
    """Emulate the scheduler for one request in slot 0 using blocks 1..; return logits per output step."""
    ad.attn = attn
    for c in ad.k_cache + ad.v_cache:
        c.zero_()
    blocks = list(range(1, ad.max_blocks_per_seq + 1))
    b.block_table.zero_()
    b.block_table[0, :len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    slot = lambda p: blocks[p // BS] * BS + p % BS  # noqa: E731
    res, p0, P = [], 0, len(prompt)
    while p0 < P:                                   # chunked prefill, chunk graph size CHUNK (padded)
        n = min(CHUNK, P - p0)
        toks = prompt[p0:p0 + n] + [0] * (CHUNK - n)
        b.input_ids[:CHUNK] = torch.tensor(toks)
        b.positions[:CHUNK] = torch.tensor([p0 + i if i < n else 0 for i in range(CHUNK)])
        b.slot_mapping[:CHUNK] = torch.tensor([slot(p0 + i) if i < n else i % BS for i in range(CHUNK)])
        b.seq_lens[0] = p0 + n
        b.query_start_loc[0], b.query_start_loc[1] = 0, n
        b.logits_idx[0] = n - 1
        ad._step(GRAPH_MIXED, CHUNK, 1)
        p0 += n
    res.append(b.logits[0].clone())
    for k, t in enumerate(outs[:-1]):              # decode, teacher-forced with the reference tokens
        p = P + k
        b.input_ids[0], b.positions[0], b.slot_mapping[0] = t, p, slot(p)
        b.seq_lens[0] = p + 1
        b.query_start_loc[0], b.query_start_loc[1] = 0, 1
        ad._step(GRAPH_DECODE, 1, 1)
        res.append(b.logits[0].clone())
    return torch.stack(res)


@torch.inference_mode()
def hf_logits(model, prompt, outs):
    x = torch.tensor([prompt + outs[:-1]], device="cuda")
    return model(input_ids=x, use_cache=False).logits[0, len(prompt) - 1:].float()


results = {}
paths = {}
for rid in ids:
    prompt, outs = reqs[rid]["tokens"], refs[str(rid)]["tokens"]
    paths[rid] = {"flash": gcpu_logits(prompt, outs, "flash").cpu(), "sdpa": gcpu_logits(prompt, outs, "sdpa").cpu()}
ad.model.set_attn_implementation("sdpa")
for rid in ids:
    paths[rid]["hf_bf16"] = hf_logits(ad.model, reqs[rid]["tokens"], refs[str(rid)]["tokens"]).cpu()
del ad.model, ad.k_cache, ad.v_cache
torch.cuda.empty_cache()
from transformers import AutoModelForCausalLM  # noqa: E402
m32 = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
for rid in ids:
    truth = hf_logits(m32, reqs[rid]["tokens"], refs[str(rid)]["tokens"]).cpu()
    row = {"prompt_len": len(reqs[rid]["tokens"]), "steps": truth.shape[0]}
    for name in ("flash", "sdpa", "hf_bf16"):
        err = (paths[rid][name] - truth).abs().max(dim=-1).values
        row[f"{name}_vs_fp32_maxerr_mean"] = round(float(err.mean()), 3)
        row[f"{name}_vs_fp32_maxerr_max"] = round(float(err.max()), 3)
        row[f"{name}_argmax_agrees_with_fp32"] = f"{int((paths[rid][name].argmax(-1) == truth.argmax(-1)).sum())}/{truth.shape[0]}"
    results[rid] = row
print(json.dumps(results, indent=1))
