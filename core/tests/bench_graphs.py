"""Time each captured library graph alone (no engine loop): what one decode / mixed step costs.

    python bench_graphs.py --adapter vllm|hf --model PATH [--dtype bfloat16] [--max-model-len 2048]
"""
import argparse
import ctypes
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
from gcpu_core.engine import GRAPH_DECODE, GRAPH_MIXED  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default="vllm")
ap.add_argument("--model", required=True)
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--max-model-len", type=int, default=2048)
ap.add_argument("--decode", default="1,8,32,64")
ap.add_argument("--mixed", default="128,512,2048")
ap.add_argument("--kv-tokens", type=int, default=65536)
a = ap.parse_args()
dec = [int(x) for x in a.decode.split(",")]
mx = [int(x) for x in a.mixed.split(",")]
kw = dict(max_model_len=a.max_model_len, nslots=max(dec), max_rows=max(dec), max_tokens=max(mx), kv_tokens=a.kv_tokens)
if a.adapter == "vllm":
    from gcpu_core.adapters.vllm import VLLMAdapter
    ad = VLLMAdapter(a.model, a.dtype, **kw)
else:
    from gcpu_core.adapters.hf import HFAdapter
    ad = HFAdapter(a.model, a.dtype, **kw)
ad.load()
cu = ctypes.CDLL("libcuda.so.1")
out = {}
for kind, size in [(GRAPH_DECODE, b) for b in dec] + [(GRAPH_MIXED, c) for c in mx]:
    rows = size if kind == GRAPH_DECODE else min(size, ad.mixed_rows)
    g = ad.capture(kind, size, rows)
    ex = ctypes.c_void_p()
    assert cu.cuGraphInstantiateWithFlags(ctypes.byref(ex), ctypes.c_void_p(g), ctypes.c_ulonglong(0)) == 0
    s = ad.stream
    st = ctypes.c_void_p(s.cuda_stream)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        cu.cuGraphLaunch(ex, st)
    e0.record(s)
    for _ in range(20):
        cu.cuGraphLaunch(ex, st)
    e1.record(s)
    e1.synchronize()
    out[f"{'decode' if kind == GRAPH_DECODE else 'mixed'}{size}_ms"] = round(e0.elapsed_time(e1) / 20, 3)
print(json.dumps({"adapter": a.adapter, "dtype": a.dtype, "max_model_len": a.max_model_len, **out}))
