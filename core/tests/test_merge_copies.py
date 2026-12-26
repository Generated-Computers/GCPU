"""GCPU_MERGE_COPIES: chains of small device-to-device copy nodes in a captured graph become one kernel node each, with
the same results. Captures a step with independent copies, a 2-D strided copy, a copy that reads what the copy before
it wrote (must stay ordered), a kernel between two chains and a copy larger than the merge limit, merges it, replays it
and compares every buffer with the same step run eagerly.

usage: CUDA_VISIBLE_DEVICES=N python core/tests/test_merge_copies.py
"""
import ctypes
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gcpu_core.adapters import common  # noqa: E402


def make():
    g = torch.Generator(device="cuda").manual_seed(0)
    B = dict(src=torch.randint(0, 1 << 30, (4096,), device="cuda", dtype=torch.int32, generator=g),
             bt=torch.randint(0, 1 << 30, (64, 20), device="cuda", dtype=torch.int32, generator=g),
             big=torch.randn(1 << 19, device="cuda", generator=g))                 # 2 MiB: above the merge limit
    for name, n in (("a", 64), ("b", 64), ("c", 64), ("x", 16), ("y", 16), ("f", 256)):
        B[name] = torch.zeros(n, device="cuda", dtype=torch.int32)
    B["d"] = torch.zeros(8, 6, device="cuda", dtype=torch.int32)
    B["h"] = torch.zeros(4, 4, device="cuda", dtype=torch.int32)
    B["bigout"] = torch.zeros(1 << 19, device="cuda")
    B["bytes"] = torch.zeros(7, device="cuda", dtype=torch.uint8)
    B["bsrc"] = torch.arange(7, device="cuda", dtype=torch.uint8)
    return B


def step(B):
    B["a"][:16].copy_(B["src"][:16])                 # chain 1: independent copies
    B["b"][:32].copy_(B["src"][100:132])
    B["c"][:8].copy_(B["src"][7:15])                  # unaligned source offset
    B["x"][:8].copy_(B["src"][200:208])
    B["y"][:8].copy_(B["x"][:8])                      # reads x: must run after the copy before
    B["bytes"].copy_(B["bsrc"])                       # 7 bytes: the byte path
    B["f"].add_(B["a"][0])                            # a kernel ends the chain
    B["d"][:, :4].copy_(B["bt"][:8, :4])             # chain 2: strided rows
    B["h"].copy_(B["bt"][:4, 4:8])
    B["c"][8:12].copy_(B["a"][:4])
    B["bigout"].copy_(B["big"])                       # not merged


def run(merge):
    B = make()
    stream = torch.cuda.Stream()
    pool, keep = torch.cuda.graph_pool_handle(), []
    raw = common.capture_raw(lambda: step(B), stream, pool, keep)
    ref = {k: v.clone() for k, v in B.items()}        # capture_raw ran the step once eagerly
    for k, v in B.items():                            # reset the outputs, then replay the graph
        if k not in ("src", "bt", "big", "bsrc"):
            v.zero_()
    before = list(common.MERGED)
    if merge:
        common._merge_copies(raw)
    merged = common.MERGED[1] - before[1]
    cu, ex = common._cu(), ctypes.c_void_p()
    assert cu.cuGraphInstantiateWithFlags(ctypes.byref(ex), ctypes.c_void_p(raw), ctypes.c_ulonglong(0)) == 0
    st = ctypes.c_void_p(stream.cuda_stream)
    assert cu.cuGraphLaunch(ex, st) == 0
    torch.cuda.synchronize()
    bad = [k for k in B if not torch.equal(B[k], ref[k])]
    return merged, bad


if __name__ == "__main__":
    for merge in (False, True):
        merged, bad = run(merge)
        print(f"merge={merge}: merged {merged} copy nodes, mismatching buffers: {bad or 'none'}")
        assert not bad, bad
        assert (merged > 0) == merge
    print("OK")
