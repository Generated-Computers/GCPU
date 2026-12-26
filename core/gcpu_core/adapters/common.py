"""What every library adapter shares: allocating the model-ABI buffers and handing a captured step over as a raw
cudaGraph_t.

The adapter contract (boot time only):
    load()                         load the model and allocate KV + ABI buffers
    capture(kind, size, rows)      capture one step as a raw cudaGraph_t (int); kind is GRAPH_DECODE or GRAPH_MIXED
    buffers()                      device pointers and geometry of the model ABI (see csrc/abi.h, GcpuBoot)
    mixed_rows                     rows a MIXED graph can take (1: the library cannot pack several sequences)
"""
import ctypes
import os

import torch

_CU = None


def _cu():
    global _CU
    if _CU is None:
        _CU = ctypes.CDLL("libcuda.so.1")
    return _CU


class ABIBuffers:
    """The tensors the GPU scheduler rewrites before every replay (vLLM's names and dtypes)."""

    def __init__(self, max_tokens, max_rows, max_blocks_per_seq, vocab, device, max_logits=None):
        T, R = max_tokens, max_rows
        G = self.max_logits = max(max_logits or R, R)      # logits rows (a VERIFY graph has one per token)
        self.input_ids = torch.zeros(T, dtype=torch.long, device=device)
        self.positions = torch.zeros(T, dtype=torch.long, device=device)
        self.slot_mapping = torch.zeros(T, dtype=torch.long, device=device)
        self.block_table = torch.zeros(R, max_blocks_per_seq, dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros(R, dtype=torch.int32, device=device)
        self.query_start_loc = torch.zeros(R + 1, dtype=torch.int32, device=device)
        self.logits_idx = torch.zeros(G, dtype=torch.long, device=device)
        self.logits = torch.zeros(G, vocab, dtype=torch.float32, device=device)

    def add_draft(self, rows, k, hidden, dtype):
        """EAGLE-3 state: the draft graphs advance it in place (ids, pos, hid, step), gcpu sets it up per step."""
        dev, T = self.seq_lens.device, self.input_ids.shape[0]
        self.d_rows, self.d_k = rows, k
        self.d_ids = torch.zeros(rows, dtype=torch.long, device=dev)      # input token of each draft row
        self.d_pos = torch.zeros(rows, dtype=torch.long, device=dev)      # its position
        self.d_lim = torch.zeros(rows, dtype=torch.long, device=dev)      # draft KV is written below this position
        self.d_gidx = torch.zeros(rows, dtype=torch.long, device=dev)     # first replay: row of the target's hidden
        self.d_first = torch.zeros(1, dtype=torch.long, device=dev)       # 1: the next replay is the first
        self.d_step = torch.zeros(1, dtype=torch.long, device=dev)        # replays done this step
        self.d_seq = torch.zeros(rows, dtype=torch.int32, device=dev)
        self.d_slot = torch.zeros(rows, dtype=torch.long, device=dev)
        self.d_qsl = torch.arange(rows + 1, dtype=torch.int32, device=dev)
        self.d_hid = torch.zeros(rows, hidden, dtype=dtype, device=dev)   # draft hidden carried between replays
        self.d_chid = torch.zeros(T, hidden, dtype=dtype, device=dev)     # target hidden (fc of aux) per step token
        self.d_drafts = torch.zeros(k, rows, dtype=torch.long, device=dev)

    def all(self):
        out = [self.input_ids, self.positions, self.slot_mapping, self.block_table, self.seq_lens,
               self.query_start_loc, self.logits_idx, self.logits]
        if hasattr(self, "d_ids"):
            out += [self.d_ids, self.d_pos, self.d_lim, self.d_gidx, self.d_first, self.d_step, self.d_seq, self.d_slot,
                    self.d_qsl, self.d_hid, self.d_chid, self.d_drafts]
        return out

    def dummy(self, kind, size, rows):
        """A harmless step for warm-up and capture: every token writes the trash block 0."""
        from ..engine import GRAPH_DECODE, GRAPH_VERIFY
        if hasattr(self, "d_ids"):
            for t in (self.d_ids, self.d_pos, self.d_lim, self.d_gidx, self.d_first, self.d_step):
                t.zero_()
        for t in (self.input_ids, self.positions, self.slot_mapping, self.block_table, self.logits_idx):
            t.zero_()
        self.seq_lens.zero_()
        if kind == GRAPH_VERIFY:
            self.logits_idx[:size] = torch.arange(size, device=self.seq_lens.device)
        if kind == GRAPH_DECODE:
            self.query_start_loc[:rows + 1] = torch.arange(rows + 1, dtype=torch.int32, device=self.seq_lens.device)
            self.seq_lens[:rows] = 1
            self.logits_idx[:rows] = torch.arange(rows, device=self.seq_lens.device)
        else:
            self.query_start_loc.fill_(size)
            self.query_start_loc[0] = 0
            self.seq_lens[0] = size
            if kind != GRAPH_VERIFY:
                self.logits_idx[0] = size - 1

    def dummy_rows(self, kind, size, rows):
        """A timing step: `size` tokens spread over min(rows, size) equal rows (the per-token cost of a step of
        many sequences; long-context attention is added by the GPU's own running measurements)."""
        from ..engine import GRAPH_DECODE, GRAPH_DRAFT, GRAPH_VERIFY
        if kind in (GRAPH_DECODE, GRAPH_DRAFT):
            return self.dummy(kind, size, rows)
        dev, r = self.seq_lens.device, min(rows, size)
        for t in (self.input_ids, self.slot_mapping, self.block_table, self.logits_idx):
            t.zero_()
        self.seq_lens.zero_()
        qsl = torch.tensor([size * i // r for i in range(r + 1)], dtype=torch.int32, device=dev)
        self.query_start_loc.fill_(size)
        self.query_start_loc[:r + 1] = qsl
        lens = qsl[1:] - qsl[:-1]
        self.seq_lens[:r] = lens
        self.logits_idx[:r] = (qsl[1:] - 1).long()
        if kind == GRAPH_VERIFY:
            self.logits_idx[:size] = torch.arange(size, device=dev)
        row = torch.repeat_interleave(torch.arange(r, device=dev), lens.long())
        self.positions[:size] = torch.arange(size, device=dev) - qsl[:-1].long()[row]

    def pointers(self):
        p = dict(input_ids=self.input_ids.data_ptr(), positions=self.positions.data_ptr(),
                 slot_mapping=self.slot_mapping.data_ptr(), block_table=self.block_table.data_ptr(),
                 seq_lens=self.seq_lens.data_ptr(), logits_idx=self.logits_idx.data_ptr(),
                 logits=self.logits.data_ptr(), query_start_loc=self.query_start_loc.data_ptr())
        if hasattr(self, "d_ids"):
            p.update(d_ids=self.d_ids.data_ptr(), d_pos=self.d_pos.data_ptr(), d_lim=self.d_lim.data_ptr(),
                     d_gidx=self.d_gidx.data_ptr(), d_first=self.d_first.data_ptr(), d_step=self.d_step.data_ptr(),
                     d_drafts=self.d_drafts.data_ptr(), d_rows=self.d_rows, d_k=self.d_k)
        return p


_MEMCPY_FIX = None
if os.environ.get("GCPU_MEMCPY_KERNEL_ONLY") == "1":
    # Only the literal "1" counts as enabled; "0" or other values must not turn it on.
    # WDDS/WSL drivers segfault in cudaGraphInstantiate when captured graphs embedded under a conditional
    # graph node contain MEMCPY nodes; rewrite them as equivalent copy-kernel nodes (kernel-only children).
    try:
        _MEMCPY_FIX = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "memcpy_fix.so"))
        # Require the signed return convention. A cached v1 binary reports failures as successes.
        _MEMCPY_FIX.convert_memcpy_nodes_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _MEMCPY_FIX.convert_memcpy_nodes_v2.restype = ctypes.c_int
    except (OSError, AttributeError) as e:
        raise RuntimeError(f"Rebuild memcpy_fix.so with `make memcpy-fix ARCH=<your arch>` (see docs/blackwell-sm120.md; {e})") from e


# Merge the chains of tiny device-to-device copy nodes that vLLM's metadata builders leave in every captured step into
# one kernel node each (libgcpu_core's gcpu_graph_merge_copies). MERGED counts [graphs touched, copy nodes merged].
_MERGE_COPIES = os.environ.get("GCPU_MERGE_COPIES", "0") == "1"
MERGED = [0, 0]


def _merge_copies(raw):
    from ..engine import lib
    L = lib()
    L.gcpu_graph_merge_copies.argtypes = [ctypes.c_void_p]
    L.gcpu_graph_merge_copies.restype = ctypes.c_int
    rc = L.gcpu_graph_merge_copies(ctypes.c_void_p(raw))
    if rc < 0:
        err = L.gcpu_engine_error().decode()
        cleanup = _cu().cuGraphDestroy(ctypes.c_void_p(raw))
        raise RuntimeError(f"merging the copy nodes of a captured graph failed (rc={rc}: {err}; graph destroy rc={cleanup})")
    if rc:
        MERGED[0] += 1
        MERGED[1] += rc


def capture_raw(step, stream, pool, keep):
    """Run step() once (warm-up), then capture it and return the raw cudaGraph_t as an int.

    PyTorch's capture is used for its allocator (graph-private pool shared by all graphs of this adapter), but
    the graph itself is taken out of the stream capture with the driver API and an empty capture is handed back
    to torch, so gcpu can embed the graph as a child node of its resident loop."""
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()                                                  # lazy init: compile, autotune, cuBLAS handles
    torch.cuda.synchronize()
    g, raw = torch.cuda.CUDAGraph(), ctypes.c_void_p()
    with torch.cuda.stream(stream):
        g.capture_begin(pool=pool)
        step()
        rc1 = _cu().cuStreamEndCapture(ctypes.c_void_p(stream.cuda_stream), ctypes.byref(raw))   # keep the real graph
        rc2 = _cu().cuStreamBeginCapture_v2(ctypes.c_void_p(stream.cuda_stream), 0)            # empty one for torch
        g.capture_end()
    torch.cuda.synchronize()
    if rc1 or rc2 or not raw.value:
        raise RuntimeError(f"capture handoff failed: {rc1}, {rc2}")
    if _MERGE_COPIES:
        _merge_copies(raw.value)
    if _MEMCPY_FIX is not None:
        rc = _MEMCPY_FIX.convert_memcpy_nodes_v2(raw, 0)
        if rc < 0:
            # A failed rewrite can leave missing edges. Never instantiate or replay that graph.
            cleanup = _cu().cuGraphDestroy(raw)
            raise RuntimeError(f"memcpy conversion failed (rc={rc}, graph destroy rc={cleanup})")
    keep.append(g)                                              # keeps the graph's private memory alive
    return raw.value


@torch.inference_mode()
def time_graphs(abi, graphs, stream, reps=3):
    """Replay each captured graph on a harmless dummy step and return its duration in ns (the scheduler's cost
    model; it keeps refining it on the GPU). graphs: [(kind, size, rows, raw)]."""
    cu, out = _cu(), []
    st = ctypes.c_void_p(stream.cuda_stream)
    for kind, size, rows, raw in graphs:
        abi.dummy_rows(kind, size, rows)
        torch.cuda.synchronize()
        ex = ctypes.c_void_p()
        if cu.cuGraphInstantiateWithFlags(ctypes.byref(ex), ctypes.c_void_p(raw), ctypes.c_ulonglong(0)):
            raise RuntimeError("cuGraphInstantiate failed")
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        cu.cuGraphLaunch(ex, st)
        e0.record(stream)
        for _ in range(reps):
            cu.cuGraphLaunch(ex, st)
        e1.record(stream)
        e1.synchronize()
        out.append(int(e0.elapsed_time(e1) / reps * 1e6))
        cu.cuGraphExecDestroy(ex)
    abi.dummy(graphs[0][0], graphs[0][1], graphs[0][2])
    torch.cuda.synchronize()
    return out
