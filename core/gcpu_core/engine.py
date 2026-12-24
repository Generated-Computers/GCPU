"""ctypes binding to libgcpu_core.so (boot process only)."""
import ctypes
import os

GRAPH_DECODE, GRAPH_MIXED, GRAPH_VERIFY, GRAPH_DRAFT, GRAPH_PREFILL_FRESH, GRAPH_PREFILL_CONT, GRAPH_CATCHUP = 1, 2, 3, 4, 5, 6, 7
MAX_FIXED = 64
MAX_GRAPHS = 320
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(os.environ.get("GCPU_CORE_LIB") or os.path.join(os.path.dirname(__file__), "libgcpu_core.so"))
        _LIB.gcpu_engine_error.restype = ctypes.c_char_p
        _LIB.gcpu_abi_sizes.restype = ctypes.c_size_t
        _LIB.gcpu_engine_shm_bytes.restype = ctypes.c_size_t
        _LIB.gcpu_engine_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        for f in ("gcpu_engine_launch", "gcpu_engine_query", "gcpu_engine_sync"):
            getattr(_LIB, f).argtypes = [ctypes.c_void_p]
        _LIB.gcpu_engine_destroy.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _LIB.gcpu_engine_plan_ipc.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _LIB.gcpu_follower_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        _LIB.gcpu_follower_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        _LIB.gcpu_engine_debug_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return _LIB


U32, VP = ctypes.c_uint32, ctypes.c_void_p


class GcpuBoot(ctypes.Structure):
    _fields_ = [("nslots", U32), ("nblocks", U32), ("block_size", U32), ("max_blocks_per_seq", U32),
                ("max_model_len", U32), ("max_prompt", U32), ("req_cap", U32), ("tok_cap", U32),
                ("vocab", U32), ("logits_stride", U32), ("max_tokens", U32), ("max_rows", U32),
                ("idle_poll_us", U32), ("n_graphs", U32), ("prefix_cache", U32), ("coalesce_us", U32),
                ("nlanes", U32), ("record_wait_us", U32), ("tp_size", U32), ("tp_rank", U32),
                ("max_logits", U32), ("vocab_offset", U32), ("vocab_total", U32),
                ("spec_k", U32), ("spec_nmin", U32), ("spec_nmax", U32),
                ("spec_method", U32), ("draft_rows", U32), ("mixed_nlog", U32), ("n_ckpt", U32),
                ("hybrid", U32), ("ids_i32", U32), ("nfg", U32), ("pg_sm_row", U32),
                ("ngram_n", U32), ("ngram_eos", U32), ("ngram_stride", U32), ("debug_step", U32),
                ("fg_bs", U32 * 64), ("fg_width", U32 * 64), ("fg_circular", U32 * 64), ("fg_sm_row", U32 * 64),
                ("fg_nblk", U32 * 64), ("fg_off", U32 * 64), ("fg_spb", U32), ("pf_pad", U32),
                ("graph_kind", U32 * MAX_GRAPHS), ("graph_size", U32 * MAX_GRAPHS), ("graph_rows", U32 * MAX_GRAPHS), ("graph_ns", U32 * MAX_GRAPHS),
                ("graphs", VP * MAX_GRAPHS),
                ("input_ids", VP), ("positions", VP), ("slot_mapping", VP), ("block_table", VP),
                ("seq_lens", VP), ("logits_idx", VP), ("logits", VP), ("query_start_loc", VP),
                ("d_ids", VP), ("d_pos", VP), ("d_lim", VP), ("d_gidx", VP), ("d_first", VP), ("d_step", VP),
                ("d_drafts", VP),
                ("fg_bt", VP * 64), ("sm_base", VP), ("ngram_ctx", VP), ("is_padding", VP), ("nacc", VP),
                ("kv_pool", VP), ("kv_page_bytes", ctypes.c_uint64), ("cu_tok", VP), ("cu_greedy", VP), ("c_ids", VP)]


def _graph_fields(b, abi, graphs):
    for i, (kind, size, rows, g, *ns) in enumerate(graphs):
        b.graph_kind[i], b.graph_size[i], b.graph_rows[i], b.graphs[i] = kind, size, rows, g
        b.graph_ns[i] = int(ns[0]) if ns else 0
    b.n_graphs = len(graphs)
    for k in ("input_ids", "positions", "slot_mapping", "block_table", "seq_lens", "logits_idx", "logits", "query_start_loc"):
        setattr(b, k, abi[k])
    for k in ("nblocks", "block_size", "max_blocks_per_seq", "max_model_len", "max_prompt", "vocab", "logits_stride",
              "max_tokens", "max_rows", "max_logits", "vocab_offset", "vocab_total", "mixed_nlog"):
        setattr(b, k, abi[k])
    if abi.get("hybrid"):                                # state-space hybrid model (vllm32 adapter)
        b.hybrid, b.ids_i32, b.pg_sm_row = 1, abi.get("ids_i32", 0), abi["pg_sm_row"]
        b.pf_pad = abi.get("pf_pad", 0)                 # PREFILL graphs: P prompt rows + P padding rows
        fx = abi["fixed"]
        assert len(fx) <= MAX_FIXED
        b.nfg = len(fx)
        for i, f in enumerate(fx):
            b.fg_bt[i], b.fg_width[i], b.fg_bs[i] = f["bt"], f["width"], f["block_size"]
            b.fg_circular[i], b.fg_sm_row[i] = f["circular"], f["sm_row"]
            b.fg_nblk[i] = f.get("nblk", 1)
        b.sm_base, b.is_padding = abi["sm_base"], abi["is_padding"]
        b.nacc = abi.get("nacc", 0) or None
        b.ngram_ctx, b.ngram_n, b.ngram_eos, b.ngram_stride = abi["ngram_ctx"], abi["ngram_n"], abi["ngram_eos"], abi["ngram_stride"]
        b.kv_pool, b.kv_page_bytes = abi.get("kv_pool") or None, abi.get("kv_page_bytes", 0)   # prompt-cache page copies
    if "d_ids" in abi:                                   # EAGLE-3 draft state
        for k in ("d_ids", "d_pos", "d_lim", "d_gidx", "d_first", "d_step", "d_drafts"):
            setattr(b, k, abi[k])
        b.draft_rows, b.spec_k, b.spec_method = abi["d_rows"], abi["d_k"], 2
        if abi.get("cu_tok"):                            # first drafts from the step's own draft-head pass
            b.cu_tok, b.cu_greedy = abi["cu_tok"], abi["cu_greedy"]
            b.c_ids = abi.get("c_ids") or None              # CATCHUP graphs (after sampling) instead of the in-graph pass


class Engine:
    def __init__(self, abi, graphs, shm_name, nslots, req_cap=64, tok_cap=1 << 14, idle_poll_us=50, prefix_cache=True,
                 coalesce_us=1000, lanes=16, record_wait_us=2000, tp_size=1, spec_k=0, spec_n=(2, 4), debug_step=False,
                 prompt_cache=0):
        """abi: dict from Adapter.buffers(); graphs: [(kind, size_tokens, rows, raw_cudaGraph_t_ptr[, ns])], ns = the
        measured duration of one replay (lets the GPU scheduler plan steps by cost; 0 = unknown). lanes: client
        lanes (each with req_cap request records and tok_cap token records)."""
        L = lib()
        assert L.gcpu_abi_sizes(3) == ctypes.sizeof(GcpuBoot), "GcpuBoot layout mismatch"
        b = GcpuBoot()
        b.nslots, b.nblocks, b.block_size = nslots, abi["nblocks"], abi["block_size"]
        b.max_blocks_per_seq, b.max_model_len = abi["max_blocks_per_seq"], abi["max_model_len"]
        b.max_prompt, b.req_cap, b.tok_cap = abi["max_prompt"], req_cap, tok_cap
        b.vocab, b.logits_stride, b.max_tokens, b.max_rows = abi["vocab"], abi["logits_stride"], abi["max_tokens"], abi["max_rows"]
        b.idle_poll_us, b.n_graphs, b.prefix_cache, b.coalesce_us = idle_poll_us, len(graphs), int(prefix_cache), coalesce_us
        b.nlanes, b.record_wait_us = lanes, record_wait_us
        b.tp_size, b.tp_rank = tp_size, 0
        b.spec_k, b.spec_nmin, b.spec_nmax = spec_k, spec_n[0], spec_n[1]
        b.spec_method = 1 if spec_k else 0
        b.debug_step = int(debug_step)
        b.n_ckpt = int(prompt_cache)                     # hybrid: recurrent-state checkpoints (prompt cache)
        _graph_fields(b, abi, graphs)                    # an EAGLE draft (in abi) sets spec_method = 2
        self._boot = b
        h = ctypes.c_void_p()
        rc = L.gcpu_engine_create(ctypes.byref(b), shm_name.encode(), ctypes.byref(h))
        if rc != 0:
            raise RuntimeError(f"gcpu_engine_create failed ({rc}): {L.gcpu_engine_error().decode()}")
        self.h, self.L, self.shm_name = h, L, shm_name

    def launch(self):
        rc = self.L.gcpu_engine_launch(self.h)
        if rc:
            raise RuntimeError(self.L.gcpu_engine_error().decode())

    def done(self):
        """True once the resident loop has exited; raises if the GPU loop faulted."""
        rc = self.L.gcpu_engine_query(self.h)
        if rc not in (0, 600):                         # 600 = cudaErrorNotReady (still running)
            raise RuntimeError(f"resident loop failed: CUDA error {rc}")
        return rc == 0

    def sync(self):
        rc = self.L.gcpu_engine_sync(self.h)
        if rc:
            raise RuntimeError(self.L.gcpu_engine_error().decode())

    def destroy(self, unlink=True):
        self.L.gcpu_engine_destroy(self.h, int(unlink))

    def debug_step(self):
        """debug_step mode: run one iteration of the loop from the host; returns (cuda error, step info dict)."""
        info = (ctypes.c_uint32 * 64)()
        rc = self.L.gcpu_engine_debug_step(self.h, info)
        n = info[4]
        return rc, dict(op=info[0], graph=info[1], nrows=info[2], ntok=info[3], iters=info[5],
                        rows=[(info[8 + 4 * i], info[9 + 4 * i], info[10 + 4 * i], info[11 + 4 * i]) for i in range(min(n, 12))])

    def plan_handle(self):
        """Tensor parallel: the CUDA IPC handle (bytes) of the plan this engine publishes for ranks > 0."""
        buf = ctypes.create_string_buffer(64)
        rc = self.L.gcpu_engine_plan_ipc(self.h, buf)
        if rc != 64:
            raise RuntimeError(f"gcpu_engine_plan_ipc failed ({rc}): {self.L.gcpu_engine_error().decode()}")
        return buf.raw


class Follower(Engine):
    """Tensor parallel rank > 0: a resident loop that copies rank 0's plan over NVLink and replays the same graph
    (this rank's shard). Same launch/done/sync/destroy as Engine."""

    def __init__(self, abi, graphs, plan_handle, tp_size, tp_rank):
        L = lib()
        assert L.gcpu_abi_sizes(3) == ctypes.sizeof(GcpuBoot), "GcpuBoot layout mismatch"
        b = GcpuBoot()
        b.tp_size, b.tp_rank = tp_size, tp_rank
        _graph_fields(b, abi, graphs)
        self._boot = b
        h = ctypes.c_void_p()
        rc = L.gcpu_follower_create(ctypes.byref(b), plan_handle, ctypes.byref(h))
        if rc != 0:
            raise RuntimeError(f"gcpu_follower_create failed ({rc}): {L.gcpu_engine_error().decode()}")
        self.h, self.L, self.shm_name = h, L, None

    def counters(self):
        out = (ctypes.c_uint64 * 3)()
        if self.L.gcpu_follower_stats(self.h, out) != 3:
            raise RuntimeError(self.L.gcpu_engine_error().decode())
        return dict(plans=out[0], steps=out[1], skipped=out[2])
