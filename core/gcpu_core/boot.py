"""Boot an gcpu engine: the only phase that needs the CPU.

    python -m gcpu_core.boot --model PATH --shm gcpu0 [--adapter vllm|hf] [--dtype bfloat16] ...

Loads the model with a library adapter, captures its graphs, starts the GPU-resident loop with one launch
and then parks. After the READY line the process does no per-request or per-token work: it can be
SIGSTOPped (freeze test) and the engine keeps serving clients through /dev/shm/<shm>. The process must stay
alive (it owns the CUDA context); it exits when a client sets ctrl.stop and the loop has stopped.

Tensor parallel (--tp N, CUDA_VISIBLE_DEVICES listing N GPUs): this process is rank 0 and starts ranks 1..N-1
(same command with --rank r). Every rank loads its shard and captures the same graphs; rank 0 runs the scheduling
loop, the others a loop that follows rank 0's plan over NVLink. All N processes can be SIGSTOPped after READY
(their pids are in the READY line).
"""
import argparse
import json
import os
import ctypes
import signal
import sys
import time


def claim_shm(name, probe_s=0.3):
    """Refuse to boot onto the shm name of a live engine (its heartbeat advances); remove a stale one."""
    path = f"/dev/shm/{name}"
    if not os.path.exists(path):
        return
    import mmap
    import struct
    from .abi import OFF
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size >= 4096:
            m = mmap.mmap(f.fileno(), 4096, prot=mmap.PROT_READ)
            hb = lambda: struct.unpack_from("<Q", m, OFF["heartbeat"])[0]  # noqa: E731
            h0 = hb(); time.sleep(probe_s); h1 = hb()
            m.close()
            if h1 != h0:
                raise SystemExit(f"an engine is running on {path} (heartbeat advancing); use another --shm")
    os.unlink(path)


def _merged_copies():
    """[graphs, copy nodes] that GCPU_MERGE_COPIES=1 merged (None when off)."""
    from .adapters import common
    return list(common.MERGED) if common._MERGE_COPIES else None


def resident_blocks(a):
    """Thread blocks of GCPU's own kernels that stay resident while the model runs: agentd's dispatcher and workers,
    python3's serve kernels (plus the bridge kernel of its MPS sidecar) and the C toolchain's slots. Each can take a
    whole SM (up to 255 registers per thread)."""
    if not a.agentd:
        return 0
    w = max(1, min(a.agentd_workers or int(os.environ.get("AGENTD_WORKERS") or 4), a.agentd))
    n = w + 1
    if os.environ.get("AGENTD_PYTHON_NATIVE") or a.agentd_python or a.agentd_py_cubin:
        n += a.agentd_py_slots or int(os.environ.get("AGENTD_PY_SLOTS") or w)
        n += os.environ.get("AGENTD_NPY_MPS") == "1"
    if os.environ.get("AGENTD_CC_FS"):
        n += int(os.environ.get("AGENTD_CC_SLOTS") or w)
    return n


def reserve_resident_sms(a):
    """Blackwell: vLLM runs the MoE of models like Qwen4 with TRT-LLM's kernels (FlashInfer), whose routing kernel for
    medium token counts is a grid-synchronized kernel with one block on every SM but a reserve
    (FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS, default 8). Its blocks wait for each other, so if GCPU's resident
    kernels hold more SMs than the reserve, it never finishes and the engine stops (seen on B300: agentd + python3 =
    10 blocks). Add them to the reserve, unless it was set by hand."""
    key = "FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS"
    n = resident_blocks(a)
    if n and key not in os.environ:
        os.environ[key] = str(8 + n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="vllm", choices=["vllm", "hf", "vllm32"],
                    help="vllm32: vLLM >= 0.32 runner for hybrid state-space models (Qwen4-35B-A3B)")
    ap.add_argument("--prefill-sizes", default="1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384",
                    help="vllm32: prefill graph sizes per row (rows of up to this many tokens; GCPU_PREFILL_PAD=0: "
                         "exactly, a prompt is split into these; with padding rows, sizes <= 1 + spec_k are skipped)")
    ap.add_argument("--prefill-rows", default="1,2,4,8,16,32,64,128",
                    help="vllm32: prompt rows of the prefill graphs (P rows x T tokens, P*T <= the largest size; "
                         "only P <= the largest decode bucket: 128 needs buckets up to 128 or more)")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vllm32: gpu_memory_utilization for the KV pool")
    ap.add_argument("--debug-steps", action="store_true",
                    help="debugging: the GPU loop stops after each iteration; this process relaunches it, syncs and logs "
                         "every model step (uses the CPU; do not freeze)")
    ap.add_argument("--shm", default="gcpu0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-tokens", type=int, default=None)
    ap.add_argument("--decode-buckets", default="1,2,4,8,16,24,32")
    ap.add_argument("--mixed-chunks", "--prefill-chunks", dest="mixed_chunks", default="128,256,512,1024,2048",
                    help="token budgets of the mixed (prefill + decode) graphs; the largest is the step budget")
    ap.add_argument("--no-compile", action="store_true", help="vllm: no torch.compile (faster boot, slower steps)")
    ap.add_argument("--lanes", type=int, default=16, help="client lanes (each client, local or RDMA, owns one)")
    ap.add_argument("--req-cap", type=int, default=64, help="request records per lane")
    ap.add_argument("--tok-cap", type=int, default=1 << 14, help="token records per lane")
    ap.add_argument("--record-wait-us", type=int, default=2000,
                    help="how long the GPU waits for an incomplete request record before rejecting it")
    ap.add_argument("--idle-poll-us", type=int, default=50)
    ap.add_argument("--no-prefix-cache", action="store_true", help="no GPU prefix cache (blocks are freed on release)")
    ap.add_argument("--coalesce-us", type=int, default=1000,
                    help="an idle engine waits up to this long after a new prompt/tool result for more arrivals")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs (CUDA_VISIBLE_DEVICES must list them)")
    ap.add_argument("--spec-ngram", type=int, default=0, metavar="K",
                    help="speculative decoding with n-gram (prompt lookup) drafts: up to K tokens per row (0 = off)")
    ap.add_argument("--spec-n", default="2,4", help="n-gram match length: min,max")
    ap.add_argument("--spec-draft", default=None, metavar="PATH",
                    help="speculative decoding with an EAGLE-3 draft head (e.g. RedHatAI/Qwen3-32B-speculator.eagle3)")
    ap.add_argument("--spec-k", type=int, default=3, help="EAGLE-3: draft tokens per step")
    ap.add_argument("--spec-mtp", type=int, default=0, metavar="K",
                    help="vllm32: speculative decoding with the model's own MTP head, up to K drafts per step")
    ap.add_argument("--attention-backend", default=None, help="vllm: e.g. FLASH_ATTN, TRITON_ATTN")
    ap.add_argument("--custom-ops", default=None, help="vllm: compilation custom_ops, comma-separated, e.g. +rms_norm")
    ap.add_argument("--verify-sizes", default="8,16,32,64,128,256", help="token budgets of the VERIFY graphs")
    ap.add_argument("--kv-block", type=int, default=64, metavar="TOKENS",
                    help="vllm32: tokens per attention KV page (0: vLLM's choice, 16). On hybrid models vLLM pads small "
                         "attention pages up to the recurrent-state page; Qwen4-35B-A3B: 64 fills the same 2.1 MiB pages "
                         "with 4x the tokens, at the same decode speed")
    ap.add_argument("--prompt-cache", type=int, default=1024, metavar="N",
                    help="vllm32 (hybrid models): keep N recurrent-state checkpoints (at most 1024, least recently used "
                         "first out, also when KV blocks run short) of prompt prefixes: a SUBMIT's ckpt field (e.g. the "
                         "shared system + tools prompt), the end of every new prompt, where the next turn of a "
                         "conversation resumes (GCPU_PROMPT_CACHE_TAIL=0: off), and every GCPU_PROMPT_CACHE_STRIDE "
                         "(16384) tokens of a prefill (0: off); 0 = no cache")
    ap.add_argument("--kv-chunk", type=int, default=0, metavar="TOKENS",
                    help="give requests KV this many tokens at a time instead of their whole turn (prompt + max_new); "
                         "when the pool is short, a running request waits and later continues from the prefix cache. "
                         "0 (default): the whole turn at admission. Not for tensor parallel")
    ap.add_argument("--tenant-isolation", action="store_true",
                    help="prefix cache per client lane: no cross-tenant prefix sharing (and no timing side channel on it)")
    ap.add_argument("--agentd", type=int, default=0, metavar="N",
                    help="start the GPU agent runtime (sandbox/csrc/agentd.cu) with N agent slots on one engine lane")
    ap.add_argument("--agentd-shm", default=None, help="agentd region name in /dev/shm (default: <shm>-agentd)")
    ap.add_argument("--agentd-think", type=int, default=0, help="agentd: 1 = the model reasons (<think>) every turn")
    ap.add_argument("--agentd-separate", action="store_true",
                    help="agentd: launch its kernel on its own stream after the engine, instead of making it a node of the "
                         "engine's resident graph (the default: one launch starts the whole system)")
    ap.add_argument("--agentd-fold", action="store_true", help=argparse.SUPPRESS)   # the default now; kept for old scripts
    ap.add_argument("--agentd-tok", default=None, help="agentd: GPU tokenizer tables (default: found or built for the model in sandbox/data)")
    ap.add_argument("--agentd-workers", type=int, default=0,
                    help="agentd: worker blocks that run agents in parallel (default: AGENTD_WORKERS or 4)")
    ap.add_argument("--agentd-data-mib", type=int, default=64, help="agentd: VRAM file data per agent (MiB)")
    ap.add_argument("--agentd-arena-mib", type=int, default=64, help="agentd: tool scratch arena per agent (MiB)")
    ap.add_argument("--agentd-inodes", type=int, default=16384, help="agentd: inodes per agent workspace")
    ap.add_argument("--agentd-python", default=None, metavar="SNAP",
                    help="agentd: python3 on the GPU from this zygote snapshot (rvvm run --snapshot; sets AGENTD_PYTHON)")
    ap.add_argument("--agentd-py-cubin", default=None, help="agentd: JIT-compiled pyvm kernel (rvvm jitc --pyvm --cubin-out)")
    ap.add_argument("--agentd-py-slots", type=int, default=0, help="agentd: python3 calls that run at once (default: workers)")
    ap.add_argument("--agentd-gpu-only", action="store_true",
                    help="agentd: GPU-only system. No host jail or network exists: every task is GPU-only whatever its "
                         "profile, and a call the GPU cannot run returns 'not available on this GPU system: <program>'")
    ap.add_argument("--cc-explicit", action="store_true",
                    help="Confidential Computing explicit-DMA mode: zero /dev/shm and zero cudaHostRegisterMapped; "
                         "engine + agentd rings live solely in GPU HBM behind X25519 + ChaCha20-Poly1305 gateways")
    ap.add_argument("--cc-http-port", type=int, default=0,
                    help="With --cc-explicit: serve sealed HTTP enclave gateway (/v1/cc/*) on 127.0.0.1:<port>")
    ap.add_argument("--cc-api-keys", default=None,
                    help="With --cc-http-port: API keys spec for multi-tenant Bearer auth")
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)       # set for ranks > 0 by rank 0
    ap.add_argument("--dist-init", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    reserve_resident_sms(a)
    if a.kv_block and a.adapter == "vllm32" and not os.environ.get("GCPU_KV_BLOCK"):
        os.environ["GCPU_KV_BLOCK"] = str(a.kv_block)    # read by the vllm32 adapter when it builds vLLM's config
    if a.kv_chunk > 0:
        os.environ["GCPU_KV_CHUNK"] = str(a.kv_chunk)  # read by the engine library when it builds the system
    if a.tenant_isolation:
        os.environ["GCPU_TENANT_ISOLATION"] = "1"     # read by the engine library when it builds the system
    cc_explicit = bool(a.cc_explicit or int(os.environ.get("GCPU_CC_EXPLICIT", "0")))
    if cc_explicit:
        os.environ["GCPU_CC_EXPLICIT"] = "1"
        os.environ["AGENTD_CC_EXPLICIT"] = "1"
        os.environ["AGENTD_GPU_ONLY"] = "1"
        a.agentd_gpu_only = True
    if (a.tp > 1 or a.spec_ngram or a.spec_draft) and a.adapter not in ("vllm", "vllm32"):
        raise SystemExit("--tp and speculative decoding need the vllm adapter")
    if sum(map(bool, (a.spec_ngram, a.spec_draft, a.spec_mtp))) > 1:
        raise SystemExit("choose one: --spec-ngram, --spec-draft or --spec-mtp")
    if a.spec_mtp and a.adapter != "vllm32":
        raise SystemExit("--spec-mtp needs the vllm32 adapter")
    agent_tok = None
    if a.agentd and a.rank == 0:            # before the weights: agents on another model's tokenizer would read garbage
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sandbox", "py"))
        import model_tok
        try:
            agent_tok = model_tok.agent_table(a.model, a.agentd_tok, log=lambda m: print(m, file=sys.stderr, flush=True))
        except model_tok.Unsupported as ex:
            raise SystemExit("--agentd: the GPU agent runtime does not support this model: %s" % ex)

    t0 = time.time()
    followers = []
    if a.rank == 0:
        if not cc_explicit:
            claim_shm(a.shm)
        if a.tp > 1:                                    # start ranks 1..tp-1: same arguments, their own rank
            import subprocess
            from .adapters.vllm import _dist_init_method
            a.dist_init = _dist_init_method()
            args = list(argv if argv is not None else sys.argv[1:])
            for r in range(1, a.tp):
                followers.append(subprocess.Popen([sys.executable, "-m", "gcpu_core.boot", *args, "--rank", str(r),
                                                   "--dist-init", a.dist_init], stdout=subprocess.DEVNULL))
    else:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG: never outlive rank 0
    if a.agentd:
        # Two resident kernels share this context (engine loop + agentd). CUDA normally shrinks device-wide local
        # memory again after a kernel that needed more; the next such launch must then grow it, which waits for an
        # idle device: a deadlock behind a resident kernel. Keep local memory at its maximum instead (set on the
        # primary context before anything initialises CUDA).
        import ctypes as _ct
        _cu = _ct.CDLL("libcuda.so.1")
        if _cu.cuInit(0) == 0:
            _n = _ct.c_int()
            _cu.cuDeviceGetCount(_ct.byref(_n))
            for _i in range(_n.value):
                _d = _ct.c_int()
                if _cu.cuDeviceGet(_ct.byref(_d), _i) == 0:
                    _rc = _cu.cuDevicePrimaryCtxSetFlags(_d, 0x10)    # CU_CTX_LMEM_RESIZE_TO_MAX
                    if _rc:
                        print(json.dumps(dict(event="WARN", msg="cuDevicePrimaryCtxSetFlags rc=%d" % _rc)), file=sys.stderr)
    import torch
    from .engine import GRAPH_CATCHUP, GRAPH_DECODE, GRAPH_DRAFT, GRAPH_MIXED, GRAPH_PREFILL_CONT, GRAPH_PREFILL_FRESH, GRAPH_VERIFY, Engine
    dec = sorted(int(x) for x in a.decode_buckets.split(","))
    mx = sorted(int(x) for x in a.mixed_chunks.split(","))
    ver = sorted(int(x) for x in a.verify_sizes.split(",")) if (a.spec_ngram or a.spec_draft) else []
    common = dict(max_model_len=a.max_model_len, block_size=a.block_size, nslots=a.slots, max_rows=max(dec),
                  max_tokens=max(mx + dec + ver), kv_tokens=a.kv_tokens)
    pfs = sorted(int(x) for x in a.prefill_sizes.split(",")) if a.adapter == "vllm32" else []
    if a.adapter == "vllm32":
        from .adapters.vllm32 import VLLM32Adapter
        ad = VLLM32Adapter(a.model, a.dtype, max_model_len=a.max_model_len, nslots=a.slots, max_rows=max(dec),
                           max_tokens=max(pfs + dec), tp=a.tp, rank=a.rank, dist_init=a.dist_init,
                           gpu_memory_utilization=a.gpu_mem, spec_k=a.spec_ngram or a.spec_mtp, mtp=bool(a.spec_mtp),
                           max_logits=max(dec) * (1 + (a.spec_ngram or a.spec_mtp)))
        # hybrid model: the prefix cache needs recurrent-state checkpoints (--prompt-cache N; 0 = off)
        a.no_prefix_cache = a.no_prefix_cache or a.prompt_cache == 0
    elif a.adapter == "vllm":
        from .adapters.vllm import VLLMAdapter
        ad = VLLMAdapter(a.model, a.dtype, compile=not a.no_compile, tp=a.tp, rank=a.rank, dist_init=a.dist_init,
                         max_logits=max(ver + dec), draft=a.spec_draft, draft_k=a.spec_k if a.spec_draft else 0,
                         mixed_nlog=max(ver + dec) if ver else 0, attention_backend=a.attention_backend,
                         custom_ops=a.custom_ops.split(",") if a.custom_ops else None,
                         **common)
    else:
        from .adapters.hf import HFAdapter
        ad = HFAdapter(a.model, a.dtype, **common)
    ad.load()
    t_load = time.time()
    session = ad.capture_session() if hasattr(ad, "capture_session") else None
    if session is not None:
        session.__enter__()
    graphs = [(GRAPH_DECODE, b, b, ad.capture(GRAPH_DECODE, b, b)) for b in dec]
    if a.adapter == "vllm32":                            # hybrid: prefill graphs (P rows x T tokens), fresh and continuing
        prs = sorted(int(x) for x in a.prefill_rows.split(","))
        for k in (GRAPH_PREFILL_FRESH, GRAPH_PREFILL_CONT):   # rows: P prompt rows (+ P padding rows: see vllm32)
            graphs += [(k, P * t, ad.prefill_rows(P), ad.capture(k, P * t, ad.prefill_rows(P)))
                       for t in ad.prefill_sizes(pfs) for P in prs if P == 1 or (P * t <= max(pfs) and P <= max(dec))]
        mx = []
    graphs += [(GRAPH_MIXED, c, min(c, ad.mixed_rows), ad.capture(GRAPH_MIXED, c, min(c, ad.mixed_rows))) for c in mx]
    if a.adapter == "vllm32":                            # hybrid: uniform VERIFY(R rows x (1 + c drafts))
        ver = []
        graphs += [(GRAPH_VERIFY, R * (1 + c), R, ad.capture(GRAPH_VERIFY, R * (1 + c), R))
                   for c in range(1, (a.spec_ngram or a.spec_mtp) + 1) for R in dec]
    graphs += [(GRAPH_VERIFY, v, min(v, max(dec)), ad.capture(GRAPH_VERIFY, v, min(v, max(dec)))) for v in ver]
    if a.spec_draft or a.spec_mtp:                       # one draft replay per decode bucket
        graphs += [(GRAPH_DRAFT, b, b, ad.capture(GRAPH_DRAFT, b, b)) for b in dec]
    if a.spec_mtp and getattr(ad, "cu_after", False):    # the draft head after sampling, one per DECODE / VERIFY graph
        graphs += [(GRAPH_CATCHUP, s, r, ad.capture(GRAPH_CATCHUP, s, r))
                   for (k, s, r, _) in list(graphs) if k in (GRAPH_DECODE, GRAPH_VERIFY)]
    if session is not None:
        session.__exit__(None, None, None)              # tp: registers the graphs' all-reduce buffers on all ranks
    from .adapters.common import time_graphs
    ns = time_graphs(ad.abi, graphs, ad.stream)          # tp: all ranks replay in lockstep (collectives)
    graphs = [g + (t,) for g, t in zip(graphs, ns)]
    t_cap = time.time()
    if a.rank > 0:
        return follow(a, ad, graphs)
    eng = Engine(ad.buffers(), graphs, a.shm, nslots=a.slots, req_cap=a.req_cap, tok_cap=a.tok_cap,
                 idle_poll_us=a.idle_poll_us, prefix_cache=not a.no_prefix_cache,
                 coalesce_us=a.coalesce_us, lanes=a.lanes, record_wait_us=a.record_wait_us, tp_size=a.tp,
                 spec_k=a.spec_ngram, spec_n=tuple(int(x) for x in a.spec_n.split(",")), debug_step=a.debug_steps,
                 prompt_cache=a.prompt_cache if a.adapter == "vllm32" else 0)
    if a.tp > 1:
        ad.broadcast(eng.plan_handle())
        ad.barrier()                                     # every follower's loop is running
    t_inst = time.time()
    agentd = None
    if a.agentd:                                         # same process and CUDA context as the engine, before the freeze
        sbx = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sandbox", "py")
        sys.path.insert(0, sbx)
        import agentd_host
        import ctypes as _ct
        eng.L.gcpu_engine_shm.restype = _ct.c_void_p
        eng.L.gcpu_engine_shm.argtypes = [_ct.c_void_p]
        eng.L.gcpu_engine_dshm.restype = _ct.c_void_p
        eng.L.gcpu_engine_dshm.argtypes = [_ct.c_void_p]
        tokp = agent_tok
        # allocations and copies first: once the resident loop runs, they would wait for an idle device
        if a.agentd_workers:
            os.environ["AGENTD_WORKERS"] = str(a.agentd_workers)
        if a.agentd_gpu_only:
            os.environ["AGENTD_GPU_ONLY"] = "1"
        if a.agentd_python:
            os.environ["AGENTD_PYTHON"] = a.agentd_python
        if a.agentd_py_cubin:
            os.environ["AGENTD_PY_CUBIN"] = a.agentd_py_cubin
        if a.agentd_py_slots:
            os.environ["AGENTD_PY_SLOTS"] = str(a.agentd_py_slots)
        eng_ptr = eng.L.gcpu_engine_dshm(eng.h) if cc_explicit else eng.L.gcpu_engine_shm(eng.h)
        agentd = agentd_host.prepare(eng_ptr, a.agentd_shm or (a.shm + "-agentd"), tokp, a.agentd,
                                     think=a.agentd_think, ino=a.agentd_inodes, data=a.agentd_data_mib << 20,
                                     arena=a.agentd_arena_mib << 20)
    if agentd and not a.agentd_separate:
        # agentd's persistent kernel becomes a root node of the engine's resident graph: one launch starts the system
        agentd_host.fold(agentd, eng.L, eng.h)
    eng.launch()
    if agentd:
        if a.agentd_separate:
            # after the engine: launching the engine's graph behind a resident kernel blocks; this kernel launch does not
            # (its stack was allocated by the warm-up in prepare, and local memory never shrinks: LMEM_RESIZE_TO_MAX)
            agentd_host.launch(agentd)
        else:
            agentd_host.mark_running(agentd)
    info = dict(event="READY", pid=os.getpid(), shm=a.shm, adapter=a.adapter, model=a.model, dtype=a.dtype,
                tp=a.tp, follower_pids=[f.pid for f in followers],
                ca_max_mib=round(getattr(ad, "ca_max_bytes", 0) / 2**20, 1),
                vocab=ad.vocab, kv_blocks=ad.nblocks, block_size=a.block_size, kv_gib=round(ad.kv_bytes / 2**30, 2),
                decode_buckets=dec, mixed_chunks=mx, mixed_rows=ad.mixed_rows, prefix_cache=not a.no_prefix_cache, coalesce_us=a.coalesce_us,
                lanes=a.lanes, shm_mib=round(eng.L.gcpu_engine_shm_bytes(eng.h) / 2**20, 1),
                graph_ms={(f"v{r}x{sz // r}" if k == GRAPH_VERIFY and a.adapter == "vllm32" else
                           f"{'dmvxfcu'[k - 1]}{sz // r if k >= 5 else sz}{'x%d' % r if k >= 5 and r > 1 else ''}"): round(t / 1e6, 2)
                          for k, sz, r, _, t in graphs},
                spec_ngram=a.spec_ngram, spec_draft=a.spec_draft, spec_mtp=a.spec_mtp, merged_copies=_merged_copies(),
                spec_k=a.spec_k if a.spec_draft else a.spec_mtp, verify_sizes=ver,
                attn_backend=getattr(ad, "backend", getattr(ad, "attn", None)), load_s=round(t_load - t0, 1), capture_s=round(t_cap - t_load, 1),
                instantiate_s=round(t_inst - t_cap, 1), gpu_mem_gib=round(torch.cuda.memory_reserved() / 2**30, 1),
                agentd=(dict(shm=None if cc_explicit else (a.agentd_shm or (a.shm + "-agentd")),
                             agents=a.agentd, lane=agentd[2], gpu_only=bool(a.agentd_gpu_only),
                             cc_explicit=cc_explicit, **agentd_host.programs(agentd))
                        if agentd else None),
                cc_explicit=cc_explicit,
                cc_http_port=a.cc_http_port if (cc_explicit and a.cc_http_port) else None)
    if cc_explicit and a.cc_http_port:
        import threading as _th
        import uvicorn as _uv
        _fe = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sandbox", "py", "frontend")
        if _fe not in sys.path:
            sys.path.insert(0, _fe)
        from cc_enclave_api import create_cc_enclave_app
        _cc_app = create_cc_enclave_app(
            eng.L, eng.h,
            agentd_lib=(agentd[0] if agentd else None),
            agentd_handle=(agentd[1] if agentd else None),
            api_keys=a.cc_api_keys,
            gpu_index=0,
            model_name=os.path.basename(a.model.rstrip("/")),
        )
        _th.Thread(
            target=lambda: _uv.run(_cc_app, host="127.0.0.1", port=a.cc_http_port, log_level="warning"),
            daemon=True,
        ).start()
    print(json.dumps(info), flush=True)
    info_path = None if cc_explicit else ("/dev/shm/%s.info.json" % a.shm)
    if info_path:
        try:
            with open(os.open(info_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                json.dump(dict(info, gpu=os.environ.get("GCPU_HOST_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES", ""), prompt_cache=a.prompt_cache,
                               kv_block=a.kv_block, t_ready=time.time(),
                               cpu_at_ready=sum(os.times()[:2])), f)
        except OSError:
            info_path = None

    # park: no work per request/token. Wake rarely only to notice that the loop has stopped.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if a.debug_steps:                                    # one iteration per launch, from here, with a log line per step
        eng.sync()
        history = []
        while True:
            rc, info = eng.debug_step()
            if rc:
                print(json.dumps(dict(event="DEBUG_FAULT", rc=rc, error=eng.L.gcpu_engine_error().decode(),
                                      last_steps=history[-6:])), file=sys.stderr, flush=True)
                os._exit(4)
            if info["op"]:
                history.append(info)
                print("STEP " + json.dumps(info), file=sys.stderr, flush=True)
            import mmap as _m, struct as _s
            if int(open(f"/dev/shm/{a.shm}", "rb").read(68)[64:68] != b"\0\0\0\0"):   # ctrl.stop set by a client
                eng.debug_step()
                break
            if not info["op"]:
                time.sleep(0.0005)
    while not eng.done():
        time.sleep(0.5)
        dead = [f.pid for f in followers if f.poll() is not None]
        if dead:                                         # the loop would wait for them forever in a collective
            print(json.dumps(dict(event="FAILED", pid=os.getpid(), dead_followers=dead)), flush=True)
            os._exit(3)
    eng.sync()
    for f in followers:
        f.wait(timeout=60)
    print(json.dumps(dict(event="STOPPED", pid=os.getpid())), flush=True)
    eng.destroy(unlink=not cc_explicit)
    for p_ in (info_path, None if cc_explicit else ("/dev/shm/%s.frontend.json" % a.shm)):
        if p_:
            try:
                os.unlink(p_)
            except OSError:
                pass
    if agentd and not cc_explicit:                                           # the agentd region goes with the system
        try:
            os.unlink("/dev/shm/" + (a.agentd_shm or (a.shm + "-agentd")))
        except OSError:
            pass


def follow(a, ad, graphs):
    """Tensor parallel rank > 0: run the follower loop until rank 0's plan says stop."""
    from .engine import Follower
    handle = ad.broadcast(None)
    f = Follower(ad.buffers(), graphs, handle, a.tp, a.rank)
    f.launch()
    ad.barrier()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while not f.done():
        time.sleep(0.5)
    f.sync()
    print(json.dumps(dict(event="FOLLOWER_STOPPED", rank=a.rank, pid=os.getpid(), **f.counters())), file=sys.stderr, flush=True)
    f.destroy()


if __name__ == "__main__":
    main()
