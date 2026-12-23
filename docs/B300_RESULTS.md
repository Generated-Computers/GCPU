# GCPU on NVIDIA B300 (Blackwell Ultra, sm_103)

First runs of GCPU on a B300 node, with what had to change and what is still open. Measured on 2026-12-20/21 on a
shared 8x B300 node; only idle GPUs were used, one at a time unless a row says otherwise.

| | |
|---|---|
| GPU | NVIDIA B300 SXM6 AC, 275 GB, 148 SMs, compute capability 10.3 (`sm_103`) |
| Driver / CUDA | 595.91.07 / CUDA 13.1 (`nvcc` 13.1.115) |
| Host | 2x AMD EPYC 9575F, Ubuntu 26.04.1, kernel 7.0 |
| Python stack | vLLM 0.32.0, torch 2.13.0+cu129, FlashInfer 0.7.0.post1 (`requirements.txt`) |
| GCPU | `f551250` plus the commits of this branch |

## Build

```bash
make -j32 ARCH=sm_103 NVCC=/usr/local/cuda/bin/nvcc      # B300; ARCH=sm_100 also runs on B300 (same 10.x family)
```

Everything builds with CUDA 13.1 (the CUDA 13 graph-API shim from the sm_120 work covers the engine). Without the
libibverbs headers `core/build.sh` now builds the engine and skips only the RDMA tools, with a warning.

## Correctness

| Test | Result |
|---|---|
| `core/tests/acceptance.py --batch-invariant`, Qwen3-8B bf16, 64 requests, 4 client processes | **64/64** token-identical to vLLM; boot process frozen (`T`, 0 CPU ticks) for the whole run; cancel and corrupt-record checks pass |
| `sandbox/csrc/sh_gpu_test` (GPU shell vs its host build, 585 commands) | **585/585** with an 8 KiB stack; 565/585 with the 6 KiB the test used to suggest (20 commands decline: see "GPU stack" below) |
| `scripts/demo.py` (forks, GPU shell, encrypted enclave) | all checks pass; RFC 8439 / 7748 self-test PASS |
| `scripts/test_cpu.sh` | passes, except the two host-jail tests, which cannot run on Ubuntu 23.10+ without an AppArmor profile for `unshare` (see SECURITY_DEPLOYMENT.md item 4) |

## Speed

### Decoding, Qwen3-8B bf16, 1 GPU (`core/tests/bench_throughput.py`, 128 prompt + 256 output tokens)

| Batch | GCPU tok/s | vLLM tok/s | GCPU / vLLM |
|---:|---:|---:|---:|
| 1 | 251.8 | 274.5 | 0.92x |
| 4 | 998.5 | 1,075.3 | 0.93x |
| 8 | 1,965.7 | 2,121.7 | 0.93x |
| 16 | 3,824.9 | 4,138.6 | 0.92x |
| 32 | 7,266.7 | 7,864.5 | 0.92x |
| 64 | 13,783.3 | 13,870.7 | 0.99x |

GCPU used 0.0 s of host CPU in every row (vLLM: 0.23-0.37 s per row). Unlike on the A100, where plain decoding is
within about 1% of vLLM, GCPU is ~7% slower here up to batch 32. Where the time goes:

- The captured decode graph itself is as fast as vLLM's step: 3.64 ms for batch 1, launched from the host.
- Inside the resident loop the step takes ~0.3 ms longer: the scheduler kernel (~50 us per step), sampling and the
  loop turn (~20 us), and ~190 us that depend on the loop's **mixed (prefill) graphs**. With one mixed graph,
  batch 1 runs at 266-268 tok/s (any size: 128, 2048 or 4096 tokens); with two or more, at 254 tok/s, even two
  identical 2048-token graphs, although decode steps never run them. Extra decode-bucket graphs cost nothing.
- The model's kernels do not get slower (3.84 ms of kernel time per step either way, from an nsys trace); the
  time is lost between the scheduler and the step graph. Moving the mixed graphs under one more IF node did not
  change it (254.0 vs 253.1 tok/s), so it is not the number of IF nodes in the loop body.
- `nsys --cuda-graph-trace=node` adds ~2 us per graph node to every device-side launch in the loop (measured on a
  synthetic loop), so it cannot show these gaps: it turns them into ~1 ms.

`--mixed-chunks 2048` (one mixed graph) recovers most of the gap for decoding (267 vs 275 tok/s at batch 1) but
makes short prefills run the 2048-token graph (18 ms instead of 4 ms for 128 tokens), so it is not a default.

### Sandbox (`bench/sandbox_scale_bench.py`, no model)

| Workload | B300 | A100 (README) |
|---|---|---|
| 128-branch patch matrix, 500 files | 239 ms (bwrap + copy: 2.16 s) | 0.33 s (bwrap: 24.4 s) |
| 1,000 isolated tool turns, plain / encrypted | **0.52 s / 0.57 s** (bwrap: 4.25 s) | 0.72 s / 0.78 s (bwrap: 94 s) |

The turn latency was 1.45 s before this branch: the Python API allocated and zeroed a 4 MiB buffer per call
(~0.8 ms; 5x the GPU time of a small command). The bwrap baseline is much faster on this host than on the A100's,
so the speedup over it is smaller (8x, not 130x); GCPU's own times are better than on the A100.

## GPU stack

The GPU shell guards its recursion with a stack budget computed from the static call-chain depth of the kernel
that runs it, measured with ptxas on sm_80 (`sbx_tools.h`: agentd chain 4,800 B; `sh_gpu_test`: 4,608 B).
sm_103 code needs more stack. `tests/stack_budget.py` (ptxas, CUDA 13.1):

| | sm_80 | sm_103 | budget |
|---|---:|---:|---:|
| `agd_kernel` (agentd) static chain | <= 4,800 B | **5,008 B** | 4,800 B, now 5,120 B for sm_100 and newer (`SBX_AGD_CHAIN`) |
| `k_cases` (`sh_gpu_test`) static chain | 4,048 B | 4,000 B | 4,096 B |
| frames on the recursion path (`sh_assign_word`, `sh_brace`, `bin_input`) | 0, 256, 296 B | 728, 568, 1,032 B | |

With the old 4,800 B budget, agentd's room for `make` and nested shells left 368 B instead of the 576 B margin for
stack that ptxas does not count, so a deep recipe could overflow the stack (CUDA error 700 for the whole context)
instead of declining. The margin itself is enough on sm_103: `sh_gpu_test` with the room set up to 576 B too large
never faulted. The larger frames make deep commands decline sooner at the same room: at the 6 KiB stack the test
used to suggest, 20 of 585 commands decline (none fail); at 8 KiB, none.

## GPU python3

The released package (`python-3.12-sm80-3`) holds only sm_80 code and cannot load on a B300 (npyvm now says so and how
to build one). This branch builds python3 for Blackwell with `ARCH=sm_100` (one build for B200 and B300; 366 MiB cubin, 5 min of
ptxas + nvlink with 16 jobs) and fixes a crash it hit on Blackwell: ptxas for sm_100 keeps values in uniform registers
(one per warp) across the points where a diverged warp switches paths, and the threads that spun next to the executor
overwrote them, so `python3 -c 'print(sum(i for i in range(5)))'` faulted the GPU. The executor now runs alone in its
warp (thread roles in `gcpu_rt.cpp`; the A100 build runs the same code, but **has not been rerun on an A100**).
Results on the B300: `vm/native/npy_diff.py` **70/74** repos identical to native CPython (as on the A100; the 4 others
print temp-file names, need ctypes, or ResourceWarnings), unittest 0.124 s (A100: 0.143 s);
`sandbox/tests/agentd_py.py` and `test_npyvm_mps.py` PASS; `examples/03` passes (tamper -> 403, replay -> 400).
Per-call overhead is higher than on the A100: 100 encrypted Python + SQLite jobs take 5.6 s (A100: 1.7 s); not
profiled yet. The released package stays sm_80-only; `package.py --arch sm_100` names a Blackwell package.

## Not done yet

- **RDMA lanes:** not tested (no libibverbs headers on this node); streaming numbers above use shared memory.
- **Qwen4 / hybrid models, MTP, tensor parallel:** not run yet.
- **`--slots 1`** cannot boot (any GPU): a one-slot KV pool is exactly one sequence long and the engine asks for one
  block more; the error says "hybrid:" for a non-hybrid model. Not changed here.
