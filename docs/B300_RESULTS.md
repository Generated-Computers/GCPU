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
| `scripts/test_cpu.sh` | passes; the host jail runs on bwrap alone here (Ubuntu 26.04 blocks `unshare --user`, SECURITY_DEPLOYMENT.md item 4): jail unit 8/8 (1 n/a), shell vs bash 554/566, the 12 others differ because of this host's tools (uutils coreutils messages, no `tree`, gawk), not the GPU shell |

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

## Qwen4-35B-A3B FP8: agentic tasks

`Qwen/Qwen4-35B-A3B-FP8` through `scripts/make_qwen4_view.py`, one GPU, MTP 3 (as in `bench/agentic`).

### What had to change for B300

- **The engine stopped at its first prefill of 512 tokens or more** whenever agentd and the python3 sidecar were
  resident. On Blackwell, vLLM runs the MoE with TRT-LLM's kernels (FlashInfer); their routing kernel for medium token
  counts is grid-synchronized over all SMs but a reserve of 8, and agentd (5 blocks) plus the sidecar (5) held 10.
  `boot.py` now adds GCPU's resident blocks to `FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS`.
- **The host jail** could not start on Ubuntu 26.04 (above); `bench/agentic` grades in it and the vLLM baseline runs its
  tools in it. It now runs on bwrap alone where `unshare --user` is blocked.
- `core/tests/q4proto.py` was missing (four Qwen4 tests import it); task 30's hidden test needed Python < 3.12.

### `bench/agentic`, tasks 1-40, 8 in flight (GCPU and vLLM on separate GPUs)

| Run | Passed | Sum of task times | Median task | Median turn | Model time per generated token |
|---|---:|---:|---:|---:|---:|
| vLLM 0.32 + host agent loop, 3 runs | 31, 34, 32 | 915, 801, 658 s | 13.7, 13.6, 14.7 s | 0.86-0.91 s | 3.66, 3.66, 4.08 ms |
| GCPU GPU-only (python3 on the GPU) | 31 | 1541 s | 23.9 s | 1.37 s | 5.09 ms |
| GCPU + host jail, python3 moved to the host after 0.5 s, 3 runs | 36, 35, 32 | 938, 948, 950 s | 19.5, 19.1, 17.7 s | 1.10-1.15 s | 4.02, 3.98, 3.86 ms |
| same, after 0.15 s | 33 | 762 s | 14.9 s | 1.10 s | 4.02 ms |
| same + SWITCH loop + FlashInfer autotune | 35 | 925 s | 18.6 s | 1.08 s | 3.85 ms |
| same + end-of-prompt checkpoints (all changes, 0.15 s) | **38** | 807 s | 18.1 s | 1.09 s | 4.16 ms |

- **Python on one GPU thread is the bottleneck of GPU-only agents.** A CPU-bound loop that takes 0.013 s in host
  CPython takes 6.1 s in the GPU build (~3.4 us per bytecode, latency-bound): in the GPU-only run, 252 python3 calls
  took 651 s, a third of all task time, and they shared the GPU with the model. Where the profile grants the host jail,
  agentd now moves a python3 call that is still running after `AGENTD_PY_SPILL_MS` (default 150) to the host: the GPU
  shell declines the command, the workspace is rolled back, and the jail runs it once from the start (also when every
  python3 slot is busy). Short calls stay on the GPU.
- **Per generated token the model is about as fast as vLLM's** (3.85-4.16 ms vs 3.66-4.08 ms within the agent runs).
  Task totals vary by +-20% from run to run on both stacks (the agents write different programs: one run generated
  155k tokens, another 212k), so single runs do not rank the stacks; AgentX below replays fixed traces.

### One request at a time, MTP 3 (`core/tests/qwen4_spec.py` vs vLLM 0.32 `LLM`), tokens/s

| Prompt | GCPU, IF loop | GCPU, SWITCH loop | vLLM |
|---|---:|---:|---:|
| copy | 594 | **675** | 589 |
| edit | 568 | **618** | 604 |
| chat4 | 314 | **353** | 349 |
| chat0 | 350 | 368 | 372 |
| chat1 | 530 | 533 | 593 |
| chat2 | 442 | 447 | 500 |

Draft acceptance is the same on both (chat1: 182 vs 188 accepted of 210). The loop's IF nodes cost ~1.8 us each per
iteration on B300 and a hybrid model with MTP has ~100 of them; one SWITCH node replaces them (on by default for one
GPU). The remaining gap on some prompts is the loop's other per-step work and the outputs differing (other lengths).

### AgentX (SemiAnalysis InferenceX): replayed Claude Code traces

`agentx-harness` 1.1.x (`agentx profile --public-dataset semianalysis_cc_traces_weka_062126_256k --concurrency 8
--benchmark-duration 600 --max-context-length 131072`) against `gcpu_serve.py --agents 0 --max-model-len 131072` and
`vllm serve ... --enable-prefix-caching --max-model-len 131072`, MTP 3 on both, one GPU each. Prompts average 79k
tokens, outputs ~300; successive turns share almost all of their prompt.

| 8 sessions | vLLM 0.32 (2 runs) | GCPU, no reuse | GCPU, end-of-prompt checkpoints | GCPU, all changes (2 runs) |
|---|---:|---:|---:|---:|
| Prompt tokens served from the prefix cache | 94% | 0% | 86-88% | 93% |
| Time to first token p50 / p90 / p99 (ms) | 225 / 314 / 834 | 3652 / - / - | 121 / 1071 / 2669 | **114 / 281 / 827** |
| Request latency p50 / p90 / p99 (ms) | 1180 / 4144 / 15665 | 9179 / - / - | 1008 / 3895 / 14067 | **820 / 3058 / 12388** |
| Inter-token latency p50 / p99 (ms) | 2.8 / 4.4 | 14.5 / - | 2.0 / 14.6 | **2.0** / 4.6 |
| Requests in 600 s | 328-331 | 261 | 333 | **337-338** |

Both generate the traces' output lengths (`ignore_eos`, which the AgentX scenario sends; GCPU's chat API accepts it
now; the "no reuse" run ignored it and stopped at end-of-turn tokens). vLLM was measured alone and next to another
replay with the same result.

What closed the gap, in order:
- **A hybrid model's prefix hit needs its recurrent state at the end of the hit.** The chat API checkpointed only the
  shared system + tools prefix, so every turn recomputed its whole history. The engine now also checkpoints the end of
  every new prompt.
- **The slow first tokens that remained were mid-session turns recomputing everything.** Capturing the prompts the
  server received and replaying them through the checkpoint pool reproduced the engine's hit rate exactly: with 32
  checkpoints, sessions and their sub-agents evicted each other's, and a prompt that departs from an earlier one before
  its end found no checkpoint before that point. Now: 256 checkpoints, one every 16384 prompt tokens of a prefill
  (`GCPU_PROMPT_CACHE_STRIDE`), and checkpoints are dropped (least recently used) when KV blocks run short.
- **Prefill of new context** was 17% slower than vLLM's (47k vs 56k tokens/s); 4096- to 16384-token prefill graphs
  (now in the defaults) make a fresh 60k prompt 1026 ms (vLLM 1058 ms).
- **The slowest 1% of first tokens** are now the first turns of sessions (40-60k tokens of new context), the same
  requests on both engines. One main-agent turn after a 265 s sub-agent run had lost its checkpoint from a 256-entry
  pool (1.3-1.5 s, vLLM 337 ms); the pool is 1024 now (284 ms). A shortest-first prefill order
  (`GCPU_PREFILL_SRPT`, off by default) lets a short turn pass a long prefill that has not started (first token 177 ms
  instead of 960 ms behind a 60k prefill) and improves p90 (262 vs 281 ms), but makes p99 worse (862 vs 827 ms over
  3 and 2 runs), since the long first turns set it.
- **The previous answer:** the chat API keeps a finished conversation parked (KV + state after its last token) and
  resumes it when the next request starts with its prompt + answer (`gcpu_serve --api-parked`). A replay of recorded
  traces sends recorded answers, so it rarely resumes (4 of 340); a real agent loop sends the model's own answer back
  (a 5-turn chat: 4 of 5 turns resumed, answers identical to the run without it).

Prefill rows of any length (see the chat-prompt section below), A/B at the same time on two GPUs, 8 sessions, one run
each: time to first token p50 / p90 / p99 87 / 213 / 934 ms with it, 110 / 246 / 950 ms with exact rows; request
latency p50 / p90 790 / 2852 ms vs 843 / 3054 ms (p99 13115 vs 12138 ms: a few requests); inter-token latency equal.

At 16 sessions (before the last two changes) the two replays sampled different requests (average output 997 tokens on
vLLM, 545 on GCPU), so only the per-token figures compare: time to first token p50 119 ms (vLLM 228), p90 1473 ms
(359); inter-token latency p50 2.1 ms (3.2), p99 14.4 ms (6.1).

## Generation speed with chat prompts (`core/tests/bench_chat_tps.py`)

64 chat prompts asking for long answers (512 tokens each), greedy, B requests at once, one B300, MTP 3 where available;
output tokens/s over the whole batch.

| Model | Engine | B=1 | B=8 | B=32 | B=64 |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B FP8 | GCPU | 396 | 2032 | 5437 | 8708 |
| | vLLM 0.32 | 421 | 2103 | 5691 | 8852 |
| Qwen3.8-Flash-Next NVFP4 (124 GB, 512 experts) | GCPU | 344 | 1669 | 4059 | 6075 |
| | vLLM 0.32 | 365 | 1722 | 4228 | 6401 |
| Qwen3.5-27B bf16 (dense), no speculation | GCPU | 92.5 | 689 | 2390 | 4067 |
| | vLLM 0.32 | 93.6 | 705 | 2447 | 4189 |

- **Without speculation the engines are even per step** (Qwen3.5-27B: 1% at B=1, 3% at B=8). GCPU's loop costs 0.1-0.2 ms
  per step (scheduler 95-183 us, sampling 11-39 us); the rest is the model, and a step at B=8 takes longer than its
  boot-time measurement because real tokens spread over most of the 256 experts.
- **With speculation GCPU makes more steps, because it drafts fewer tokens per step.** Its drafts are accepted as
  often as vLLM's: accepted per drafted token, GCPU vs vLLM, each prompt alone 0.50 vs 0.48 (mean of 8); 2, 4 or 8
  prompts together 0.48-0.51 vs 0.42-0.46. GCPU's planner drafts 2.5-2.65 tokens per step at these sizes, vLLM always 3.
  Drafting the full depth on every step was slower at every batch size, so the planner's shorter drafts stay.
- **A burst of different prompts prefills in one or a few steps.** All three models are hybrids (GDN layers), whose
  prefill steps used to take rows of exactly the graph's length: 64 prompts of 41-48 tokens needed ~30 steps. A PREFILL
  graph now holds up to P prompt rows of 1..T tokens each plus P padding rows on the null block for the rest of its
  P x T tokens, and the scheduler picks the graph with the most prompt tokens per measured ns. Slowest first token
  at B=64, before and after:

  | Model | Before | After |
  |---|---:|---:|
  | Qwen4-35B-A3B FP8 | 498 ms | 121 ms |
  | Qwen3.8-Flash-Next NVFP4 | 508 ms | 175 ms |
  | Qwen3.5-27B bf16 | 822 ms | 268 ms |

  Outputs (`core/tests/qwen4_burst.py`, Qwen4, greedy): the first token equals vLLM's for 64/64 prompts of a burst and
  8/8 single prompts, and the output agrees with vLLM's as long as with exact rows (mean common prefix 23.5 and 17.1
  tokens, exact rows 22.1 and 17.6; vLLM itself diverges from its own burst run after 8-36 tokens). Two parts of
  vLLM's capture-time metadata had to change for padding rows: the Triton GDN prefill's chunk tables (each row gets
  the largest row's chunk count; else the padding rows' chunk states overwrite the next rows') and the short
  convolution's output for padding tokens (zeroed, as decode padding rows get; else uninitialized memory reaches the
  MoE router and the null block). `GCPU_PREFILL_PAD=0` restores exact rows; tensor parallel (tp > 1) keeps them.
- Qwen3.5-27B with MTP does not run on GCPU yet: its draft head is compiled by vLLM for inputs GCPU's catch-up step does
  not give it.

## Not done yet

- **RDMA lanes:** not tested (no libibverbs headers on this node); streaming numbers above use shared memory.
- **Tensor parallel:** NCCL could not initialize in vLLM's own setup on this node (TP=2, GPUs 0,1), so neither TP nor
  the SWITCH loop for TP followers (off by default there) was run.
- **Qwen4 exactness vs vLLM** (`qwen4_exact.py`): its reference script (`proto/q4ref.py`) is not in the repository.
- **`--slots 1`** cannot boot (any GPU): a one-slot KV pool is exactly one sequence long and the engine asks for one
  block more; the error says "hybrid:" for a non-hybrid model. Not changed here.
