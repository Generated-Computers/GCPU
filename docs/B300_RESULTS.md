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

GCPU used 0.0 s of host CPU in every row (vLLM: 0.23-0.37 s per row). These rows are from Dec 20, when the loop had
one IF node per graph; GCPU was ~7% slower than vLLM up to batch 32. **That loop was the cause.** With one SWITCH node
choosing the step's graph (the default on one GPU since Dec 21) and the scheduler changes below, Qwen3-8B decodes
within 1% of vLLM (2026-12-28, same GPU one after the other):

| Qwen3-8B bf16, `bench_chat_tps.py --mtp 0` (64 chat prompts, 512 tokens each, greedy), tok/s | B=1 | B=8 | B=32 |
|---|---:|---:|---:|
| GCPU, SWITCH loop | 266.6 | 2105.9 | 7930.3 |
| GCPU, IF loop (`GCPU_GRAPH_SWITCH=0`) | 253.8 | 2002.9 | 7592.8 |
| vLLM 0.32 | 269.5 | 2112.0 | 8001.6 |

- **The IF nodes cost ~190 us per step.** From the scheduler's end to the next sample kernel, a step took 3897 us at
  batch 1 in the IF loop and 3709 us in the SWITCH loop. `core/tests/loop_branch_bench.cu` (no model) shows why: one
  chain of 300 kernels runs in every iteration and up to 64 other graphs never run. With an IF node per graph, the graphs
  that never run add 13 us to 1.8 ms per iteration, depending on how many there are and what they contain. With one
  SWITCH node they add nothing: 277-290 us per iteration for any number of them (the chain alone, launched from the
  host: 268.5 us).
- **What is left is the loop's own work, ~63 us per token at batch 1.** Timestamps around the step graph: 9.5 us from
  the scheduler's end to the graph's start, 3678 us of graph, 10.2 us from its end to the next sample kernel; then
  sampling (9.5 us) and the scheduler (27 us). vLLM's own per-step work is inside its 3711 us per token.
- The number of graphs in the loop no longer matters: with 8 instead of 144 prefill graphs (`--prefill-sizes 2048
  --prefill-rows 1`), batch 1 runs at 265.4 tok/s.
- `nsys --cuda-graph-trace=node` adds ~2 us per graph node to every device-side launch in the loop (measured on a
  synthetic loop), so it cannot show gaps like these: it turns them into ~1 ms.

### Scheduler kernel per step

The scheduler kernel (one thread block) took 47-108 us per step at 1-64 decode rows on Qwen3-8B, plus ~8 us after its
own timers stop (publishing the lanes' tails). Almost all of it was serial work: on the GPU one thread pays ~70 ns per
loop iteration (a 64-iteration loop that does nothing took 5.4 us cold and 4.7 us warm, so it is not instruction fetch)
and ~0.5-1 us per dependent global read. What changed:

- Loops on one thread over every slot, row or lane: the n-gram loop ran over every slot without speculation, the step
  choice walked every slot with a modulo, the request scan walked every lane, and the finished-turn, prefix-cache and
  checkpoint checks read each row's slot on thread 0. Now the decode and prefill rows come from a ballot compaction, the
  row threads flag their own blocks to publish and checkpoints to save, and the request, cancel and waiting-request
  sections are skipped when nothing is pending.
- The block-table copy: a warp per row with four loads in flight (all threads used to copy one row after another).
- Counters: fire-and-forget atomic adds instead of read-modify-writes on thread 0.
- The end of the iteration: one release fence on each publishing thread (it was a system fence on every thread, then
  two release stores in a row).
- The lanes' counters and the stop flag are read over PCIe while the bookkeeping runs (two acquire reads in a row
  before); the step switch is set only when the step's graph changes, the loop switch only to stop.

| Qwen3-8B bf16 (`bench_chat_tps.py --mtp 0 --gpu-mem 0.1`, greedy) | B=1 | B=8 | B=32 | B=64 |
|---|---:|---:|---:|---:|
| scheduler kernel per step, before (us) | 47.5 | 55.0 | 78.2 | 108.3 |
| after (us) | 26.0 | 29.1 | 34.9 | 41.7 |
| tok/s before | 264.0 | 2087.4 | 7792.6 | 14128.8 |
| tok/s after | 266.7 | 2111.9 | 7911.9 | 14317.5 |

On Qwen3-0.6B (steps of ~1.15 ms) the gain is larger: +2.5%, +2.8% and +4.5% tok/s at 1, 8 and 64 rows; the scheduler
and its untimed end went from 55 to 25 us at 1 row and from 112 to 41 us at 64 rows. Checked: `acceptance.py` (Qwen3-8B,
64/64 exact vs vLLM, cancel and corrupt-record tests), `agent_mech.py`, `tenant_isolation.py`, the prompt cache on a
hybrid model (Qwen3.5-0.8B: the restored state gives the same tokens), and 128 of 128 identical outputs with n-gram
speculation (old vs new engine, batch-invariant). Not run here: MTP speculation (Qwen4) and tensor parallel.

**Prefill-heavy steps: publishing KV blocks.** 64 prompts of 2,000 distinct tokens (Qwen3-0.6B, `vllm` adapter, max_new
1) publish ~125 blocks per step, and thread 0 inserted each in the prefix-cache table at ~1.15 us: 144 us of a 281 us
scheduler, beside a 3.44 ms model step. The block's tokens are now copied in the parallel hashing pass, every block's
table key is computed by a thread per row (keys depend only on the tokens) with the table bucket and the parent's
generation prefetched into L2, and the table counters are added once per pass. Thread 0 still inserts in row order, so
the same blocks win dedups as before.

| 64 x 2,000-token prompts, per busy iteration | before | after |
|---|---:|---:|
| publishing blocks (us) | 144 | 65 |
| scheduler kernel (us) | 281 | 200 |
| wall time of the 64 prefills (ms) | 240.5 | 234.2 |

Checked: identical tokens old vs new engine with sampling (224 of 224 requests, `vllm` adapter), `acceptance.py` Qwen3-8B
64/64, `agent_mech.py` 18/18, `tenant_isolation.py` with and without isolation, and the Qwen4 prompt cache (the same hits
and tokens as the old engine).

**Bursts of short prompts** (64 x 100 tokens, as a burst of tool results) spent 660-680 us per busy iteration in the
scheduler beside a 2.84 ms model step. Three serial parts on thread 0, now parallel or cheaper:
- admission read each request's header field by field from host memory (~1-2 us per PCIe read, ~23 us per request):
  the header's 25 words now come into shared memory in one round trip, and the checksum covers exactly that copy;
- the prefill rows' order: thread 0 read every row's slot and insertion-sorted them; now a thread per row computes its
  key and its rank (stable, as before);
- the shortest-first planner looked up the step graph for each of its ~m^2/2 candidates (m = 64) by scanning the graph
  table; the graph that holds a candidate only moves forward with it, so one pass per row does.

| per busy iteration (us) | 64 x 100 tokens: before | after | 64 x 2,000 tokens: before | after |
|---|---:|---:|---:|---:|
| admission | 323-327 | 81-88 | 44-47 | 26-28 |
| step choice (thread 0) | 181-208 | 73-77 | 54 | 47 |
| scheduler kernel | 661-677 | 307-314 | 200-204 | 177-178 |
| wall time of the burst (ms) | 15.0-15.2 | 13.5 | 234.7 | 232.6-233.4 |

The same tokens as the previous engine with sampling (224 of 224). A follow-up moved what the step choice reads of each
prefill row (remaining prompt, KV position, priority, deadline) and the totals over them into the same parallel pass,
and counts the step's statistics once: the step choice 76 -> 70 us (short prompts) and 47 -> 42 us (long), the same
tokens again. What remains for a burst is mostly the planner's dynamic program on thread 0 (~2k dependent steps for
64 prompts) and the per-request KV admission (~125 us per iteration).

On the agent workload of the host-CPU audit (`gcpu_serve`, Qwen3.5-0.8B, 8 tasks of 40 GPU tool calls each, every turn
a burst of tool results) the tasks now end in 3.61 s instead of 3.83-3.85 s, at 0.014 host cores; the live API test
(`test_openai.py`, Qwen3-8B) still passes 21 of 21 at 266-268 tok/s for one stream.

### 256 rows per step

A step held at most 64 rows (sequences), so throughput stopped growing at 64 requests in flight. The limit is 256 now
(`MAXB`; up to 1024 logits rows with drafts). Qwen3-8B bf16, `bench_chat_tps.py --mtp 0` (64 chat prompts reused,
512 tokens each, greedy), decode buckets up to 256, 2026-12-28. Another user's job shared the GPU during these runs, so
single numbers are noisy; GCPU and vLLM ran one after the other:

| Requests at once | GCPU tok/s | vLLM 0.32 tok/s |
|---:|---:|---:|
| 1 | 256.3 | 260.4 |
| 64 | 14,346 | 14,641 |
| 128 | 24,411 | 20,059 |
| 256 | 34,079 | 36,543 |

- **Exact:** `acceptance.py --batch-invariant --nreq 256 --slots 256 --decode-buckets 1,...,256` gives 256/256
  token-identical to vLLM's batch-1 reference, with up to 168 requests in flight at once; cancel and corrupt-record
  checks pass and the boot process stays frozen.
- **Nothing is lost at small batches:** at 1 row the scheduler (28.6 us) and the sampler (10.1 us) take what they did
  with the 64-row build; the model step is the same graph.
- **Per step at 256 rows:** scheduler 106 us, sampler 47 us (6.6 ms steps). The 256 prompts of a round arrive at once;
  prefill graphs of 128 prompt rows (in the default list since; used when the decode buckets reach 128) take them in
  fewer steps: Qwen3-8B 19 -> 17 prefill steps, slowest first token 191 -> 175 ms, +2.0% tok/s; Qwen3-0.6B 12 -> 8
  steps, +0.6% (same tokens with batch-invariant kernels, 768/768).

### Sandbox (`bench/sandbox_scale_bench.py`, no model)

| Workload | B300 | A100 (README) |
|---|---|---|
| 128-branch patch matrix, 500 files | 239 ms (bwrap + copy: 2.16 s) | 0.33 s (bwrap: 24.4 s) |
| 1,000 isolated tool turns, plain / encrypted | **0.52 s / 0.57 s** (bwrap: 4.25 s) | 0.72 s / 0.78 s (bwrap: 94 s) |

The turn latency was 1.45 s before this branch: the Python API allocated and zeroed a 4 MiB buffer per call
(~0.8 ms; 5x the GPU time of a small command). The bwrap baseline is much faster on this host than on the A100's,
so the speedup over it is smaller (8x, not 130x); GCPU's own times are better than on the A100.

**Host jail calls** (the shell commands the GPU cannot run; `sandbox/py/jail.py`, `warm_jail.py`), median per call:

| workspace | fresh jail (before) | fresh jail (now: + cgroup) | warm jail | agent's first call (spare jail) |
|---|---:|---:|---:|---:|
| empty | 37 ms | 49 ms | 1.7 ms | |
| 20 files | 42 ms | | 1.6 ms | 20 ms (`python3 -c`) |
| 500 files, 5 MB | 70 ms | | 2.7 ms | |
| 2,000 files, 10 MB | 135 ms | | 11 ms | |

187 shell commands (`sh_diff.py`'s corpus) through one warm jail and through fresh ones: the same exit status,
output, changed and deleted files, except 6 that show what a warm jail keeps between calls (real mtimes in `ls -l`,
directories an earlier command made); 3.1 s instead of 10.1 s. `agentd_fake.py` (agentd on the GPU, real jail
worker) gives the same RESUMEs with warm and fresh jails.

## Host CPU

The engine's boot process stays frozen (state `T`, 0 CPU ticks) in every run; the host CPU that remains is the API
server's. Measured per process from `/proc` on 2026-12-28/29 (`gcpu_serve` with agents and the console on,
Qwen3.5-0.8B):

| | Host CPU |
|---|---:|
| Idle, 30 s | 0.001 cores (server), 0 (boot process) |
| 64 chat streams (4 API slots with agents on: 2.7k tok/s) | 0.076 cores, ~28 us per token |
| 8 agent tasks at once: 284 tool calls, all on the GPU, 5 s | 0.05 CPU-seconds in all (0.01 cores) |

Fixed on the way:
- **The agent events reader walked every task the server ever had**, four times per pass, every 5 ms while a task ran
  (and so did the quota check): 1.44 ms per pass at 10,000 tasks (29% of a core), now 0.01 ms (only open tasks).
- **The console sampled the system 4 times a second from the server's start**, nobody watching; without pynvml each
  sample ran `nvidia-smi` (90 ms of CPU: 36% of a core). Now only while someone looks at it.
- **Finished agent tasks were kept forever** (record, workspace export, clone): now at most the newest 512, for 24 h.
- **Streaming cost a wake-up per request and step and a socket write per token**: one wake-up per engine poll and one
  chunk per request and poll; `--stream-interval-ms 20` cuts chunks 5x and server CPU 30-50% at 64 streams.

What is left under load is per chunk: the HTTP framework and one socket write per stream and step (an event loop on
uvloop instead of asyncio saved only ~5%).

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

**The decoding settings of the table above were not the same.** AgentX sends no temperature: GCPU's chat API then
decodes greedily, `vllm serve` applies the model's `generation_config.json` (temperature 1.0, top-k 20, top-p 0.95), and
sampled tokens accept fewer drafts. With vLLM greedy as well (`--override-generation-config '{"temperature": 0}'`) and
GCPU with the speculation changes of the chat section below, 2 runs each:

| 8 sessions, both greedy | vLLM 0.32 | GCPU |
|---|---:|---:|
| Time to first token p50 / p90 / p99 (ms) | 217-241 / 309-352 / 849-920 | **88-89 / 224-235** / 941-948 |
| Request latency p50 / p90 / p99 (ms) | 1040-1093 / 3552-3702 / 14323-16359 | **773-782 / 2838-2904 / 11572-11840** |
| Inter-token latency p50 / p90 / p99 (ms) | 2.33-2.35 / 3.02-3.08 / 4.03-4.27 | **1.90-1.92 / 2.47-2.63** / 3.92-6.41 |
| Requests in 600 s / output tokens/s | 333 / 386.2-386.5 | **339 / 394.2-394.5** |

Sampling did not change vLLM's first tokens (prefill); its decoding got faster (request latency p50 1180 -> 1040-1093 ms,
inter-token 2.8 -> 2.3 ms). GCPU's inter-token p99 is set by the 2-5 requests (of 339) whose few tokens overlapped
another session's long prefill; the first run had 5 such requests (6.41 ms), the second 2 (3.92 ms).

With the model's sampling on both (`vllm serve` as it starts by default; `gcpu_serve --sampling-defaults model`), and
GCPU with the sampling changes of the chat section, 2 runs each:

| 8 sessions, temperature 1.0 / top-k 20 / top-p 0.95 | vLLM 0.32 | GCPU |
|---|---:|---:|
| Time to first token p50 / p90 / p99 (ms) | 218-220 / 291-299 / 834-837 | **81-82 / 209-216** / 925-933 |
| Request latency p50 / p90 / p99 (ms) | 1178-1181 / 3909-3975 / 15592-17980 | **872-873 / 3245-3538 / 12652-14400** |
| Inter-token latency p50 / p90 / p99 (ms) | 2.77-2.83 / 3.53-3.61 / 4.33-4.35 | **2.23 / 2.96-3.02** / 4.07-4.58 |
| Requests in 600 s / output tokens/s | 329-331 / 381.9 | **336 / 388.6-389.7** |

GCPU greedy with these changes (one run): first token p50 / p90 / p99 81 / 223 / 902 ms, request latency 754 / 2808 /
11425 ms, inter-token 1.89 / 2.55 / 3.82 ms, 341 requests.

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
output tokens/s over each batch. Each batch size runs max(2, 16 // B) rounds of different prompts (B=1: 16 prompts one
at a time): one prompt's speed depends on how well its text is drafted, and a different draft depth changes the
numerics and so the text (one prompt alone varied 369-431 tok/s between runs of the same code). GCPU and vLLM ran on
the same GPU one after the other.

| Model | Engine | B=1 | B=8 | B=32 | B=64 |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B FP8 | GCPU | **412** | 2114 | **5760** | **9303** |
| | vLLM 0.32 | 409 | 2144 | 5600 | 9067 |
| | GCPU before these changes (one round) | 389 | 2007 | 5515 | 8599 |
| Qwen3.8-Flash-Next NVFP4 (124 GB, 512 experts) | GCPU | 356 | 1704 | 4263 | 6353 |
| | vLLM 0.32 | 363 | 1786 | 4301 | 6491 |
| | GCPU before these changes (one round) | 344 | 1669 | 4059 | 6075 |
| Qwen3.5-27B bf16 (dense), no speculation (one round, before these changes) | GCPU | 92.5 | 689 | 2390 | 4067 |
| | vLLM 0.32 | 93.6 | 705 | 2447 | 4189 |

Greedy: on Qwen4 GCPU is level with vLLM from 1 to 64 requests (-1.4% to +2.9%; runs of the same code vary by about 1%);
it was 2-6% behind before these changes. On Qwen3.8-Flash-Next it is 1-5% behind: both engines make as many steps per
request (200-212 vs 200-202), so the rest is time per step, not explained yet.

**With the model's sampling** (temperature 1.0, top-k 20, top-p 0.95: Qwen's `generation_config.json`, which `vllm serve`
applies to requests that set none; `--sampling model --ignore-eos`, 512 tokens each), GCPU is ahead on both models:

| Model | Engine | B=1 | B=8 | B=32 | B=64 |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B FP8 | GCPU | **400** | **2046** | **5524** | **8933** |
| | vLLM 0.32 | 380 | 1946 | 4696 | 8169 |
| | GCPU before the sampling changes below | 343 | 1772 | 4865 | 8046 |
| Qwen3.8-Flash-Next NVFP4 | GCPU | **336** | **1634** | **3960** | **5957** |
| | vLLM 0.32 | 319 | 1546 | 3830 | 5592 |

The changes:

- **First drafts without a replay.** GCPU ran the draft head once more per step than vLLM: over the step's tokens inside
  the target graph (to write the head's KV), then once per draft, the first replay redoing the last valid position with
  its real next token. For greedy rows that token is the target's own greedy token, which the graph already has: the
  in-graph pass now takes it as each token's successor and keeps the head's greedy token and hidden state at every
  token, and the next step takes its first drafts from there. Draft time per step: 881 -> 487 us at B=1, 1002 -> 405 us
  at B=64. Steps with a sampled (temperature > 0) row replay as before, and pay ~120 us per step for the in-graph head;
  `GCPU_DRAFT_SKIP0=0` turns it off.
- **FP8 draft head.** A draft replay ends in the LM head (248,320 x 2,048 bf16, 1 GB); the draft head reads an FP8 copy
  with per-row scales (cuBLAS row-wise FP8): 120-141 us instead of 166-206 us for 1-64 rows. The target's logits are
  untouched (`GCPU_DRAFT_FP8=0`).
- **Draft depth.** A draft is accepted, given the ones before it were, less often the deeper it is: 0.70, 0.60, 0.57 at
  positions 1-3. The planner now takes the measured rate of each position over all requests, scaled by how the request's
  own drafts fare (`GCPU_SPEC_REQ`), instead of one rate per request at every position.
- **Rows near their max_new.** A hybrid model drafts the same depth in every row of a step, and the depth was the
  smallest room of all rows, so one row about to finish capped the whole batch (or made it a step without drafts): 12% of
  steps clamped and 10% without drafts at B=64. Requests now get spec_k positions of KV slack, and a row near its end
  verifies the step's depth inside its own blocks and emits only up to max_new. B=64: 8.9k -> 9.2k tok/s.
- **Top-k / top-p sampling cost 0.6-1.2 ms per step** (sample kernel 180-640 us, the scheduler's merge 380-650 us): the
  sample kernel's per-slice top-K walked its slice in 60 rounds of two barriers while one thread insertion-sorted
  candidates, and the scheduler merged the 16 slices' lists of every logits row on one thread per row. Now each thread's
  best gives a cutoff (the K-th best of the threads' bests), one pass collects the few elements at or above it, and a
  warp per row merges the slices right after sampling (`pick_kernel`). The tokens are those of the old kernels (20 / 20
  sampled outputs with fixed seeds and depth); the scheduler's time with sampling went from 488 to 95 us at B=1.
- **First drafts after sampling.** The draft head's pass over a step's tokens ran inside the step's graph, before
  sampling, so only greedy rows could take their first drafts from it. It now runs in a CATCHUP graph of its own after
  sampling (one per DECODE / VERIFY graph, with the step's inputs still in place, each token's sampled successor), so a
  sampled VERIFY step also needs one draft replay fewer (`GCPU_DRAFT_AFTER=0`: the in-graph pass).
- **Bursts of short prompts prefill in one step.** The padded PREFILL graph with the most prompt tokens per ns cut rows
  that one more step would finish (Qwen3.8's 31-37-token prompts went into 32-token rows, then 1-5-token CONT steps
  between decode steps); the scheduler now takes the graph that finishes them if it costs no more than both steps.
  And a burst waits up to `coalesce_us` (1 ms) for the rest of its prompts when nothing is decoding, as non-hybrid
  models did. Qwen3.8, prefill steps at B=8 / 32 / 64: 3.5 / 6 / 5 -> 1 / 1 / 3, slowest first token 70 / 183 / 186 ->
  26 / 65 / 168 ms.
- **The drafts are as good as vLLM's, alone and batched.** Accepted drafts per row and step at depth 3, from per-position
  counters (GCPU: engine stats `pos_tried_j` / `pos_acc_j`; vLLM: `spec_decode_num_accepted_tokens_per_pos`):

  | Prompts | GCPU | vLLM 0.32 |
  |---|---:|---:|
  | P0..P7, each alone | 1.36 (0.70 / 0.60 / 0.57) | 1.37 (0.70 / 0.63 / 0.53) |
  | P0..P7 together | 1.37 (0.72 / 0.61 / 0.54) | 1.43 (0.73 / 0.61 / 0.59) |
  | P0..P31 together | 1.32 (0.71 / 0.63 / 0.58) | 1.37 (0.70 / 0.61 / 0.58) |

  (An earlier version of this page said GCPU's drafts are accepted more often under load: that compared accepted per
  drafted token at GCPU's shallower depth with vLLM's depth 3, which favours the shallower one.)
- **Depth and this benchmark.** All rows start together and a batch ends with its slowest row. Deeper drafts lower the
  average row's steps (213 vs 233 per row at B=32 for depth 3 vs 2) but hardly the slowest row's, so at B=32 a fixed
  depth 2 finishes first (5751 tok/s) although depth 3 makes more tokens per step (+2.6%). The planner optimizes tokens
  per step, which is what a server with arriving requests sees; GCPU_SPEC_DEPTH=k fixes the depth for experiments.
- **Without speculation the engines are even per step** (Qwen3.5-27B: 1% at B=1, 3% at B=8). GCPU's loop costs 0.1-0.25 ms
  per step (scheduler 100-205 us, sampling 11-42 us), about 2% of a step; the rest is the model.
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

- **Qwen3.8-Flash-Next, greedy:** 1-5% fewer tokens/s than vLLM (with sampling GCPU is 3-7% ahead). At 8 requests the
  target's verify step takes ~8.8 ms in GCPU and ~8.45 ms in vLLM (nsys, vLLM's graph scaled to its unprofiled speed; GCPU
  from its own timers), with about as many kernels per launch (1555 vs 1577); GCPU's draft passes (~1.2 vs ~1.4 ms) and
  per-step overhead (~0.25 vs ~0.5 ms) are cheaper. Not found yet which kernels differ: nsys does not record the kernels
  of GCPU's resident loop (only its boot-time graph replays; `TPS_NO_FREEZE=1` keeps the boot process running for
  profilers, which did not help), so the next step is a host-driven replay of the captured verify graph with real
  inputs. Draft depth: a fixed depth 3 gained ~1% at 8 requests.
- **RDMA lanes:** not tested (no libibverbs headers on this node); streaming numbers above use shared memory.
- **Tensor parallel:** NCCL could not initialize in vLLM's own setup on this node (TP=2, GPUs 0,1), so neither TP nor
  the SWITCH loop for TP followers (off by default there) was run. TP therefore still runs the IF loop, which costs
  ~190 us per step on one GPU (above); turning the SWITCH loop on for TP (`want_switch` in `engine.cu`) needs that run.
- **Qwen4 exactness vs vLLM** (`qwen4_exact.py`): its reference script (`proto/q4ref.py`) is not in the repository.
- **`--slots 1`** boots and runs with the default KV pool (Qwen3-0.6B, 2026-12-28: 416 tok/s). A KV pool of about one
  sequence cannot boot: the engine needs room for more than one `max_model_len` sequence. The error message used to say
  "hybrid:" for any model; it now says what must fit.
