<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>A GPU-resident operating system for LLM inference and coding agents.</b><br>
  One persistent CUDA graph runs the model, continuous-batching scheduler, paged KV / hybrid prefix cache,
  token-ID tool parser, capability policy, per-agent VRAM file system, shell, <code>git</code>, <code>sqlite3</code>,
  and <code>python3</code>. The host CPU only boots it—after <code>READY</code>, the boot process can be
  <code>SIGSTOP</code>ped (<b>0.00 server CPU cores</b>).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#performance-tps-ttft--host-cpu-vs-vllm"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#classical-stack-vs-gcpu"><b>Classical vs. GCPU</b></a> ·
  <a href="#performance-tps-ttft--host-cpu-vs-vllm"><b>TPS &amp; TTFT</b></a> ·
  <a href="#agent-execution-branching--gpu-python"><b>Agent Primitives</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="docs/RUNNING.md"><b>Docs</b></a>
</p>

## Live console

![GCPU hacker-mode console: live agent log (sample data)](docs/img/console_log.png)

A single 160×50 screen model drives the curses terminal (`gcpu_console.py`), the browser HUD (`/console`, with live link
indicator, `F1`–`F3` panes, `F4` CRT scanline toggle, theme switcher, and inline command drawer), framebuffer PNGs, and
plain-text agent control (`GET /console/screen.txt`, `POST /console/cmd`). See
[sandbox/py/console/README.md](sandbox/py/console/README.md).

---

## Classical stack vs. GCPU

In a classical deployment, every agent turn crosses **HTTP → Python serving loop → CUDA launch → detokenize → agent
orchestrator → container runtime → filesystem → retokenize → HTTP**, keeping 1–2 host CPU cores busy per GPU and
requiring a separate container fleet for sandboxing. GCPU collapses the inference control plane and the agent's execution
environment into one resident CUDA graph:

| Layer | Classical stack (vLLM + container fleet) | GCPU (GPU-resident OS) |
|---|---|---|
| **Scheduler & sampler** | Python `EngineCore` loop on host CPU (~1.2–1.5 cores/GPU) | Persistent CUDA graph `sched_kernel` (**~56 µs/step**) + GPU sampler (**8–21 µs**); **0.00 server CPU cores** |
| **Multi-turn agent loop** | HTTP round trip + host orchestrator + full-history resubmit | `agentd` kernel node in the same CUDA graph; parked KV stays resident; GPU BPE encodes tool output (**−35% to −38%** resume TTFT) |
| **Sandbox & tools** | Docker / Firecracker / gVisor fleet on CPU nodes | Per-agent VRAM VFS + GPU interpreters (`bash`, `awk`, `jq`, `sed`, `git`, `python3`, `sqlite3`, `cc`) + token-ID tool parsing (**100%** of non-network coding benchmark calls on GPU; **72/72** red-team attacks blocked) |
| **Workspace branching** | OverlayFS / container clone (10–200 ms + host I/O) | `sbx_vfs_clone_cow_block` in VRAM: **128 MiB repo forked 256 ways in 0.008 ms** (**0.03 µs/branch**, **30 B** overlay) |
| **Remote I/O** | HTTP / gRPC terminated on server CPU | One-sided RoCE / IB RDMA (`gcpu-rdma`, `agentd-rdma`) directly into pinned lane rings (**0.000 s** server CPU while `SIGSTOP`ped) |

### Why this matters for systems & agent engineers

- **Serving without host-loop overhead:** GCPU reuses **vLLM's exact model math, quantization (FP8/AWQ/BF16), and
  attention kernels** via CUDA graph capture while moving scheduling, KV allocation, prefix caching, and sampling into a
  resident GPU loop. As fast MoE and speculative steps approach 1–2 ms, eliminating host Python dispatch yields up to
  **+34.8% higher single-stream MTP TPS** and **30–58% lower median TTFT under load** at **0.00 server CPU cores**.
- **Zero-container agent execution & test-time search:** Keeping workspaces and lightweight tools in VRAM removes
  container lifecycle latency and enables microsecond Copy-on-Write workspace branching (`branch_runner.py`), letting
  one GPU run parallel execution-verified search or RL/GRPO repo rollouts while sharing `core`'s KV prefix cache.
- **Tighter isolation & path to single-enclave confidential agents:** Tool calls are parsed from model token IDs
  (`allow_special=false`), so generated text cannot forge a syscall. Because weights, KV cache, scheduler, policy, VFS,
  and tools stay inside VRAM, replacing zero-copy host lanes with explicit encrypted copies enables single-enclave
  execution on H100/B200 Confidential Computing GPUs.

> **Scope:** GCPU is designed for high-frequency, lightweight tool turns (**100%** of non-network coding benchmark tool
> calls). Heavy CPU-bound builds (`cargo`, `npm`, large C++ toolchains) remain better suited to CPU hosts.

---

## Performance: TPS, TTFT & host CPU vs. vLLM

All numbers measured on **NVIDIA A100-SXM4-80GB** with GCPU's boot (and RDMA) processes `SIGSTOP`ped (**0.0 s server CPU**).

### Throughput (TPS) — Qwen4-35B-A3B FP8 (`bench_throughput.py`, 128-tok prompt, 256-tok output)

| Setup | Batch | GCPU (tok/s) | vLLM 0.32 (tok/s) | GCPU + MTP k=3 (tok/s) | vLLM + MTP k=3 (tok/s) | MTP delta |
|---|---:|---:|---:|---:|---:|---:|
| **1× A100 (TP=1)** | 1 | 122.5 | 120.0 | **274.7** | 203.8 | **+34.8%** |
| **1× A100 (TP=1)** | 16 | 988 | 1,011 | **1,220** | 1,214 | +0.5% |
| **1× A100 (TP=1)** | 32 | 1,622 | 1,644 | 1,837 | 1,858 | −1.1% |
| **1× A100 (TP=1)** | 64 | 2,262 | 2,305 | **2,709** | 2,511 | **+7.9%** |
| **2× A100 (TP=2)** | 1 / 16 / 32 | — | — | **334 / 1,750 / 2,662** | 316 / 1,683 / 2,564 | **+3.8% to +5.7%** |

On interactive single-stream coding tasks (Qwen4-35B-A3B FP8, 1× A100), GCPU + MTP k=3 runs at **241 tok/s** on code
renames (vs. 218 tok/s on vLLM, **+10.6%**) and **261 tok/s** on copy/edit prompts (**353 tok/s** with GPU n-gram
drafts vs. 235 tok/s on vLLM). On dense **Qwen3-32B (4× A100)**, GCPU matches or beats vLLM at **73.3 tok/s** B=1 and
**3,400 vs. 3,112 tok/s** B=64 plain BF16, **128–186 tok/s** with exact EAGLE-3 k=3, and **229–292 tok/s** with AWQ int4
+ EAGLE-3—at **0.0 s** engine host CPU vs. 21.9–32.1 s for vLLM.

### TTFT, TPS & Server CPU under load over RDMA (`cpu_flat.py`, Llama-3.1-8B BF16, 1× A100)

Closed-loop streaming chat (~420-token prompts, 128 output tokens). GCPU serves exclusively over one-sided RoCE RDMA
(`gcpu-rdma`) with both server processes `SIGSTOP`ped; baseline is `vllm serve` with prefix caching.

| Concurrency | TPS (GCPU / vLLM) | **Server CPU cores** (GCPU / vLLM) | **TTFT p50** (ms) | TTFT p50 delta | TTFT p95 (ms) | ITL p50 (ms) |
|---:|---|---|---:|---:|---|---|
| **1** | **92** / 89 | **0.00** / 1.21 | **39** / 43 | **−9%** | **42** / 44 | 10.6 / 10.7 |
| **4** | **342** / 340 | **0.00** / 1.26 | **74** / 92 | **−20%** | **75** / 100 | 10.8 / 10.8 |
| **16** | **1,127** / 1,127 | **0.00** / 1.37 | **80** / 193 | **−58%** | **175** / 298 | 11.5 / 11.5 |
| **64** | **2,471** / 2,417 | **0.00** / 1.49 | **257** / 491 | **−48%** | **815** / 886 | 16.1 / 16.1 |

*Trade-off:* cost-planned prefill batching starts prefills earlier to cut TTFT by 20–58%, which increases ITL p95 under
heavy load (38 vs. 13 ms at c=16; 76 vs. 49 ms at c=64; p50 is identical and p99 is equal at c=64).

- **Multi-turn agent resume TTFT (`agents.py` over RDMA):** On 3-turn tool workloads, GCPU cuts median resume TTFT from
  **58.0 → 37.5 ms (−35%)** on Llama-3.1-8B (p95: 112.3 → 80.4 ms; 295.2 vs. 294.4 tok/s) and **60.1 → 37.4 ms (−38%)**
  on Qwen3-8B (p95: 113.6 → 80.5 ms; 285.6 vs. 285.0 tok/s) at **0.0 s** engine host CPU vs. 93.5–93.8 s for vLLM
  `AsyncLLM`.
- **Hybrid prompt cache & 64-token KV packing (Qwen4-35B-A3B):** Checkpointing recurrent Gated-DeltaNet states cuts
  1.3k-token agent prompt TTFT from **186–214 ms → 54–58 ms (−71%)**. Packing 64 tokens per KV page increases context
  capacity **4×** (187k → 747k tokens in 11,675 pages), scaling **128 concurrent agents** on one A100 from 100/128
  timed-out to **128/128 completed** (+57% turns/s).

---

## Agent execution, branching & GPU Python

- **100-task coding benchmark ([bench/agentic/REPORT.md](bench/agentic/REPORT.md)):** On Qwen4-35B-A3B FP8, GCPU
  passed **72/100** and **69/100** in `--gpu-only` mode against **66.3/100** (3-run mean) for vLLM with a conventional
  host agent loop on the same model, prompt, and hidden graders. After adding the remaining GPU-OS builtins (`sqlite3`
  via GPU `_sqlite3`, `ln -s`, `free`, `df`, `ulimit`, `ifne`, `ls -b`, `gzip -c /dev/null`, `tar --help`, UTF-8
  locale), replay of all previously declined non-network calls across Build 3 (103) and Build 4 (62) drops to **0/165
  declines — 100.0% GPU tool placement**.
- **Copy-on-Write VFS branching (`sandbox/csrc/vfs_fork_bench.cu`):** Forking a **128 MiB** repo **256 ways (32 GiB
  logical)** takes **0.008 ms** total (**0.03 µs/branch**) using only **30 B** of overlay per edited branch; 256
  concurrent `sed`/`grep`/`awk` edit+verify runs complete in **30.3 ms** with 128/128 valid fixes passing, 128/128
  broken fixes rejected, and zero cross-branch leakage. Full-copy fork of a 512 KiB / 64-file repo 256 ways takes
  **0.345 ms** (1.35 µs/branch; 23.8 ms for 256 edit+verify runs).
- **K-way batched search (`branch_runner.py`, `bench/agentic/run_gcpu_branch.py`):** Submits K parallel branches sharing
  `core`'s KV prefix cache, verifies workspaces as they finish, and cancels slower branches early (`test_branch_runner.py`:
  4 GPU branches verified in **0.182 s**; live Qwen4-35B-A3B run `branch_k4_12`: 12 hard tasks × 4 branches = **48 GPU
  trajectories**, **9/12 passed**, 22 early cancels, **0.02 s** frozen boot CPU across 576 s wall time).
- **Native `nvptx64` CPython 3.12 + SQLite 3.55 with MPS isolation (`make agentd-npy`):** Compiling CPython directly to
  `nvptx64` cuts `01_stats_median` `unittest` from **2.1 s (1.25 s JIT) → 0.143 s** (**15×–28× faster** than `rvvm`)
  and matches native CPython on **70/74** benchmark repos (median **0.420 s**). Running the isolated `npyvm-mps` sidecar
  under user-mode CUDA MPS (`AGENTD_NPY_MPS=1`, 4% SMs = 4 SMs) enforces hardware MMU memory separation and cuts the
  64 KiB stack VRAM reservation **54×** (**13.6 GiB → 252–504 MiB**) while keeping `agentd` at a 7,168 B stack—verified
  **7/7 PASS in 0.74 s** (`4,128 MiB` peak total VRAM in `test_npyvm_mps.py`).
- **One-sided RDMA `agentd` (`make agentd-rdma`, `sandbox/py/agentd_rdma.py`):** `RdmaAgentClient` is a drop-in
  replacement for `agentd_host.Client` over RoCE / InfiniBand. Verified live on ConnectX-6 `mlx5_1`
  (`test_agentd_rdma.py`): **6–10 ms** single GPU task + workspace export and **97.2 ms** K=4 branching with early
  cancellation at **0.0000 s** `agentd-rdma` CPU while `SIGSTOP`ped.
- **Exactness & security:** **64/64** token-identical to vLLM batch-1 across Llama-3.1-8B, Qwen3-8B, OLMoE-1B-7B, and
  Qwen3-32B TP=2 (plain & EAGLE-3, shm & RDMA); **96/96** exact across 58 multi-turn preemptions (fp32); GPU tokenizer
  matches HF on **320k texts**; GPU shell matches GNU bash on **566/566** differential cases (`sh_diff.py`, 0 failures)
  and **580/580** GPU vs. host cases (675 µs median); **1,070/1,070** exact chat-template turns; **72/72** red-team
  attacks blocked (0 escapes) and **36.6 M** fuzz runs (36 bugs fixed; see
  [security_report.md](sandbox/results/security_report.md)).

---

## Architecture

```text
BOOT (CPU, once)                          STEADY STATE (100% GPU — boot & RDMA servers SIGSTOPped)
load weights via vLLM adapter             WHILE (!stop) {
capture decode/mixed/MTP CUDA graphs  ──▶   sample_kernel   (8-21 us)    exact Gumbel-max / greedy
allocate VRAM VFS + agentd rings            sched_kernel    (56 us)      lanes, prefix cache, hybrid ckpt, EDF/cost DP
launch ONE resident CUDA graph              IF(g_k) { model step }       vLLM kernels / custom NVLink all-reduce
                                          }  ||  agentd (1+W blocks)     token-ID tool parse, policy, CoW VFS, bash/git/py/cc
```

| OS layer | Implementation in GCPU | Location |
|---|---|---|
| **Kernel / scheduler** | Resident CUDA graph: continuous batching, chunked prefill, cost-planned DP, priorities/EDF, preemption, MTP & EAGLE-3 | `core/csrc/engine.cu` |
| **Memory** | Paged KV pool (64-tok packing on hybrid models) + polynomial-hash exact prefix cache + recurrent-state checkpoints | `core/csrc/engine.cu` |
| **Processes & supervisor** | `agentd` root node in the same graph: lock-free dispatcher + parallel worker blocks; parked KV across tool calls; subagents | `sandbox/csrc/agentd.cu` |
| **Syscalls & capabilities** | Tool calls parsed from model token IDs; per-agent budgets, capability policies, interactive approvals (`EV_ASK`) | `sandbox/csrc/sbx_agent.h`, `sandbox/py/policy.py` |
| **File system** | Per-agent VRAM VFS (`/workspace`, `/tmp`, `/skills`) with GC and O(1) CoW block fork (`sbx_vfs_clone_cow_block`) | `sandbox/csrc/sbx_vfs.h` |
| **Userland** | Bash (`declare -A`, ~50 coreutils, `awk`, `jq`, `sed`, `make`, `tar`, `gzip`, `ln`, `df`, `free`, `ulimit`, `ifne`, `sqlite3`, `xargs`/`find -exec sh -c`), PowerShell subset, regex, BPE | `sandbox/csrc/sbx_*.h` |
| **Runtimes** | `python3`: `rvvm` (`pyvm`) and native `nvptx64` CPython 3.12 + SQLite (`npyvm` / MPS sidecar `npyvm-mps`). Experimental: native `git`, TinyCC (`cvm`) | `vm/`, `sandbox/csrc/{pyvm,npyvm,npyvm_mps,cvm}.cu` |
| **I/O & console** | Shared-memory & one-sided RDMA lanes (`gcpu-rdma`, `agentd-rdma`, `RdmaAgentClient`), OpenAI HTTP API, 160×50 hacker console | `core/csrc/`, `sandbox/csrc/agentd_rdma*.c`, `sandbox/py/` |

---

## Quick start

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for environment/model setup and [docs/RUNNING.md](docs/RUNNING.md) for a
step-by-step guide. Model weights are not included; `python3` (`rvvm`) and `cc` guest images are built via
`vm/guests/python/build.sh` and `vm/guests/cc/build.sh`.

```bash
make -j4 && make tokenizer MODEL=~/qwen4-fp8-view
python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only
python sandbox/py/gcpu_console.py                    # terminal console (or http://127.0.0.1:8811/console)
```

Optional builds:
```bash
make agentd-npy       # native nvptx64 CPython backend (libsbx_agentd_npy.so + MPS sidecar npyvm-mps)
make agentd-rdma      # one-sided RDMA server (agentd-rdma) + client library (libagentd_rdma.so)
```

Interfaces:
- **OpenAI API:** `POST /v1/chat/completions` (streaming, `tool_calls`).
- **GPU agent API:** `POST /v1/agent/tasks {"prompt": "...", "repo": "<path or git URL>"}` → `GET /v1/agent/tasks/<id>/diff`.
- **Console / agent CLI:** `gcpu_console.py --cmd "submit --repo ~/proj fix the failing test"`.

---

## Work in progress

Detailed status and backlog: [docs/STATUS.md](docs/STATUS.md).

- **Sampler & K-way search:** Add `top_p` / `top_k` to `sample_kernel` so sampled branches (`T > 0`) stay coherent over
  large vocabularies, then run a full 100-task K=4/K=8 sweep on `bench/agentic`.
- **Native `python3` + MPS/MIG:** `npyvm-mps` passes 7/7 in 0.74 s under 4% MPS SMs (`4,128 MiB` peak total VRAM).
  Next: validate under full LLM boot and add MIG fault containment (Ampere MPS isolates memory via MMU but propagates
  fatal faults across clients).
- **GPU networking:** GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl`, and `git clone` pass over a test link. Next: wire `python3`
  sockets/`ssl` (`pip install`) and enable DOCA GPUNetIO + `nvidia-peermem` (needs admin setup).
- **Confidential Computing & auth:** `agentd-rdma` + `RdmaAgentClient` and host-git-free `gpu_diff.py` are landed. Next:
  API auth and explicit encrypted lane copies for H100/B200 Confidential Computing.
- **Toolchains & hardware:** Make `--gpu-only` the default, promote native `git` (401/403 vs. git 2.50) and `cc`
  (85/85 vs. gcc/make) out of experimental, and validate on H100/B200 and more model families.

---

## Layout

- `core/` — Kernel: resident CUDA graph engine, client lanes, `gcpu-rdma`, vLLM/HF adapters, boot.
- `sandbox/` — Agent layer: `agentd`, GPU userland, policy, CoW VFS benchmark, `branch_runner.py`, `agentd-rdma`, `npyvm-mps`, HTTP front end, hacker-mode console.
- `vm/` — `rvvm` (RV32IMA/RV64 + Linux syscall layer, interpreter & JIT) and native `nvptx64` CPython tooling.
- `bench/agentic/` — 100 test-verified coding tasks, single-branch & K-way branching harnesses, full report.
- `docs/` — Setup ([QWEN4_SETUP.md](docs/QWEN4_SETUP.md)), running ([RUNNING.md](docs/RUNNING.md)), [STATUS.md](docs/STATUS.md), [SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md).
- `scripts/` — Model view generator and test runners.

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
