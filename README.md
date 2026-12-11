<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>An operating system for agents that lives on the GPU.</b><br>
  One persistent CUDA graph runs the model, continuous-batching scheduler, paged KV / hybrid prefix cache,
  token-ID tool parser, capability policy, per-agent VRAM file system, shell, <code>git</code>, and <code>python3</code>.
  The host CPU only boots it—after <code>READY</code>, the boot process can be <code>SIGSTOP</code>ped (<b>0.00 server CPU cores</b>).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#serving-throughput-tps-ttft--server-cpu-vs-vllm"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#classical-stack-vs-gcpu"><b>Classical vs. GCPU</b></a> ·
  <a href="#serving-throughput-tps-ttft--server-cpu-vs-vllm"><b>TPS &amp; TTFT</b></a> ·
  <a href="#agent-latency-branching--gpu-python"><b>Agent Benchmarks</b></a> ·
  <a href="#architecture-what-runs-on-the-gpu"><b>Architecture</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="docs/RUNNING.md"><b>Docs</b></a>
</p>

## Live hacker-mode console

![GCPU hacker-mode console: live agent log (sample data)](docs/img/console_live_log.png)

A single 160×50 screen model drives the curses terminal (`gcpu_console.py`), the browser HUD (`/console`, with live link
indicator, `F1`–`F3` panes, `F4` CRT scanline toggle, theme switcher, and inline command drawer), framebuffer PNGs, and
plain-text agent control (`GET /console/screen.txt`, `POST /console/cmd`). See
[sandbox/py/console/README.md](sandbox/py/console/README.md).

---

## Classical stack vs. GCPU

In a classical agent deployment, every turn crosses **HTTP → Python serving loop → CUDA launch → detokenize → agent
orchestrator → container runtime → filesystem → retokenize → HTTP**, keeping 1–2 host CPU cores busy per GPU and
forcing a separate container fleet for sandboxing. GCPU collapses the inference control plane and the agent's execution
environment into one resident CUDA graph:

| Subsystem | Classical stack (vLLM + container fleet) | GCPU (GPU-resident OS) | Practical impact |
|---|---|---|---|
| **Inference scheduler** | Python `EngineCore` loop on host CPU (~1.2–1.5 cores/GPU) | Persistent CUDA graph `sched_kernel` (**~56 µs/step**) + GPU sampler (**8–21 µs**) | **0.00 server CPU cores** at up to **2,471 tok/s**; no host-launch jitter as steps shrink to 1–2 ms |
| **Multi-turn agent loop** | HTTP round trip + Python orchestrator + full-history resubmit | `agentd` kernel node inside the same CUDA graph; parked KV stays resident; GPU BPE re-encodes tool output | **−35% to −38%** median resume TTFT; zero host round trips per GPU tool turn |
| **Tool call parsing** | Regex / JSON parser over detokenized strings on host | Parsed directly from **model token IDs** on GPU (`allow_special=false` tokenizer) | Model text cannot forge a tool call; **72/72** red-team attacks blocked, **0 escapes** |
| **Agent sandbox** | Docker / Firecracker / gVisor fleet on CPU nodes | Per-agent VRAM VFS + GPU interpreters (`bash`, `awk`, `jq`, `sed`, `git`, `python3`, `sqlite3`, `cc`) + capability policy | **Zero container fleet**; **100%** of non-network coding benchmark tool calls stay on the GPU (**0/165** remaining declines on build 3 & 4 replay) |
| **Workspace fork / reset** | Copy-on-write overlayfs / container clone (10–200 ms + host I/O) | `sbx_vfs_clone_cow_block` in VRAM (**O(1)** in repo size) | **128 MiB repo forked 256 ways in 0.008 ms** (**0.03 µs/branch**, **30 B** overlay) |
| **Remote transport** | HTTP / gRPC terminated on server CPU | One-sided RoCE / IB RDMA (`gcpu-rdma`, `agentd-rdma`) directly into pinned lane rings | NIC-enforced lane isolation; **0.000 s server CPU** with server processes `SIGSTOP`ped |
| **Python execution** | Host container process | Native `nvptx64` CPython 3.12 + SQLite 3.55 (`npyvm`), or `rvvm` JIT | **0.143 s** `unittest` (**15×–28×** faster than `rvvm`); **54×** lower stack VRAM via CUDA MPS |
| **Confidentiality boundary** | Split across GPU, host kernel, Python server, and container host | Weights, KV, scheduler, policy, VFS, and tools all stay in GPU VRAM | Direct path to **single-enclave H100/B200 Confidential Computing** (explicit encrypted lane copies) |

### What this unlocks for developers & infrastructure teams

- **For ML systems & serving engineers:** Reuses **vLLM's exact model math, quantization (FP8/AWQ/BF16), and attention
  kernels** via CUDA graph capture—while replacing the Python scheduler with a ~56 µs GPU kernel. Delivers parity or
  higher TPS (**+7.9% to +34.8%** with MTP on Qwen4-35B-A3B), **30–58% lower median TTFT under load**, bit-exact
  speculative decoding (**64/64** vs. vLLM batch-1), and **0.00 server CPU cores** even over RDMA.
- **For coding-agent & test-time-compute builders:** Eliminates sandbox orchestration overhead for the lightweight tools
  that dominate agent trajectories (`read`/`edit`/`grep`/`bash`/`git`/`jq`/`awk`/`python3` tests). Microsecond CoW VFS
  branching + shared KV prefix caching lets a single GPU run **K-way parallel execution-verified search**
  (`branch_runner.py`), cancelling slower branches as soon as a verified patch passes.
- **For RL / post-training engineers:** Resets and branches hundreds of repo rollouts in **microseconds in VRAM** without
  managing a CPU container cluster, keeping generation, execution, and grading co-located on the GPU.

> **Engineering scope:** GCPU is built for high-frequency, lightweight tool turns (**100%** of non-network coding
> benchmark tool calls). Heavy CPU-bound builds (`cargo`, `npm`, large C++ compiles) remain better suited to CPU hosts.

---

## Serving throughput (TPS), TTFT & server CPU vs. vLLM

### 1. Throughput (TPS) & MTP speculative decoding — Qwen4-35B-A3B FP8 (`bench_throughput.py`)

Measured on **NVIDIA A100-SXM4-80GB** (128-token prompts, 256 output tokens; GCPU boot process `SIGSTOP`ped = **0.0 s host CPU**).

| Setup | Batch | GCPU (tok/s) | vLLM 0.32 (tok/s) | GCPU + MTP k=3 (tok/s) | vLLM + MTP k=3 (tok/s) | Delta (MTP) |
|---|---:|---:|---:|---:|---:|---:|
| **1× A100 (TP=1)** | 1 | 122.5 | 120.0 | **274.7** | 203.8 | **+34.8%** |
| **1× A100 (TP=1)** | 16 | 988 | 1,011 | **1,220** | 1,214 | +0.5% |
| **1× A100 (TP=1)** | 32 | 1,622 | 1,644 | 1,837 | 1,858 | −1.1% |
| **1× A100 (TP=1)** | 64 | 2,262 | 2,305 | **2,709** | 2,511 | **+7.9%** |
| **2× A100 (TP=2)** | 1 | — | — | **334** | 316 | **+5.7%** |
| **2× A100 (TP=2)** | 16 | — | — | **1,750** | 1,683 | **+4.0%** |
| **2× A100 (TP=2)** | 32 | — | — | **2,662** | 2,564 | **+3.8%** |

Single-stream interactive coding speed on **1× A100 (Qwen4-35B-A3B FP8)**:
- **Code rename:** **241 tok/s** (GCPU + MTP k=3) vs. 218 tok/s (vLLM + MTP k=3) (**+10.6%**).
- **Copy / edit passage:** **261 tok/s** (GCPU + MTP k=3) and **353 tok/s** (GCPU + n-gram k=3) vs. 235 tok/s (vLLM + MTP k=3).
- **Dense 32B on 4× A100 (Qwen3-32B, `bench_spec.py`):** **73.3 tok/s** plain BF16 at B=1 (vLLM: 71.7; **3,400 vs. 3,112 tok/s** at B=64), **128–186 tok/s** with EAGLE-3 k=3 (exact), and **229–292 tok/s** with AWQ int4 + EAGLE-3—all at **0.0 s** engine host CPU (vs. 21.9–32.1 s for vLLM).

### 2. TTFT, TPS, ITL & Server CPU under load over RDMA (`cpu_flat.py`)

Closed-loop streaming chat (Llama-3.1-8B-Instruct BF16, 1× A100, ~420-token prompts, 128 output tokens). GCPU serves
clients solely through one-sided RoCE RDMA (`gcpu-rdma`) with **both boot and `gcpu-rdma` `SIGSTOP`ped**; baseline is
`vllm serve` with prefix caching.

| Concurrency | TPS (GCPU / vLLM) | **Server CPU cores** (GCPU / vLLM) | **TTFT p50** (ms) | TTFT p50 delta | TTFT p95 (ms) | ITL p50 (ms) |
|---:|---|---|---:|---:|---|---|
| **1** | **92** / 89 | **0.00** / 1.21 | **39** / 43 | **−9%** | **42** / 44 | 10.6 / 10.7 |
| **4** | **342** / 340 | **0.00** / 1.26 | **74** / 92 | **−20%** | **75** / 100 | 10.8 / 10.8 |
| **16** | **1,127** / 1,127 | **0.00** / 1.37 | **80** / 193 | **−58%** | **175** / 298 | 11.5 / 11.5 |
| **64** | **2,471** / 2,417 | **0.00** / 1.49 | **257** / 491 | **−48%** | **815** / 886 | 16.1 / 16.1 |

> **Trade-off (transparent):** Cost-planned prefill batching starts prefills sooner to cut TTFT by 20–58%, which raises
> ITL p95 under heavy load (38 vs. 13 ms at c=16; 76 vs. 49 ms at c=64; p50 is identical and p99 is equal at c=64).

### 3. Multi-turn agent resume TTFT & hybrid prompt cache (`agents.py`, `prompt_cache.py`)

| Workload / Model | Transport | TPS | **Resume TTFT p50** | Resume TTFT p95 | Engine host CPU |
|---|---|---:|---:|---:|---:|
| Llama-3.1-8B (3 tool turns) — vLLM `AsyncLLM` | local | 294.4 | 58.0 ms | 112.3 ms | 93.8 s |
| Llama-3.1-8B (3 tool turns) — **GCPU** | **RDMA** | **295.2** | **37.5 ms (−35%)** | **80.4 ms (−28%)** | **0.0 s** |
| Qwen3-8B (3 tool turns) — vLLM `AsyncLLM` | local | 285.0 | 60.1 ms | 113.6 ms | 93.5 s |
| Qwen3-8B (3 tool turns) — **GCPU** | **RDMA** | **285.6** | **37.4 ms (−38%)** | **80.5 ms (−29%)** | **0.0 s** |
| Qwen4-35B-A3B FP8 (1.3k-tok prompt, cold → hybrid cache) | GPU | 124.7 | **186–214 → 54–58 ms (−71%)** | — | **0.0 s** |

With **64-token KV page packing** (`--kv-block 64`, default on Qwen4), the same 11,675 VRAM pages hold **747k tokens**
instead of 187k (**4× context capacity**), scaling **128 concurrent agents** on one A100 from 100/128 timed-out to
**128/128 completed** (+57% turns/s).

---

## Agent latency, branching & GPU Python

### 1. 100-task coding benchmark (`bench/agentic`, Qwen4-35B-A3B FP8, 1× A100)

| Stack | Pass rate | Tool calls on GPU | Host CPU / task | Notes |
|---|---:|---:|---:|---|
| **GCPU (`--gpu-only`, Build 3)** | **72/100** | 96.5% (103 JAIL declines) | ~0 s (boot frozen) | Historical run before shell round 3 + GPU-OS builtins |
| **GCPU (`--gpu-only`, Build 4)** | **69/100** | 97.8% (62 JAIL declines) | ~0 s (boot frozen) | Historical run before shell round 3 + GPU-OS builtins |
| **GCPU (`--gpu-only`, current `main`)** | **9/12** hard subset (48 branches, `branch_k4_12`) | **100.0%** (**0/165** remaining declines on Build 3 & 4 replay) | **0.02 s** (576 s wall, frozen) | Adds `sqlite3`, `ln -s`, `free`, `df`, `ulimit`, `ifne`, `ls -b`, `gzip -c /dev/null`, `tar --help`, UTF-8 locale |
| GCPU (with parallel host jail, 3-run mean) | 66.0/100 (61–71) | 52.2% (pre-GPU-py) | **3.6 s** (jail only) | **3.4× less host CPU** than classical stack |
| Classical vLLM + host agent loop (3-run mean) | 66.3/100 (64–68) | 0% | 12.2 s | Same model, prompt, tools, and hidden graders |

Full methodology, per-task breakdowns, and statistical tests: [bench/agentic/REPORT.md](bench/agentic/REPORT.md).

### 2. GPU agent primitives (VRAM CoW branching, native GPU Python, RDMA `agentd`)

| Primitive | Measurement (1× A100-SXM4-80GB) | Comparison / Isolation | Source |
|---|---|---|---|
| **CoW VFS branching** (128 MiB repo × 256 branches = 32 GiB logical) | **0.008 ms** total (**0.03 µs/branch**); **30 B** overlay/branch after edit; 256 parallel `sed`/`grep`/`awk` verify runs in **30.3 ms** | 128/128 valid pass, 128/128 broken rejected, 0 leakage; orders of magnitude faster than container clone | `sandbox/csrc/vfs_fork_bench.cu` |
| **Full-copy VFS fork** (512 KiB, 64 files × 256) | **0.345 ms** total (**1.35 µs/branch**); 256 parallel edit+verify runs in **23.8 ms** | Contiguous block-parallel VRAM copy (`sbx_vfs_clone_block`) | `sandbox/csrc/sbx_vfs.h` |
| **K-way batched branching** (`branch_runner.py`, `run_gcpu_branch.py`) | **4 GPU branches** verified with early cancel in **0.182 s** (unit); **12 hard tasks × 4 branches (48 GPU trajectories)** on Qwen4-35B-A3B (**9/12 pass**, 22 early cancels, **0.02 s** frozen boot CPU) | Cancels remaining K−1 branches as soon as first verified fix lands; shares KV prefix cache | `sandbox/tests/test_branch_runner.py`, `bench/agentic/run_gcpu_branch.py` |
| **Remote `agentd` over RDMA** (`agentd-rdma` + `RdmaAgentClient`) | **6 ms** single GPU task + workspace export; **97.3 ms** K=4 branching on live `mlx5_1` RoCE | **0.0000 s** `agentd-rdma` CPU while `SIGSTOP`ped; drop-in for `agentd_host.Client` | `sandbox/tests/test_agentd_rdma.py` |
| **Native `nvptx64` CPython 3.12 + SQLite 3.55** (`make agentd-npy`) | `01_stats_median` `unittest` in **0.143 s** (**15×–28×** vs. `rvvm`'s 2.1 s / 1.25 s JIT); **70/74** repos identical (0.420 s median); `agentd_py` **7/7 PASS in 0.74 s** | Live MPS sidecar (`npyvm-mps`, 4% SMs): **7/7 PASS in 0.74 s** at **4,128 MiB** peak VRAM (vs. 16+ GiB in-process) while `agentd` stays at **7,168 B** stack | `sandbox/csrc/npyvm.cu`, `npyvm_mps.cu`, `test_npyvm_mps.py` |

### 3. Exactness, differential testing & security

| Check | Result | Test / Report |
|---|---|---|
| **Token exactness vs. vLLM batch-1** | **64/64** identical (Llama-3.1-8B, Qwen3-8B, OLMoE-1B-7B, Qwen3-32B TP=2 plain & EAGLE-3, shm & RDMA) | `core/tests/acceptance.py` |
| **Multi-turn preemption exactness** | **96/96** identical to vLLM batch-1 (fp32, 58 preemptions, ~5,000 KV evictions) | `core/tests/agent_ref.py` |
| **GPU tokenizer** | Matches Hugging Face on **320k texts** (`allow_special=false`) | `sandbox/csrc/tok_gpu_test.cu` |
| **GPU shell (`bash` + coreutils + `awk`/`jq`/`sed`)** | **566/566** differential cases vs. GNU bash (0 failures); **580/580** GPU vs. host (675 µs median) | `sandbox/tests/sh_diff.py`, `sh_gpu_test` |
| **Chat template fidelity** | **1,070/1,070** agent turns exact | `sandbox/README.md` |
| **Red-team & fuzzing** | **72/72** attacks blocked (**0 escapes**); **36.6 M** fuzz executions (36 bugs fixed); NIC-enforced RDMA lane isolation | [security_report.md](sandbox/results/security_report.md) |

---

## Architecture: what runs on the GPU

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

| Track | Current state | Next |
|---|---|---|
| **Native `python3` + MPS isolation** | `npyvm-mps` sidecar verified **7/7 PASS in 0.74 s** under 4% MPS SMs (`4,128 MiB` peak total VRAM, `agentd` at 7,168 B stack, hardware MMU isolation) | End-to-end validation under full LLM boot + MIG fault-containment profile |
| **K-way execution-verified search** | CoW VFS (0.008 ms / 256 forks), `branch_runner.py`, and `run_gcpu_branch.py` verified on 12 Qwen4-35B-A3B tasks (48 GPU branches, 22 early cancels) | Add `top_p` / `top_k` to `sample_kernel` so sampled branches (`T>0`) stay sharp, then run full 100-task K=4 sweep |
| **GPU-only userland** | **100.0%** of non-network coding benchmark tool calls on GPU (**0/165** remaining declines on Build 3 & 4 replay); 566/566 bash diff tests; parallel `-dc` builds 12–14× faster | Make `--gpu-only` the default mode and retire the host jail |
| **GPU networking** | GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl`, and `git clone` pass over a test link | Wire `python3` sockets/`ssl` (`pip install`) and DOCA GPUNetIO + `nvidia-peermem` (needs admin setup) |
| **RDMA & Confidential Computing** | `agentd-rdma` + `RdmaAgentClient` verified live on `mlx5_1` (6 ms task, 0.000 s server CPU); `gpu_diff.py` removes host `git` | Add API auth and explicit encrypted lane copies for H100/B200 Confidential Computing |
| **Toolchains & hardware** | Native `git` (401/403 vs. git 2.50) and `cc` (85/85 vs. gcc/make) in experimental; A100 verified | Promote `git` & `cc` out of experimental; validate on H100/B200 and additional model families |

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
