<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>An operating system for agents that lives on the GPU.</b><br>
  The model, scheduler, agents, file systems, shell, <code>git</code>, and <code>python3</code> all run inside one
  resident CUDA graph. The CPU only boots it.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#measured-results"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#what-this-opens-up"><b>What this opens up</b></a> ·
  <a href="#measured-results"><b>Measured results</b></a> ·
  <a href="#what-runs-on-the-gpu"><b>Architecture</b></a> ·
  <a href="bench/agentic/REPORT.md"><b>Benchmark</b></a> ·
  <a href="docs/RUNNING.md"><b>Docs</b></a>
</p>

## The console

![GCPU hacker-mode console: live agent log (sample data)](docs/img/console_live_log.png)

A live 160×50 console shows every agent turn, tool placement, GPU utilization, memory pool, inference rate, and host CPU
budget. Use it in a terminal (`gcpu_console.py`), in a browser (`/console`, with HUD controls, `F4` CRT toggle, and
theme switcher), or programmatically as plain text (`GET /console/screen.txt`, `POST /console/cmd`).
See [sandbox/py/console/README.md](sandbox/py/console/README.md).

---

## Why GCPU

- **No sandbox fleet.** Every agent's file system, shell, `git`, `make`, `python3`, and `cc` run directly on the GPU
  next to the model—no containers or VMs.
- **Zero round-trip agent turns.** While a tool runs, the agent's KV cache stays resident on the GPU and the next turn
  resumes inside the same CUDA graph.
- **Tighter isolation.** Agent code runs only inside GPU interpreters/VMs with per-agent VRAM file systems, budgets,
  and capability policies. Tool calls are parsed from token IDs, so generated text cannot forge one (**72 red-team
  attacks, 0 escapes**).
- **Same or better accuracy.** On 100 test-verified coding tasks (`bench/agentic`), GCPU passed **72/100** and
  **69/100** vs. **66.3/100** average for vLLM with a conventional agent loop on the same model.
- **One binary to operate.** OpenAI-compatible API, an agent API that returns a `git diff`, and a shared console.

---

## What this opens up

Keeping the inference control plane and the agent's computer inside the GPU unlocks workflows that bottleneck on
CPU-driven serving and container fleets:

1. **Zero-CPU serving as decode steps shrink.**
   The scheduler (~56 µs), KV/prefix cache, and token rings live on the GPU while reusing vLLM's model math. Over
   one-sided RDMA (`gcpu-rdma`), with the server processes `SIGSTOP`ped, GCPU serves **2,471 tok/s at 0.00 server CPU
   cores** (vs. 1.21–1.49 cores for `vllm serve`) and cuts median TTFT by **30–58%** under load.

2. **Microsecond Copy-on-Write workspace branching & K-way verified search.**
   Because an agent's workspace is contiguous VRAM (`sbx_vfs_clone_cow_block`), branching a repository to test parallel
   fixes or reset RL rollouts is O(1) in repo size:
   - **CoW fork (128 MiB repo × 256 branches = 32 GiB logical):** **0.008 ms** total (**0.03 µs/branch**), **30 B**
     overlay per edited branch, 256 concurrent edit+verify runs in **30.3 ms** with zero cross-branch leakage
     (`sandbox/csrc/vfs_fork_bench.cu`).
   - **K-way batched search (`sandbox/py/branch_runner.py`):** launches K branches with per-task `temperature`/`seed`
     sharing `core`'s KV prefix cache, verifies each workspace as it finishes, and cancels slower branches as soon as a
     verified fix passes (**4 GPU branches verified in 0.182 s** in `test_branch_runner.py`).

3. **Native GPU Python with bounded memory isolation.**
   CPython 3.12.16 + SQLite 3.55.0 compiled directly to `nvptx64` (`make agentd-npy`) runs `unittest` in **0.143 s**
   (**15×–28× faster** than `rvvm`), hits **70/74** identical benchmark repos (median **0.420 s**), and passes
   `agentd_py` **7/7 in 0.74 s**. User-mode CUDA MPS (`2–4 SMs`) enforces hardware MMU memory separation while cutting
   the 64 KiB stack VRAM cost **54×** (**13.6 GiB → 252–504 MiB**) with zero latency penalty.

4. **A direct path to single-enclave confidential agents.**
   Weights, KV cache, scheduler, tokenizer (`allow_special=false`), policy, VRAM file system, and tools already stay on
   the GPU. Moving client lanes from zero-copy host memory to explicit encrypted copies enables single-enclave
   execution on H100/B200 Confidential Computing GPUs where the host CPU never sees plaintext code or tool state.

> **Scope:** GCPU targets the high-frequency, lightweight tool turns that dominate agent loops (edits, search, shell,
> `git`, `jq`, `awk`, SQLite, unit tests — **97.8%+** of coding benchmark calls). Heavy CPU builds (`cargo`, `npm`,
> large C++ toolchains) remain better suited to CPU hosts.

---

## Measured results

All numbers measured on a single **NVIDIA A100-SXM4-80GB** with **Qwen4-35B-A3B FP8**.

| Area | Result | Source / Test |
|---|---|---|
| **Agent correctness** | **72/100** & **69/100** vs. **66.3/100** (vLLM loop); **96.5–97.8%** of calls on GPU | [bench/agentic/REPORT.md](bench/agentic/REPORT.md) |
| **Serving & CPU** | **0.00 server CPU cores** up to **2,471 tok/s** over RDMA; **30–58%** lower median TTFT (80 vs. 193 ms @ c=16) | `core/tests/cpu_flat.py`, `agents.py` |
| **Prompt & KV cache** | Agent TTFT **0.19 s → 0.055 s** (hybrid prefix cache); **4×** context per VRAM (64-tok pages) | [core/README.md](core/README.md) |
| **CoW VFS branching** | 128 MiB repo forked **256 ways in 0.008 ms** (0.03 µs/branch, 30 B overlay); 256 edit+verify runs in **30.3 ms** | `sandbox/csrc/vfs_fork_bench.cu` |
| **K-way branch runner** | **4 GPU branches** with per-task sampling, prefix sharing & early cancel in **0.182 s** | `sandbox/tests/test_branch_runner.py` |
| **Native GPU Python** | **0.143 s** `unittest` (**15×–28×** vs. `rvvm`); **70/74** repos identical (0.420 s median); **252 MiB** stack VRAM via MPS | `sandbox/csrc/npyvm.cu`, `vm/native/` |
| **Shell & tokenizer** | **566/566** bash diff tests (0 fail); **580/580** GPU vs. host (675 µs median); tokenizer matches HF on **320k** texts | `sandbox/tests/sh_diff.py`, `sh_gpu_test` |
| **Security** | **72/72** red-team attacks blocked (0 escapes); **36.6 M** fuzz runs (36 bugs found & fixed); per-lane isolation | [security_report.md](sandbox/results/security_report.md) |

---

## What runs on the GPU

Every supported agent action runs on the GPU. Capabilities not yet implemented on the GPU (such as network tools)
return `not available on this GPU system` under `--gpu-only`.

| OS layer | Implementation in GCPU | Location |
|---|---|---|
| **Kernel / scheduler** | Single resident CUDA graph: admission, priorities, preemption, MTP speculation, model steps | `core/csrc/engine.cu` |
| **Memory** | Paged KV pool + hybrid prefix cache with recurrent-state checkpoints | `core/csrc/engine.cu` |
| **Processes & supervisor** | `agentd` node in the same graph: dispatcher + parallel worker blocks; parked KV across tool calls; subagents | `sandbox/csrc/agentd.cu` |
| **Syscalls & policy** | Tool calls parsed from model token IDs; per-agent budgets, capability policies, human approvals | `sandbox/csrc/sbx_agent.h`, `sandbox/py/policy.py` |
| **File system** | Per-agent VRAM VFS (`/workspace`, `/tmp`, `/skills`) with GC and O(1) CoW block fork | `sandbox/csrc/sbx_vfs.h` |
| **Userland** | Bash (`declare -A`, ~45 coreutils, `awk`, `jq`, `sed`, `make`, `tar`, `xargs`/`find -exec sh -c`), PowerShell subset, regex, BPE | `sandbox/csrc/sbx_*.h` |
| **Runtimes** | `python3`: `rvvm` (`pyvm`) and native `nvptx64` CPython 3.12 + SQLite (`npyvm`). Experimental: native `git`, TinyCC (`cvm`) | `vm/`, `sandbox/csrc/{pyvm,npyvm,cvm}.cu`, `sbx_git*.h` |
| **I/O & console** | Shared-memory and RDMA client lanes (`agentd-rdma`), OpenAI HTTP API, 160×50 hacker-mode console | `core/csrc/abi.h`, `sandbox/csrc/agentd_rdma.c`, `sandbox/py/` |

---

## Quick start

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for environment/model setup and [docs/RUNNING.md](docs/RUNNING.md) for a
full walkthrough. Model weights are not included; `python3` (`rvvm`) and `cc` guest images are built via
`vm/guests/python/build.sh` and `vm/guests/cc/build.sh`.

```bash
make -j4 && make tokenizer MODEL=~/qwen4-fp8-view
python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only
python sandbox/py/gcpu_console.py                    # terminal console (or http://127.0.0.1:8811/console)
```

Use it via HTTP or the console:
- **Chat / completions:** `POST /v1/chat/completions` (OpenAI-compatible; tools return `tool_calls`).
- **GPU agent task:** `POST /v1/agent/tasks {"prompt": "...", "repo": "<path or git URL>"}` → `GET /v1/agent/tasks/<id>/diff`.
- **Console CLI:** `gcpu_console.py --cmd "submit --repo ~/proj fix the failing test"`.

---

## Work in progress

Full roadmap and status: [docs/STATUS.md](docs/STATUS.md).

| Track | Current state | Next |
|---|---|---|
| **Native `python3` in `agentd`** | `make agentd-npy` builds `libsbx_agentd_npy.so` (**7/7** on `agentd_py` in 0.74 s); MPS cuts stack VRAM 54× (252 MiB @ 2 SMs) | Wire MPS-isolated `npyvm` slots into `agentd` (note: full fault containment needs MIG) |
| **GPU-only userland** | 566/566 bash diff tests pass; parallel `-dc` builds 12–14× faster; CoW VFS & K-way `branch_runner.py` landed | Add `ln -s`, `sqlite3` CLI, and make `--gpu-only` the default |
| **GPU networking** | GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl`, and `git clone` pass over a test link | Wire `python3` sockets/`ssl` (`pip install`) and DOCA GPUNetIO + `nvidia-peermem` (needs admin setup) |
| **RDMA & Confidential Computing** | `agentd-rdma` registers task/event rings with the NIC; `gpu_diff.py` drops host `git` dependency | Add RDMA Python client for `agentd`, API auth, and explicit encrypted copies for H100/B200 CC |
| **Toolchains & hardware** | Native `git` (401/403 vs. git 2.50) and `cc` (85/85 vs. gcc/make) in experimental; verified on A100 + Qwen4 | Promote `git` & `cc` out of experimental; validate on H100/B200 and more model families |

---

## Layout

- `core/` — Kernel: resident CUDA graph engine, client lanes, RDMA, vLLM adapters, boot.
- `sandbox/` — Agent layer: `agentd`, GPU userland, policy, CoW VFS benchmark, `branch_runner.py`, HTTP front end, hacker-mode console.
- `vm/` — `rvvm` (RV32IMA/RV64 + Linux syscall layer, interpreter & JIT) and native `nvptx64` CPython build scripts.
- `bench/agentic/` — 100 test-verified coding tasks, harnesses, and report.
- `docs/` — Setup ([QWEN4_SETUP.md](docs/QWEN4_SETUP.md)), running ([RUNNING.md](docs/RUNNING.md)), [STATUS.md](docs/STATUS.md), [SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md).
- `scripts/` — Model view tools and tests.

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
