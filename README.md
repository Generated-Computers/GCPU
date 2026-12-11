<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>An operating system that runs on the GPU.</b><br>
  GCPU turns a GPU into a standalone computer for AI agents. The model, the scheduler, the agents, their
  file systems, their shell, git and Python all run inside one resident CUDA graph. The CPU only boots it.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#work-in-progress"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#what-this-opens-up"><b>What this opens up</b></a> ·
  <a href="#what-runs-on-the-gpu"><b>What runs on the GPU</b></a> ·
  <a href="bench/agentic/REPORT.md"><b>Benchmark</b></a> ·
  <a href="#the-console"><b>Console</b></a> ·
  <a href="docs/RUNNING.md"><b>Documentation</b></a>
</p>

## The console

![GCPU console: live agent log (sample data)](docs/img/console_log.png)

The console shows everything the system does, in a 1280x800 text screen: agent turns and tool calls, GPU, memory,
inference and agent runtime. People use it in a terminal or a browser; agents use the same commands as text
(`gcpu_console.py --cmd ...`, `POST /console/cmd`). See [sandbox/py/console/README.md](sandbox/py/console/README.md).

## Why

For people who run coding agents, GCPU puts the model and the agents' computers on the same GPU:

- **No sandbox fleet.** Each agent's shell, file system, `git`, `make`, `python3` and `cc` run on the GPU next to the
  model, with no containers or VMs.
- **Agents stay warm.** While a tool call runs, the agent's KV cache stays on the GPU and the next turn resumes from
  it. Tool calls are dispatched inside the same CUDA graph as the model, with no round trip to an agent loop.
- **A smaller attack surface.** Agent code runs only inside GPU interpreters and virtual machines. Each agent gets its
  own VRAM file system, budgets and a capability policy, and tool calls are parsed from token ids, so model text cannot
  forge one. 72 red-team attacks, 0 escapes.
- **Same results.** On 100 coding tasks GCPU passed 72 and 69 in its two latest runs, against 66.3 on average for
  vLLM with a conventional agent loop, on the same model and agent code.
- **One thing to run.** One process, an OpenAI-compatible API, an agent API that returns a `git diff`, and a console
  that people and agents share.

## What this opens up

Putting the inference control plane and the agent's lightweight computer inside the GPU unlocks workflows that are
awkward or bottlenecked on CPU-driven serving and container fleets:

- **Zero-CPU serving as decode steps shrink toward 1–2 ms.** Fast MoE models and speculative decoding make Python host
  schedulers a growing share of latency. GCPU keeps the scheduler (~56 µs), KV/prefix cache, and token rings on the GPU
  while reusing vLLM's model math. Over one-sided RDMA (`gcpu-rdma`), with both the boot process and `gcpu-rdma`
  `SIGSTOP`ped, GCPU serves up to **2,471 tok/s at 0.00 server CPU cores** (vs. 1.21–1.49 cores for `vllm serve`),
  cutting median TTFT under load by **30–58%** (80 ms vs. 193 ms at concurrency 16; 38 ms vs. 60 ms on agent resume).
- **Sub-millisecond Copy-on-Write workspace branching & K-way verified search.** Because an agent's workspace is
  contiguous VRAM (`sbx_vfs_clone_cow_block` in `sandbox/csrc/sbx_vfs.h`), forking a repo to test competing fixes or
  reset RL rollouts is O(1) in repo size rather than a container lifecycle. Measured with
  `sandbox/csrc/vfs_fork_bench.cu` on one A100 (default 7,168 B stack):
  - **Full-copy fork (512 KiB, 64-file repo):** 1 → 256 forks in **0.345 ms** (1.35 µs/branch); 256 parallel
    `sed`/`grep`/`awk` edit+verify runs finish in **23.8 ms** total (93 µs/branch).
  - **Copy-on-Write fork (128 MiB repo, 32 GiB logical across 256 branches):** 1 → 256 forks in **0.008 ms total**
    (**0.03 µs/branch**), using only **30 B of overlay per branch** after editing, and 256 parallel edit+verify runs
    finish in **30.3 ms** with 128/128 valid branches passing, 128/128 broken branches rejected, and the parent
    workspace untouched.
  - **K-way batched branching (`sandbox/py/branch_runner.py` + per-task `temperature`/`seed` in `agentd.cu`):** submits
    K parallel branches sharing `core`'s KV prefix cache, verifies each exported workspace as it finishes, and cancels
    remaining branches as soon as a verified fix lands (`sandbox/tests/test_branch_runner.py`: 4 GPU branches verified
    end-to-end in **0.182 s** with early cancellation).
- **Native GPU Python with bounded memory isolation.** Compiling CPython 3.12.16 + SQLite 3.55.0 directly to `nvptx64`
  (no RISC-V emulator; built in `gcpu-release` via `make agentd-npy`) cuts `unittest` from **2.1 s → 0.143 s**
  (**15×–28× faster**), reaches **70/74** identical on the benchmark repos (median **0.420 s**, beating `rvvm`'s
  68/74), and passes `agentd_py` **7/7 in 0.74 s**. Running each slot under user-mode CUDA MPS
  (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=2–5`) enforces hardware MMU memory separation (`cudaErrorIllegalAddress` on
  cross-process reads) while cutting the 64 KiB stack VRAM reservation **54×** (**13.6 GiB → 252 MiB** at 2 SMs,
  **504 MiB** at 4 SMs) with no latency penalty (**0.143 s** `unittest`).
- **A path to single-enclave confidential agents.** Because the weights, KV cache, scheduler, tokenizer
  (`allow_special=false`), capability policy, VRAM file system, and tools stay inside the GPU, nothing in the agent loop
  requires a host process or host file system. Moving client lanes from zero-copy host memory to explicit encrypted
  copies enables single-enclave execution on H100/B200 Confidential Computing GPUs where the host CPU never sees
  plaintext code or tool state.

GCPU is designed for the high-frequency, lightweight tool turns that dominate agent loops (file edits, search, shell,
`git`, `jq`, `awk`, SQLite, unit tests — 97.8%+ of coding benchmark calls). Heavy CPU-bound compute or full Linux
ecosystems (`npm`, `cargo`, large C++ builds) remain better suited to CPU hosts.

What is still being built: [Work in progress](#work-in-progress).

## What runs on the GPU

Everything an agent does runs on the GPU. A capability the GPU does not have yet is switched off: the network
(`git clone`, `pip install`, `curl`) and a few programs answer `not available on this GPU system`.

| OS concept | In GCPU | Where |
|---|---|---|
| Kernel / scheduler | One resident CUDA graph: sample, schedule, model step; admission, priorities, preemption, MTP speculation | `core/csrc/engine.cu` |
| Memory | Paged KV pool, prefix cache with recurrent-state checkpoints (the prompt cache for hybrid models) | `core/csrc/engine.cu` |
| Processes | Agents: requests that park on a tool call with their KV kept on the GPU and resume later; subagents | `sandbox/csrc/agentd.cu` |
| Process supervisor | agentd: a node of the same graph; one dispatcher block plus worker blocks that run agents in parallel | `sandbox/csrc/agentd.cu` |
| System calls | Tool calls, parsed from the model's token ids, so text cannot forge one | `sandbox/csrc/sbx_agent.h` |
| Capabilities | Per-agent policy with budgets and user approvals | `sandbox/csrc/sbx_agent.h`, `sandbox/py/policy.py` |
| File system | A VRAM file system per agent: `/workspace`, private `/tmp`, read-only `/skills`, garbage collection, block-parallel fork (`sbx_vfs_clone_block`) | `sandbox/csrc/sbx_vfs.h` |
| Userland | opencode tools; bash (the language incl. `declare -A`, ~45 coreutils, awk, jq, sed, make, `sh -c` in `xargs`/`find -exec`), exact against bash and GNU tools; a PowerShell subset; regex; BPE tokenizer | `sandbox/csrc/sbx_*.h` |
| Programs | `python3`: CPython 3.12 in rvvm (`pyvm`) and native `nvptx64` CPython 3.12 + SQLite (`vm/native`). Experimental: `git` (native, real repositories) and `cc` (TinyCC in a 64-bit RISC-V VM, `cvm`) | `vm/`, `sandbox/csrc/pyvm.cu`, `sbx_git*.h`, `cvm.cu` |
| Devices | Client lanes in shared memory or registered with an RDMA NIC; an OpenAI-compatible HTTP front end | `core/csrc/abi.h`, `sandbox/py/frontend/` |
| Console | A live 160x50 text console (terminal, browser, text for agents, framebuffer PNG) | `sandbox/py/console/` |

## Quick start

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for the environment and the model, and [docs/RUNNING.md](docs/RUNNING.md) for a step-by-step walkthrough. In short:

```
make -j4 && make tokenizer MODEL=~/qwen4-fp8-view
python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only
python sandbox/py/gcpu_console.py                    # the console (or http://127.0.0.1:8811/console)
```

`python3` and `cc` need guest images built by `vm/guests/python/build.sh` and `vm/guests/cc/build.sh`. Model weights
are not included.

Then:
- **The model:** `POST /v1/chat/completions` (OpenAI-compatible; tools become `tool_calls`).
- **An agent on the GPU:** `POST /v1/agent/tasks {"prompt": "...", "repo": "<path or git URL>"}`, then
  `GET /v1/agent/tasks/<id>/diff` for the changes as a `git diff`.
- **From the console:** `gcpu_console.py --cmd "submit --repo ~/proj fix the failing test"`. Agents can drive the
  system through the console's text commands.

## Measured (A100-SXM4-80GB, Qwen4-35B-A3B FP8, one GPU)

- **Correctness.** On 100 test-verified coding tasks (`bench/agentic`), GCPU passed 72/100 and 69/100 in its two
  latest runs, against 66.3/100 on average for vLLM with a conventional agent loop, on the same model and agent
  code. 96.5% and 97.8% of tool calls ran on the GPU; the rest asked for something the GPU does not have yet and
  were declined.
- **Serving & latency.** Over RDMA (`core/tests/cpu_flat.py`, `agents.py`), GCPU runs at **0.00 server CPU cores** up
  to 2,471 tok/s with 30–58% lower median TTFT under load. With the hybrid prompt cache, TTFT on a 1.3k-token agent
  prompt drops from 0.19 s to 0.055 s, and 64-token KV pages hold 4× the context in the same VRAM.
- **Workspace branching (`sandbox/csrc/vfs_fork_bench.cu`).** Copy-on-Write forking of a **128 MiB** workspace
  **256 ways (32 GiB logical)** takes **0.008 ms** (0.03 µs/branch, 30 B overlay after edit); 256 concurrent
  `sed`/`grep`/`awk` edit+verify pipelines finish in **30.3 ms** total (118 µs/branch) with 0 cross-branch leakage.
  K-way batched branching (`sandbox/py/branch_runner.py`, `test_branch_runner.py`) passes 4-branch GPU verification
  with per-branch `temperature`/`seed` and early cancellation in **0.182 s**.
- **Python on the GPU.**
  - `rvvm` (`pyvm`): CPython 3.12 matches native CPython on 68/74 benchmark repos; `01_stats_median` `unittest` takes
    2.1 s (1.25 s with the JIT).
  - Native `nvptx64` CPython 3.12 + SQLite 3.55.0 (`vm/native`): matches native CPython on **70/74** benchmark repos
    (median **0.420 s**); `01_stats_median` `unittest` takes **0.143 s** (**15×–28× faster**); passes `agentd_py`
    **7/7 in 0.75 s**; user-mode CUDA MPS (2–4 SMs) reduces the 64 KiB stack VRAM cost from 13.6 GiB to **252–504 MiB**.
- **Exactness.**
  - The tokenizer matches Hugging Face on 320k texts.
  - The GPU shell matches bash on **566/566** differential cases (`sh_diff.py`, 0 failures) and **580/580** GPU vs.
    host cases (`sh_gpu_test`, 675 µs median).
  - The agent core matches the model's chat template on 1,070/1,070 turns.
- **Security.**
  - 72 red-team attacks, 0 escapes.
  - Fuzzing (36.6 M executions) found and fixed 36 bugs in the GPU userland.
  - Tenant isolation: request ownership per lane, record validation, private regions.

Details and methods: [core/README.md](core/README.md), [sandbox/README.md](sandbox/README.md),
[sandbox/results/security_report.md](sandbox/results/security_report.md), [docs/SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md).

## Work in progress

Current state, results and next steps: [docs/STATUS.md](docs/STATUS.md).

- **Native `python3` in `agentd`.** Native `nvptx64` CPython 3.12.16 + SQLite 3.55.0 runs 15×–28× faster than `rvvm`
  (70/74 benchmark repos; 7/7 in 0.75 s on `agentd_py`), and user-mode CUDA MPS cuts its 64 KiB stack VRAM cost 54×
  (13.6 GiB → 252 MiB at 2 SMs). Next: wire MPS-isolated `npyvm` slots into `agentd` (note: Ampere MPS isolates
  memory via hardware MMU but propagates fatal faults across clients; full fault containment requires MIG).
- **Every lightweight tool call on the GPU.** Shell round 3, `declare -A` / `${!a[@]}`, `tar --mtime=@EPOCH` /
  `--transform`, `sh -c` inside `xargs` / `find -exec`, and block-parallel VFS forking (`sbx_vfs_clone_block`) are on
  `main` (566/566 differential cases, 0 failures; 12×–14× faster GPU builds via parallel `-dc` units). Next: `ln -s`,
  `sqlite3` CLI, and retiring the host jail so `--gpu-only` is the default mode.
- **Network from the GPU.** The GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl` and `git clone` stack is built and tested over a
  test link. Next: wire `python3` sockets/`ssl` for `pip install` and enable DOCA GPUNetIO + `nvidia-peermem` (needs
  admin setup) so CUDA kernels drive the NIC directly.
- **Clients over RDMA lanes only & confidential computing.** `sandbox/csrc/agentd_rdma.c` (`make sandbox/csrc/agentd-rdma`)
  registers `agentd`'s control, task, and event rings with the RDMA NIC for 0-CPU remote clients, and
  `sandbox/py/gpu_diff.py` produces `git apply`-compatible diffs without host `git`. Next: RDMA Python client for
  `agentd`, API authentication, and an explicit copy path for H100/B200 Confidential Computing (which forbids zero-copy
  host rings).
- **`git` and `cc` out of experimental** (401/403 against git 2.50; 85/85 against gcc and make today).
- **More hardware and models.** Tested on A100 with Qwen4-35B-A3B; H100/B200 and more model families next.

## Layout

- `core/`: the kernel. Resident engine, client lanes, RDMA, vLLM adapters, boot.
- `sandbox/`: the agent layer. agentd, GPU userland, policy, VFS fork benchmark, front ends (`py/frontend`), console (`py/console`).
- `vm/`: rvvm, the RISC-V virtual machine (RV32IMA and RV64 for the C toolchain) with a Linux system-call layer: GPU interpreter and JIT tiers.
- `bench/agentic/`: the correctness benchmark: 100 tasks with hidden graders, both harnesses, the report.
- `docs/`: setup ([QWEN4_SETUP.md](docs/QWEN4_SETUP.md)), running ([RUNNING.md](docs/RUNNING.md)), security deployment.
- `scripts/`: model view, tests.

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
