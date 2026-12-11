<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="34%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="34%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>The operating system for AI agents, running entirely on the GPU.</b><br>
  The model, the sandbox and the encryption run in one CUDA graph, so an agent never leaves the GPU.<br>
  As a result, agents get their first token sooner, run tools in instant sandboxes and keep their data on the chip.
</p>

<div align="center">
<table>
  <tr>
    <td align="center" width="25%"><h3>2.4×</h3>faster first token<br><sub>80 ms vs. 193 ms for vLLM,<br>16 users on one A100</sub></td>
    <td align="center" width="25%"><h3>130×</h3>faster sandboxed tool calls<br><sub>1,000 isolated turns: 0.72 s<br>vs. 94 s with <code>bwrap</code></sub></td>
    <td align="center" width="25%"><h3>0 bytes</h3>of plaintext in host RAM<br><sub>prompts, files and code are<br>decrypted only on the GPU</sub></td>
    <td align="center" width="25%"><h3>0.00</h3>CPU cores after boot<br><sub>at 2,471 tok/s;<br>vLLM needs 1.49</sub></td>
  </tr>
</table>
</div>

<p align="center">
  <a href="#try-it-in-30-seconds"><b>Quick start</b></a> ·
  <a href="#plug-it-into-your-agent"><b>Use with Claude Code or Cursor</b></a> ·
  <a href="#what-you-can-build"><b>What you can build</b></a> ·
  <a href="#proof"><b>Benchmarks</b></a> ·
  <a href="docs/CONFIDENTIAL_AGENTS.md"><b>Security</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#try-it-in-30-seconds"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#proof"><img src="https://img.shields.io/badge/tested%20on-NVIDIA%20A100-lightgrey.svg" alt="Tested on NVIDIA A100"></a>
</p>

---

## Three things change when an agent stays on the GPU

### 1. It gets its first token sooner, even under load

An agent waits for a first token on every turn, hundreds of times in a single task. That makes time to first token the speed an agent
feels most. With GCPU, that wait stays short as more users arrive:

```text
Time to first token, p50 · Llama-3.1-8B · one A100 · lower is better

 4 users  GCPU  ███▊                        74 ms
          vLLM  ████▋                       92 ms

16 users  GCPU  ████                        80 ms
          vLLM  █████████▋                 193 ms

64 users  GCPU  ████████████▉              257 ms
          vLLM  ████████████████████████▌  491 ms
```

There are three reasons:

- **The agent's memory stays on the GPU.** Between turns, the agent's KV cache stays parked in VRAM. To resume, GCPU sends only the
  new tool result, not the whole history over HTTP. A turn resumes in **37.5 ms**; vLLM takes 58.0 ms (**−35%**).
- **The scheduler is a GPU kernel, not a Python loop.** It runs in 56 µs and starts new prompts as soon as the GPU has room.
- **Shared prompts are cached on the GPU.** A warm 1.3k-token system and tools prompt starts in **54–58 ms**, compared with
  186–214 ms from a cold start (**−71%**).

Generating tokens is faster too: **+34.8%** tok/s for a single stream (Qwen4-35B-A3B with MTP), and **+50.2%** on copy-and-edit
work with n-gram drafting.

*The cost:* under heavy load, the gaps between later tokens vary more (p95 38 ms vs. 13 ms at 16 users). The median gap is the same.

### 2. Every agent gets its own computer, and copying it is free

Each agent gets a full workspace on the GPU: `bash` with about 50 coreutils, `git`, `make`, `cc`, `sqlite3` and `python3`.
You don't need containers or a fleet of CPU machines. Workspaces are copy-on-write in VRAM, so a fork takes **~15 µs** and
copies nothing.

- **1,000 isolated tool turns:** **0.72 s**, compared with 94.0 s with `bwrap` (**130×**)
- **128 branches, each forked, patched, tested and diffed:** **0.33 s**, compared with 24.4 s with `bwrap` (**73.5×**)
- **256 forks of a 128 MiB repo:** **0.008 ms**
- **100-task coding benchmark, same model:** **72/100**, compared with 66.3 for vLLM with a host agent loop

Try it without model weights: `python3 examples/01_backtracking_coding_agent.py --gpu 0`

### 3. Its data never leaves the chip

- **Sealed inside GPU memory:** in encrypted mode, prompts, files, SQL and Python are decrypted only inside GPU
  memory (X25519 + ChaCha20-Poly1305 over explicit DMA). Host RAM only holds ciphertext. Tampered or replayed messages are
  rejected inside GPU kernels. This costs **58 µs** per turn.
- **Text can't fake a tool call:** tool calls are recognised from the model's token IDs, not by matching text, so a
  file or web page can't produce one. A capability policy also limits what each tool call can do. **72/72** red-team attacks were blocked
  with **0** escapes, and **36.6 M** fuzz runs found 36 bugs, all fixed.
- **Tenants are kept apart:** each tenant gets its own prefix cache, and Python runs with hardware memory separation (CUDA MPS). Tenants
  also get their own API keys and quotas, and usage is exported as Prometheus metrics for billing.

Try it: `python3 examples/03_confidential_enclave_agent.py --gpu 0`

---

## What you can build

| Build this | Uses | Start from |
|---|---|---|
| **A coding agent that can't wreck your repo.** It saves a checkpoint before every command, rolls back in microseconds and returns only a tested diff. | Sandbox | [example 01](examples/01_backtracking_coding_agent.py) |
| **Best-of-N bug fixing.** It tests 32 or 128 candidate patches at once on one GPU and keeps the one that passes. | Sandbox + speed | [example 02](examples/02_parallel_patch_search.py) |
| **Agents that stay responsive with many users.** Their memory is parked on the GPU, so each turn resumes in 37 ms, and at 16 users the first token arrives in 80 ms. | Speed | [docs/RUNNING.md](docs/RUNNING.md) |
| **A private agent for regulated data.** It works on bank or patient records in a sealed enclave, and the server operator only ever sees ciphertext. | Security + sandbox | [example 03](examples/03_confidential_enclave_agent.py) |
| **An agent cloud in one box.** Many tenants share one GPU, with keys, quotas and billing, and there is no fleet of CPU sandbox machines to run. | All three | [example 04](examples/04_multitenant_cloud_node.py) |
| **A GPU sandbox for the agent you already use.** It plugs into Claude Code, Cursor or Antigravity in 60 seconds. | Sandbox + security | [MCP setup](examples/06_mcp_configs/README.md) |

---

## Why it works: one decision

In a normal agent stack, every turn makes a round trip through the host:

```text
GPU → HTTP → Python serving loop → orchestrator → container fleet → disk → HTTP → GPU
```

Each GPU costs 1–2 CPU cores, each sandbox fork takes 10–200 ms, and your data sits in plaintext in host RAM.

GCPU puts the whole loop inside **one CUDA graph that never exits**. The CPU loads the weights, launches the graph and is then
put to sleep with `SIGSTOP`. Speed, sandboxing and security all follow from that one decision.

![The GCPU console](docs/img/console_live_log.png)
<sub>The GCPU console. Bottom right, the host process: <code>state T frozen</code>, <code>cpu since ready 0.00 s</code>.
On the left, the agents are still running tests and forking branches on the GPU. (This screenshot uses sample data.)</sub>
<!-- TODO: replace with a real 20-second recording: the agent log next to `htop` showing the boot process in state T at 0.0% CPU. -->

---

## Try it in 30 seconds

**Needs:** Linux x86-64, an NVIDIA GPU, CUDA toolkit 12.8 (`nvcc`) and `g++`. Tested on A100 with driver 570. The build
targets `sm_80` by default, so set `ARCH=` for other GPUs. You don't need model weights for this step.

```bash
git clone https://github.com/Generated-Computers/GCPU && cd GCPU
make demo GPU=0          # copy-on-write forks, GPU sandbox and encrypted enclave
make bench-scale GPU=0   # 128 branches × 500 files and 1,000 isolated turns, vs. bwrap and git worktree
```

## Plug it into your agent

GCPU works without its own model. Put it behind Claude, GPT or vLLM, and your agent's tools run on the GPU.

**MCP** (Claude Code, Cursor, Antigravity; see the [60-second setup](examples/06_mcp_configs/README.md)):

```bash
make -j4 sandbox-gpu
python3 sandbox/py/gcpu_mcp_server.py --local-gpu 0 --encrypted
```

**Python SDK** (start the server first: `python3 sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820 --api-keys "acme:sk-acme"`):

```python
from sandbox.py.gcpu_sdk import GcpuSandbox
with GcpuSandbox("http://127.0.0.1:8820", api_key="sk-acme", encrypted=True) as sbx:
    sbx.put_file("calc.py", "print(sum(range(100)))\n")
    print(sbx.run_python("import calc").output)   # decrypted and run inside GPU memory
    with sbx.fork() as branch:                    # ~15 µs copy-on-write fork
        branch.exec("sed -i 's/100/200/' calc.py")
        print(branch.diff())                      # diff without host git
```

## Run the whole computer

To run the model and the agent OS together on the GPU, see [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) and
[docs/RUNNING.md](docs/RUNNING.md). Standard Hugging Face models (`Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, …)
work with `--adapter auto`, which is the default.

```bash
make -j4 && make tokenizer MODEL=~/qwen4-fp8-view
python3 sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only \
  --api-keys "team:sk-team"
python3 sandbox/py/gcpu_console.py      # or open http://127.0.0.1:8811/console
```

---

## Proof

All numbers were measured on an NVIDIA A100-SXM4-80GB with the GCPU boot process stopped. Each row names the script or report it comes from.

| Claim | GCPU | Baseline | Source |
|---|---|---|---|
| Time to first token, 16 users | **80 ms** | vLLM: 193 ms | `core/tests/cpu_flat.py` |
| Resuming a multi-turn agent | **37.5 ms** | vLLM: 58.0 ms | `core/tests/agents.py` |
| First token with a warm prompt cache | **54–58 ms** | GCPU cold: 186–214 ms | `core/tests/prompt_cache.py` |
| CPU used while serving | **0.00 cores** at 2,471 tok/s | vLLM: 1.49 cores | `core/tests/cpu_flat.py` |
| 1,000 isolated tool turns | **0.72 s** | `bwrap`: 94.0 s | [SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md) |
| 128-branch patch and verify | **0.33 s** | `bwrap`: 24.4 s | [SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md) |
| 100-task coding benchmark | **72 / 100** | vLLM + host loop: 66.3 | [bench/agentic/REPORT.md](bench/agentic/REPORT.md) |
| Output matches vLLM | **64/64** token-identical | 4 models | `core/tests/acceptance.py` |
| Red-team attacks | **72/72** blocked, 0 escapes | | [security_report.md](sandbox/results/security_report.md) |

<!-- TODO before publishing: reconcile these numbers with docs/STATUS.md (2026-12-10):
     README "566/566 bash cases" vs STATUS "553 of 573, 20 skipped";
     README "0/165 declines, 100% GPU placement" vs STATUS "96.5% / 97.8% on GPU, shell round 3 not merged". -->

<details>
<summary><b>Time to first token and server CPU under load (full table)</b></summary>

| Workload (1× A100) | GCPU TTFT p50 | vLLM TTFT p50 | Change | TPS (GCPU / vLLM) | Server CPU (GCPU / vLLM) |
|---|---:|---:|---:|---|---|
| RDMA streaming chat, c=4 (Llama-3.1-8B) | **74 ms** | 92 ms | −20% | 342 / 340 | **0.00** / 1.26 cores |
| RDMA streaming chat, c=16 (Llama-3.1-8B) | **80 ms** | 193 ms | −58% | 1,127 / 1,127 | **0.00** / 1.37 cores |
| RDMA streaming chat, c=64 (Llama-3.1-8B) | **257 ms** | 491 ms | −48% | 2,471 / 2,417 | **0.00** / 1.49 cores |
| Multi-turn agent resume (Llama-3.1-8B, RDMA) | **37.5 ms** | 58.0 ms | −35% | 295.2 / 294.4 | **0.0 s** / 93.8 s |
| Multi-turn agent resume (Qwen3-8B, RDMA) | **37.4 ms** | 60.1 ms | −38% | 285.6 / 285.0 | **0.0 s** / 93.5 s |

Hybrid prompt cache (Qwen4-35B-A3B, 1.3k-token prefix): **54–58 ms** warm vs. 186–214 ms cold, both on GCPU (−71%).

**Trade-off:** GCPU starts prefills earlier to cut time to first token. Under heavy load, this raises the p95 gap between tokens (38 vs.
13 ms at c=16; 76 vs. 49 ms at c=64). The p50 gap is the same, and the p99 gap is equal at c=64. With 64-token KV pages
(`--kv-block 64`), the same VRAM holds 4× more context (187k → 747k tokens), and one A100 completes all 128 of 128 concurrent agents.
</details>

<details>
<summary><b>Throughput (tok/s) vs. vLLM</b></summary>

| Workload (A100-SXM4-80GB) | GCPU (tok/s) | vLLM (tok/s) | Speedup | Server CPU (GCPU / vLLM) |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B FP8 + MTP k=3**, B=1 (1× A100) | **274.7** | 203.8 | **+34.8%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + n-gram k=3**, copy/edit (1× A100) | **353** | 235 (MTP) | **+50.2%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + MTP k=3**, code rename (1× A100) | **241** | 218 | **+10.6%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + MTP k=3**, B=64 (1× A100) | **2,709** | 2,511 | **+7.9%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + MTP k=3**, TP=2 B=1 / B=32 (2× A100) | **334 / 2,662** | 316 / 2,564 | **+5.7% / +3.8%** | **0.0 s** / active |
| **Qwen3-32B BF16**, TP=4 B=64 (4× A100) | **3,400** | 3,112 | **+9.3%** | **0.0 s** / 21.9–32.1 s |

On plain decoding with Llama-3.1-8B, Qwen3-8B, OLMoE-1B-7B and Qwen3-32B, GCPU is within about 1% of vLLM while using 0.0 s
of server CPU.
</details>

<details>
<summary><b>Sandbox, branching and enclave benchmarks</b></summary>

- **128-branch patch matrix** (500-file, 3.9 MiB repo; fork → patch → verify → diff): **0.33 s** vs. **24.36 s** with
  `bwrap` + `copytree`. Forking alone is **381.7×** faster than `git worktree`.
- **1,000 isolated tool turns:** **0.72 s** in plain mode and **0.78 s** encrypted, vs. **93.96 s** with `bwrap`.
- **100 encrypted Python 3.12 + SQLite enclaves** (create → key exchange → sealed put → compute → sealed read → wipe, 0 B of plaintext on the host):
  **12.77 s** vs. **12.03 s** for unencrypted host `bwrap`.
- **Native CPython 3.12 on the GPU** (`nvptx64`, no emulator): `unittest` runs in **0.143 s**, down from 2.1 s, and
  output matches native CPython on **70/74** benchmark repos.
- **K-way search:** 12 hard tasks × 4 branches share one KV prefix cache. **9/12** pass, and losing branches are cancelled early.
</details>

---

## How it works

```text
BOOT (CPU, once)                          STEADY STATE (GPU only — boot process SIGSTOPped)
load weights via vLLM adapter             WHILE (!stop) {
capture decode/mixed/MTP CUDA graphs  ──▶   sample_kernel   (8-21 µs)    exact Gumbel-max / greedy
allocate VRAM file system + agentd rings    sched_kernel    (56 µs)      lanes, prefix cache, checkpoints
launch ONE resident CUDA graph              IF(g_k) { model step }       vLLM kernels / NVLink all-reduce
                                          }  ||  agentd                  tool parse, policy, CoW VFS, bash/git/py
```

- **`core/`, the kernel:** the resident CUDA graph engine. It reuses vLLM's model math, quantization (FP8, AWQ, BF16) and
  attention kernels through graph capture, and replaces the Python dispatch loop with a 56 µs GPU scheduler.
- **`sandbox/`, the userland:** `agentd` and `libsbx_sandbox_gpu.so`. It provides the copy-on-write VRAM file system, GPU `bash` with about 50
  coreutils, `awk`, `jq`, `sed`, `git`, `sqlite3`, native CPython 3.12, the enclave, the REST API, the SDK, the MCP server and the console.
- **`vm/`, language VMs:** `rvvm` (RISC-V with a Linux syscall layer, interpreter and JIT) and the native CPython tooling.

### Words you'll see

| Term | Meaning |
|---|---|
| **Resident graph** | The one CUDA graph that runs for as long as GCPU does. It is GCPU's kernel. |
| **Lane** | One agent's slot in the scheduler. Lanes can be isolated per tenant and encrypted. |
| **Park / resume** | An agent between turns. Its KV cache stays on the GPU, so it resumes without re-reading its history. |
| **Fork** | A copy-on-write snapshot of a workspace in VRAM. It takes about 15 µs and adds a 30 B overlay. |
| **agentd** | The agent runtime on the GPU. It parses tool calls, applies policy and runs the tools. |
| **Enclave** | The encrypted mode. Plaintext exists only in GPU memory. |
| **GPU-only** | A mode where tool calls that can't run on the GPU are declined instead of being sent to the host. |

---

## When to use it, and when not to

**A good fit:** coding and data agents that make many small tool calls, heavy branching and rollback, short-lived
encrypted Python and SQLite jobs, and multi-tenant agent nodes.

**Not yet a good fit:** heavy multi-threaded native builds (`cargo`, `llvm`, large `npm` trees) and tools that depend on the
network. Both still belong on CPU hosts for now (GPU networking is [in progress](#where-its-going)).

---

## Where it's going

Full status: [docs/STATUS.md](docs/STATUS.md).

- **Networking on the GPU:** TCP/IP, TLS 1.3, HTTP, `curl` and `git clone` already work over a test link. Next: Python sockets and `pip install`.
- **Hardware confidential computing:** validation inside an H100/H200/B200 confidential VM, with signed NVIDIA attestation.
- **Smarter search:** `top_p` / `top_k` sampling for branches, then K=4 and K=8 sweeps on the full benchmark.
- **Defaults:** making `--gpu-only` the default and promoting native `git` and `cc` out of experimental.

---

## Repository layout

| Path | What's there |
|---|---|
| `core/` | Resident CUDA graph engine, encrypted lanes, RDMA, vLLM and HF adapters |
| `sandbox/` | `agentd`, GPU userland, REST API, Python SDK, MCP server, console |
| `vm/` | `rvvm` and native CPython tooling |
| `examples/` | Six runnable examples that need no model weights |
| `bench/` | The 100-task coding benchmark and the GPU-vs-host sandbox benchmarks |
| `docs/` | [Confidential agents](docs/CONFIDENTIAL_AGENTS.md) · [Sandbox benchmark](docs/SANDBOX_BENCHMARK.md) · [Security deployment](docs/SECURITY_DEPLOYMENT.md) · [Running](docs/RUNNING.md) · [Status](docs/STATUS.md) |

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
