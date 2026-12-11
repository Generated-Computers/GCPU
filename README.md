<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h3 align="center">GCPU: the computer for AI agents lives on the GPU.<br>After boot, the CPU goes to sleep.</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#try-it-in-30-seconds"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#proof"><img src="https://img.shields.io/badge/tested%20on-NVIDIA%20A100-lightgrey.svg" alt="Tested on NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#three-ideas"><b>Three ideas</b></a> ·
  <a href="#try-it-in-30-seconds"><b>Try it</b></a> ·
  <a href="#plug-it-into-your-agent"><b>Plug it into your agent</b></a> ·
  <a href="#proof"><b>Proof</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#where-its-going"><b>Roadmap</b></a>
</p>

<!-- TODO: replace this screenshot with a real 20-second recording (no sample data):
     left, the agent log fixing a bug; right, `htop` showing the boot process in state T at 0.0% CPU. -->
![The GCPU console](docs/img/console_live_log.png)
<sub>The GCPU console. Bottom right, the host process: <code>state T frozen</code>, <code>cpu since ready 0.00 s</code>.
On the left, agents are still reading files, running tests and forking branches, all on the GPU. (This screenshot uses sample data.)</sub>

---

## The CPU has run every computer you've used

The GPU was the coprocessor. The CPU told it what to do, waited, copied the results back and decided what came next.

AI agents turned this around. An agent thinks on the GPU, but each time it acts (runs a test, edits a file, calls
`git`), the work goes back to the host:

```text
HTTP → Python serving loop → CUDA launch → orchestrator → container fleet → disk → HTTP
```

That happens on every turn, for every agent, thousands of times per task. Each GPU burns 1–2 CPU cores on the round trip, each
sandbox fork costs 10–200 ms, and your customers' data sits in plaintext in host RAM and third-party sandboxes.

**GCPU asks what happens if the agent never leaves the GPU.**

---

## Three ideas

### 1. The CPU sleeps

The whole agent computer runs as **one CUDA graph that never exits**: the model, the scheduler, the KV cache, the
shell, `git`, `sqlite3` and `python3`. The CPU loads the weights, launches the graph, and is then put to sleep with
`SIGSTOP`.

> **0.00 CPU cores** while streaming **2,471 tok/s** to 64 clients. vLLM uses 1.49 cores at the same load.

**See it:** start `gcpu_serve.py` ([below](#run-the-whole-computer)) and watch the console's HOST panel. Start it again with
`--no-freeze` to compare.

### 2. Time is free

A workspace forks in **~15 µs** because nothing is copied: forks are copy-on-write in VRAM. An agent can save a
checkpoint before every risky edit, try 128 patches at once, keep the one that passes and drop the rest.

> **256 forks** of a 128 MiB repo in **0.008 ms**. Forking, patching, testing and diffing 128 branches takes **0.33 s**;
> with `bwrap` it takes **24.4 s** (**73.5×**).

**See it** (no model weights needed):

```bash
python3 examples/01_backtracking_coding_agent.py --gpu 0
```

The agent breaks the repo, then runs `rm -rf src`. It rolls back in 0.0 ms and delivers a verified diff in 34 ms.

### 3. Nothing leaves the chip

Prompts, files, SQL and Python are decrypted **only inside GPU memory** (X25519 + ChaCha20-Poly1305 over explicit
DMA), so host RAM only ever holds ciphertext. Tool calls are recognised from the model's token IDs, not by matching text, so text in a
file or web page can't pose as a tool call.

> **0** plaintext buffers mapped to the host, **58 µs** overhead per turn, **72/72** red-team attacks blocked, **0** escapes.

**See it:**

```bash
python3 examples/03_confidential_enclave_agent.py --gpu 0
```

The example runs a financial-audit agent in a sealed enclave. If you tamper with a message, the GPU rejects it (`403`).
If you replay a message, it is rejected again (`400`).

### All three at once

> Your agent tries 128 futures at once, keeps the one that passes, and none of it touches the CPU or leaves the chip.

---

## Try it in 30 seconds

**Needs:** Linux x86-64, an NVIDIA GPU, CUDA toolkit 12.8 (`nvcc`) and `g++`. Tested on A100 with driver 570. The
build targets `sm_80` by default, so set `ARCH=` for other GPUs. You don't need model weights for this step.

```bash
git clone https://github.com/Generated-Computers/GCPU && cd GCPU
make demo GPU=0          # CoW forks, GPU sandbox and encrypted enclave
make bench-scale GPU=0   # 128 branches × 500 files and 1,000 isolated turns, vs. bwrap and git worktree
```

More runnable examples, none of which need model weights:

| Example | What you'll see |
|---|---|
| [01 Backtracking agent](examples/01_backtracking_coding_agent.py) | A checkpoint before every edit; rollback from `rm -rf src` in 0.0 ms |
| [02 Parallel patch search](examples/02_parallel_patch_search.py) | Best-of-32 patches across 32 isolated VRAM branches (8.9 ms to fork) |
| [03 Confidential enclave](examples/03_confidential_enclave_agent.py) | A sealed Python 3.12 + SQLite audit, with live tamper and replay rejection |
| [04 Multi-tenant node](examples/04_multitenant_cloud_node.py) | 8 tenants on 1 GPU: auth, isolation, quotas, Prometheus billing |
| [05 Tool-calling agent](examples/05_openai_tool_agent.py) | A drop-in coding agent for any OpenAI-compatible LLM (`--mock`, `--encrypted`) |

---

## Plug it into your agent

GCPU works without its own model. Put it behind Claude, GPT or vLLM, and your agent's tools run on the GPU.

**MCP** (Claude Code, Cursor, Antigravity; see the [60-second setup](examples/06_mcp_configs/README.md)):

```bash
make -j4 sandbox-gpu
python3 sandbox/py/gcpu_mcp_server.py --local-gpu 0 --encrypted
```

**Python SDK:**

```python
from sandbox.py.gcpu_sdk import GcpuSandbox
with GcpuSandbox("http://127.0.0.1:8820", api_key="sk-acme", encrypted=True) as sbx:
    sbx.put_file("calc.py", "print(sum(range(100)))\n")
    print(sbx.run_python("import calc").output)   # decrypted and run inside GPU HBM
    with sbx.fork() as branch:                    # ~15 µs copy-on-write fork
        branch.exec("sed -i 's/100/200/' calc.py")
        print(branch.diff())                      # diff without host git
```

The SDK needs the sandbox server (`python3 sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820 --api-keys "acme:sk-acme"`).

## Run the whole computer

The full setup runs the model and the agent OS together on the GPU. See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) and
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

| Claim | Number | vs. | Source |
|---|---|---|---|
| CPU used while serving | **0.00 cores** at 2,471 tok/s | vLLM: 1.49 cores | `core/tests/cpu_flat.py` |
| Time to first token, 16 concurrent chats | **80 ms** | vLLM: 193 ms (−58%) | `core/tests/cpu_flat.py` |
| Resuming a multi-turn agent | **37.5 ms** | vLLM: 58.0 ms (−35%) | `core/tests/agents.py` |
| 128-branch patch-and-verify | **0.33 s** | `bwrap`: 24.4 s (73.5×) | [SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md) |
| 1,000 isolated tool turns | **0.72 s** | `bwrap`: 94.0 s (130.5×) | [SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md) |
| 100-task coding benchmark, same model | **72 / 100** | vLLM + host agent loop: 66.3 | [bench/agentic/REPORT.md](bench/agentic/REPORT.md) |
| Same answers as vLLM | **64/64** token-identical | across 4 models | `core/tests/acceptance.py` |
| Red-team attacks | **72/72** blocked, 0 escapes | | [security_report.md](sandbox/results/security_report.md) |

<!-- TODO before publishing: reconcile these numbers with docs/STATUS.md (2026-12-10):
     README "566/566 bash cases" vs STATUS "553 of 573, 20 skipped";
     README "0/165 declines, 100% GPU placement" vs STATUS "96.5% / 97.8% on GPU, shell round 3 not merged". -->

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
<summary><b>Time to first token and server CPU under load</b></summary>

| Workload (1× A100) | GCPU TTFT p50 | vLLM TTFT p50 | Change | TPS (GCPU / vLLM) | Server CPU (GCPU / vLLM) |
|---|---:|---:|---:|---|---|
| RDMA streaming chat, c=4 (Llama-3.1-8B) | **74 ms** | 92 ms | −20% | 342 / 340 | **0.00** / 1.26 cores |
| RDMA streaming chat, c=16 (Llama-3.1-8B) | **80 ms** | 193 ms | −58% | 1,127 / 1,127 | **0.00** / 1.37 cores |
| RDMA streaming chat, c=64 (Llama-3.1-8B) | **257 ms** | 491 ms | −48% | 2,471 / 2,417 | **0.00** / 1.49 cores |
| Multi-turn agent resume (Llama-3.1-8B, RDMA) | **37.5 ms** | 58.0 ms | −35% | 295.2 / 294.4 | **0.0 s** / 93.8 s |
| Multi-turn agent resume (Qwen3-8B, RDMA) | **37.4 ms** | 60.1 ms | −38% | 285.6 / 285.0 | **0.0 s** / 93.5 s |
| Hybrid prompt cache (Qwen4-35B-A3B, 1.3k tokens) | **54–58 ms** | 186–214 ms (cold) | −71% | 124.7 | **0.0 s** |

**Trade-off:** GCPU starts prefills earlier to cut time to first token. Under heavy load, this raises the p95 gap between tokens (38 vs. 13 ms at
c=16; 76 vs. 49 ms at c=64). The p50 gap is the same, and the p99 gap is equal at c=64.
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
