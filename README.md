<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>The GPU-resident operating system and confidential sandbox for AI agents.</b><br>
  One persistent CUDA graph runs LLM inference, continuous-batching scheduling, paged KV / hybrid prefix caching,
  token-ID tool parsing, capability policy, Copy-on-Write VRAM workspaces, shell, <code>git</code>, <code>sqlite3</code>,
  and native <code>python3</code>—with <b>0.00 server CPU cores</b> after boot and an optional
  <b>zero-plaintext GPU HBM enclave</b> (<code>X25519 + ChaCha20-Poly1305</code> over explicit <code>cudaMemcpyAsync</code> DMA).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#performance-tps-ttft--zero-server-cpu-vs-vllm"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#classical-stack-vs-gcpu"><b>Why GCPU</b></a> ·
  <a href="#performance-tps-ttft--zero-server-cpu-vs-vllm"><b>TPS &amp; TTFT</b></a> ·
  <a href="#zero-container-sandbox-branching--confidential-enclave"><b>Sandbox &amp; Enclave</b></a> ·
  <a href="#runnable-examples"><b>Examples</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="docs/CONFIDENTIAL_AGENTS.md"><b>Security</b></a>
</p>

## Live console

![GCPU hacker-mode console: live agent log (sample data)](docs/img/console_live_log.png)

A single 160×50 screen model drives the curses terminal (`gcpu_console.py`), the browser HUD (`/console`, with live link
indicator, `F1`–`F3` panes, `F4` CRT scanline toggle, theme switcher, and inline command drawer), framebuffer PNGs, and
plain-text agent control (`GET /console/screen.txt`, `POST /console/cmd`). See
[sandbox/py/console/README.md](sandbox/py/console/README.md).

---

## Classical stack vs. GCPU

Conventional agent stacks cross **HTTP → Python serving loop → CUDA launch → host orchestrator → Docker/Firecracker
fleet → host disk → HTTP** on every turn, burning 1–2 host CPU cores per GPU, paying 10–200 ms per sandbox fork, and
exposing plaintext customer data to host RAM and external sandboxes. GCPU puts the entire agent computer inside GPU HBM:

| Capability | Classical stack (vLLM + container fleet) | GCPU (GPU-resident OS & enclave) |
|---|---|---|
| **Server host CPU under load** | 1.21–1.49 CPU cores/GPU (`vllm serve` loop + HTTP) | **0.00 CPU cores** up to **2,471 tok/s** (boot & RDMA processes `SIGSTOP`ped; **~56 µs** GPU scheduler) |
| **Multi-turn agent TTFT** | Full-history resubmit over HTTP + host orchestrator | **−35% to −38% resume TTFT** (**−48% to −58%** under load; **−71%** with hybrid prompt cache); parked KV stays resident |
| **Sandbox & tool execution** | Docker / Firecracker / `bwrap` fleet on CPU nodes | **Zero container fleet** — **100%** of coding calls on GPU; **1,000 isolated turns in 0.72 s** vs. **94.0 s** `bwrap` (**130.5× faster**; **1.2 min vs. 2.61 hr** at 100k turns) |
| **Workspace branching & rollback** | OverlayFS / `git worktree` / container clone | **0.008 ms** for **256 CoW forks** of a 128 MiB repo (**30 B** overlay); **128-branch 500-file patch+diff in 0.33 s** vs. **24.4 s** `bwrap` (**73.5× faster**; **382× faster** fork than `git worktree`) |
| **Security & data boundary** | Plaintext tool state & prompts in host RAM / 3rd-party sandboxes | **Zero-plaintext GPU HBM boundary** (`X25519 + ChaCha20-Poly1305` over explicit `cudaMemcpyAsync` DMA in both `core` & sandbox); token-ID tool parsing (**72/72** attacks blocked, **0 escapes**) |

### Core advantages

- **More agent turns per GPU-dollar (0.00 server CPU cores):** GCPU reuses **vLLM's exact model math, quantization
  (FP8/AWQ/BF16), and attention kernels** via CUDA graph capture while replacing the Python dispatch loop with a ~56 µs
  GPU scheduler. That delivers **+34.8% to +50.2% higher speculative TPS**, **−35% to −58% lower TTFT**, **72/100** vs.
  **66.3/100** on our 100-task coding benchmark, and eliminates the separate CPU sandbox fleet.
- **Instant zero-container sandboxes & microsecond time-travel branching:** Use GCPU standalone (zero LLM weights
  required, works behind Claude/GPT/vLLM via REST, Python SDK, or MCP) or co-located with `core`. Forking a workspace
  takes **~15 µs** via O(1) CoW VRAM—enabling speculative rollback after every risky edit, 128-way parallel patch
  verification in **0.33 s**, and O(dirty) host-git-free diffs (**4.4 ms** on a 500-file repo).
- **Zero-plaintext GPU data boundary (finance, healthcare & multi-tenant clouds):** Both `core/csrc/engine.cu`
  (`GCPU_CC_EXPLICIT=1`) and `libsbx_sandbox_gpu.so` operate with **zero `cudaHostRegisterMapped` pointers**, decrypting
  prompts, files, SQL, and Python 3.12 code inside GPU HBM via `X25519 + HKDF-SHA256 + ChaCha20-Poly1305` (only **58 µs/turn**
  overhead; tamper & replay rejected in GPU kernels). Combined with token-ID anti-injection (`72/72` blocked), CUDA MPS
  MMU separation (`npyvm-mps`), per-lane KV prefix isolation (`GCPU_TENANT_ISOLATION=1`), Bearer auth/quotas, and
  Prometheus `/v1/metrics`, one GPU node becomes a high-density multi-tenant agent computer. See
  [docs/CONFIDENTIAL_AGENTS.md](docs/CONFIDENTIAL_AGENTS.md).

> **Scope:** GCPU excels at high-frequency coding/data tool turns (**100%** of non-network coding benchmark calls),
> massive workspace branching, and encrypted short-lived Python/SQLite enclaves. Heavy multi-threaded native builds
> (`cargo`, `llvm`, large `npm` trees) remain better suited to CPU hosts.

---

## Performance: TPS, TTFT & zero server CPU vs. vLLM

All numbers measured on **NVIDIA A100-SXM4-80GB** with GCPU's boot (and RDMA) processes `SIGSTOP`ped (**0.0 s server CPU**).

### Speed & throughput (TPS) — where zero-CPU GPU scheduling pulls ahead

| Workload (A100-SXM4-80GB) | GCPU (tok/s) | vLLM (tok/s) | Speedup | Server CPU (GCPU / vLLM) |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B FP8 + MTP k=3**, B=1 (1× A100) | **274.7** | 203.8 | **+34.8%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + n-gram k=3**, copy/edit (1× A100) | **353** | 235 (MTP) | **+50.2%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + MTP k=3**, code rename (1× A100) | **241** | 218 | **+10.6%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + MTP k=3**, B=64 (1× A100) | **2,709** | 2,511 | **+7.9%** | **0.0 s** / active |
| **Qwen4-35B-A3B FP8 + MTP k=3**, TP=2 B=1 / B=32 (2× A100) | **334 / 2,662** | 316 / 2,564 | **+5.7% / +3.8%** | **0.0 s** / active |
| **Qwen3-32B BF16**, TP=4 B=64 (4× A100) | **3,400** | 3,112 | **+9.3%** | **0.0 s** / 21.9–32.1 s |

On plain decode across Llama-3.1-8B, Qwen3-8B, OLMoE-1B-7B, and Qwen3-32B (and EAGLE-3 / AWQ+EAGLE-3 up to **292 tok/s**
single-stream), GCPU maintains throughput parity (within ~1% of vLLM) at **0.0 s** server CPU.

### Time to First Token (TTFT) & zero server CPU under load (`cpu_flat.py`, `agents.py`, `prompt_cache.py`)

| Workload (1× A100) | GCPU TTFT p50 | vLLM TTFT p50 | TTFT reduction | TPS (GCPU / vLLM) | **Server CPU** (GCPU / vLLM) |
|---|---:|---:|---:|---|---|
| **RDMA streaming chat, c=4** (Llama-3.1-8B) | **74 ms** | 92 ms | **−20%** | **342** / 340 | **0.00** / 1.26 cores |
| **RDMA streaming chat, c=16** (Llama-3.1-8B) | **80 ms** | 193 ms | **−58%** | **1,127** / 1,127 | **0.00** / 1.37 cores |
| **RDMA streaming chat, c=64** (Llama-3.1-8B) | **257 ms** | 491 ms | **−48%** | **2,471** / 2,417 | **0.00** / 1.49 cores |
| **Multi-turn agent resume** (Llama-3.1-8B, RDMA) | **37.5 ms** | 58.0 ms | **−35%** | **295.2** / 294.4 | **0.0 s** / 93.8 s |
| **Multi-turn agent resume** (Qwen3-8B, RDMA) | **37.4 ms** | 60.1 ms | **−38%** | **285.6** / 285.0 | **0.0 s** / 93.5 s |
| **Hybrid prompt cache** (Qwen4-35B-A3B, 1.3k-tok) | **54–58 ms** | 186–214 ms (cold) | **−71%** | **124.7** | **0.0 s** |

*Trade-off:* cost-planned prefill batching starts prefills earlier to cut TTFT by 20–58%, which raises ITL p95 under
heavy load (38 vs. 13 ms at c=16; 76 vs. 49 ms at c=64; ITL p50 is identical and p99 is equal at c=64). With
**64-token KV page packing** (`--kv-block 64`), the same 11,675 VRAM pages hold **4× more context** (187k → 747k
tokens), scaling **128 concurrent agents** on one A100 from 100/128 timed-out to **128/128 completed** (+57% turns/s).

---

## Zero-container sandbox, branching & confidential enclave

- **Practical scale benchmarks vs. Linux `bwrap` & `git worktree` ([docs/SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md), `make bench-scale`):**
  - **128-branch patch matrix (500-file / 3.9 MiB repo: fork → patch → verify → O(dirty) diff):** **0.33 s** (`0.035 s` CoW fork) vs. **24.36 s** `bwrap`+`copytree` (**73.5× faster**; **381.7× faster** fork than `git worktree`'s `13.33 s`) — at 16,000 candidate branches, **~41 s vs. ~51 min**.
  - **1,000 isolated multi-tenant tool turns:** **0.72 s** plain (`1,389 turns/s`, **130.5× faster**) and **0.78 s** E2E encrypted (**120.8× faster**) vs. **93.96 s** (`1.57 min`) `bwrap` — at 100k daily turns, **1.2 min (1.3 min encrypted) vs. 2.61 hours**.
  - **100 E2E encrypted Python 3.12 + SQLite enclaves (full create → X25519 → sealed put → compute → sealed read → wipe, 0 B host plaintext):** **12.77 s** (`127.7 ms/job`, 1 GPU slot) vs. **12.03 s** unencrypted host `bwrap`.
  - **256-way 128 MiB CoW VRAM microbench (`vfs_fork_bench`):** **0.008 ms** total (**0.03 µs/branch**, **30 B** overlay); 128/128 valid pass, 128/128 broken rejected, zero cross-branch leakage.
- **100-task coding benchmark ([bench/agentic/REPORT.md](bench/agentic/REPORT.md)):** On Qwen4-35B-A3B FP8, GCPU passed
  **72/100** and **69/100** in `--gpu-only` mode against **66.3/100** (3-run mean) for vLLM with a host agent loop on
  the same model, prompt, and hidden graders. Replay of all previously declined non-network calls across Build 3 (103)
  and Build 4 (62) drops to **0/165 declines — 100.0% GPU tool placement**.
- **K-way batched search (`branch_runner.py`, `run_gcpu_branch.py`):** Submits K parallel branches sharing `core`'s KV
  prefix cache, verifies workspaces as they finish, and cancels losing branches early (`branch_k4_12`: 12 hard tasks × 4
  branches = **48 GPU trajectories**, **9/12 passed**, 22 early cancels, **0.02 s** frozen boot CPU across 576 s).
- **Native `nvptx64` CPython 3.12 + SQLite 3.55 + MPS isolation (`make agentd-npy`):** Cuts `unittest` from **2.1 s →
  0.143 s** (**15×–28× faster** than `rvvm`) and matches native CPython on **70/74** benchmark repos (median **0.420 s**).
  The `npyvm-mps` sidecar (`AGENTD_NPY_MPS=1`, 4% SMs) enforces hardware MMU memory separation and cuts stack VRAM
  **54×** (**13.6 GiB → 252–504 MiB**, **7/7 PASS in 0.74 s**).
- **End-to-end encrypted GPU HBM lanes (`core` & sandbox) + RDMA:**
  - **Core LLM engine (`GCPU_CC_EXPLICIT=1`, `make test-core-cc` 5/5 PASS):** Zero `cudaHostRegisterMapped` host memory,
    explicit `cudaMemcpyAsync` DMA + in-GPU `X25519`/`ChaCha20-Poly1305` for prompt submission, token streaming, and
    multi-turn `PARK`/`RESUME` (Python client: [core/gcpu_core/cc_client.py](core/gcpu_core/cc_client.py)).
  - **One-sided RDMA `agentd` (`make agentd-rdma`, `RdmaAgentClient`):** **6–10 ms** remote GPU agent task and **97.2 ms**
    K=4 branching on ConnectX-6 `mlx5_1` at **0.0000 s** `agentd-rdma` CPU while `SIGSTOP`ped.
- **Exactness & security:** **64/64** token-identical to vLLM batch-1 across Llama-3.1-8B, Qwen3-8B, OLMoE-1B-7B, and
  Qwen3-32B TP=2; **96/96** exact across 58 preemptions; **320k** exact tokenizer texts; **566/566** differential GNU
  bash cases; **72/72** red-team attacks blocked (**0 escapes**) and **36.6 M** fuzz runs (**36 bugs fixed**,
  [security_report.md](sandbox/results/security_report.md)).

---

## Runnable examples

Every example runs directly on any NVIDIA GPU with **zero LLM weights required**:

- **[01_backtracking_coding_agent.py](examples/01_backtracking_coding_agent.py):** Instant ~18 µs CoW VRAM checkpoints before every risky edit—rolls back from a broken refactor and `rm -rf src` in 0.0 ms, delivering a verified diff in **34 ms**.
- **[02_parallel_patch_search.py](examples/02_parallel_patch_search.py):** Best-of-32 parallel patch verification across 32 isolated VRAM branches (**8.9 ms** total fork, supports GPU `python3 -m unittest`).
- **[03_confidential_enclave_agent.py](examples/03_confidential_enclave_agent.py):** Zero-plaintext financial audit agent inside an E2E encrypted GPU HBM enclave (sealed Python 3.12 + SQLite, live `403` tamper & `400` replay proof, `/v1/cc/attestation`).
- **[04_multitenant_cloud_node.py](examples/04_multitenant_cloud_node.py):** 8-tenant cloud node on 1 GPU (`401` unauth, `404` cross-tenant isolation, `429` quotas, live `/v1/metrics` & Prometheus billing telemetry).
- **[05_openai_tool_agent.py](examples/05_openai_tool_agent.py):** Drop-in multi-turn tool-calling coding agent for any OpenAI-compatible LLM (`gcpu_serve.py`, vLLM, OpenAI) plus zero-key `--mock` and `--encrypted` modes.
- **[06_mcp_configs/README.md](examples/06_mcp_configs/README.md):** 60-second MCP setup to plug GCPU into Claude Code, Cursor, or Antigravity as an encrypted GPU sandbox.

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

- **Kernel (`core/`):** Resident CUDA graph engine (`engine.cu`, with `GCPU_CC_EXPLICIT=1` explicit-DMA encrypted lanes
  and `GCPU_TENANT_ISOLATION=1` per-lane prefix caching), one-sided `gcpu-rdma`, `CoreCcClient`, vLLM/HF adapters.
- **Agent runtime & GPU userland (`sandbox/`):** `agentd` + standalone `libsbx_sandbox_gpu.so` (O(1) CoW VRAM VFS,
  O(dirty) host-git-free diffs, GPU `bash` + ~50 coreutils + `awk`/`jq`/`sed`/`git`/`sqlite3`, native `nvptx64` CPython
  3.12 + `npyvm-mps`, X25519/ChaCha20-Poly1305 enclave, Bearer auth & `/v1/metrics`, Python SDK, MCP server, hacker-mode console).
- **Language VMs (`vm/`):** `rvvm` (RV32IMA/RV64 + Linux syscall layer, interpreter & JIT) and native `nvptx64` CPython tooling.

---

## Quick start

### 1. 30-second zero-model demo & benchmarks (any NVIDIA GPU, no LLM weights needed)

```bash
make demo GPU=0          # builds libsbx_sandbox_gpu.so + runs CoW fork, GPU sandbox & E2E encrypted enclave demo
make bench-scale GPU=0   # practical scale benchmark (500-file x 128 branches, 1,000 turns vs. host bwrap / git worktree)
make test-core-cc GPU=0  # live test of core/csrc/engine.cu in GCPU_CC_EXPLICIT=1 explicit-DMA encrypted lane mode
```

### 2. Standalone GPU Sandbox API, Python SDK & MCP Server

```bash
make -j4 sandbox-gpu
python3 sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820 \
  --api-keys "acme:sk-acme,beta:sk-beta" [--python-cubin python_sql.cubin --python-usr fsroot/usr]

# Plug directly into Claude Code / Cursor / any MCP client (remote HTTP or --local-gpu 0):
python3 sandbox/py/gcpu_mcp_server.py --local-gpu 0 --encrypted
```

```python
from sandbox.py.gcpu_sdk import GcpuSandbox
with GcpuSandbox("http://127.0.0.1:8820", api_key="sk-acme", encrypted=True) as sbx:
    sbx.put_file("calc.py", "print(sum(range(100)))\n")
    print(sbx.run_python("import calc").output)   # X25519 + ChaCha20-Poly1305 inside GPU HBM
    with sbx.fork() as branch:                    # O(1) CoW VRAM fork (~15 us)
        branch.exec("sed -i 's/100/200/' calc.py")
        print(branch.diff())                      # O(dirty) host-git-free unified diff
```

### 3. Full GPU-resident LLM + Agent OS

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for Qwen4-35B-A3B setup and [docs/RUNNING.md](docs/RUNNING.md) for a
step-by-step guide. Standard HuggingFace models (`Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, etc.) work
directly via `--adapter auto` (default).

```bash
make -j4 && make tokenizer MODEL=~/qwen4-fp8-view
python3 sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only \
  --api-keys "team:sk-team"
python3 sandbox/py/gcpu_console.py               # terminal console (or http://127.0.0.1:8811/console)
```

Optional builds: `make agentd-npy` (native `nvptx64` CPython + `npyvm-mps`), `make agentd-rdma` (one-sided RDMA `agentd`).

---

## Work in progress

Detailed status and backlog: [docs/STATUS.md](docs/STATUS.md).

- **Sampler & K-way search:** Add `top_p` / `top_k` to `sample_kernel` so sampled branches (`T > 0`) stay coherent over
  large vocabularies, then run a full 100-task K=4/K=8 sweep on `bench/agentic`.
- **Hardware Confidential Computing validation:** Explicit-DMA encrypted lanes in both `core/csrc/engine.cu`
  (`GCPU_CC_EXPLICIT=1`) and `libsbx_sandbox_gpu.so` are live-verified on A100. Next: validate inside an H100/H200/B200
  Confidential VM (SEV-SNP/TDX) and wire signed NVIDIA remote attestation into `/v1/cc/attestation`.
- **Native `python3` + MPS/MIG:** `npyvm-mps` passes 7/7 in 0.74 s under 4% MPS SMs (`4,128 MiB` peak total VRAM).
  Next: validate under full LLM boot and add MIG fault containment.
- **GPU networking:** GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl`, and `git clone` pass over a test link. Next: wire `python3`
  sockets/`ssl` (`pip install`) and enable DOCA GPUNetIO + `nvidia-peermem` (needs admin setup).
- **Toolchains:** Make `--gpu-only` the default and promote native `git` (401/403 vs. git 2.50) and `cc` (85/85 vs.
  gcc/make) out of experimental.

---

## Docs & Layout

- `core/` — Resident CUDA graph engine, explicit-DMA CC lanes (`GCPU_CC_EXPLICIT=1`), `CoreCcClient`, `gcpu-rdma`, vLLM/HF adapters.
- `sandbox/` — `agentd`, `libsbx_sandbox_gpu.so`, GPU userland, `npyvm-mps`, `agentd-rdma`, `branch_runner.py`, REST API, Bearer auth & `/v1/metrics`, Python SDK, MCP server, hacker-mode console.
- `examples/` — 6 runnable zero-model agent examples covering backtracking, parallel search, confidential enclaves, multi-tenant cloud nodes, tool-calling LLMs, and MCP configs.
- `bench/` — 100-task coding benchmark (`bench/agentic/`) and reproducible GPU-vs-host sandbox scale benchmarks (`sandbox_scale_bench.py`, `sandbox_vs_host.py`).
- `docs/` — [CONFIDENTIAL_AGENTS.md](docs/CONFIDENTIAL_AGENTS.md), [SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md), [SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md), [QWEN4_SETUP.md](docs/QWEN4_SETUP.md), [RUNNING.md](docs/RUNNING.md), [STATUS.md](docs/STATUS.md).

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
