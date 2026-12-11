<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<p align="center">
  <b>GCPU:An operating system for agents that lives on the GPU.</b><br>
  One persistent CUDA graph runs the model, continuous-batching scheduler, paged KV / hybrid prefix cache,
  token-ID tool parser, capability policy, per-agent VRAM file system, shell, <code>git</code>, <code>sqlite3</code>,
  and <code>python3</code>. The host CPU only boots it—after <code>READY</code>, the boot process can be
  <code>SIGSTOP</code>ped (<b>0.00 server CPU cores</b>).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#performance-tps-ttft--zero-server-cpu-vs-vllm"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#classical-stack-vs-gcpu"><b>Classical vs. GCPU</b></a> ·
  <a href="#performance-tps-ttft--zero-server-cpu-vs-vllm"><b>TPS &amp; TTFT</b></a> ·
  <a href="#agent-execution-branching--gpu-python"><b>Agent Primitives</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="docs/RUNNING.md"><b>Docs</b></a>
</p>

## Live console

![GCPU hacker-mode console: live agent log (sample data)](docs/img/console_live_log.png)

A single 160×50 screen model drives the curses terminal (`gcpu_console.py`), the browser HUD (`/console`, with live link
indicator, `F1`–`F3` panes, `F4` CRT scanline toggle, theme switcher, and inline command drawer), framebuffer PNGs, and
plain-text agent control (`GET /console/screen.txt`, `POST /console/cmd`). See
[sandbox/py/console/README.md](sandbox/py/console/README.md).

---

## Classical stack vs. GCPU

In a classical deployment, every agent turn crosses **HTTP → Python serving loop → CUDA launch → detokenize → agent
orchestrator → container runtime → filesystem → retokenize → HTTP**, burning 1–2 host CPU cores per GPU and requiring a
separate container fleet. GCPU puts the inference control plane and the agent's computer inside one resident CUDA graph:

| Capability | Classical stack (vLLM + container fleet) | GCPU (GPU-resident OS) |
|---|---|---|
| **Server host CPU under load** | 1.21–1.49 CPU cores/GPU (`vllm serve` loop + HTTP) | **0.00 CPU cores** up to **2,471 tok/s** (boot & RDMA processes `SIGSTOP`ped; **~56 µs** GPU scheduler) |
| **Multi-turn agent TTFT** | Full-history resubmit over HTTP + host orchestrator | **−35% to −38% resume TTFT** (and **−71%** with hybrid prompt cache); parked KV stays resident in the graph |
| **Sandbox & tool execution** | Docker / Firecracker / gVisor / `bwrap` on CPU nodes | **Zero container fleet** — **100%** of coding calls on GPU; **1,000 isolated turns in 0.72 s** vs. **94.0 s** `bwrap` (**130.5× faster**; **1.2 min vs. 2.61 hr** at 100k turns); **72/72** attacks blocked |
| **Workspace branching & reset** | OverlayFS / `git worktree` / container clone | **0.008 ms** for **256 CoW forks** of a 128 MiB repo (**30 B** overlay); **128-branch 500-file patch+diff in 0.33 s** vs. **24.4 s** `bwrap` (**73.5× faster**; **382× faster** fork than `git worktree`) |
| **Remote & encrypted transport** | HTTP / gRPC plaintext on server CPU | One-sided RoCE/IB RDMA (**6 ms** task, **0.000 s** server CPU) **+** E2E encrypted GPU enclave & explicit-DMA core lanes (`X25519` + `ChaCha20-Poly1305` in HBM: **1,000 sealed turns in 0.78 s**, **0 B host plaintext**) |

### Why this matters for systems & agent engineers

- **Zero-CPU serving as step times shrink:** GCPU reuses **vLLM's exact model math, quantization (FP8/AWQ/BF16), and
  attention kernels** via CUDA graph capture while replacing the Python host loop with a ~56 µs GPU scheduler. When
  fast MoE and speculative steps drop toward 1–2 ms, eliminating host dispatch delivers up to **+34.8% higher MTP
  single-stream TPS**, **+50.2% on copy/edit with GPU n-gram drafts**, and **−48% to −58% median TTFT under load** at
  **0.00 server CPU cores**.
- **Instant zero-container sandbox API & microsecond VRAM branching:** Keeping workspaces, shell, `git`, `sqlite3`, and
  native `nvptx64` `python3` in VRAM eliminates container cold starts and host filesystem I/O. Run the standalone
  multi-tenant GPU Sandbox API (`gcpu_sandbox_serve.py`, zero model weights required) for **15–19 µs** CoW workspace
  forks, **0.68 ms** shell execution, Bearer API key tenant isolation, and host-git-free diffs—or pair it with `core`
  to share KV prefix caches across K parallel coding trajectories.
- **Hardware-bounded isolation & end-to-end encrypted GPU enclaves:** Tool calls are parsed from model token IDs
  (`allow_special=false`), so model output cannot forge a call. Native GPU Python runs inside a CUDA MPS sidecar
  (`npyvm-mps`) with hardware MMU memory separation and **54× lower stack VRAM** (**13.6 GiB → 252–504 MiB**). For
  sensitive customer code and data, the GPU sandbox terminates **X25519 + HKDF-SHA256 + ChaCha20-Poly1305** directly
  inside HBM over explicit `cudaMemcpyAsync` DMA (zero host zero-copy mappings), decrypting inputs and encrypting
  outputs on the GPU in **506 µs** (**0.88 ms** HTTP round trip) with zero plaintext on the host wire—ready for
  H100/H200/B200 Confidential Computing.

> **Scope:** GCPU targets high-frequency, lightweight tool turns (**100%** of non-network coding benchmark calls).
> Heavy CPU-bound builds (`cargo`, `npm`, large C++ toolchains) remain better suited to CPU hosts.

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
single-stream), GCPU stays at throughput parity (within ~1% of vLLM) while eliminating server host CPU completely.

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

## Agent execution, branching & GPU Python

- **100-task coding benchmark ([bench/agentic/REPORT.md](bench/agentic/REPORT.md)):** On Qwen4-35B-A3B FP8, GCPU
  passed **72/100** and **69/100** in `--gpu-only` mode against **66.3/100** (3-run mean) for vLLM with a conventional
  host agent loop on the same model, prompt, and hidden graders. After adding the remaining GPU-OS builtins (`sqlite3`
  via GPU `_sqlite3`, `ln -s`, `free`, `df`, `ulimit`, `ifne`, `ls -b`, `gzip -c /dev/null`, `tar --help`, UTF-8
  locale), replay of all previously declined non-network calls across Build 3 (103) and Build 4 (62) drops to **0/165
  declines — 100.0% GPU tool placement**.
- **Copy-on-Write VFS branching (`sandbox/csrc/vfs_fork_bench.cu`):** Forking a **128 MiB** repo **256 ways (32 GiB
  logical)** takes **0.008 ms** total (**0.03 µs/branch**) using only **30 B** of overlay per edited branch; 256
  concurrent `sed`/`grep`/`awk` edit+verify runs finish in **30.3 ms** (128/128 valid pass, 128/128 broken rejected,
  zero cross-branch leakage). Full-copy fork of a 512 KiB / 64-file repo 256 ways takes **0.345 ms** (1.35 µs/branch).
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
- **Standalone Zero-Container GPU Sandbox, Python SDK & MCP Server (`make sandbox-gpu`, `gcpu_sandbox_serve.py`, `gcpu_sdk.py`, `gcpu_mcp_server.py`):**
  Runs on any NVIDIA GPU with **zero LLM weights** (`libsbx_sandbox_gpu.so`), exposing `/v1/sandbox/*` and `/v1/cc/*`
  with Bearer API key auth (`auth.py`), strict per-tenant isolation, O(dirty) host-git-free `/diff`, a zero-dependency
  Python SDK (`with GcpuSandbox(url, api_key=..., encrypted=True) as sbx:`), and a standard JSON-RPC 2.0 MCP stdio
  server for Claude Code / Cursor / LangGraph. Optionally links native `nvptx64` CPython 3.12 + SQLite 3.55
  (`--python-cubin` / `--python-usr`) directly inside GPU HBM. Practical scale benchmarks vs. Linux `bwrap` +
  `git worktree` on A100 (`make bench-scale`, full report in [docs/SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md)):
  - **128-branch patch matrix (500-file / 3.9 MiB repo: fork → patch → verify → diff):** **0.33 s** (`0.035 s` CoW fork) vs. **24.36 s** `bwrap`+`copytree` (**73.5× faster**, **381.7× faster** fork than `git worktree`'s `13.33 s`) — at 16,000 candidate branches, **~41 s vs. ~51 min**.
  - **1,000 isolated agent tool turns:** **0.72 s** plain (`1,389 turns/s`, **130.5× faster**) / **0.78 s** E2E encrypted (**120.8× faster**) vs. **93.96 s** (`1.57 min`) `bwrap` — at 100k daily turns, **1.2 min (1.3 min encrypted) vs. 2.61 hours**.
  - **100 E2E encrypted Python 3.12 + SQLite enclaves (full lifecycle, 0 B host plaintext):** **12.77 s** (`127.7 ms/job`, 1 GPU slot) vs. **12.03 s** unencrypted host `bwrap` (throughput parity while fully encrypted in HBM).
- **End-to-End Encrypted GPU Enclave & Explicit-DMA Inference Lanes (`core/csrc/engine.cu`, `sbx_sandbox_gpu.cu`, `cc_attest.py`):**
  Both `core/csrc/engine.cu` (`GCPU_CC_EXPLICIT=1`) and `libsbx_sandbox_gpu.so` run with **zero `cudaHostRegisterMapped`
  zero-copy host pointers**, transferring only **X25519 (RFC 7748) + HKDF-SHA256 + ChaCha20-Poly1305 (RFC 8439)**
  ciphertext over explicit `cudaMemcpyAsync` DMA (H100/H200/B200 CC-compliant). Live-verified on A100:
  - **Core resident CUDA graph (`make test-core-cc`, `core/tests/test_cc_explicit_lane.cu` 5/5 PASS):** `gcpu_engine_shm == nullptr`, RFC 8439 self-test PASS, exact 8/8 sealed tokens, 1-bit tamper (`-13`) and replay (`-2`) rejected in HBM, and sealed multi-turn `PARK`/`RESUME`.
  - **GPU sandbox enclave (`test_sandbox_cc.py` 5/5 PASS, `test_sdk_mcp_python.py` 4/4 PASS):** sealed shell/Python/SQLite execution with 0 plaintext on wire, tamper (`403`) & replay (`400`) blocked, and NVML CC posture via `/v1/cc/attestation`.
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

- **Kernel & memory (`core/csrc/engine.cu`):** Resident CUDA graph running continuous batching, chunked prefill,
  cost-planned DP, priorities/EDF, preemption, MTP/EAGLE-3 speculation, 64-token paged KV packing, polynomial-hash
  exact prefix caching, and hybrid recurrent-state checkpoints.
- **Agent supervisor & policy (`sandbox/csrc/agentd.cu`, `sbx_agent.h`, `sandbox/py/policy.py`):** `agentd` runs as a
  root node in the same graph (lock-free dispatcher + parallel worker blocks), parsing tool calls directly from model
  token IDs with per-agent budgets, capability policies, interactive approvals (`EV_ASK`), and subagents.
- **VRAM file system & userland (`sandbox/csrc/sbx_vfs.h`, `sbx_*.h`):** Per-agent VRAM VFS (`/workspace`, `/tmp`,
  `/skills`) with GC and O(1) CoW block forking (`sbx_vfs_clone_cow_block`), powering GPU `bash` (`declare -A`, ~50
  coreutils, `awk`, `jq`, `sed`, `make`, `tar`, `gzip`, `ln`, `df`, `free`, `ulimit`, `ifne`, `sqlite3`, `xargs`/`find
  -exec sh -c`), PowerShell subset, regex, and BPE tokenizer.
- **Language runtimes (`vm/`, `sandbox/csrc/{pyvm,npyvm,npyvm_mps,cvm}.cu`):** `python3` via `rvvm` (`pyvm`) or native
  `nvptx64` CPython 3.12 + SQLite 3.55 (`npyvm` / MPS sidecar `npyvm-mps`); experimental native GPU `git` and TinyCC
  (`cvm`).
- **I/O & console (`core/csrc/`, `sandbox/csrc/agentd_rdma*.c`, `sandbox/py/`):** Shared-memory and one-sided RDMA
  lanes (`gcpu-rdma`, `agentd-rdma`, `RdmaAgentClient`), OpenAI-compatible HTTP front end, and the 160×50 hacker-mode
  console.

---

## Quick start

### 1. 30-second zero-model GPU demo & benchmark (any NVIDIA GPU, no LLM weights needed)

```bash
make demo GPU=0          # builds libsbx_sandbox_gpu.so + runs CoW fork, GPU sandbox & E2E encrypted enclave demo
make bench-scale GPU=0   # practical scale benchmark (500-file x 128 branches, 1,000 turns vs. host bwrap / git worktree)
make test-core-cc GPU=0  # live test of core/csrc/engine.cu in GCPU_CC_EXPLICIT=1 explicit-DMA encrypted lane mode
```

### 2. Standalone GPU Sandbox, Python SDK & MCP Server

```bash
make -j4 sandbox-gpu
python sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820 \
  --api-keys "acme:sk-acme,beta:sk-beta" [--python-cubin python_sql.cubin --python-usr fsroot/usr]

# Plug directly into Claude Code / Cursor / any MCP client (remote HTTP or --local-gpu 0):
python sandbox/py/gcpu_mcp_server.py --local-gpu 0 --encrypted
```

```python
from sandbox.py.gcpu_sdk import GcpuSandbox
with GcpuSandbox("http://127.0.0.1:8820", api_key="sk-acme", encrypted=True) as sbx:
    sbx.put_file("calc.py", "print(sum(range(100)))\n")
    print(sbx.run_python("import calc").output)   # encrypted X25519+ChaCha20-Poly1305 in GPU HBM
    with sbx.fork() as branch:                    # O(1) CoW VRAM fork (~15 us)
        branch.exec("sed -i 's/100/200/' calc.py")
        print(branch.diff())                      # host-git-free unified diff
```

### 3. Full GPU-resident LLM + Agent OS

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for Qwen4-35B-A3B setup and [docs/RUNNING.md](docs/RUNNING.md) for a
step-by-step guide. Standard HuggingFace models (`Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, etc.) work
directly via `--adapter auto` (default). `python3` (`rvvm`) and `cc` guest images are built via
`vm/guests/python/build.sh` and `vm/guests/cc/build.sh`.

```bash
make -j4 && make tokenizer MODEL=~/qwen4-fp8-view
python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only \
  --api-keys "sk-team:team"
python sandbox/py/gcpu_console.py                    # terminal console (or http://127.0.0.1:8811/console)
```

Optional builds:
```bash
make agentd-npy       # native nvptx64 CPython backend (libsbx_agentd_npy.so + MPS sidecar npyvm-mps)
make agentd-rdma      # one-sided RDMA server (agentd-rdma) + client library (libagentd_rdma.so)
```

Interfaces:
- **Sandbox & Encrypted Enclave API:** `POST /v1/sandbox/sessions` → `/fork`, `/exec`, `/diff`, `/cc/handshake`, `/cc/exec_sealed`, `GET /v1/cc/attestation`.
- **OpenAI API:** `POST /v1/chat/completions` (streaming, `tool_calls`).
- **GPU agent API:** `POST /v1/agent/tasks {"prompt": "...", "files": {...} | "repo": "..."}` → `GET /v1/agent/tasks/<id>/diff` (host-git-free).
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
- **Confidential Computing & auth:** Multi-tenant Bearer API key auth (`auth.py`), standalone GPU Sandbox API + SDK +
  MCP server, and explicit-copy `cudaMemcpyAsync` DMA + in-GPU X25519/HKDF-SHA256/ChaCha20-Poly1305 encrypted lanes
  across **both** `core/csrc/engine.cu` (`GCPU_CC_EXPLICIT=1`, `test_cc_explicit_lane.cu` 5/5 PASS) and
  `libsbx_sandbox_gpu.so` (`test_sandbox_cc.py` 5/5 PASS, `test_sdk_mcp_python.py` 4/4 PASS) are live-verified on A100.
  Next: validate inside an H100/H200/B200 Confidential VM with signed NVIDIA hardware remote attestation.
- **Toolchains & hardware:** Make `--gpu-only` the default, promote native `git` (401/403 vs. git 2.50) and `cc`
  (85/85 vs. gcc/make) out of experimental, and validate on H100/B200 and more model families.

---

## Layout

- `core/` — Kernel: resident CUDA graph engine, client lanes, `gcpu-rdma`, vLLM/HF adapters, boot.
- `sandbox/` — Agent layer: `agentd`, GPU userland, policy, CoW VFS benchmark, `branch_runner.py`, `agentd-rdma`, `npyvm-mps`, HTTP front end, hacker-mode console.
- `vm/` — `rvvm` (RV32IMA/RV64 + Linux syscall layer, interpreter & JIT) and native `nvptx64` CPython tooling.
- `bench/agentic/` — 100 test-verified coding tasks, single-branch & K-way branching harnesses, full report.
- `docs/` — Setup ([QWEN4_SETUP.md](docs/QWEN4_SETUP.md)), running ([RUNNING.md](docs/RUNNING.md)), [SANDBOX_BENCHMARK.md](docs/SANDBOX_BENCHMARK.md), [STATUS.md](docs/STATUS.md), [SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md).
- `scripts/` — Model view generator and test runners.

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
