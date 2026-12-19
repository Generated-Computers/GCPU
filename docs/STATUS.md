# GCPU status, 2026-12-16

This page records where GCPU stands on `main` today, what has been live-verified on NVIDIA A100-SXM4-80GB, and what
remains next.

## Summary (on `main`)

- **Core GPU-resident LLM engine (`core/`):**
  - Persistent CUDA graph (`sample_kernel` + `sched_kernel` + vLLM/HF captured model graphs) with **0.00 server CPU
    cores** up to **2,471 tok/s** (`boot` & `gcpu-rdma` `SIGSTOP`ped).
  - **64/64** token-identical to vLLM across 4 models; **−35% to −58%** TTFT under load; **+34.8% to +50.2%** higher
    speculative TPS on Qwen4-35B-A3B FP8.
  - **GPU `top_k` (k ≤ 64) + `top_p` (nucleus over the 64 most likely tokens) sampling (`core/csrc/engine.cu`,
    `abi.h`):** Packed into `GcpuReq.top_kp` (backward compatible, zero ABI break), wired through `abi.py`,
    `cc_client.py`, `openai_api.py` (`/v1/chat/completions`), and `agentd.cu` (`top_k=40, top_p=0.95` for sampled
    branches). Live-verified over a 152,064-token vocabulary across all 16 `SAMPLE_SPLIT` blocks (`make test-top-kp`,
    `core/tests/test_top_kp_sampling.cu`: **7/7 PASS**, 0 tail leaks).
  - **Full-stack zero-plaintext Confidential Computing LLM + `agentd` OS (`--cc-explicit`, `GCPU_CC_EXPLICIT=1`):**
    Zero `/dev/shm` files and zero `cudaHostRegisterMapped` host pointers anywhere in the CUDA context; both `core`
    (`engine.cu`) and `agentd` (`agentd.cu`) rings live purely in GPU HBM behind explicit `cudaMemcpyAsync` DMA + in-GPU
    `X25519 + HKDF-SHA256 + ChaCha20-Poly1305` gateways (`cc_enclave_api.py`, `agentd_cc_client.py`, `cc_client.py`).
    Live-verified **5/5 PASS** on **`Qwen4-35B-A3B FP8`** + native GPU Python 3.12 (`test_cc_full_stack_llm.py`,
    [cc_full_stack_35b_results.json](../bench/cc_full_stack_35b_results.json)): sealed 35B LLM inference in **150 ms**,
    tamper rejected with HTTP `403`, and an autonomous 3-tool encrypted financial audit agent completing in **2.98 s**
    (**0 host jail calls**, **0 B host plaintext**).
- **Multi-GPU Sandbox & Enclave Pool Router (`--gpus 0,1,2,3`) + Pure-Python/GPU-Native `pytest` Overlay:**
  - `MultiGpuSandboxPool` (`sandbox/py/frontend/multi_gpu_pool.py`) fronts 1 isolated worker per physical GPU with
    least-loaded placement, parent-GPU locality for O(1) CoW forks, aggregated `/v1/metrics` + `/v1/cc/attestation`,
    and non-blocking `asyncio.to_thread` concurrency across all slots (`sandbox_api.py`).
  - Live **4× A100 (32 native `nvptx64` encrypted Python slots)** benchmark (`bench/multi_gpu_scale_bench.py`,
    [multi_gpu_scale_results.json](../bench/multi_gpu_scale_results.json)): **320 E2E encrypted Python 3.12 + SQLite
    enclaves in 2.40 s (`133.5 jobs/s`, 0 B host plaintext; ~267 jobs/s projected on 8× A100)** and **4,000 isolated
    shell turns in 2.28 s (`1,754 turns/s`)**.
  - Pure-Python `/usr` overlay (`vm/native/bundle_packages.py` + `vm/native/gpu_pytest.py`) bundles 11 packages
    (`pytest` GPU-native runner, `PyYAML`, `Jinja2`, `MarkupSafe`, `attrs`, `click`, `tabulate`, `packaging`,
    `typing_extensions`) fitting the 64 KiB GPU stack (**5/5 PASS** live on A100).
- **GPU userland & 100% GPU coding-benchmark tool placement (`sandbox/`):**
  - Shell round 3 + all remaining non-network builtins (`sqlite3` via GPU `_sqlite3`, `ln -s`, `free`, `df`, `ulimit`,
    `ifne`, `ls -b`, `/proc/cpuinfo`, `gzip -c /dev/null`, `tar --help`, `declare -A`, `xargs`/`find -exec sh -c`,
    UTF-8 locale) are merged on `main`.
  - Differential shell suite (`sandbox/tests/sh_diff.py`): **566 passed, 0 failed**.
  - Replay of all previously declined non-network coding benchmark calls across Build 3 (103) and Build 4 (62) drops to
    **0/165 declines — 100.0% GPU tool placement**.
  - **72/72** red-team attacks blocked (**0 escapes**); **36.6 M** fuzz runs (**36 bugs fixed**,
    [security_report.md](../sandbox/results/security_report.md)).
- **Native `nvptx64` CPython 3.12 + SQLite & C-to-`.cubin` toolchain (`vm/native/`, `npyvm.cu`, `npyvm-mps`):**
  - Retires the `rvvm` RISC-V CPU emulator: `01_stats_median` `unittest` drops **2.1 s → 0.143 s** (**15×–28× faster**),
    matching native CPython on **70/74** benchmark repos.
  - Fast 2-probe ELF section linearity + single-launch `npy_snapshot_globals_kernel` boots **8 parallel native GPU
    Python slots in 12.57 s** (`make bench-nvptx`).
  - Pure standard C (`musl libc`, prime sieve of 200k + FNV-1a via `vm/native/ncc_gpu_exec.py`) compiles directly to a
    native `sm_80` `.cubin` running in **16.0 ms** kernel / **0.2 ms** snapshot restore, bit-exact with `gcc -O2`.
  - CUDA MPS isolated sidecar (`npyvm-mps`, 4% SMs) gives python3 its own GPU address space, and a 256 KiB stack per thread for
    2 GiB of VRAM (in agentd's context: 54 GiB). `test_npyvm_mps.py`: **7/7 PASS**.
  - **No known Python program can fault the GPU (2026-12-17).** A fault ends every process on the GPU, the model server included, and the
    GPU has no page protection that a program could rely on. So the compiler adds it (`vm/native/sandbox_pass.cpp`): every access
    of CPython, SQLite and musl is confined to a 4 GiB window of addresses that belongs to that one process, indirect calls go
    through a checked table, and return addresses are out of the program's reach. A program that uses a wrong pointer ends with
    "Segmentation fault" (exit 139). Damaged bytecode, `gc.get_referrers()` tricks and deep recursion are all just errors of
    that call. The speed cost is about 7%, on micro-benchmarks and on the benchmark repos' test suites alike (median 0.44 s -> 0.47 s).
    - `agentd_crash.py`: **66/66** programs, then 270 crashes in a row; python3 works after each of them.
    - `npy_fuzz.py`: more than **70,000** runs with random damage to the process memory or to bytecode, no GPU fault.
    - `fuzz_syscalls.cpp`: 42 million random system calls under AddressSanitizer, no bad access. It found bugs that plain Python
      could reach (`os.stat(..., dir_fd=...)`, `truncate()` near 4 GB); they are fixed.
  - **The server survives a GPU fault:** `gcpu_serve.py` notices it within 20 s, fails the open requests with HTTP 503 and restarts
    itself (serving again after 138 s with Qwen4-35B).
  - **Time limits are enforced by the GPU** for every tool call and `timeout` (shell, awk, jq, sed, C, python3); cancelling a task
    stops its running tool within 10 ms. No host process polls: the python3 sidecar uses 0.00–0.05% of a CPU core under load.
  - `agentd_host.py` and `sandbox_api.py` automatically prefer native `nvptx64` when available.
- **Production K-Way GPU Branching API (`POST /v1/agent/tasks`, `agent_api.py`, `gcpu_sdk.py`):**
  - First-class `branches` (`1..8`), `temps`, and `verify_cmd` parameters on `POST /v1/agent/tasks` and
    `GcpuClient.run_agent_task()`: submits `K` parallel GPU trajectories sharing one KV prefix cache (`branch 0`
    greedy, `1..K-1` sampled with exact GPU `top_k=40, top_p=0.95`), runs `verify_cmd` on the GPU in each branch's own
    workspace when the branch ends, immediately cancels losing branches on the GPU (also inside a tool call), streams `BRANCH_VERIFY` / `BRANCH_WINNER` SSE
    events, and filters transient `__pycache__/*.pyc` artifacts so `GET /v1/agent/tasks/{id}/diff` always applies
    cleanly with `git apply`.
  - Verified with CPU unit tests (`sandbox/tests/test_branch_api_unit.py`, wired into `scripts/test_cpu.sh`: **3/3 PASS**)
    and live E2E on **`Qwen4-35B-A3B FP8` through `gcpu_serve.py`** (`sandbox/tests/test_branch_api_e2e.py`,
    [branch_api_e2e_results.json](../bench/branch_api_e2e_results.json): **4/4 PASS** on `06_money_rounding_allocation`,
    branch 3 won in **35.8 s**, **3** losing branches cancelled early on GPU, `git apply` + hidden grader `test.sh`
    **PASS**, `boot_state=T`, **0** host jail calls, **20** native GPU Python calls).
- **Standalone zero-container GPU Sandbox, Confidential Enclave, SDK, MCP & Examples:**
  - `make sandbox-gpu` (`libsbx_sandbox_gpu.so`) + `gcpu_sandbox_serve.py` runs on any NVIDIA GPU with zero LLM weights,
    providing `/v1/sandbox/*`, `/v1/cc/*`, `/v1/metrics` (JSON + Prometheus), Bearer API key auth & quotas (`auth.py`),
    O(1) CoW VRAM forks (**15 µs**), O(dirty) host-git-free diffs (**4.4 ms** on 500 files), zero-dependency Python SDK
    (`gcpu_sdk.py`), and standard JSON-RPC 2.0 MCP stdio server (`gcpu_mcp_server.py`).
  - Scale benchmarks vs. Linux `bwrap` & `git worktree` ([docs/SANDBOX_BENCHMARK.md](SANDBOX_BENCHMARK.md)):
    - **1,000 isolated tool turns:** **0.72 s** plain / **0.78 s** E2E encrypted vs. **93.96 s** `bwrap` (**130.5× / 120.8×**).
    - **128-branch 500-file patch+verify+diff:** **0.33 s** (`0.035 s` fork) vs. **24.36 s** `bwrap`+`copytree` (**73.5×**; **381.7×** faster fork than `git worktree`).
    - **100 E2E encrypted Python 3.12 + SQLite enclaves (8 GPU slots, 0 B host plaintext):** **1.73 s** (`57.9 jobs/s`) vs. **17.90 s** 1-CPU `bwrap` (**10.4×**) and **6.11 s** 8-CPU `bwrap` (**3.54×**).
    - **256-way 128 MiB CoW fork (`vfs_fork_bench`):** **0.008 ms** total (`0.03 µs/branch`, `30 B` overlay).
  - Six live-verified zero-model examples in `examples/` (`01` backtracking, `02` parallel patch search, `03` confidential finance enclave, `04` 8-tenant cloud node, `05` OpenAI tool-calling agent, `06` MCP configs).
- **One-sided RDMA `agentd` (`make agentd-rdma`):** `agentd-rdma` + `libagentd_rdma.so` + `RdmaAgentClient` verified
  live on ConnectX-6 `mlx5_1` (`test_agentd_rdma.py`: **6–10 ms** single task, **97.2 ms** K=4 branching at **0.0000 s**
  `agentd-rdma` CPU while `SIGSTOP`ped).

---

## Coding Benchmark (`bench/agentic`, 100 tasks, Qwen4-35B-A3B FP8)

| Run | Passed | Tool calls on GPU | Notes |
|---|---:|---:|---|
| **K=4 GPU branching, 2026-12-16: the repository's visible tests, run on the GPU, pick the branch** (`k4_visible_2026-12-16.json`) | **74 / 100** | 98.1% (0 jail) | **34/40** + **40/60**; **195** early cancels; **4,526** GPU Python calls; 14 tasks passed their visible tests but not the hidden ones |
| **K=1 GPU-only, 2026-12-16** (`k1_2026-12-16.json`) | **70 / 100** | 98.0% (0 jail) | **38/40** + **32/60**; **1,141** native GPU Python calls |
| K=1 GPU-only, earlier on 2026-12-16 | **71 / 100** | 96.8% (0 jail) | **35/40** + **36/60**; **69.7 s** median task; **1,344** native GPU Python calls |
| Integrated K=1 GPU-only (`m2_k1_100`, `npyvm-mps` + `cvm`) | **66 / 100** | 91.2% (0 jail) | **0.00 s** frozen boot CPU; **1,251** native GPU Python calls; **0** host jail calls |
| Build 3 (baseline GPU-only, `rvvm` Python) | **72 / 100** | 96.5% | Before round-3 builtins |
| Round-3 + remaining builtins replay | — | **100.0%** | **0 / 165** non-network declines remaining |
| vLLM + conventional host loop (3-run mean) | 66.3 / 100 | — | Reference baseline (`12.2 s/task` host CPU, `72–75 s` median) |

One attempt per task is on par with vLLM. An earlier version of this page gave 88/100 for K=4: there the hidden grader itself
picked the branch, and the tasks that failed were run again. That measures whether *any* of several attempts is right (83/100
for one round of four), and it must not be compared with a single attempt.

---

## Remaining Work & Open Decisions

1. **Hardware Confidential Computing validation (H100 / H200 / B200):** Run `test_cc_full_stack_llm.py` and
   `make test-core-cc` inside an H100/H200/B200 Confidential VM (SEV-SNP/TDX) and wire NVIDIA signed remote attestation
   reports into `/v1/cc/attestation`.
2. **GPU networking (`DOCA GPUNetIO` + `nvidia-peermem`):** GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl`, and `git clone` over
   HTTPS pass over a test link (207/207 crypto KATs, real GitHub clone). Needs administrator setup for DOCA GPUNetIO +
   `nvidia-peermem` (see `docs/NET_GPUNETIO.md`) and wiring Python `socket`/`ssl` for `pip install`.
3. **MIG slice fault containment on H100/H200/B200:** Validate multi-tenant MIG slice boundaries alongside `npyvm-mps`
   (already live-validated under full 35B LLM boot on A100).
4. **Toolchains & packaging:** `--gpu-only` is now the default in `gcpu_serve.py` (`--allow-host-jail` opt-in), `AGENTD_STACK` defaults to 16 KiB (clearing GPU `make` and nested `bash` stack-guard declines), and reproducible `tar`/`gzip` flags are landed in `sbx_gz.h` (566/566 `sh_diff.py` PASS). Next: promote native `git` (401/403 vs. git 2.50) and `cc` (85/85 vs. gcc/make) out of experimental and expand pure-Python/C package coverage.
