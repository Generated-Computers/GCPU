# GCPU GPU Sandbox & Confidential Enclave — Practical Scale Benchmarks

Single-call microbenchmarks (0.7 ms vs. 78 ms) are hard to translate into real engineering decisions. This report measures **practical, production-shaped developer and AI agent workloads in seconds and minutes** on the same machine, comparing **GCPU's GPU-native Sandbox & Confidential Enclave** against standard **Linux `bwrap` (user/PID/mount namespaces)**, host filesystem copies (`shutil.copytree`), and **`git worktree`**.

- **Hardware:** NVIDIA A100-SXM4-80GB (`sm_80`), CUDA 12.8, Linux host
- **Reproduce in one command:** `make bench-scale GPU=0` (or `python3 bench/sandbox_scale_bench.py --gpu 0 --python-cubin <python_sql.cubin> --python-usr <fsroot/usr>`)
- **Raw saved results:** [bench/sandbox_scale_results.json](../bench/sandbox_scale_results.json)

---

## Measured Practical Workloads (Same Machine, End-to-End)

| Practical Workload | GCPU GPU Sandbox | Host Linux Baseline (`bwrap` / `git`) | Real Speedup |
|---|---:|---:|---:|
| **128-branch patch matrix** (500-file / 3.9 MiB repo: fork → patch → verify → diff) | **0.33 s** (`0.035 s` fork) | **24.36 s** (`5.54 s` copy + `18.82 s` eval/diff) | **73.5× faster** (**158.5×** fork vs. copy) |
| **128-way repo fork only** (500-file / 3.9 MiB repo) | **0.035 s** (O(1) CoW VRAM) | **13.33 s** (`git worktree add`) | **381.7× faster** |
| **1,000 isolated agent tool turns** (search + transform + check, plain) | **0.72 s** (`1,389 turns/s`) | **93.96 s** (`1.57 min`, `10.6 turns/s`) | **130.5× faster** |
| **1,000 isolated turns, E2E Encrypted Enclave** (`X25519 + ChaCha20-Poly1305`, 0 B host plaintext) | **0.78 s** (`1,286 turns/s`) | **93.96 s** *(unencrypted `bwrap`)* | **120.8× faster** *(while E2E encrypted)* |
| **100 E2E encrypted Python 3.12 + SQLite enclaves** (create → X25519 → sealed put → GPU Python/SQLite → sealed read → wipe) | **12.77 s** (`127.7 ms/job`, 1 GPU slot, **0 B host plaintext**) | **12.03 s** (`120.3 ms/job`, *unencrypted `bwrap`*) | **Parity (~1×)** *(with full HBM encryption)* |
| **256-way 128 MiB repo CoW fork** (32 GiB logical total, `vfs_fork_bench`) | **0.008 ms** (`0.03 µs/branch`, `30 B` overlay) | — | **O(1)** (`146 ms` for all 256 edit+verify runs) |

---

## What These Speedups Mean at Production Scale

Linearly scaling the measured batch rates above to everyday AI coding, CI, and multi-tenant agent volumes:

- **High-frequency coding agent / IDE tool calls (100,000 turns/day — 100× the measured 1,000-turn batch):**
  - **GCPU GPU Sandbox (plain):** **1.2 minutes** total execution time
  - **GCPU E2E Encrypted Enclave:** **1.3 minutes** total execution time (0 plaintext bytes on host)
  - **Host Linux `bwrap` (single worker, unencrypted):** **2.61 hours** (or **7.8 hours** at 300,000 turns/day vs. **3.6 minutes** on GCPU)
- **Large-scale patch verification / test-time search (1,000 tasks × 16 candidate patches = 16,000 isolated branches of a 500-file repo — 125× the measured 128-branch batch):**
  - **GCPU GPU Sandbox (O(1) CoW VRAM + O(dirty) diff):** **~41 seconds** total
  - **Host Linux `bwrap` + `copytree` + `git diff`:** **~50.7 minutes**
  - **Forking alone with `git worktree`:** **~27.8 minutes** vs. **4.4 seconds** on GCPU
- **Confidential Python 3.12 + SQLite analytics enclaves:**
  - Each isolated encrypted session performs a fresh ephemeral **X25519** key exchange inside GPU HBM, uploads encrypted JSON + Python code via explicit `cudaMemcpyAsync`, executes native `nvptx64` CPython 3.12 + SQLite 3.55 in HBM, returns encrypted output, and zeroes keys/buffers on destroy.
  - Even with a **single** GPU Python slot (`--python-slots 1`), 100 full encrypted enclave sessions finish in **12.77 s** — matching unencrypted host `bwrap` (**12.03 s**) while exposing **zero plaintext bytes** to host RAM or the network wire.

---

## Scope & Honest Trade-Offs

- **Where GCPU dominates:** High-frequency shell/tool turns (`grep`, `sed`, `awk`, `jq`, `git`, `sqlite3`, coreutils), massive workspace branching (SWE-bench / test-time search / RL / CI patch matrices), O(dirty) CoW unified diffs, and end-to-end encrypted short-lived Python/SQLite enclaves with zero container fleet.
- **Where host CPUs still win:** Heavy multi-threaded native C/C++/Rust compilation (`cargo`, `llvm`, large `npm` builds) or Python jobs requiring compiled C-extension wheels (`numpy`/`scipy`/`torch` C extensions) not compiled to `nvptx64`.
- **Single-slot vs. multi-slot GPU Python:** Workload 3 above ran with `--python-slots 1` sequentially. Concurrency scales linearly with `--python-slots N` (or CUDA MPS sidecars via `AGENTD_NPY_MPS=1` when sharing a GPU with an LLM).

---

## Reproducing All Tests & Benchmarks

```bash
# 1. Human-scale practical benchmark (500-file x 128 branches, 1,000 turns, 100 encrypted Python jobs)
make bench-scale GPU=0

# 2. Quick 32-branch head-to-head benchmark vs. bwrap / copytree / git worktree
make bench-sandbox GPU=0

# 3. End-to-end LLM engine Confidential Computing explicit-DMA lane test (GCPU_CC_EXPLICIT=1, zero mapped host memory)
make test-core-cc GPU=0
```
