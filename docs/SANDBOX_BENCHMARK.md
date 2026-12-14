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
| **100 E2E encrypted Python 3.12 + SQLite enclaves (8 native `nvptx64` GPU slots, 1× A100)** (full create → X25519 → sealed put → GPU Python/SQLite → sealed read → wipe) | **1.73 s** (`57.9 jobs/s`, **0 B host plaintext**) | **17.90 s** (1 CPU) / **6.11 s** (8 CPUs) *(unencrypted `bwrap`)* | **10.4× faster** than 1 CPU / **3.54× faster** than 8 unencrypted CPUs |
| **Multi-GPU Node Scale: 320 E2E encrypted Python 3.12 + SQLite enclaves over HTTP (4× A100 × 8 slots = 32 native `nvptx64` slots)** (`bench/multi_gpu_scale_bench.py`) | **2.40 s** (`133.5 jobs/s`, **0 B host plaintext**; projects to **~267 jobs/s** on 8× A100) | **57.3 s** (1 CPU) / **19.6 s** (8 CPUs) *(scaled unencrypted `bwrap`)* | **23.9× vs. 1 CPU** / **8.2× vs. 8 CPUs** *(full HTTP + E2E encrypted)* |
| **Multi-GPU Node Scale: 4,000 isolated GPU shell turns over HTTP (4× A100)** (`bench/multi_gpu_scale_bench.py`) | **2.28 s** (`1,754 turns/s`; projects to **~3,508 turns/s** on 8× A100) | **375.8 s** (6.3 min, 1-worker `bwrap`) | **164.8× faster** *(over HTTP)* |
| **Pure-Python + GPU-native `pytest` `/usr` overlay (`vm/native/bundle_packages.py`, `gpu_pytest.py`)** | **5/5 PASS** (`pytest`, `PyYAML`, `Jinja2`, `MarkupSafe`, `attrs`, `click`, `tabulate`, `packaging`) | — | **11 packages** in GPU `/usr` (fits 64 KiB stack) |
| **Pure C (`musl libc`) compiled directly to native `sm_80` `.cubin`** (Sieve of 200k + FNV-1a, zero `rvvm` emulator, `vm/native/ncc_gpu_exec.py`) | **16.0 ms** kernel (`0.2 ms` snapshot restore, bit-exact with `gcc -O2`) | — | **Zero CPU emulation** (native PTX on SMs) |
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
- **Confidential Python 3.12 + SQLite analytics enclaves (10,000 isolated encrypted jobs — 100× the measured 100-job batch):**
  - Each isolated encrypted session performs a fresh ephemeral **X25519** key exchange inside GPU HBM, uploads encrypted JSON + Python code via explicit `cudaMemcpyAsync`, executes native `nvptx64` CPython 3.12 + SQLite 3.55 in HBM (zero CPU emulation), returns encrypted output, and zeroes keys/buffers on destroy.
  - With **8 parallel native `nvptx64` GPU Python slots** (`--python-slots 8`, raw data in [bench/native_nvptx_results.json](../bench/native_nvptx_results.json)): **100 encrypted enclaves finish in `1.73 s`** (`57.9 jobs/s`, **7.4×** scaling over 1 slot's `12.77 s`), beating unencrypted host `bwrap` by **10.36× vs. 1 CPU core (`17.90 s`)** and **3.54× vs. 8 parallel CPU cores (`6.11 s`)** — scaling to **`2.9 minutes` on 1 GPU (100% encrypted) vs. `29.8 minutes` (1 CPU) or `10.2 minutes` (8 CPUs, unencrypted)** at 10,000 jobs.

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

# 4. 8-slot parallel native nvptx64 GPU Python + pure C-to-sm_80-cubin benchmark (zero CPU emulator)
make bench-nvptx GPU=0 SLOTS=8

# 5. Multi-GPU node scale benchmark (4x A100 = 32 encrypted Python slots over HTTP, MultiGpuSandboxPool)
python3 bench/multi_gpu_scale_bench.py --gpus 3,4,5,6 --slots 8 --py-jobs 320 --shell-turns 4000 --json-out bench/multi_gpu_scale_results.json
```
