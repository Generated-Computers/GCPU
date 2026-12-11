# GCPU status, 2026-12-10

This page records where GCPU stands today: what is on `main`, what has been built and tested but is not merged yet,
and what is next. The numbers come from one A100-SXM4-80GB running Qwen4-35B-A3B FP8.

## Summary

- **On `main`.** Agents, their shell and tools, `git`, `make`, `cc` and `python3` run on the GPU. On the 100-task
  coding benchmark, GCPU passed 72/100 and 69/100 in GPU-only mode, with 96.5% and 97.8% of tool calls on the GPU.
  The rest were declined. vLLM with a conventional agent loop scored 66.3/100 on the same model.
- **Built and tested, not yet merged:**
  - **Shell round 3.** It would cut the calls the benchmark still declines by about two thirds.
  - **A network stack on the GPU:** TCP/IP, TLS 1.3, HTTP, `curl`, and `git clone` over HTTPS. It fetches real
    sites from a GPU thread through a test link.
- **In progress:**
  - **Native CPython on the GPU, with no emulator.** Compiled, linked with SQLite 3.55.0 (`_sqlite3`), and verified on
    an A100: **15x–28x faster** than the RISC-V emulator (`print(6*7)` 0.016 s, `fib(22)` 0.456 s, 1M loop 20.06 s,
    `01_stats_median` unittest 0.144 s), raises `RecursionError` cleanly, and beats `rvvm` with **70/74** identical on
    `npy_diff` (median 0.420 s, mean 0.554 s, max 2.940 s) after adding an in-process `subprocess.run` shim for Python
    self-invocations.
  - **The network card path for the GPU network stack (DOCA GPUNetIO).** It is written, but enabling it needs
    administrator setup on the machine.

## On `main`

### GPU-only benchmark (`bench/agentic`, 100 tasks)

| Run | Passed | Tool calls on the GPU | Declined | Invalid |
|---|---:|---:|---:|---:|
| Build 3 (python3 speedups, per-call deadline, cc watchdog) | **72** | 96.5% | 3.2% | 0.3% |
| Build 4 (adds shell round 2) | **69** | 97.8% | 2.1% | 0.1% |
| vLLM with a conventional agent loop (reference, mean) | 66.3 | – | – | – |

The pass rate varies by about ±5 tasks from run to run. Per-program tables of the declined calls are in
`bench/agentic/results/gpuonly_build{3,4}_r1_nongpu.txt`.

### Programs on the GPU

- **Shell.** Matches bash on 553 of the 573 differential cases; the other 20 are skipped (`sandbox/tests/sh_diff`).
  The GPU build matches the reference build on 814-case and 626-case command suites; see round 3 below for the
  latest counts.
- **git.** Native and using the real repository format. Matches git 2.50 on 401/403 commands; the two differences
  are the network clones that this build declines on purpose.
- **cc and make.** TinyCC runs in a 64-bit RISC-V VM on the GPU. They match gcc and GNU make on 85/85 programs and
  57/57 makefiles.
- **python3.** CPython 3.12 runs in rvvm, a RISC-V VM on the GPU. It matches native CPython on 68/74 test commands
  from the benchmark repositories.
  - A `unittest` call of 7.9 M guest instructions takes 2.1 s, or 1.25 s with the RISC-V-to-PTX JIT.
  - On the GPU interpreter without the JIT:

    | Program | Time |
    |---|---:|
    | `print(6*7)` | 0.28 s |
    | `fib(22)` | 12.7 s |
    | a 1 M-iteration loop | 307 s |

### Stack budget

`sandbox/tests/stack_budget.py` checks the GPU stack frames against their budgets. On the round-3 tree it is green:

| Function | Frame | Budget |
|---|---:|---:|
| `k_cases` | 3,936 B | 4,096 B |
| `sh_command` | 40 B | 64 B |
| `sh_step_simple` | 64 B | 64 B |

The default `AGENTD_STACK` is 7168 B per thread. Raising it is not a free fix: the limit is reserved for every
resident thread, so 9216 B would cost about 400 MB of VRAM.

## Built and tested, not yet merged

These changes are in the development tree. They land on `main` after one integrated build passes the stack check,
`agentd_fake`, `agentd_py` and the network agent test.

### Shell round 3

- **Fixes:**
  - Arithmetic: `$var`, `${...}` and `${p[$i]}` inside `$(( ))` and in array subscripts.
  - jq runtime errors: the exact jq 1.6 messages and exit status 5.
  - mktemp: all options, plus GNU template rules and error messages.
  - `${a[@]+word}`.
  - sed compile errors.
  - `file` on gzip and INI files.
  - diff when both files are missing.
  - `set -x` traces.
- **Stack:** the jq evaluator and parser were reworked to use less stack. Pipe and comma chains now run in a loop,
  and the large frames were split. In the 626-case suite at the default stack, declines fell from 101 to 8.
- **GPU vs reference at the default stack:** 810/814 and 618/626. All 12 mismatches are declines ("jq: filter nested
  too deep"), never a wrong output.
- **Differential tests:** all pass with no failures.

  | Suite | Passed / failed / skipped |
  |---|---|
  | shell | 553 / 0 / 20 |
  | tools | 264 / 0 / 1 |
  | shell fuzz | 557 / 0 / 43 |
  | awk fuzz | 1450 / 0 / 50 |
  | jq fuzz, set 1 | 320 / 0 / 80 |
  | jq fuzz, set 2 | 159 / 0 / 41 |
  | jq runtime-error cases | 89 / 0 / 4 |
  | jq type-error cases | 19 / 0 / 0 |
- **Effect on the benchmark:** replaying the declined calls, build 3 drops from 103 to 30 and build 4 from 64 to 22.
  Build 4 would then run about 99.3% of tool calls on the GPU.
- **Still declined:**
  - `free`, `df`, `ulimit` and `ln -s`.
- **Newly added on `main`:**
  - `declare -A` / `local -A` (associative arrays with exact bash 5.0 FNV-1a bucket order), `a=([k]=v ...)`, `a[k]=v`,
    `a[k]+=v`, `unset "a[k]"`, `${!a[@]}` / `${!arr[@]}`, and arithmetic reads `$(( a[k] ))`.
  - `tar --mtime=@EPOCH` and `tar --transform='s<d>^<d><prefix><d>'` (in GPU-only mode).
  - `sh -c` / `bash -c` inside `xargs`, `find -exec` (`\;` and `+`), and `timeout`.
  - Parallel `-dc` CUDA separate compilation for `awk`, `jq`, and `git` (`sh_gpu_test` 43m → 3.5m; `libsbx_agentd.so` 54m → 3.8m).

### Network on the GPU

Files: `sandbox/csrc/sbx_net_{crypto,pk,x509,ip,tls,curl,git,boot,doca}*.h`, plus the tests `net_kat_test.cu`,
`net_test.cu`, `tests/net_curl_diff.py` and `tests/agentd_net.py`.

- **Stack:** ARP, IPv4, ICMP, UDP and DNS; TCP with retransmission and windows; a TLS 1.3 client; an HTTP/1.1 client
  with redirects, chunked transfer and gzip; `curl`; and `git clone` / `ls-remote` over smart HTTP, with packs indexed
  on the GPU.
  - Key exchange: X25519.
  - Ciphers: ChaCha20-Poly1305 and AES-128-GCM.
  - Hashes: SHA-256 and SHA-384.
  - Certificates: RSA and ECDSA P-256/P-384 chains, verified against a read-only CA bundle.
- **Crypto:** 207/207 known-answer and differential vectors pass. They include the full RFC 8448 TLS 1.3 trace
  (byte-exact) and the RFC 7748, RFC 8439, RFC 4231 and RFC 5869 vectors.
- **curl:** matches curl 7.68 on 40 of 49 cases. Eight of the nine misses are git cases from a test binary built
  before git was integrated; one is not yet explained. The cases cover:
  - HTTPS with ECDSA and RSA chains;
  - HelloRetryRequest;
  - certificate errors (name mismatch, expired, unknown issuer);
  - `-k -L -d -o -O -w -I -i -f`;
  - gzip and chunked responses, `--max-time`, and DNS and connection errors.
- **Real sites:** a GPU thread fetched example.com, pypi.org, github.com, raw.githubusercontent.com,
  files.pythonhosted.org and a wheel download. A real GitHub repository cloned correctly.
- **git over HTTPS:** matches git on 47/49 cases, measured with the reference build of the same code.
- **Single-thread cost:**

  | Operation | Cost |
  |---|---:|
  | X25519 | 4 ms |
  | ECDSA P-256 verify | 13 ms |
  | ECDSA P-384 verify | 34 ms |
  | RSA-2048 verify | ~13 ms |
  | ChaCha20-Poly1305 | 20 MB/s |
  | AES-GCM | 5 MB/s |
  | SHA-256 | 25 MB/s |
  | TLS handshake | 50–100 ms |
  | github.com page (540 KB) | 269 ms |
- **Network card path:** the GPUNetIO backend (`sbx_net_doca.cuh`, `sbx_net_doca_host.h`) lets CUDA kernels drive
  the NIC queues directly. It is written but not compiled. Until it is enabled, frames pass through a test-only link.
  `docs/NET_GPUNETIO.md` lists the machine setup it needs:
  - install DOCA, including GPUNetIO;
  - load the `nvidia-peermem` module;
  - add a flow-steering rule, so only GCPU's traffic reaches the GPU queues.

  The machine has a ConnectX-6 Dx, which GPUNetIO supports.
- **Not done:**
  - Not yet tested: the agentd build with the network stack (`agentd_net.py`) and the GPU shell test with git.
  - `pip install`: python3's sockets and `ssl` are not yet connected to the stack.

## In progress: native CPython on the GPU

**Goal:** run CPython as native GPU code instead of inside the RISC-V emulator. Emulation is what limits `python3`
today.

### Done

- **Toolchain:** LLVM/clang 23, targeting `nvptx64-nvidia-cuda`.
- **C library:** musl 1.2.5, ported to the GPU. Its system calls go to GCPU's GPU system-call and file-system layer.
  A C test program (printf, malloc, files, directories) runs correctly on the GPU, including a snapshot and restore of
  its globals.
- **CPython 3.12.16** compiles to GPU code with no errors.
  - Changes for the GPU: no computed gotos, single-thread TLS, global-initialiser cycles broken, and the
    static-strings initialiser rewritten as a table loop.
  - No `ctypes` and no other module that exposes raw memory.
  - The C recursion limit is lowered to 200, to stay inside the GPU stack.
- **Linking was the blocker.** NVIDIA's stack-size analysis follows every indirect call through CPython's recursive
  call graph, about 98,000 indirect call sites, and never finished. Trampolines cut those sites to 63. The CPython
  module then linked as a 188 MB cubin in about two minutes.
- **First GPU runs (A100-SXM4-80GB, `npy_run` + `npy_diff.py`):**
  - `print(6*7)`: **0.016 s** (vs 0.28 s on rvvm interpreter — **17.5x faster**).
  - `fib(22)`: **0.456 s** (vs 12.7 s on rvvm interpreter — **27.9x faster**).
  - 1 M-iteration loop: **20.06 s** (vs 307 s on rvvm interpreter — **15.3x faster**).
  - `01_stats_median` (`unittest`): **0.143 s** (vs 2.1 s interpreter / 1.25 s JIT — **8.7x–14.7x faster**).
  - Deep recursion cleanly raises `RecursionError` (`exit=0`, no GPU stack fault).
  - `npy_diff.py` (74 benchmark repos, with SQLite 3.55.0 / `_sqlite3` linked into `python_sql.cubin`, 204.5 MiB, plus
    the in-process Python `subprocess.run` shim in `_gcpu_zygote_n.py`): **70/74 identical** (median 0.420 s, mean
    0.554 s, max 2.940 s) — **beating `rvvm`'s 68/74**. The only 4 remaining diffs are temp-file names in warnings (3,
    same exit status) and `_ctypes` (1, intentionally disabled for security).
- **Runtime pieces are written:**
  - `sandbox/csrc/npyvm.cu`: a drop-in for `pyvm.cu`, with one module per slot.
  - `vm/native/gcpu_rt.cpp`: a persistent kernel for each module that restores the post-start snapshot before every
    call.
  - A private build of agentd that uses them.
- **Cython was tried and dropped.** Compiling the standard-library modules that `unittest` uses brought no gain.

### Next

1. **Isolation, measured on A100 (2026-12-11):**
   - Full-device separate `CUcontext` at 64 KiB stack costs **13.6 GiB VRAM per context** (108 SMs × 2,048 threads × 64 KiB).
   - CUDA 12.8 Green Contexts share the primary context's address space and stack limit (not isolated).
   - **User-mode CUDA MPS (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=2–5`, no root required)** drops the 64 KiB stack VRAM cost
     by **27×–54×** (**252 MiB** at 2 SMs, **504 MiB** at 4 SMs) with **0.143 s** `unittest` (no latency penalty) and
     hardware MMU blocking of cross-process VRAM reads (`cudaErrorIllegalAddress`). Note: on Ampere (`sm_80`), a fatal
     MMU fault in one MPS client still propagates to other clients on the same MPS server, so full fault containment
     requires MIG.
2. **Native CPython in `gcpu-release` (`make agentd-npy`):** `sandbox/csrc/npyvm.cu` is integrated (with single-slab
   async global snapshots + 64 KiB stack limit) and `libsbx_agentd_npy.so` passes `agentd_py.py` **7/7 in 0.74 s**
   (vs. 4.84 s on `rvvm`). `os._exit()` in `_gcpu_zygote_n.py` now raises an internal sentinel caught by `_serve()`
   (skipping `atexit` without retiring a GPU executor thread: verified `state=1 exit=7` in 18 ms).
3. **Copy-on-Write VRAM workspace branching (`sbx_vfs_clone_cow_block`, `sandbox/csrc/vfs_fork_bench.cu`):** measured on
   A100 (default 7,168 B stack): **1 → 256 CoW forks of a 128 MiB repo (32 GiB logical) in 0.008 ms** (0.03 µs/branch,
   only **30 B overlay** per branch after editing); 256 concurrent `sed`/`grep`/`awk` edit+verify runs finish in
   **30.3 ms** (118 µs/branch) with 0 cross-branch leakage and parent untouched.
4. **K-way batched execution-verified branching (`sandbox/py/branch_runner.py` + `agentd.cu` sampling):** per-task
   `(temperature, seed)` is packed into `AgdTask.sample` and forwarded to engine `SUBMIT`/`RESUME` records. Verified
   end-to-end on GPU (`sandbox/tests/test_branch_runner.py`): 4 concurrent branches complete in **0.182 s**, selecting
   the verified winner and cancelling remaining branches early.
5. **RDMA `agentd` server & host-git-free diff (`sandbox/csrc/agentd_rdma.c`, `sandbox/py/gpu_diff.py`):**
   `make sandbox/csrc/agentd-rdma` registers `AgdCtrl`, task, and event rings with the NIC for 0-CPU remote access;
   `gpu_diff.py` generates `git apply --check`-validated unified diffs without spawning host `git`.

## Other work in progress

- **Clients over RDMA lanes**, so that requests reach the GPU with no serving process on the machine.
- **API authentication.**
- **GPU-only as the only mode.**
- **More hardware and models:** H100, and more model families.
- **Confidential computing.**

## Decisions needed

1. **Machine setup for the network card path:** install DOCA GPUNetIO and load `nvidia-peermem`. This needs an
   administrator.
2. **If native CPython does not reach its targets,** pick one:
   - (a) keep CPython in the emulator and speed up the JIT;
   - (b) write a Python interpreter natively for the GPU, trading compatibility for speed;
   - (c) split CPython into separately linked modules.
