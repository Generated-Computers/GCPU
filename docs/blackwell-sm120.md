# Blackwell (sm_120) support — experimental

**Status: experimental, opt-in.** The sm_120 path is tested on two devices:
**RTX 5090 and RTX 5070 Ti, both driver 621.47 (WSL2, Ubuntu 24.04).**
The default build (`ARCH=sm_80`, CUDA 12.8) is unaffected: nothing here is
built or loaded unless you opt in.

## Why this exists — two separate problems

**1. Purpose: the WSL conditional-body instantiate crash.** On WSL2 (WDDS)
driver 621.47, `cudaGraphInstantiate` segfaults when a graph embedded under
a conditional node contains MEMCPY nodes. The converter
(`core/gcpu_core/adapters/memcpy_fix.cu`) rewrites captured MEMCPY nodes
into equivalent copy-kernel nodes, so conditional bodies stay kernel-only and
instantiate safely.

**2. Binding: how the helper talks to the driver.** CUDA 13.x drivers do not
export the unversioned v1 graph entry points (`cuGraphAddKernelNode` etc.);
`cuda.h` hid that behind per-toolchain macros (CUDA 12.8:
`#define cuGraphAddKernelNode cuGraphAddKernelNode_v2`). A `.so` compiled
against 13.x headers cannot link the v1 names at all. `memcpy_fix.cu` itself
contains no such macros: it `dlopen`s the live `libcuda.so.1` and `dlsym`s
exact versioned symbol names at runtime, so one binary binds on both driver
eras. A missing symbol fails loudly with **−16** — −16 always means "the
live driver lacks a symbol this helper binds", never a rejected copy.

The engine side needs one compatibility shim (`GCPU_GRAPH_ADD_NODE` in
`core/csrc/engine.cu`): CUDA 13 inserted a `dependencyData` argument after
`pDependencies` in `cudaGraphAddNode`. It is gated on `CUDART_VERSION >=
13000`; 12.x call sites compile unchanged.

## Build requirement

`ARCH=sm_120` requires **nvcc 12.8 or newer** — 12.8 is the first CUDA with
sm_120 codegen, and its `nvcc` builds both `memcpy_fix.cu` and
`core/csrc/engine.cu` for sm_120. CUDA 13.x is *not* required; our test
lanes happen to run nvcc 13.1. sm_120 on nvcc < 12.8 fails with an
unknown-arch error, which is expected.

## What the converter accepts and rejects

Converted: **contiguous, zero-offset, single-row copies where every endpoint
is either device memory on the current device or *pinned* (registered) host
memory** — the pinned-host arm lands in v3.1. Every other MEMCPY request is
rejected with **−7** at capture time, so boot fails loudly rather
than corrupting silently:

- pitched / multi-row / non-contiguous copies;
- copies with a **pageable** host endpoint: `cuMemHostGetFlags` proves
  registration, and pageable memory stays rejected. **Pinned** host
  endpoints do convert (v3.1): the copy kernel reads/writes the pinned
  buffer directly through its `CU_POINTER_ATTRIBUTE_DEVICE_POINTER`
  address (under UVA the host VA itself). This is the shape of the
  8-byte and 1-byte H2D control copies Qwen4-35B-A3B captures in its
  decode graphs, which previously failed the boot this way; those now
  fit the accepted shape (an end-to-end Qwen4 boot through the
  converter has not been run on our hosts — no GPU here is large
  enough). A kernel copy through pinned host memory is far slower than
  the DMA engine; the accepted payload is flag/word-sized, not bulk
  H2D staging;
- **cross-GPU D2D copies**: replaying the converted kernel copy across GPUs
  is an illegal access unless peer access is enabled, which the converter
  cannot observe. Each DEVICE endpoint's `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL`
  is compared against `cuCtxGetDevice`; mismatch → −7. (A pinned HOST
  endpoint has no owning GPU and is exempt from the ordinal check.)

So under `GCPU_MEMCPY_KERNEL_ONLY=1` the supported set is **device-to-device
copies on the current device plus single-row copies to/from pinned host
memory**; graphs needing pageable-host or cross-device copies fail at boot
with −7.

Nested-graph structures (legacy child graphs, conditional nodes) that could
hide MEMCPY nodes from the walker reject the whole graph with **−17**.

## How to opt in

```
make memcpy-fix ARCH=<your arch>     # e.g. ARCH=sm_120 on Blackwell
GCPU_MEMCPY_KERNEL_ONLY=1 <launch>   # only the literal "1" counts as enabled
```

Loading is a **runtime opt-in**: `adapters/common.py` loads and applies the
converter only when `GCPU_MEMCPY_KERNEL_ONLY` is exactly `1` (a `0` does not
enable it). Without the variable the engine runs exactly as before. Nothing
auto-gates on driver capability.

## What was tested

`core/tests/converter_regress.cu` — currently 22 checks (S0 pinned-symbol
existence, P1–P5 positive convert+replay byte-parity — P4/P5 pinned-host
endpoints, N1–N5 rejection arms).
N5 (cross-device D2D → −7) reports `n/a`, not a pass, on single-GPU hosts
where the structure cannot exist; skips and failures both exit nonzero.

| host | arch / toolchain | driver | battery | verdict |
|---|---|---|---|---|
| X99 native Linux (A2) | sm_86, nvcc 12.8 | 595.112.07 | 17 checks | 17/17 PASS |
| 4070 Ti WSL2 | sm_89, nvcc 12.8 | 621.47 (WSL) | 17 checks | 17/17 PASS |
| 3060 WSL2 | sm_86, nvcc 12.8 | 621.47 (WSL) | 17 checks | 17/17 PASS |
| A100 (maintainer) | sm_80, nvcc 12.8 | 570.xx | 17 checks | 17/17 PASS; default build unchanged; Qwen3-8B 64/64 vLLM-identical with converter live |
| hub WSL2, **RTX 5090** (`CUDA_VISIBLE_DEVICES=0`) | **sm_120, nvcc 13.1** | 621.47 (WSL) | 17 checks | 17/17 PASS (2026-12-17) |
| hub WSL2, **RTX 5070 Ti** (`CUDA_VISIBLE_DEVICES=1`) | **sm_120, nvcc 13.1** | 621.47 (WSL) | 17 checks | 17/17 PASS (2026-12-17) |
| hub WSL2, both Blackwell GPUs visible | **sm_120, nvcc 13.1** | 621.47 (WSL) | 18 checks | **18/18 PASS, N5 live** (2026-12-18, rebased tip) |
| hub WSL2, each Blackwell GPU pinned | **sm_120, nvcc 13.1** | 621.47 (WSL) | 18 checks | 17/17 PASS, 1 n/a (N5 needs 2 GPUs), exit 0 (2026-12-18) |
| **X99 native Linux (A2)** v3.1 battery | sm_86, nvcc 12.8 | 595.112.07 (3 A-series GPUs visible) | 22 checks | **22/22 PASS, N5 live** (2026-12-22); `memcpy_fix.so` sha256 prefix `9903994bcd4679b5` |
| **3060-box WSL2** v3.1 battery | sm_86, nvcc 12.8 | 621.14 (WSL) | 22 checks | **22/22 PASS, N5 live** (2026-12-22); `memcpy_fix.so` sha256 prefix `3fb4e49d3beeb53f` |

Separate probe (2026-12-22, pre-PR): a standalone CUDA probe confirmed on
both stacks that kernels read AND write mapped pinned host memory, and that
`cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_DEVICE_POINTER)` returns a usable
device address for pinned host buffers — on A4000 native Linux and 3060
WSL2. This is the capability P4/P5 exercise inside the converter itself.

Evidence for the Blackwell rows: current battery run (2026-12-18, from the
rebased PR branch) `memcpy_fix.so` sha256 prefix `a04d43e17e4f9f3b`, built
with `nvcc 13.1 -arch=sm_120` on WSL2 Ubuntu 24.04; earlier pinned-device
runs (2026-12-17, pre-N5 battery) used sha256 prefix `243c2ccaaff94dd2`.
Devices are pinned explicitly via `CUDA_VISIBLE_DEVICES` (the suite uses
device 0 of the visible set; earlier un-pinned hub runs enumerated the RTX
5090 first, so those also ran on the 5090). Live-engine confirmation: our
sm_86/sm_89 WSL lanes boot Qwen3-8B-class models through converted graphs
(boot battery: swarm4 4/4 exact, decode step latency unchanged), and the
maintainer's A100 run reproduced 64/64 vLLM-identical tokens with all 6,386
decode steps through the converted graph.

## Out of scope

Jail hardening and the executor-starvation issue are separate changes; this
helper touches neither.
