# Blackwell (sm_120) support — experimental

**Status: experimental.** The sm_120 path is tested on two devices:
**RTX 5090 and RTX 5070 Ti, both driver 621.47 (WSL2, Ubuntu 24.04),
CUDA 13.1 nvcc.**
The default build (`ARCH=sm_80`, CUDA 12.8) is unaffected: nothing here is
built or loaded unless you opt in.

## Why this is needed

On CUDA 13.x drivers the v1 graph entry points (`cuGraphAddKernelNode` etc.)
are no longer exported by the driver — `cuda.h` maps the unversioned names to
the `_v2` symbols. A shared helper that links the v1 names directly cannot
bind at load time on such a driver, so the adapter fails before the engine
boots. `memcpy_fix.cu` (converter v3) solves this by:

1. **Pinned driver binding** — every `cuGraph*` call resolves through
   `dlopen`/`dlsym` to the `_v2` symbols explicitly, with a per-toolchain-era
   macro (CUDA 12.8 keeps the v1 names). It binds on both driver eras.
2. **Hardening** — rejects unsafe conversions the old helper accepted:
   nested-graph boundary crossings (`-17`), pitched/host memcpy requests
   (`-7`, `-16`). Rejections are validated with real driver objects, not
   mocks.

The engine side needs one compatibility shim (`GCPU_GRAPH_ADD_NODE` in
`core/csrc/engine.cu`): CUDA 13 inserted a `dependencyData` argument after
`pDependencies` in `cudaGraphAddNode`. It is gated on `CUDART_VERSION >=
13000`; 12.x call sites compile unchanged.

## How to opt in

```
make memcpy-fix ARCH=sm_120     # requires CUDA 13.x nvcc
```

This builds `core/gcpu_core/adapters/memcpy_fix.so`. Loading it is a
**runtime opt-in**: `adapters/common.py` loads and applies the converter only
when `GCPU_MEMCPY_KERNEL_ONLY=1` is set in the environment; without that
variable the engine runs exactly as before (no conversion). Set it on WSL2
drivers where captured graphs with MEMCPY nodes under conditional graphs
break instantiation and the v1 graph entry points are absent (our test hosts:
driver 621.47, CUDA 13.1).

## What was tested

`experiments/converter_regress.cu` — 17 checks (S0/P3/N3/N4 matrix, N1
in-bounds arm, −7/−16/−17 rejection arms). Results:

| host | arch / toolchain | driver | verdict |
|---|---|---|---|
| X99 native Linux (A2) | sm_86, nvcc 12.8 | 595.112.07 | 17/17 PASS |
| 4070 Ti WSL2 | sm_89, nvcc 12.8 | 621.47 (WSL) | 17/17 PASS |
| 3060 WSL2 | sm_86, nvcc 12.8 | 621.47 (WSL) | 17/17 PASS |
| hub WSL2, **RTX 5090** (`CUDA_VISIBLE_DEVICES=0`) | **sm_120, nvcc 13.1** | 621.47 (WSL) | 17/17 PASS (2026-12-17) |
| hub WSL2, **RTX 5070 Ti** (`CUDA_VISIBLE_DEVICES=1`) | **sm_120, nvcc 13.1** | 621.47 (WSL) | 17/17 PASS (2026-12-17) |

The suite selects device 0 of the visible set; earlier (12-14) hub sm_120
runs used the default device, which enumerates the RTX 5090 first — so those
runs were on the 5090 as well. The 2026-12-17 runs above pin each Blackwell
device explicitly.

Full evidence, hashes and errata: `docs/wsl-converter-v3-closure-2026-12-14.md`.
