# Blackwell (sm_120) support — experimental

**Status: experimental.** The sm_120 path is tested on exactly one device:
**RTX 5070 Ti, driver 621.47 (WSL2, Ubuntu 24.04), CUDA 13.1 nvcc.**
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

This builds `core/gcpu_core/adapters/memcpy_fix.so`; `adapters/common.py`
loads it only when the driver lacks the v1 graph symbols.

## What was tested

`experiments/converter_regress.cu` — 17 checks (S0/P3/N3/N4 matrix, N1
in-bounds arm, −7/−16/−17 rejection arms). Result on 2026-12-14:

| host | arch / toolchain | driver | verdict |
|---|---|---|---|
| X99 native Linux (A2) | sm_86, nvcc 12.8 | 595.112.07 | 17/17 PASS |
| 4070 Ti WSL2 | sm_89, nvcc 12.8 | 621.47 (WSL) | 17/17 PASS |
| 3060 WSL2 | sm_86, nvcc 12.8 | 621.47 (WSL) | 17/17 PASS |
| hub WSL2, **RTX 5070 Ti** | **sm_120, nvcc 13.1** | 621.47 (WSL) | 17/17 PASS |

Full evidence, hashes and errata: `docs/wsl-converter-v3-closure-2026-12-14.md`.
