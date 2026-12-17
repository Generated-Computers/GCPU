# Converter HOLD closure — memcpy_fix v3 + regress v2 (2026-12-14)

Closes the last open design item from `docs/reviews/chatgpt-r8-wsl-lanes-2026-12-14.md`
item 5: both WSL lanes set `GCPU_MEMCPY_KERNEL_ONLY=1` and therefore **exercise**
the held converter; R8 required correctness validation (or a verified no-converter
path) before the lanes could be called qualified.

## What changed

### `core/gcpu_core/adapters/memcpy_fix.cu` → v3 (patch-06)
1. **Explicit driver binding.** Every `cuGraph*` call now goes through a
   function pointer `dlsym`'d from the live `libcuda.so.1` under an exact
   symbol name. The v2 source called unversioned names that `cuda.h`
   macro-maps per toolchain era (CUDA 12.8: `#define cuGraphAddKernelNode
   cuGraphAddKernelNode_v2`), so the linked behavior of the `.so` silently
   depended on which header compiled it. v3 pins the versioned variant where
   one exists (`AddKernelNode_v2`, `Get/AddDependencies_v2`) and uses
   unversioned names only where no versioned variant exists (`GetNodes`,
   `NodeType`, `MemcpyNodeGetParams`, `DestroyNode`). Missing symbol =
   loud **−16**, never a silent fallback.
2. **Nested-graph boundary.** The walker enumerates top-level nodes only. A
   legacy child-graph (`CU_GRAPH_NODE_TYPE_GRAPH`) or conditional node can
   hide MEMCPY nodes from conversion. v3 scans for these **before any
   mutation** and rejects the whole graph with **−17** (rejected graph left
   whole; `common.py` `rc<0` contract then destroys it at capture).
3. **Rejection semantics unchanged** for the existing contract: pitched /
   multi-row / host-memory memcpy still **−7**. The copy kernel keeps
   pitch/height parameters but the guard stays single-row-contiguous — the
   engine's adapter graphs only produce that shape; broadening it is
   deliberately NOT part of this closure (no demand, no test surface).

### `experiments/converter_regress.cu` → v2
- **S0_pinned_symbols**: dlsym-existence test for the exact symbol set v3
  binds — catches ABI drift at test time, not at engine capture.
- **P3**: MEMSET passthrough + replay byte parity (convert-mixed graph,
  memset untouched, parity after replay).
- **N3_conditional_rejected**: builds a real conditional node via
  `cuGraphAddNode` + `cuGraphConditionalHandleCreate` (CUDA 12.8 form: body
  graphs are CUDA-owned **outputs** via `phGraph_out`; an empty body already
  proves the boundary since the walker cannot see inside either way) and
  requires **−17**.
- **N4_child_graph_rejected**: legacy `cuGraphAddChildGraphNode` → requires
  **−17**.
- N1 (pitched memcpy → −7) unchanged: the node itself cannot be constructed
  under WDDS, so it SKIPs with `rc=201` (= `cuGraphAddMemcpyNode` refused).
  **[SUPERSEDED — see Erratum below: the rc201 was a harness bug, not WDDS;
  N1 now PASSes live on all lanes.]**

## Lane results (fresh build from v3 sources, staged with sha gate)

Sources staged on both boxes (9p cache traps documented below), built via
`nvcc_shared.sh -arch=$ARCH -shared -o memcpy_fix.so ... -lcuda`:

| lane | regress (v2 harness) | verdict |
|---|---|---|
| 4070Ti sm_89 (`GPU-5b7e1ebd…95aa50`) | `converter-regress-4070ti.txt` | **15/15 PASS**, N1 SKIP rc201 |
| 3060 sm_86 (`GPU-c6cc8a27…0ad213`) | `converter-regress-3060.txt` | **15/15 PASS**, N1 SKIP rc201 |

Key point: **N3 and N4 PASS live on both lanes** — conditional and child-graph
nodes ARE constructible under WDDS (unlike pitched memcpy nodes), so the new
−17 nested-boundary rejection is validated with real driver objects, not a
stub. The one arm WSL cannot construct (N1) is exactly the shape the converter
rejects with the already-live −7 family (N2 host-copy is live −7 on both lanes).

New artifact hashes (per lane, recorded in `reg-hashes-<lane>.txt`):
- 4070Ti `memcpy_fix.so` `a5af9c2acb5c7b8f…`, harness `37ef61fb6bd379b3…`
- 3060 `memcpy_fix.so` `50816087ddc842a5…`, harness `d60f6a88f0042d36…`
- shared source shas: converter `705b2a42e89e4e50…`, regress `31092a2e3d9ea8f3…`

## Engine re-validation with v3 `.so` (batteryC, bootC tag)

qc_boot + swarm4 + reg + cohorts + kvload on both lanes — see
`/home/akbon/qc-evidence/*bootC*` and hub captures `batteryC_<lane>.out`.
Completed 2026-12-14T23:11 both lanes, rc=0:

| gate | 4070Ti bootC | 3060 bootC |
|---|---|---|
| qc_boot | BOOT_OK, jail canary 829348951 exact, `jail_ready` userns | BOOT_OK, same canary exact |
| live engine (v3 .so dlopen'd at capture) | kv_blocks 362 / 3.18 GiB, d1 10.46 ms | kv_blocks 365 / 3.21 GiB, d1 14.77 ms |
| swarm4 | 4/4 exact, MIN_FREE 1936 MiB | 4/4 exact, MIN_FREE 2531 MiB |
| converter regress | 15/15 PASS (N1 SKIP rc201) | 15/15 PASS (N1 SKIP rc201) |
| hygiene cohorts | userns 12/12, fallback 17/17 | userns 12/12, fallback 17/17 |
| kvload | ASSERT 7/7 parsed-exact, KV_RC=0 | ASSERT 7/7 parsed-exact, KV_RC=0 |

Capture timing matches bootB within noise (4070Ti d1 10.5→10.46, 3060
14.8→14.77) — v3 binding adds no measurable cost. Provenance first-lines
carry harness sha `c5ebad2d…` + `tag=bootC` on both lanes.

## Staging pitfalls hit (recorded)

- WSL 9p `/mnt/c` directory listings can be **stale by minutes** after a
  Windows-side write; the body script now waits for the files AND hard-gates
  on sha256 before touching the repo copy — a stale-cache read fails loud.
- `run_wsl.sh` passes the script as a cmd.exe command line: ~30 KB inlined
  base64 payloads exceed the cmd line limit ("exec request failed on channel
  0"). Payloads go via `scp` to the box's own `C:\Users\akbon\qcsrc\`
  instead.
- CUDA 12.8 `CUDA_CONDITIONAL_NODE_PARAMS` = `{handle, type, size,
  phGraph_out, ctx}` — no input `body` field; `CUgraphConditionalHandle` is
  `unsigned long` (not a pointer). First harness build failed on both.

## HOLD status

- WSL lanes: converter now validated at the regress level on both lanes with
  live −17/−7 arms + engine battery re-run (bootC). Lanes move from
  "provisional pending converter" to **qualified on validated converter**.
- Native (X99, non-WDDS) N1 arm: **CLOSED same day — see Erratum** (was:
  "X99 offline; run `qc_reg.sh` equivalent when reachable").
- `docs/UPSTREAM_RFC_DRAFT.md` "out of scope" paragraph stays accurate for
  PR 1 (serving works without the converter); update the gap sentence once
  the upstream conversation actually reaches the converter.

## Erratum + final closure (patch-06b/06c, same day, after X99 power-up)

**The "WDDS cannot construct pitched MEMCPY nodes" claim is WITHDRAWN.** The
`N1 SKIP rc201` on both WSL lanes was a **regress v2 harness bug**: the
explicit `cuGraphAddMemcpyNode` params were out-of-bounds —
`srcPitch×Height = 2 MiB` read from the 1 MiB `dS1`, and `dstPitch×Height =
2 MiB + 512 B` over the 2 MiB `dPitched`. The driver's extent validation
returned `CUDA_ERROR_INVALID_VALUE` (=1 → rc 201) on every host, WSL or
native. Per the honesty rule, the bug and the misattribution are recorded
here next to the corrected results.

**regress v2.1** (same file, sha256
`63e54c3512ebcb46619be2bbdae7153290a69aed5f3d4b623f9cfee455b5b971`): N1 params
made in-bounds (4-row pitched copy, 1 MiB src / <2 MiB dst). Result —
**CONVERT_REGRESS 17/17 PASS on four host/toolchain combinations, N1 live
−7 + graph-discarded everywhere**:

| host | arch / toolchain | driver | verdict |
|---|---|---|---|
| X99 native Linux, A2 `GPU-eb3ec976…` | sm_86, nvcc cuda_12.8 (conda gcc on PATH) | 595.112.07 | **17/17 PASS** |
| 4070Ti WSL `GPU-5b7e1ebd…` | sm_89, nvcc 12.8 | 621.47 (WSL) | **17/17 PASS** |
| 3060 WSL `GPU-c6cc8a27…` | sm_86, nvcc 12.8 | 621.47 (WSL) | **17/17 PASS** |
| hub WSL, RTX 5070 Ti `GPU-85e9ee0b…` | **sm_120, CUDA 13.1 nvcc** | 621.47 (WSL) | **17/17 PASS** |

The sm_120 / CUDA-13.1 rebuild (hub WSL, `/home/akbon/p06-hub/`) also closes
the last RFC caveat: v3's dlsym-pinned `_v2` kernel-node bindings build and
pass against CUDA 13 headers on the Blackwell lane (hub .so
`ad8aff97…`, regress `daac342d…`; NOT deployed into hub serving — this was a
qualification run only). Evidence: X99 `~/qc-p06/`, lanes
`converter-regress-<lane>.txt` (v2.1 re-run), hub `p06-hub/regress-hub-sm120.txt`.

Converter status after patch-06: **fully qualified** — no pending arms. The
pitched-node path remains unsupported BY CONTRACT (−7), now demonstrated live
on native and WSL alike; nested structures rejected −17; the 3060 A2-D
capture shows no MEMCPY nodes at all, consistent with the capture-vs-explicit
node-type behavior. `docs/UPSTREAM_RFC_DRAFT.md` updated to match.
