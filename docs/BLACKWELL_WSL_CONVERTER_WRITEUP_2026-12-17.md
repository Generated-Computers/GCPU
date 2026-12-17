# Blackwell/WSL converter contribution — full writeup (2026-12-17)

Status line: **converter fully qualified (17/17 on four host/toolchain combos incl. sm_120/CUDA-13.1); RFC upstream at Generated-Computers/GCPU#1 (filed 12-15); PR branch `pr1/blackwell-sm120` (14 commits, fork `vikingdude81/GCPU`) HOLDING at the maintainer gate — no PR until upstream signals scope.**

---

## 1. What the contribution is

Three pieces, all authored on our fork and offered upstream:

1. **`core/gcpu_core/adapters/memcpy_fix.cu` → v3** — a small shared object that GCPU dlopens at graph-capture time. It walks a freshly-captured CUDA graph, **replaces every `CU_GRAPH_NODE_TYPE_MEMCPY` node with an equivalent copy-kernel launch node** (`gcpu_memcpy_node_kernel`, preserving the node's dependency edges), so the graph that GCPU's resident engine instantiates is **kernel-only**.
2. **`experiments/converter_regress.cu` → v2.1** — a 17-arm ground-truth regression harness: it builds real driver objects (pitched/host/conditional/child-graph nodes via `cuGraphAddMemcpyNode`, `cuGraphAddConditionalHandle`, `cuGraphAddChildGraphNode`) and asserts the converter's exact contract — converts the legal, rejects the illegal with precise negative codes, and replays converted graphs for byte parity. Not stubs: every arm exercises the live driver.
3. **Engine-side CUDA-13 shim** (`cudaGraphAddNode` wrapper: CUDA 13 inserted a `dependencyData` arg after `pDependencies`; 12.x call sites unchanged) — required because every sm_120 (RTX 50-series / Blackwell) card in our fleet is built against the CUDA 13 toolchain.

## 2. Why it was needed (the problem being solved)

GCPU replays adapter-captured graphs (torch/vLLM capture) inside its resident engine loop. Two WSL/Blackwell-specific facts collide:

- Under the WSL display driver stack (WDDS, 621.x), captured graphs **materialize explicit MEMCPY nodes** that native Linux captures do not, and the driver **segfaults instantiating memcpy nodes** in those graph contexts (observed on driver 621.01). Without conversion there is no stable WSL lane — that is what `GCPU_MEMCPY_KERNEL_ONLY=1` papers over.
- `cuda.h` **macro-maps unversioned `cuGraph*` names per toolchain era** (CUDA 12.8: `#define cuGraphAddKernelNode cuGraphAddKernelNode_v2`), so a converter `.so` compiled against 12.8 headers silently linked different driver behavior than one compiled against 13.x — a correctness landmine exactly where Blackwell forces CUDA 13.

## 3. How v3 works (design points)

1. **Explicit, pinned driver binding.** Every driver call goes through a function pointer `dlsym`'d from the live `libcuda.so.1` under an *exact* symbol name — the versioned variant where one exists (`cuGraphAddKernelNode_v2`, `cuGraphGetEdges_v2`-family `Get/AddDependencies_v2`), unversioned only where the ABI itself has no versioned variant (`GetNodes`, `NodeType`, `MemcpyNodeGetParams`, `DestroyNode`). A missing symbol is a loud **−16**, never a silent fallback. Identical linked behavior across CUDA 12.8 and 13.1.
2. **The walker.** Enumerate top-level nodes → for each MEMCPY: read params (`CUDA_MEMCPY3D`), remove the node, insert a kernel-node launch of `gcpu_memcpy_node_kernel(dst, src, dstPitch, srcPitch, width, height)` wired to the same dependency set. The engine's adapter graphs are flat (GCPU's resident WHILE wrapper attaches *after* conversion), so top-level enumeration is sound — and enforced:
3. **Contract rejections, never silent skips.**
   - pitched / multi-row / host-memory memcpys → **−7** (unsupported by contract; guard stays single-row-contiguous, matching what adapter graphs actually produce);
   - nested `CU_GRAPH_NODE_TYPE_GRAPH` (legacy child) or `CONDITIONAL` nodes that could **hide** MEMCPYs from conversion → **−17**, scanned *before* any mutation, rejected graph left whole, boot fails loudly via `common.py`'s `rc<0` contract.
4. **Regression arms (harness):** `S0_pinned_symbols` (ABI drift caught at test time), `P3` (MEMSET passthrough + replay byte parity on a converted mixed graph), `N1` (pitched → −7 live), `N2` (host-copy → −7 live), `N3`/`N4` (real conditional + child-graph → −17 live).

## 4. Evidence (all by real execution, hashes on record)

**regress v2.1 — 17/17 PASS, N1 live −7 + graph-discarded everywhere, on four host/toolchain combos:**

| host | arch / toolchain | driver | verdict |
|---|---|---|---|
| X99 native Linux, A2 `GPU-eb3ec976…` | sm_86, nvcc cuda_12.8 | 595.112.07 | **17/17** |
| 4070Ti WSL `GPU-5b7e1ebd…` | sm_89, nvcc 12.8 | 621.47 (WSL) | **17/17** |
| 3060 WSL `GPU-c6cc8a27…` | sm_86, nvcc 12.8 | 621.47 (WSL) | **17/17** |
| hub WSL, RTX 5070 Ti `GPU-85e9ee0b…` | **sm_120, CUDA 13.1 nvcc** | 621.47 (WSL) | **17/17** |

**Engine re-validation with the v3 `.so` (batteryC, both WSL lanes, 12-14T23:11, rc=0):** qc_boot BOOT_OK + jail canary exact; live engine dlopens v3 at capture (kv_blocks 362/365; d1 10.46 ms / 14.77 ms — **no measurable capture cost vs pre-v3**); swarm4 4/4 exact; hygiene cohorts 12/12 + 17/17; kvload 7/7 parsed-exact.

**Honesty artifact (kept in the closure doc, a selling point):** the earlier claim "WDDS cannot construct pitched MEMCPY nodes" was **withdrawn in-day** — `N1 SKIP rc201` was our harness's out-of-bounds params, self-caught; erratum + corrected results sit in the same document.

Full closure: `docs/wsl-converter-v3-closure-2026-12-14.md`. Evidence: X99 `~/qc-p06/`, lanes `converter-regress-<lane>.txt`, hub `p06-hub/regress-hub-sm120.txt`; per-lane `.so`/harness sha256 in `reg-hashes-<lane>.txt` (shared sources: converter `705b2a42…`, regress `31092a2e…`).

## 5. What it enables

- **GCPU as a first-class lane on WSL RTX 50-series (sm_120, CUDA 13.1)** — Blackwell cards on Windows/WSL2 boot the resident engine with the converter exercised live, instead of the kernel-only blind spot. (Our own fleet: hub 5070 Ti qualified 17/17; batteries have booted on the hub 5090 with this path.)
- **Toolchain-proof ABI**: one converter behaves identically under CUDA 12.8 and 13.1 — removes a silent-fallback class of bugs for every WSL user, not just Blackwell.
- **A test surface upstream previously lacked**: ground-truth converter regression with real driver objects + loud negative-code contract (`−7`/`−16`/`−17`), suitable for CI.
- **Nested-structure safety**: graphs that could evade conversion now fail boots loudly rather than replaying unconverted MEMCPYs.

## 6. Upstream status & gate discipline

- **RFC filed 12-15: Generated-Computers/GCPU issue #1** ("converter inclusion" scope probe). Re-verified upstream drift before any PR: `main` moved (`ARCH?=sm_80` default, `infra.sh` removed, no CONTRIBUTING) — the PR rebase must re-check these.
- **HOLD rule:** no PR until a maintainer signals scope. Branch `pr1/blackwell-sm120` is rebased-ready (14 commits on `upstream/main`).
- Upstream author = Arip (@machinestein), Generated Computers; launch thread 12-12.

## 7. Attribution — how this shows up on GitHub (read carefully)

- **The PR itself is 100% attributed to you**: it opens from `vikingdude81/GCPU` → shows "*vikingdude81 wants to merge …*". Fork, branch, PR author, and any review comments are your account.
- **Commit-level credit is email-linked** — and was **RESOLVED 12-17**: all 14 commits re-authored (plumbing replay, trees byte-identical, range-diff metadata-only) as **`Alex Bone <96321985+vikingdude81@users.noreply.github.com>`** — the noreply form of the verified-identity email, so every commit renders linked to vikingdude81 with no email-verification dependency. Old-author branch preserved for provenance at tag `archive/pr1-old-authors-2026-12-17` (old tip `ede8a78` → new tip `b8b1d6a`). Fork branch force-pushed while PR is still unopened (zero review churn).

## 8. Social draft pack (Twitter/X) — publish only after approval/announcement

**Etiquette rule we set:** if upstream announces first → quote their announcement with our angle; if the merge is quiet → we may announce with a direct PR link. Never pre-announce while the RFC is at the gate. Credit @machinestein / Generated Computers always.

- **T1 (announcement, ≤280):**
  `Upstreamed a fix that makes GCPU run on WSL + Blackwell RTX 50-series: we rewrite captured CUDA-graph MEMCPY nodes into copy kernels, with pinned driver-ABI binding (CUDA 12.8↔13.1). 17/17 ground-truth regression tests across sm_86/89/120. 🛠️ [PR link] cc @machinestein`
- **T2 (technical hook):**
  `WSL's driver segfaults instantiating MEMCPY nodes in captured graphs — and CUDA headers silently macro-map cuGraph* to _v2 per toolchain, so a converter .so changes behavior depending on which header compiled it. Our v3 pins every driver symbol via dlsym + rejects hidden nesting with loud error codes. 17/17 on four hosts incl. RTX 5070 Ti / CUDA 13.1.`
- **T3 (results hook):**
  `Zero runtime cost: engine step times unchanged (10.46→10.46 ms, 14.77→14.77 ms) with the converter in the capture path; full battery green on three boxes (native + two WSL lanes). Test harness shipped with the fix.`

## 9. Where everything lives

- Fork/PR branch: `github.com/vikingdude81/GCPU` → `pr1/blackwell-sm120` (14 ahead of upstream `main`)
- Private backup: `vikingdude81/gcpu-x99` (this repo = `gcplane` clone; `docs/wsl-converter-v3-closure-2026-12-14.md`, this writeup)
- RFC: `Generated-Computers/GCPU#1`
- Evidence: WSL `~/qc-p06/`, `~/qc-evidence/*bootC*`, hub `~/p06-hub/`
