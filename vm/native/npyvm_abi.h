// npyvm_abi.h - what the GPU-native python3 (gcpu_rt.cpp, sandbox_pass.cpp) and the hosts that load it (sandbox/csrc/npyvm.cu,
// npyvm_mps.cu, npy_run.cpp) agree on: the stack of its thread, and the window of addresses that its program can reach.
#pragma once
#include <stdint.h>

// ---- the stack. A thread that runs over its stack faults, and a fault ends every process that shares the GPU; so the program
// is told where the stack ends. GCPU_STACK_TOP is the sm_8x fallback; npy_set_limits() probes the live GPU's actual stack top
// via gcpu_probe_sp so Ada/Hopper/Blackwell architectures work without hardcoding.
#define GCPU_STACK_TOP 0xFFFE00u       // local memory address where a thread's stack starts (sm_8x fallback)

// the guards need 2 KiB below them: the frames of functions without a guard, and register saves
static constexpr uint32_t npy_stack_end_from(uint32_t top, uint32_t bytes) { return top - bytes + 2048u; }
// RecursionError: early enough for what may follow (the tokenizer, realpath and others need 17-20 KiB)
static constexpr uint32_t npy_stack_soft_from(uint32_t top, uint32_t bytes) { return top - bytes + (bytes >= (192u << 10) ? 48u << 10 : bytes / 6u); }
static constexpr uint32_t npy_stack_end(uint32_t bytes) { return npy_stack_end_from(GCPU_STACK_TOP, bytes); }
static constexpr uint32_t npy_stack_soft(uint32_t bytes) { return npy_stack_soft_from(GCPU_STACK_TOP, bytes); }

// ---- gcpu_serve's threads. The executor runs the program alone in its warp. Uniform registers (sm_75 and newer) belong to the
// warp, not to a thread, and ptxas for sm_100 keeps values such as the window's upper half in them across the points where the
// paths of a diverged warp take turns: a thread that spins in the executor's warp overwrites them (on a B300 python3 then
// faulted in CPython's compiler, "out of range address"). So the executor's warp-mates wait in a warp barrier during a call,
// and the watcher is the first thread of the next warp. An executor in the last warp has no watcher: the kernel retires then.
static constexpr uint32_t npy_serve_watcher(uint32_t ex) { return (ex | 31u) + 1u; }
static constexpr bool npy_serve_retired(uint32_t ex, uint32_t nthreads) { return npy_serve_watcher(ex) >= nthreads; }

// ---- the window: 4 GiB of addresses, aligned to 4 GiB, all of them mapped. The process RAM is at its start; the rest is a
// small block of memory that repeats (so is a margin on both sides), so no address in it can fault.
//   RAM:  NPY_ENV_OFF    the environment, written by the host
//         NPY_USTACK_*   the program's second stack (variables whose address is taken), growing down
//         NPY_DATA_OFF   the program's variables; the heap (brk) starts behind them
#define NPY_WIN_BYTES (1ull << 32)
#define NPY_WIN_MARGIN (2ll << 20)
#define NPY_WIN_BIG (8ull << 20)
#define NPY_ENV_OFF 0x1000u
#define NPY_USTACK_LO 0x10000u
#define NPY_USTACK_SOFT 0x80000u       // below it: RecursionError (CPython: pyport.h)
#define NPY_USTACK_TOP 0x400000u
#define NPY_DATA_OFF 0x400000u
#define NPY_FN_HI 0x46500000u          // upper half of a function pointer (no address of memory)

#ifdef __cuda_cuda_h__
#include <string.h>
#include <string>
#include <vector>
// Map a window whose first `ram` bytes (a multiple of 2 MiB) are the process RAM, zeroed.
static inline CUresult npy_window(CUdeviceptr *out, size_t ram, CUdevice dev) {
    #define NPY_TRY(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) return e_; } while (0)
    CUmemAllocationProp pr; memset(&pr, 0, sizeof pr);
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED; pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE; pr.location.id = dev;
    size_t gran = 0;
    NPY_TRY(cuMemGetAllocationGranularity(&gran, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    const size_t big = (size_t)NPY_WIN_BIG, mar = (size_t)NPY_WIN_MARGIN;      // (a block can be mapped many times, but only as a whole)
    if (ram % mar || mar % gran || ram > NPY_WIN_BYTES) return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr va;
    NPY_TRY(cuMemAddressReserve(&va, 2 * NPY_WIN_BYTES + 2 * mar, 0, 0, 0));
    const CUdeviceptr w = (va + mar + NPY_WIN_BYTES - 1) & ~(CUdeviceptr)(NPY_WIN_BYTES - 1);
    CUmemAccessDesc ac; memset(&ac, 0, sizeof ac);
    ac.location = pr.location; ac.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUmemGenericAllocationHandle hr, hb, hs;
    NPY_TRY(cuMemCreate(&hr, ram, &pr, 0));
    NPY_TRY(cuMemCreate(&hb, big, &pr, 0));
    NPY_TRY(cuMemCreate(&hs, mar, &pr, 0));
    NPY_TRY(cuMemMap(w, ram, 0, hr, 0));
    NPY_TRY(cuMemMap(w - mar, mar, 0, hs, 0));
    NPY_TRY(cuMemMap(w + NPY_WIN_BYTES, mar, 0, hs, 0));
    for (size_t o = ram; o < NPY_WIN_BYTES;) {
        const bool s = o % big != 0;
        NPY_TRY(cuMemMap(w + o, s ? mar : big, 0, s ? hs : hb, 0));
        o += s ? mar : big;
    }
    for (auto h : {hr, hb, hs}) NPY_TRY(cuMemRelease(h));            // (the memory lives as long as it is mapped)
    NPY_TRY(cuMemSetAccess(w - mar, NPY_WIN_BYTES + 2 * mar, &ac, 1));
    NPY_TRY(cuMemsetD8(w, 0, ram));
    NPY_TRY(cuMemsetD8(w - mar, 0, mar));
    if (ram < NPY_WIN_BYTES) NPY_TRY(cuMemsetD8(w + NPY_WIN_BYTES - big, 0, big));
    *out = w;
    return CUDA_SUCCESS;
}
static inline void npy_window_free(CUdeviceptr w) { cuMemUnmap(w - NPY_WIN_MARGIN, NPY_WIN_BYTES + 2 * NPY_WIN_MARGIN); }   // (its addresses stay reserved)
// Probe the live GPU's local-memory stack top once via gcpu_probe_sp (fallback to GCPU_STACK_TOP for older cubins).
static inline uint32_t npy_probe_stack_top(CUmodule m) {
    static uint32_t cached = 0;
    if (cached) return cached;
    CUfunction f = nullptr;
    if (cuModuleGetFunction(&f, m, "gcpu_probe_sp") != CUDA_SUCCESS) return GCPU_STACK_TOP;
    CUdeviceptr out = 0;
    if (cuMemAlloc(&out, 4) != CUDA_SUCCESS) return GCPU_STACK_TOP;
    uint32_t sp = 0;
    void *args[] = {&out};
    CUresult e = cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, 0, args, nullptr);
    if (e == CUDA_SUCCESS) e = cuCtxSynchronize();
    if (e == CUDA_SUCCESS) e = cuMemcpyDtoH(&sp, out, 4);
    cuMemFree(out);
    if (e != CUDA_SUCCESS || sp < 4096u) return GCPU_STACK_TOP;
    cached = (sp + 511u) & ~511u;
    return cached;
}
// Tell a loaded program its stack size and its window; before its first kernel. False: a cubin of another version.
static inline bool npy_set_limits(CUmodule m, size_t stack, CUdeviceptr window) {
    const uint32_t top = npy_probe_stack_top(m);
    const struct { const char *name; uint32_t v; bool opt; } c[] = {
        {"gcpu_stack_end", npy_stack_end_from(top, (uint32_t)stack), false},
        {"gcpu_stack_soft", npy_stack_soft_from(top, (uint32_t)stack), false},
        {"gcpu_win_hi", (uint32_t)(window >> 32), false},
        {"gcpu_stack_top", top, false},          // (an older cubin lacks it, and reads the workspace in an older layout)
    };
    for (auto &x : c) {
        CUdeviceptr p; size_t n;
        if (cuModuleGetGlobal(&p, &n, m, x.name) != CUDA_SUCCESS) { if (x.opt) continue; return false; }
        if (cuMemcpyHtoD(p, &x.v, 4) != CUDA_SUCCESS) return false;
    }
    return true;
}
// The environment of the program's start in its RAM: envp (and an empty auxv behind its NULL) and argv[0].
static inline CUresult npy_env(CUdeviceptr ram, const std::vector<std::string> &env, const char *arg0, CUdeviceptr *envp, CUdeviceptr *argv0) {
    std::string blob; std::vector<uint64_t> p;
    for (auto &e : env) { p.push_back(ram + NPY_ENV_OFF + blob.size()); blob += e; blob.push_back(0); }
    *argv0 = ram + NPY_ENV_OFF + blob.size(); blob += arg0; blob.push_back(0);
    while (blob.size() % 16) blob.push_back(0);
    for (uint64_t x : {0, 6, 4096, 0, 0}) p.push_back(x);              // NULL, AT_PAGESZ, AT_NULL
    *envp = ram + NPY_ENV_OFF + blob.size();
    blob.append((const char *)p.data(), p.size() * 8);
    return NPY_ENV_OFF + blob.size() > NPY_USTACK_LO ? CUDA_ERROR_INVALID_VALUE : cuMemcpyHtoD(ram + NPY_ENV_OFF, blob.data(), blob.size());
}
#undef NPY_TRY
#endif
