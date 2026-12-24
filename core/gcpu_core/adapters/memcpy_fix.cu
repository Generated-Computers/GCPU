#include <cstdio>
#include <cstring>
#include <cstdint>
#include <dlfcn.h>
#include <cuda_runtime.h>
#include <cuda.h>

// Generic device-side copy kernel: replaces captured MEMCPY graph nodes so that
// graphs embedded under conditional nodes are kernel-only (WDDS shim on
// driver 621.01 segfaults instantiating memcpy nodes inside conditional bodies).
// Since v3.1 a host endpoint is possible: the kernel then dereferences the
// pinned buffer's UVA device address directly (slower than DMA but exact, and
// sized for flag/word payloads).
extern "C" __global__ void gcpu_memcpy_node_kernel(char *dst, char *src,
                                                   size_t dstPitch, size_t srcPitch,
                                                   size_t widthBytes, size_t height) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t total = widthBytes * height;
    if (i >= total) return;
    size_t row = i / widthBytes, col = i % widthBytes;
    dst[row * dstPitch + col] = src[row * srcPitch + col];
}

// ---------------------------------------------------------------------------
// v3 (patch-06, converter HOLD closure):
//  (1) EXPLICIT driver binding. Every cuGraph* call goes through a function
//      pointer dlsym'd from the live libcuda.so.1 under an exact symbol name.
//      The old source called unversioned names that cuda.h macro-maps per
//      toolchain era (CUDA 12.8: #define cuGraphAddKernelNode
//      cuGraphAddKernelNode_v2), so linked behavior silently depended on
//      which header compiled the .so. Here the versioned variant is pinned
//      where one exists (AddKernelNode_v2, Get/AddDependencies_v2); the
//      unversioned names are used only where the driver ABI itself has no
//      versioned variant (GetNodes, NodeType, MemcpyNodeGetParams, DestroyNode).
//      A missing symbol is a loud failure (-16), never a silent fallback.
//  (2) NESTED-GRAPH BOUNDARY. The walker enumerates top-level nodes only; a
//      legacy child-graph (CU_GRAPH_NODE_TYPE_GRAPH) or conditional
//      (CU_GRAPH_NODE_TYPE_CONDITIONAL) node can hide MEMCPY nodes inside its
//      body from conversion. Such graphs are now a hard rejection (-17)
//      instead of silently skipping nested content. The engine's adapter
//      graphs are flat (the resident WHILE wrapper is attached AFTER
//      conversion), so -17 on a real capture means unexpected structure and
//      boot fails loudly via common.py's rc<0 contract.
// Negative codes: -1..-15 unchanged from v2; -16 = driver symbol unavailable;
// -17 = nested-graph structure present (kernel-only children not guaranteed).
// -7 = unsupported memcpy request: pitched/multi-row/non-contiguous, a
// PAGEABLE or unmappable host-side endpoint, or a DEVICE endpoint that does
// not live on the current device (cross-GPU D2D needs peer access the
// converter cannot verify).
//  (3) v3.1 PINNED HOST ENDPOINTS (Qwen4 follow-up, maintainer-invited):
//      an H2D/D2H memcpy whose host endpoint is PINNED (registered) host
//      memory now converts. Registration is proven with cuMemHostGetFlags
//      (pageable memory fails it and stays rejected with -7); the kernel-
//      dereferenceable address is CU_POINTER_ATTRIBUTE_DEVICE_POINTER —
//      under UVA that is the host VA itself, and kernels read AND write
//      mapped pinned buffers through it (verified on A4000 native Linux
//      and 3060 WSL2). This is exactly the shape of the 1-byte decode-graph
//      H2D flag copy that blocked Qwen4-35B-A3B from booting with the
//      converter. A kernel copy through pinned host memory is far slower
//      than the DMA engine — acceptable for flag/word payloads, which is
//      all this arm targets; the single-row/contiguous restriction stands.
//      A HOST endpoint is exempt from the device-ordinal check (pinned
//      host memory has no owning GPU); the DEVICE endpoint is still pinned
//      to the current device exactly as before.
// ---------------------------------------------------------------------------
namespace {
struct Drv {
    int (*GetNodes)(CUgraph, CUgraphNode *, size_t *);
    int (*NodeType)(CUgraphNode, CUgraphNodeType *);
    int (*MemcpyGetParams)(CUgraphNode, CUDA_MEMCPY3D *);
    int (*GetDeps)(CUgraphNode, CUgraphNode *, CUgraphEdgeData *, size_t *);
    int (*GetDependents)(CUgraphNode, CUgraphNode *, CUgraphEdgeData *, size_t *);
    int (*AddKernelNode)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, const CUDA_KERNEL_NODE_PARAMS *);
    int (*AddDeps)(CUgraph, const CUgraphNode *, const CUgraphNode *, const CUgraphEdgeData *, size_t);
    int (*DestroyNode)(CUgraphNode);
    int (*PointerGetAttr)(void *, CUpointer_attribute, CUdeviceptr);
    int (*CtxGetDevice)(CUdevice *);
    int (*MemHostGetFlags)(unsigned *, void *);  // driver order: flags OUT first
};
Drv drv = {};
bool drv_ready = false;

bool load_driver() {
    if (drv_ready) return true;
    void *lc = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lc) { fprintf(stderr, "convert: dlopen libcuda.so.1 failed: %s\n", dlerror()); return false; }
    bool ok = true;
    const char *bad = nullptr;
    auto bind = [&](void **dst, const char *name) {
        if (!ok) return;
        void *slot = dlsym(lc, name);
        if (!slot) { bad = name; ok = false; }
        *dst = slot;
    };
    bind((void **)&drv.GetNodes, "cuGraphGetNodes");
    bind((void **)&drv.NodeType, "cuGraphNodeGetType");
    bind((void **)&drv.MemcpyGetParams, "cuGraphMemcpyNodeGetParams");
    bind((void **)&drv.GetDeps, "cuGraphNodeGetDependencies_v2");
    bind((void **)&drv.GetDependents, "cuGraphNodeGetDependentNodes_v2");
    bind((void **)&drv.AddKernelNode, "cuGraphAddKernelNode_v2");
    bind((void **)&drv.AddDeps, "cuGraphAddDependencies_v2");
    bind((void **)&drv.DestroyNode, "cuGraphDestroyNode");
    bind((void **)&drv.PointerGetAttr, "cuPointerGetAttribute");
    bind((void **)&drv.CtxGetDevice, "cuCtxGetDevice");
    bind((void **)&drv.MemHostGetFlags, "cuMemHostGetFlags");
    if (!ok) { fprintf(stderr, "convert: live libcuda missing symbol %s\n", bad); return false; }
    drv_ready = true;  // handle intentionally never dlclosed
    return true;
}
}  // namespace

// v2+ returns a conversion count on success and a negative code on any failure.
// The caller must discard a partially rewritten graph after any error; -16/-17
// leave the graph wholly untouched (rejections happen before any mutation).
extern "C" int convert_memcpy_nodes_v2(void *gh, int dump) {
    if (!load_driver()) return -16;
    CUgraph graph = (CUgraph)gh;
    size_t n = 0;
    if (drv.GetNodes(graph, nullptr, &n) != CUDA_SUCCESS) return -1;
    if (n == 0) return 0;
    if (n > 4096) return -2;
    CUgraphNode buf[4096];
    size_t m = n;
    if (drv.GetNodes(graph, buf, &m) != CUDA_SUCCESS || m != n) return -3;

    // Boundary scan FIRST: reject nested structures before touching anything,
    // so a rejected graph is left whole for the caller to discard.
    for (size_t i = 0; i < m; ++i) {
        CUgraphNodeType t;
        if (drv.NodeType(buf[i], &t) != CUDA_SUCCESS) return -5;
        if (t == CU_GRAPH_NODE_TYPE_GRAPH || t == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
            fprintf(stderr, "convert: nested graph node %zu (type %d): walker cannot see inside; rejecting\n",
                    i, (int)t);
            return -17;
        }
    }

    cudaFunction_t fn = nullptr;
    if (cudaGetFuncBySymbol(&fn, (const void *)gcpu_memcpy_node_kernel) != cudaSuccess || !fn)
        return -4;
    int converted = 0;
    for (size_t i = 0; i < m; ++i) {
        CUgraphNodeType t;
        if (drv.NodeType(buf[i], &t) != CUDA_SUCCESS) return -5;
        if (t != CU_GRAPH_NODE_TYPE_MEMCPY) continue;  // MEMSET/HOST/etc. pass through
        CUDA_MEMCPY3D p = {};
        if (drv.MemcpyGetParams(buf[i], &p) != CUDA_SUCCESS) return -6;
        // This kernel accepts only contiguous, zero-offset, single-row copies.
        if (!p.WidthInBytes || p.Height != 1 || p.Depth != 1 ||
            p.srcXInBytes || p.dstXInBytes || p.srcY || p.dstY || p.srcZ || p.dstZ) {
            fprintf(stderr, "Unsupported memcpy at graph node %zu (w=%zu h=%zu d=%zu)\n",
                    i, p.WidthInBytes, p.Height, p.Depth);
            return -7;
        }
        // Resolve every endpoint to an address the kernel can dereference.
        //  - DEVICE endpoint: already a device address; it must belong to the
        //    CURRENT device. A captured cross-GPU D2D copy looks exactly like
        //    a supported one here, but replaying the kernel copy only works
        //    with peer access — something the converter cannot observe.
        //  - HOST endpoint (v3.1): supported only if PINNED. cuMemHostGetFlags
        //    proves registration (pageable host memory fails it and stays
        //    rejected); the device address is CU_POINTER_ATTRIBUTE_DEVICE_POINTER.
        //    Pinned host memory has no owning GPU, so it is exempt from the
        //    ordinal check below.
        CUdeviceptr srcAddr = 0, dstAddr = 0;
        bool srcHost = false, dstHost = false;
        auto pinned_host_addr = [&](CUdeviceptr base, CUdeviceptr *out) -> bool {
            unsigned flags = 0;
            if (drv.MemHostGetFlags(&flags, (void *)(uintptr_t)base) != CUDA_SUCCESS) return false;
            if (drv.PointerGetAttr((void *)out, CU_POINTER_ATTRIBUTE_DEVICE_POINTER, base) != CUDA_SUCCESS || !*out)
                return false;
            return true;
        };
        if (p.srcMemoryType == CU_MEMORYTYPE_HOST) {
            srcHost = true;
            if (!pinned_host_addr((CUdeviceptr)(uintptr_t)p.srcHost, &srcAddr)) {
                fprintf(stderr, "convert: memcpy at graph node %zu has a pageable or unmappable host src endpoint; only pinned (cudaHostAlloc / cudaHostRegister) host memory is supported\n", i);
                return -7;
            }
        } else if (p.srcMemoryType == CU_MEMORYTYPE_DEVICE) {
            srcAddr = p.srcDevice;
        } else {
            fprintf(stderr, "convert: memcpy at graph node %zu has an unsupported src memory type %d\n", i, (int)p.srcMemoryType);
            return -7;
        }
        if (p.dstMemoryType == CU_MEMORYTYPE_HOST) {
            dstHost = true;
            if (!pinned_host_addr((CUdeviceptr)(uintptr_t)p.dstHost, &dstAddr)) {
                fprintf(stderr, "convert: memcpy at graph node %zu has a pageable or unmappable host dst endpoint; only pinned (cudaHostAlloc / cudaHostRegister) host memory is supported\n", i);
                return -7;
            }
        } else if (p.dstMemoryType == CU_MEMORYTYPE_DEVICE) {
            dstAddr = p.dstDevice;
        } else {
            fprintf(stderr, "convert: memcpy at graph node %zu has an unsupported dst memory type %d\n", i, (int)p.dstMemoryType);
            return -7;
        }
        if (!srcHost || !dstHost) {
            CUdevice cur = -1;
            if (drv.CtxGetDevice(&cur) != CUDA_SUCCESS || cur < 0) {
                fprintf(stderr, "convert: cuCtxGetDevice failed at graph node %zu\n", i);
                return -7;
            }
            if (!srcHost) {
                CUdevice sdev = -1;
                if (drv.PointerGetAttr(&sdev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, srcAddr) != CUDA_SUCCESS) {
                    fprintf(stderr, "convert: memcpy at graph node %zu has a src endpoint with no owning device\n", i);
                    return -7;
                }
                if (sdev != cur) {
                    fprintf(stderr, "convert: memcpy at graph node %zu has its src on device %d (current device %d); D2D copies must be peer-accessible, unsupported\n",
                            i, (int)sdev, (int)cur);
                    return -7;
                }
            }
            if (!dstHost) {
                CUdevice ddev = -1;
                if (drv.PointerGetAttr(&ddev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, dstAddr) != CUDA_SUCCESS) {
                    fprintf(stderr, "convert: memcpy at graph node %zu has a dst endpoint with no owning device\n", i);
                    return -7;
                }
                if (ddev != cur) {
                    fprintf(stderr, "convert: memcpy at graph node %zu has its dst on device %d (current device %d); D2D copies must be peer-accessible, unsupported\n",
                            i, (int)ddev, (int)cur);
                    return -7;
                }
            }
        }
        size_t nd = 0, nn = 0;
        if (drv.GetDeps(buf[i], nullptr, nullptr, &nd) != CUDA_SUCCESS ||
            drv.GetDependents(buf[i], nullptr, nullptr, &nn) != CUDA_SUCCESS) return -8;
        if (nd > 64 || nn > 64) return -9;
        CUgraphNode deps[64], depsn[64];
        size_t in_count = nd, out_count = nn;
        if (nd && (drv.GetDeps(buf[i], deps, nullptr, &in_count) != CUDA_SUCCESS ||
                   in_count != nd)) return -10;
        if (nn && (drv.GetDependents(buf[i], depsn, nullptr, &out_count) != CUDA_SUCCESS ||
                   out_count != nn)) return -11;

        // cuGraphAddKernelNode_v2 copies the argument array and values during the call.
        // srcAddr/dstAddr: kernel-dereferenceable addresses for BOTH endpoints
        // (for a pinned HOST endpoint this is its UVA device address, not the
        // raw memcpy param).
        void *argv[] = {&dstAddr, &srcAddr, &p.dstPitch, &p.srcPitch,
                        &p.WidthInBytes, &p.Height};
        CUDA_KERNEL_NODE_PARAMS kp = {};
        kp.func = (CUfunction)fn;
        const size_t blocks = 1 + (p.WidthInBytes - 1) / 256;
        if (blocks > 0x7fffffffU) return -12;
        kp.gridDimX = (unsigned)blocks;
        kp.gridDimY = 1; kp.gridDimZ = 1;
        kp.blockDimX = 256; kp.blockDimY = 1; kp.blockDimZ = 1;
        kp.kernelParams = argv;
        CUgraphNode newn = nullptr;
        if (drv.AddKernelNode(&newn, graph, nd ? deps : nullptr, nd, &kp) != CUDA_SUCCESS)
            return -13;
        for (size_t j = 0; j < nn; ++j)
            if (drv.AddDeps(graph, &newn, &depsn[j], nullptr, 1) != CUDA_SUCCESS)
                return -14;
        if (drv.DestroyNode(buf[i]) != CUDA_SUCCESS) return -15;
        ++converted;
    }
    if (dump || converted) {
        printf("  converted %d memcpy nodes (failed=0)\n", converted);
        fflush(stdout);
    }
    return converted;
}
