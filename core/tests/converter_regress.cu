// Ground-truth regression for convert_memcpy_nodes_v2 (R9 qualification item 4,
// closes the converter-vs-ground-truth gap behind the 0c49abf HOLD on WSL lanes).
// Builds REAL captured CUDA graphs containing MEMCPY nodes on the live device,
// runs the EXACT memcpy_fix.so the engine dlopens, replays the converted graph
// and byte-compares against the known payload; plus rejection (negative) cases
// and the caller contract (discard on rc<0).
// v2 (patch-06): adds S0 (converter's pinned driver symbols exist on the live
// libcuda), P3 (MEMSET nodes pass through untouched), N3 (conditional-node
// graphs rejected -17), N4 (legacy child-graph nodes rejected -17).
// v2.1: N1 params were OUT-OF-BOUNDS (srcPitch*Height=2 MiB read from the 1 MiB
// dS1; dst extent 2 MiB+512 over the 2 MiB dPitched) -> the driver's extent
// validation returned INVALID_VALUE, which was misattributed to WDDS. Fixed to
// an in-bounds 4-row pitched copy so the explicit node constructs natively.
// v2.2: N5_cross_device_rejected — a captured D2D copy whose endpoints live on
// two different GPUs must be rejected (-7). Reports N/A (not counted) on
// single-GPU hosts, where the arm's structure cannot exist by construction.
// v2.3 (converter v3.1, pinned host endpoints): P4_pinned_h2d and P5_pinned_d2h
// convert and replay byte-exact (the kernel reads/writes the pinned buffer via
// its UVA device address); N2 keeps PAGEABLE host copies rejected with -7.
// S0 additionally pins cuMemHostGetFlags.
// Build: nvcc -O2 -std=c++17 -arch=$ARCH converter_regress.cu -o converter_regress -lcuda -ldl
// Run:   ./converter_regress /abs/path/memcpy_fix.so
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <cuda.h>
#include <cuda_runtime.h>

typedef int (*conv_t)(void *, int);
static conv_t CONV = nullptr;
static int fails = 0, passes = 0, skips = 0, not_applicable = 0;

static void row(const char *test, const char *verdict, long long extra) {
    printf("{\"test\":\"%s\",\"verdict\":\"%s\",\"rc\":%lld}\n", test, verdict, extra);
    fflush(stdout);
    if (!strcmp(verdict, "PASS")) passes++;
    else if (!strcmp(verdict, "SKIP")) skips++;
    else if (!strcmp(verdict, "NA")) not_applicable++;  // structure impossible on this host
    else fails++;
}

static const size_t N = 1u << 20;
static unsigned char *host_src = nullptr;

// Build a captured graph issuing fn() on the capture stream.
static cudaGraph_t capture(void (*fn)(cudaStream_t)) {
    cudaStream_t s;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { cudaStreamDestroy(s); return nullptr; }
    fn(s);
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(s, &g) != cudaSuccess) g = nullptr;
    cudaStreamDestroy(s);
    return g;
}

static cudaError_t replay(cudaGraph_t g) {
    cudaGraphExec_t ge = nullptr;
    cudaError_t e = cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    if (e != cudaSuccess) return e;
    e = cudaGraphLaunch(ge, 0);
    if (e != cudaSuccess) { cudaGraphExecDestroy(ge); return e; }
    e = cudaDeviceSynchronize();
    cudaGraphExecDestroy(ge);
    return e;
}

// --- graph bodies ---
static unsigned char *dA, *dB, *dS1, *dS2, *dPitched, *dBeeF;
static void twoCopies(cudaStream_t s) {
    cudaMemcpyAsync(dA, dS1, N, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(dB, dS2, N, cudaMemcpyDeviceToDevice, s);
}
static void hostToDev(cudaStream_t s) {
    cudaMemcpyAsync(dA, host_src, 4096, cudaMemcpyHostToDevice, s);
}
static void memsetPlusCopy(cudaStream_t s) {
    cudaMemsetAsync(dBeeF, 0xAB, 4096, s);
    cudaMemcpyAsync(dB, dS2, N, cudaMemcpyDeviceToDevice, s);
}
static unsigned char *dX0 = nullptr, *dY1 = nullptr;  // N5: endpoints on two GPUs
static void crossDevCopy(cudaStream_t s) {
    cudaMemcpyAsync(dY1, dX0, 4096, cudaMemcpyDeviceToDevice, s);
}
static void emptyBody(cudaStream_t) {}

// Pinned-host endpoints (converter v3.1): pPinH2D is filled by the HOST and
// read by the converted kernel (H2D); pPinD2H is written by the converted
// kernel and verified by the HOST (D2H). Together they prove the kernel
// dereferences the pinned buffer's UVA device address in both directions.
static unsigned char *pPinH2D = nullptr, *pPinD2H = nullptr;
static void pinnedH2D(cudaStream_t s) { cudaMemcpyAsync(dA, pPinH2D, 4096, cudaMemcpyHostToDevice, s); }
static void pinnedD2H(cudaStream_t s) { cudaMemcpyAsync(pPinD2H, dS1, 4096, cudaMemcpyDeviceToHost, s); }

// Live libcuda (never the nvcc link-time stub) for direct driver construction.
static void *LC = nullptr;
template <typename T>
static T sym(const char *name) { return LC ? (T)dlsym(LC, name) : nullptr; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s /abs/memcpy_fix.so\n", argv[0]); return 2; }
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { printf("{\"test\":\"loader\",\"verdict\":\"FAIL\",\"rc\":%lld}\n", (long long)-1);
              fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    CONV = (conv_t)dlsym(h, "convert_memcpy_nodes_v2");
    if (!CONV) { printf("{\"test\":\"loader\",\"verdict\":\"FAIL_no_v2_symbol\",\"rc\":%lld}\n", (long long)-1); return 1; }
    row("loader", "PASS", 0);

    LC = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!LC) { printf("{\"test\":\"live_libcuda\",\"verdict\":\"FAIL\",\"rc\":-1}\n"); return 1; }
    row("live_libcuda", "PASS", 0);

    // S0: every symbol the v3 converter pins by name must exist on this driver,
    // otherwise the converter would fail -16 at first call.
    {
        const char *pinned[] = {"cuGraphGetNodes", "cuGraphNodeGetType", "cuGraphMemcpyNodeGetParams",
                                "cuGraphNodeGetDependencies_v2", "cuGraphNodeGetDependentNodes_v2",
                                "cuGraphAddKernelNode_v2", "cuGraphAddDependencies_v2", "cuGraphDestroyNode",
                                "cuPointerGetAttribute", "cuCtxGetDevice", "cuMemHostGetFlags"};
        int missing = 0;
        for (const char *nm : pinned)
            if (!dlsym(LC, nm)) { fprintf(stderr, "S0 missing: %s\n", nm); missing++; }
        row("S0_pinned_symbols", missing ? "FAIL" : "PASS", missing);
    }

    if (cudaSetDevice(0) != cudaSuccess || cudaFree(0) != cudaSuccess) {
        printf("{\"test\":\"cuda_init\",\"verdict\":\"FAIL\",\"rc\":-1}\n"); return 1; }

    host_src = (unsigned char *)malloc(N);
    unsigned long long x = 0xC0FFEEULL;
    for (size_t i = 0; i < N; ++i) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; host_src[i] = (unsigned char)(x >> 33); }
    if (cudaMalloc(&dA, N) || cudaMalloc(&dB, N) || cudaMalloc(&dS1, N) || cudaMalloc(&dS2, N) || cudaMalloc(&dPitched, 2 * N) || cudaMalloc(&dBeeF, 4096)) {
        printf("{\"test\":\"cuda_malloc\",\"verdict\":\"FAIL\",\"rc\":-1}\n"); return 1; }
    cudaMemcpy(dS1, host_src, N, cudaMemcpyHostToDevice);
    for (size_t i = 0; i < N; ++i) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; host_src[i] = (unsigned char)(x >> 33); }
    cudaMemcpy(dS2, host_src, N, cudaMemcpyHostToDevice);
    cudaMemset(dA, 0, N); cudaMemset(dB, 0, N); cudaMemset(dBeeF, 0, 4096);

    // Pinned host buffers for P4/P5 (default flags: UVA-mapped on all lanes).
    if (cudaHostAlloc((void **)&pPinH2D, 4096, cudaHostAllocDefault) != cudaSuccess) pPinH2D = nullptr;
    if (cudaHostAlloc((void **)&pPinD2H, 4096, cudaHostAllocDefault) != cudaSuccess) pPinD2H = nullptr;
    if (pPinH2D) { unsigned long long xp = 0xBADC0DEULL; for (int i = 0; i < 4096; ++i) { xp = xp * 6364136223846793005ULL + 1442695040888963407ULL; pPinH2D[i] = (unsigned char)(xp >> 33); } }

    CUcontext cur = nullptr;
    if (auto pCtxGet = sym<int (*)(CUcontext *)>("cuCtxGetCurrent")) pCtxGet(&cur);

    // E0: empty graph converts to 0 (no-op contract)
    {
        cudaGraph_t g = capture(emptyBody);
        int rc = g ? CONV((void *)g, 0) : -100;
        row("E0_empty_graph", rc == 0 ? "PASS" : "FAIL", rc);
        if (g) cudaGraphDestroy(g);
    }

    // P1: positive — two captured D2D memcpy nodes -> converted=2, replay byte-parity
    {
        cudaGraph_t g = capture(twoCopies);
        if (!g) { row("P1_capture", "FAIL", -1); }
        else {
            int rc = CONV((void *)g, 0);
            if (rc != 2) { row("P1_convert_count", "FAIL", rc); cudaGraphDestroy(g); }
            else {
                cudaError_t e = replay(g);
                if (e != cudaSuccess) { row("P1_replay_converted", "FAIL", (long long)e); cudaGraphDestroy(g); }
                else {
                    // byte-parity: fetched dst contents must equal the fetched src contents
                    unsigned char *h1 = (unsigned char *)malloc(N);
                    unsigned char *h2 = (unsigned char *)malloc(N);
                    cudaMemcpy(h1, dS1, N, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h2, dA, N, cudaMemcpyDeviceToHost);
                    bool parityA = memcmp(h1, h2, N) == 0;
                    cudaMemcpy(h1, dS2, N, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h2, dB, N, cudaMemcpyDeviceToHost);
                    bool parityB = memcmp(h1, h2, N) == 0;
                    free(h1); free(h2);
                    row("P1_convert_count", "PASS", rc);
                    row("P1_replay_converted", "PASS", 0);
                    row("P1_byte_parity_A", parityA ? "PASS" : "FAIL", 0);
                    row("P1_byte_parity_B", parityB ? "PASS" : "FAIL", 0);
                    // P2: idempotence — no memcpy nodes remain
                    row("P2_reconvert_idempotent", CONV((void *)g, 0) == 0 ? "PASS" : "FAIL", 0);
                    cudaGraphDestroy(g);
                }
            }
        }
    }

    // P3: mixed MEMSET+MEMCPY graph — MEMSET node must pass through untouched,
    // only the memcpy converts; replay must produce BOTH effects.
    {
        cudaGraph_t g = capture(memsetPlusCopy);
        if (!g) row("P3_capture", "FAIL", -1);
        else {
            int rc = CONV((void *)g, 0);
            if (rc != 1) { row("P3_convert_count", "FAIL", rc); cudaGraphDestroy(g); }
            else {
                // Poison the copy destination OUTSIDE the capture before replay:
                // without this, the byte-parity check below can pass vacuously
                // (P1 already leaves dB == dS2, so a no-op memcpy would go unnoticed).
                cudaMemset(dB, 0x5A, N);
                cudaError_t e = replay(g);
                unsigned char hb[4096];
                bool ok = (e == cudaSuccess);
                cudaMemcpy(hb, dBeeF, 4096, cudaMemcpyDeviceToHost);
                for (int i = 0; i < 4096 && ok; ++i) if (hb[i] != 0xAB) ok = false;
                row("P3_convert_count", "PASS", rc);
                row("P3_replay_mixed", ok ? "PASS" : "FAIL", (long long)e);
                unsigned char *h1 = (unsigned char *)malloc(N);
                unsigned char *h2 = (unsigned char *)malloc(N);
                cudaMemcpy(h1, dS2, N, cudaMemcpyDeviceToHost);
                cudaMemcpy(h2, dB, N, cudaMemcpyDeviceToHost);
                row("P3_byte_parity_after_memset", memcmp(h1, h2, N) == 0 ? "PASS" : "FAIL", 0);
                free(h1); free(h2);
                cudaGraphDestroy(g);
            }
        }
    }

    // P4: positive (v3.1) — pinned-host H2D inside a captured graph converts
    // (count=1) and replays byte-exact: the converted kernel READS the pinned
    // buffer through its UVA device address. Poison the device destination
    // OUTSIDE the capture before replay so a no-op cannot pass vacuously.
    if (!pPinH2D) row("P4_pinned_h2d_converted", "FAIL", -999);
    else {
        cudaGraph_t g = capture(pinnedH2D);
        if (!g) row("P4_pinned_h2d_converted", "FAIL", -1);
        else {
            int rc = CONV((void *)g, 0);
            if (rc != 1) { row("P4_pinned_h2d_converted", "FAIL", rc); cudaGraphDestroy(g); }
            else {
                row("P4_pinned_h2d_converted", "PASS", rc);
                cudaMemset(dA, 0x5A, 4096);
                cudaError_t e = replay(g);
                unsigned char *hb = (unsigned char *)malloc(4096);
                cudaMemcpy(hb, dA, 4096, cudaMemcpyDeviceToHost);
                bool ok = (e == cudaSuccess) && memcmp(hb, pPinH2D, 4096) == 0;
                row("P4_pinned_h2d_parity", ok ? "PASS" : "FAIL", (long long)e);
                free(hb); cudaGraphDestroy(g);
            }
        }
    }

    // P5: positive (v3.1) — pinned-host D2H: the converted kernel WRITES the
    // pinned buffer. Poison the pinned host buffer OUTSIDE the capture before
    // replay; after replay it must equal the freshly fetched dS1 contents.
    if (!pPinD2H) row("P5_pinned_d2h_converted", "FAIL", -999);
    else {
        cudaGraph_t g = capture(pinnedD2H);
        if (!g) row("P5_pinned_d2h_converted", "FAIL", -1);
        else {
            int rc = CONV((void *)g, 0);
            if (rc != 1) { row("P5_pinned_d2h_converted", "FAIL", rc); cudaGraphDestroy(g); }
            else {
                row("P5_pinned_d2h_converted", "PASS", rc);
                memset(pPinD2H, 0x33, 4096);
                cudaError_t e = replay(g);
                unsigned char *hs = (unsigned char *)malloc(4096);
                cudaMemcpy(hs, dS1, 4096, cudaMemcpyDeviceToHost);
                bool ok = (e == cudaSuccess) && memcmp(pPinD2H, hs, 4096) == 0;
                row("P5_pinned_d2h_parity", ok ? "PASS" : "FAIL", (long long)e);
                free(hs); cudaGraphDestroy(g);
            }
        }
    }

    // N1: negative — pitched 2D copy (Height>1) must be rejected (-7) and the
    // graph discarded by the caller (contract: never instantiate). Built with an
    // EXPLICIT cuGraphAddMemcpyNode: under WSL (WDDS) the driver rejects node
    // construction outright -> SKIP (rc 1xx/2xx says which call); native
    // drivers (X99) construct it and the -7 path runs for real.
    {
        auto pCreate = sym<int (*)(CUgraph *, unsigned)>("cuGraphCreate");
        auto pAdd = sym<int (*)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, const CUDA_MEMCPY3D *, CUcontext)>("cuGraphAddMemcpyNode");
        auto pDestroy = sym<int (*)(CUgraph)>("cuGraphDestroy");
        CUgraph dg = nullptr; CUgraphNode dn = nullptr;
        CUDA_MEMCPY3D pp = {};
        pp.srcMemoryType = CU_MEMORYTYPE_DEVICE; pp.srcDevice = (CUdeviceptr)dS1; pp.srcPitch = N / 4;
        pp.dstMemoryType = CU_MEMORYTYPE_DEVICE; pp.dstDevice = (CUdeviceptr)dPitched; pp.dstPitch = N / 4 + 64;
        pp.WidthInBytes = N / 4; pp.Height = 4; pp.Depth = 1; // in-bounds: src 1 MiB, dst <2 MiB
        int r1 = pCreate ? pCreate(&dg, 0) : -1;
        int r2 = (r1 == 0 && pAdd) ? pAdd(&dn, dg, nullptr, 0, &pp, cur) : -1;
        if (r1 != 0 || r2 != 0) {
            row("N1_pitched_rejected", "SKIP", r1 != 0 ? 100 + r1 : 200 + r2);
            if (dg && pDestroy) pDestroy(dg);
        }
        else {
            int rc = CONV((void *)dg, 0);
            row("N1_pitched_rejected", rc == -7 ? "PASS" : "FAIL", rc);
            if (pDestroy && pDestroy(dg) == 0) row("N1_graph_discarded", "PASS", 0);
            else row("N1_graph_discarded", "FAIL", -1);
        }
    }

    // N2: negative — a PAGEABLE host-side memcpy node must still be rejected
    // (-7): only PINNED host endpoints convert (v3.1). host_src is malloc'd.
    {
        cudaGraph_t g = capture(hostToDev);
        if (!g) row("N2_capture", "FAIL", -1);
        else {
            int rc = CONV((void *)g, 0);
            row("N2_host_copy_rejected", rc == -7 ? "PASS" : "FAIL", rc);
            cudaGraphDestroy(g);
        }
    }

    // N3: negative — a conditional node (body contains memcpys the walker cannot
    // see) must be rejected (-17) before any mutation. Construction via
    // cuGraphConditionalHandleCreate + cuGraphAddNode; SKIP if the shim rejects.
    {
        auto pCreate = sym<int (*)(CUgraph *, unsigned)>("cuGraphCreate");
        auto pDestroy = sym<int (*)(CUgraph)>("cuGraphDestroy");
        auto pCondCreate = sym<int (*)(CUgraphConditionalHandle *, CUgraph, CUcontext, unsigned, unsigned)>("cuGraphConditionalHandleCreate");
        auto pAddNode = sym<int (*)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, CUgraphNodeParams *)>("cuGraphAddNode");
        // CUDA 12.8 form: body graph(s) are CUDA-OWNED OUTPUTS (phGraph_out)
        // allocated at node creation; an empty body already proves the point —
        // the walker cannot see inside the conditional either way.
        CUgraph dg = nullptr; CUgraphConditionalHandle ch = 0; CUgraphNode node = nullptr;
        CUgraph bodies[2] = {nullptr, nullptr};
        int r1 = pCreate ? pCreate(&dg, 0) : -1;
        int r2 = (r1 == 0 && pCondCreate) ? pCondCreate(&ch, dg, cur, 1, 0) : -1;
        CUgraphNodeParams np = {};
        np.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
        np.conditional.handle = ch;
        np.conditional.type = CU_GRAPH_COND_TYPE_WHILE;
        np.conditional.size = 1;
        np.conditional.phGraph_out = bodies;
        np.conditional.ctx = cur;
        int r3 = (r1 == 0 && r2 == 0 && pAddNode) ? pAddNode(&node, dg, nullptr, 0, &np) : -1;
        if (r1 != 0 || r2 != 0 || r3 != 0)
            row("N3_conditional_rejected", "SKIP", r1 != 0 ? 400 + r1 : (r2 != 0 ? 500 + r2 : 600 + r3));
        else {
            int rc = CONV((void *)dg, 0);
            row("N3_conditional_rejected", rc == -17 ? "PASS" : "FAIL", rc);
            if (pDestroy) pDestroy(dg);
        }
    }

    // N4: negative — a legacy child-graph node (cuGraphAddChildGraphNode embeds
    // a whole graph whose memcpys the walker cannot see) must be rejected (-17).
    {
        auto pCreate = sym<int (*)(CUgraph *, unsigned)>("cuGraphCreate");
        auto pDestroy = sym<int (*)(CUgraph)>("cuGraphDestroy");
        auto pAddChild = sym<int (*)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t, CUgraph)>("cuGraphAddChildGraphNode");
        cudaGraph_t innerG = capture(twoCopies);
        CUgraph dg = nullptr; CUgraphNode cn = nullptr;
        int r1 = pCreate ? pCreate(&dg, 0) : -1;
        int r2 = (r1 == 0 && pAddChild && innerG) ? pAddChild(&cn, dg, nullptr, 0, (CUgraph)innerG) : -1;
        if (!innerG) row("N4_child_graph_rejected", "SKIP", 700);
        else if (r1 != 0 || r2 != 0)
            row("N4_child_graph_rejected", "SKIP", r1 != 0 ? 800 + r1 : 900 + r2);
        else {
            int rc = CONV((void *)dg, 0);
            row("N4_child_graph_rejected", rc == -17 ? "PASS" : "FAIL", rc);
            if (pDestroy) pDestroy(dg);
            cudaGraphDestroy(innerG);
        }
    }

    // N5: negative — a captured D2D copy whose endpoints live on two different
    // GPUs must be rejected (-7): the converted kernel copy only replays with
    // peer access, which the converter cannot verify. The converter checks
    // CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL against cuCtxGetDevice. On
    // single-GPU hosts this structure cannot exist by construction — the arm
    // reports NA (loudly, not counted) rather than silently passing.
    {
        int ndev = 0;
        cudaGetDeviceCount(&ndev);
        if (ndev < 2) {
            row("N5_cross_device_rejected", "NA", ndev);
        } else {
            cudaSetDevice(0);
            if (cudaMalloc(&dX0, 4096) != cudaSuccess) dX0 = nullptr;
            cudaSetDevice(1);
            if (cudaMalloc(&dY1, 4096) != cudaSuccess) dY1 = nullptr;
            cudaSetDevice(0);
            if (!dX0 || !dY1) {
                row("N5_cross_device_rejected", "FAIL", -1);  // allocation failure is a harness failure
            } else {
                cudaGraph_t g = capture(crossDevCopy);
                if (!g) row("N5_cross_device_rejected", "SKIP", 300);  // capture refused here
                else {
                    int rc = CONV((void *)g, 0);
                    row("N5_cross_device_rejected", rc == -7 ? "PASS" : "FAIL", rc);
                    cudaGraphDestroy(g);
                }
                cudaSetDevice(0); if (dX0) cudaFree(dX0);
                cudaSetDevice(1); if (dY1) cudaFree(dY1);
                cudaSetDevice(0);
            }
        }
    }

    printf("CONVERT_REGRESS %d/%d PASS, %d skipped, %d n/a\n",
           passes, passes + fails + skips, skips, not_applicable);
    // Every counted check in this battery is required (SKIP arms are node
    // construction failures on N1/N3/N4/N5, not optional platforms; NA means
    // the structure cannot exist on this host, e.g. N5 on a single-GPU box):
    // a skipped check means the qualification battery did not actually
    // exercise that rejection, so exit nonzero rather than report a clean pass.
    return (fails || skips) ? 1 : 0;
}
