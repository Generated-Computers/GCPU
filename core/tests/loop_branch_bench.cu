// Do graphs that never run slow down the one that does? gcpu's loop is WHILE { tick ; SWITCH(sel) { graph 0 |
// graph 1 | ... } } with every model graph a child-graph node in one branch. On B300, decoding got ~190 us slower
// per step once the loop held two or more mixed (prefill) graphs, although decode steps never run them.
//
// Here branch 0 is a chain of NK small PDL kernels (like a decode step); M more branches hold graphs of one
// variant and are never selected. Per loop iteration time (globaltimer in the tick kernel), for M = 0..64:
//   plain    chain of NK PDL kernels, same kernel as branch 0
//   bigsmem  same chain, kernels with 200 KB dynamic shared memory (a different shared-memory carveout)
//   memset   chain + a captured cudaMemsetAsync
//   memcpy   chain + a captured device-to-device cudaMemcpyAsync
//   fork     chain whose middle forks to a second stream and joins (event nodes, two parallel paths)
//   cluster  chain of kernels launched with 2-CTA clusters
//   funcs    chain of 32 distinct kernel functions (templates)
// Modes: switch (one SWITCH node, gcpu's default) and if (one IF node per graph, GCPU_GRAPH_SWITCH=0).
// B300, 2026-12-28: switch 277-290 us for every variant and M (the chain launched from the host: 268.5 us); if: the
// graphs that never run add 13 us to 1.8 ms per iteration (docs/B300_RESULTS.md).
// nvcc -O2 -std=c++17 -arch=sm_103 -o /tmp/loop_branch_bench core/tests/loop_branch_bench.cu && /tmp/loop_branch_bench [variants] [Ms]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e)); exit(1); } } while (0)
#if CUDART_VERSION >= 13000
#define ADD_NODE(n, g, d, nd, p) cudaGraphAddNode((n), (g), (d), nullptr, (nd), (p))
#else
#define ADD_NODE(n, g, d, nd, p) cudaGraphAddNode((n), (g), (d), (nd), (p))
#endif

static const int NK = 300, N = 4096, WORK = 16, ITER = 400;

template <int K> __global__ void step(float *x, int n, int iters) {
    extern __shared__ float sm[];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.f;
    for (int k = 0; k < iters; ++k) v = v * 0.9999f + 1e-6f * (K + 1);
    asm volatile("griddepcontrol.launch_dependents;");
    if (i < n) x[i] = v;
    (void)sm;
}

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
struct Tick { unsigned long long t0, t1; int cnt; };
__global__ void tick(Tick *T, cudaGraphConditionalHandle loop_h, cudaGraphConditionalHandle sel_h, int use_sel,
                     cudaGraphConditionalHandle if0) {
    const int c = ++T->cnt;
    if (c == 2) T->t0 = gtimer();               // iteration 1 warms up
    if (c == ITER + 1) T->t1 = gtimer();
    if (use_sel) cudaGraphSetConditional(sel_h, 0);
    else cudaGraphSetConditional(if0, 1);
    if (c > ITER) cudaGraphSetConditional(loop_h, 0);
}

typedef void (*KFn)(float *, int, int);
static KFn kfn(int k) {
    static KFn t[32] = {step<0>, step<1>, step<2>, step<3>, step<4>, step<5>, step<6>, step<7>, step<8>, step<9>,
                        step<10>, step<11>, step<12>, step<13>, step<14>, step<15>, step<16>, step<17>, step<18>,
                        step<19>, step<20>, step<21>, step<22>, step<23>, step<24>, step<25>, step<26>, step<27>,
                        step<28>, step<29>, step<30>, step<31>};
    return t[k & 31];
}

static void launch(cudaStream_t s, float *x, KFn f, size_t smem, int cluster) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N / 256); cfg.blockDim = dim3(256); cfg.stream = s; cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[2]; int na = 0;
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1; ++na;
    if (cluster) { at[na].id = cudaLaunchAttributeClusterDimension; at[na].val.clusterDim.x = cluster;
                   at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1; ++na; }
    cfg.attrs = at; cfg.numAttrs = na;
    int n = N, w = WORK;
    void *args[] = {&x, &n, &w};
    CK(cudaLaunchKernelExC(&cfg, (const void *)f, args));
}

static cudaGraph_t capture(const std::string &v, float *x, float *y, cudaStream_t s, cudaStream_t s2) {
    cudaEvent_t e1, e2; CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&e2, cudaEventDisableTiming));
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    const size_t smem = v == "bigsmem" ? 200 * 1024 : 0;
    const int cl = v == "cluster" ? 2 : 0;
    if (v == "memset") CK(cudaMemsetAsync(y, 0, 1 << 20, s));
    if (v == "memcpy") CK(cudaMemcpyAsync(y, y + (1 << 18), 1 << 20, cudaMemcpyDeviceToDevice, s));
    for (int k = 0; k < NK; ++k) {
        if (v == "fork" && k == NK / 2) {
            CK(cudaEventRecord(e1, s)); CK(cudaStreamWaitEvent(s2, e1, 0));
            launch(s2, y, kfn(0), 0, 0);
            CK(cudaEventRecord(e2, s2));
        }
        if (v == "fork" && k == NK / 2 + 4) CK(cudaStreamWaitEvent(s, e2, 0));
        launch(s, x, kfn(v == "funcs" ? k : 0), smem, cl);
    }
    cudaGraph_t g; CK(cudaStreamEndCapture(s, &g));
    return g;
}

// WHILE { tick ; SWITCH or IFs } with branch 0 = g0 and M extra graphs; returns us per iteration
static double run(cudaGraph_t g0, const std::vector<cudaGraph_t> &extra, bool sw, Tick *T, cudaStream_t s) {
    cudaGraph_t G; CK(cudaGraphCreate(&G, 0));
    cudaGraphConditionalHandle loop_h; CK(cudaGraphConditionalHandleCreate(&loop_h, G, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams wp = {}; wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = loop_h; wp.conditional.type = cudaGraphCondTypeWhile; wp.conditional.size = 1;
    cudaGraphNode_t wn; CK(ADD_NODE(&wn, G, nullptr, 0, &wp));
    cudaGraph_t body = wp.conditional.phGraph_out[0];
    std::vector<cudaGraph_t> all{g0}; all.insert(all.end(), extra.begin(), extra.end());
    cudaGraphConditionalHandle sel_h = 0; std::vector<cudaGraphConditionalHandle> ifh(all.size());
    if (sw) CK(cudaGraphConditionalHandleCreate(&sel_h, body, 0, 0));
    else for (auto &h : ifh) CK(cudaGraphConditionalHandleCreate(&h, body, 0, 0));
    int use_sel = sw ? 1 : 0;
    cudaGraphConditionalHandle if0 = sw ? 0 : ifh[0];
    void *args[] = {&T, &loop_h, &sel_h, &use_sel, &if0};
    cudaKernelNodeParams kp = {}; kp.func = (void *)tick; kp.gridDim = dim3(1); kp.blockDim = dim3(32); kp.kernelParams = args;
    cudaGraphNode_t tn; CK(cudaGraphAddKernelNode(&tn, body, nullptr, 0, &kp));
    if (sw) {
        cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
        ip.conditional.handle = sel_h; ip.conditional.type = cudaGraphCondTypeSwitch; ip.conditional.size = (unsigned)all.size();
        cudaGraphNode_t in; CK(ADD_NODE(&in, body, &tn, 1, &ip));
        for (size_t i = 0; i < all.size(); ++i) { cudaGraphNode_t c; CK(cudaGraphAddChildGraphNode(&c, ip.conditional.phGraph_out[i], nullptr, 0, all[i])); }
    } else {
        for (size_t i = 0; i < all.size(); ++i) {
            cudaGraphNodeParams ip = {}; ip.type = cudaGraphNodeTypeConditional;
            ip.conditional.handle = ifh[i]; ip.conditional.type = cudaGraphCondTypeIf; ip.conditional.size = 1;
            cudaGraphNode_t in; CK(ADD_NODE(&in, body, &tn, 1, &ip));
            cudaGraphNode_t c; CK(cudaGraphAddChildGraphNode(&c, ip.conditional.phGraph_out[0], nullptr, 0, all[i]));
        }
    }
    cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, G, 0)); CK(cudaGraphUpload(ex, s));
    double best = 1e30;
    for (int r = 0; r < 3; ++r) {
        CK(cudaMemsetAsync(T, 0, sizeof(Tick), s));
        CK(cudaGraphLaunch(ex, s)); CK(cudaStreamSynchronize(s));
        Tick h; CK(cudaMemcpy(&h, T, sizeof h, cudaMemcpyDeviceToHost));
        const double us = (h.t1 - h.t0) / 1e3 / ITER;
        if (us < best) best = us;
    }
    CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(G));
    return best;
}

static double host_chain(cudaGraph_t g, cudaStream_t s) {
    cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0));
    for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ex, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, s); for (int i = 0; i < 50; ++i) CK(cudaGraphLaunch(ex, s)); cudaEventRecord(b, s);
    CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b);
    CK(cudaGraphExecDestroy(ex));
    return ms * 1000 / 50;
}

int main(int argc, char **argv) {
    std::vector<std::string> vars{"plain", "bigsmem", "memset", "memcpy", "fork", "cluster", "funcs"};
    std::vector<int> Ms{0, 1, 2, 4, 16, 64};
    if (argc > 1) { vars.clear(); char *p = strtok(argv[1], ","); while (p) { vars.push_back(p); p = strtok(nullptr, ","); } }
    if (argc > 2) { Ms.clear(); char *p = strtok(argv[2], ","); while (p) { Ms.push_back(atoi(p)); p = strtok(nullptr, ","); } }
    for (int k = 0; k < 32; ++k) CK(cudaFuncSetAttribute((const void *)kfn(k), cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024));
    float *x, *y; CK(cudaMalloc(&x, N * 4)); CK(cudaMalloc(&y, 4 << 20)); CK(cudaMemset(x, 0, N * 4)); CK(cudaMemset(y, 0, 4 << 20));
    Tick *T; CK(cudaMalloc(&T, sizeof(Tick)));
    cudaStream_t s, s2; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    cudaGraph_t g0 = capture("plain", x, y, s, s2);
    printf("branch 0: %d PDL kernels; host launch of the chain: %.1f us\n", NK, host_chain(g0, s));
    printf("%-8s %-6s", "variant", "mode");
    for (int M : Ms) printf(" %8s", ("M=" + std::to_string(M)).c_str());
    printf("   (us per loop iteration)\n");
    for (auto &v : vars) {
        std::vector<cudaGraph_t> pool;
        const int Mmax = Ms.empty() ? 0 : *std::max_element(Ms.begin(), Ms.end());
        for (int i = 0; i < Mmax; ++i) pool.push_back(capture(v, x, y, s, s2));
        for (int sw = 1; sw >= 0; --sw) {
            printf("%-8s %-6s", v.c_str(), sw ? "switch" : "if");
            for (int M : Ms) {
                std::vector<cudaGraph_t> ex(pool.begin(), pool.begin() + M);
                printf(" %8.1f", run(g0, ex, sw, T, s));
                fflush(stdout);
            }
            printf("\n");
        }
        for (auto g : pool) cudaGraphDestroy(g);
    }
    return 0;
}
