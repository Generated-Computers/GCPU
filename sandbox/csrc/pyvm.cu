// pyvm.cu - the GPU side of python3 for agentd (protocol: pyvm.h). A persistent kernel, one block per job slot,
// a root node of the resident graph next to the engine loop and agentd. Block k waits for slot k to be posted,
// copies the zygote snapshot into the slot (all threads), then thread 0 resumes the hart with rvvm's interpreter
// (vm/src/exec.h + linux.h) until it exits, faults or runs out of its instruction budget, and marks the slot DONE.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "pyvm.h"
#include "../../vm/src/exec.h"

#include "../../vm/src/pyvm_kern.h"
#include <cuda.h>

using namespace rv;

__device__ __forceinline__ UOp pv_ldu(const UOp *p) {
    uint2 w = __ldg((const uint2 *)p);
    UOp u;
    u.op = (uint8_t)w.x; u.rd = (uint8_t)(w.x >> 8); u.rs1 = (uint8_t)(w.x >> 16); u.rs2 = (uint8_t)(w.x >> 24);
    u.imm = w.y;
    return u;
}

// Run slot k's hart until it stops. Thread 0 only.
namespace rv {
// The interpreter: exec.h's semantics, one instruction at a time. (A specialised inline switch with registers in
// shared memory measured slower on an A100: 1.0 vs 1.7 M instr/s on unittest runs.)
__device__ __noinline__ void pv_run(PyCtl *c, PyJob *J, uint32_t k) {
    uint32_t xr[33];
    PHart s;
    s.init(c, J, k, xr);
    const UOp *code = c->code;
    const uint32_t lo = c->text_lo, nw = c->nwords;
    const unsigned long long lim = c->icount + (J->budget ? J->budget : c->budget);
    uint32_t end = PY_BUDGET;
    unsigned long long poll = s.icount;                 // next check of the stop flag (every ~1 M instructions)
    while (s.icount < lim) {
        if (s.icount >= poll) { poll = s.icount + 0x100000; if (pv_stopping(c)) { end = PY_STOPPED; break; } }
        uint32_t off = s.pc - lo, idx = (off >> 2) | (off << 30);
        UOp u;
        if (idx < nw && !(s.flags & HF_SMC)) {
            // 4 micro-ops per memory latency, run while control falls through; common ops on the
            // branch-light fast path (gpu_rt.h); code[nw] is the SENTINEL, never fast
            UOp v[4];
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = pv_ldu(code + min(idx + j, nw));
            bool slow = false;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (!fast_exec(v[j], s)) { u = v[j]; slow = true; break; }
                s.icount++;
                if (is_term(v[j].op) || s.icount >= lim) break;
            }
            if (!slow) continue;
        } else if (!slow_fetch(s, u)) { end = PY_FAULT; break; }
        else if (fast_exec(u, s)) { s.icount++; continue; }
        int ev = exec_cold(u, s);   // rare ops and events out of line, on a copy: s stays in registers
        if (ev == EV_OK) { s.icount++; continue; }
        uint32_t st = ST_RUNNING;
        if (on_event_reg(ev, s, st)) { end = st == ST_EXITED ? PY_EXITED : st == ST_BREAK ? PY_BREAK : PY_FAULT; break; }
    }
    s.finish(c, J, end);
}
}  // namespace rv

// ------------------------------------------------------------------ host side
static PyCtl *g_dctl = nullptr;      // device copy
static uint32_t g_nslots = 0;
static cudaStream_t g_stream = nullptr;
static CUfunction g_jitfn = nullptr;  // AGENTD_PY_CUBIN: the JIT-compiled pyvm_kernel (else the built-in interpreter)

#define PCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "pyvm: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return nullptr; } } while (0)

extern "C" int pyvm_enabled() { return g_dctl != nullptr; }

extern "C" void *pyvm_prepare(uint32_t nslots, uint64_t budget) {
    const char *path = getenv("AGENTD_PYTHON");
    if (!path || !*path || !nslots) return nullptr;
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "pyvm: cannot open %s: python3 stays unavailable\n", path); return nullptr; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d(n);
    if (fread(d.data(), 1, n, f) != (size_t)n) { fclose(f); return nullptr; }
    fclose(f);
    uint32_t hdr[14];
    memcpy(hdr, d.data(), sizeof hdr);
    if (hdr[0] != 0x4e535950u || hdr[1] != 1) { fprintf(stderr, "pyvm: %s is not a rvvm snapshot\n", path); return nullptr; }
    PyCtl H; memset(&H, 0, sizeof H);
    H.magic = PY_MAGIC; H.nslots = nslots; H.ram_size = hdr[2]; H.ksize = hdr[3]; H.text_lo = hdr[4]; H.nwords = hdr[5];
    H.pc = hdr[7]; H.brk = hdr[8]; H.brk_lo = hdr[9]; H.brk_hi = hdr[10]; H.budget = budget; H.ocap = 1u << 20;
    if (H.ksize != lx::KSIZE) { fprintf(stderr, "pyvm: snapshot kernel area %u != %u (rebuild it)\n", H.ksize, lx::KSIZE); return nullptr; }
    const uint32_t npages = hdr[11], fsl = hdr[12];
    size_t o = sizeof hdr;
    memcpy(&H.icount, &d[o], 8); o += 8;
    memcpy(H.regs, &d[o], 128); o += 128;
    const uint8_t *kmem = &d[o]; o += H.ksize;
    std::vector<UOp> code(H.nwords + 1);
    memcpy(code.data(), &d[o], (size_t)H.nwords * sizeof(UOp)); o += (size_t)H.nwords * sizeof(UOp);
    code[H.nwords] = UOp{SENTINEL, 0, 0, 0, 0};
    std::vector<uint8_t> ram(H.ram_size, 0);
    for (uint32_t k = 0; k < npages; k++) {
        uint32_t pg; memcpy(&pg, &d[o], 4); o += 4;
        if ((size_t)pg * 4096 + 4096 <= ram.size()) memcpy(&ram[(size_t)pg * 4096], &d[o], 4096);
        o += 4096;
    }
    const uint8_t *fs = &d[o];
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    const size_t per = (size_t)H.ram_size + H.ksize + (64u << 10) + (4u << 20) + 2 * (size_t)H.ocap;
    const size_t need = per * nslots + H.ram_size + H.ksize + code.size() * sizeof(UOp) + fsl;
    if (need + (256ull << 20) > fr) { fprintf(stderr, "pyvm: not enough device memory (%.0f MiB needed)\n", need / 1048576.0); return nullptr; }
    uint8_t *p;
    PCK(cudaMalloc(&p, H.ram_size)); PCK(cudaMemcpy(p, ram.data(), H.ram_size, cudaMemcpyHostToDevice)); H.snap_ram = p;
    PCK(cudaMalloc(&p, H.ksize)); PCK(cudaMemcpy(p, kmem, H.ksize, cudaMemcpyHostToDevice)); H.snap_kmem = p;
    PCK(cudaMalloc(&p, code.size() * sizeof(UOp))); PCK(cudaMemcpy(p, code.data(), code.size() * sizeof(UOp), cudaMemcpyHostToDevice));
    H.code = (const UOp *)p;
    PCK(cudaMalloc(&p, fsl)); PCK(cudaMemcpy(p, fs, fsl, cudaMemcpyHostToDevice)); H.fs = p;
    std::vector<PyJob> jobs(nslots);
    memset(jobs.data(), 0, sizeof(PyJob) * nslots);
    for (uint32_t k = 0; k < nslots; k++) {
        PyJob &J = jobs[k];
        PCK(cudaMalloc(&J.ram, H.ram_size)); PCK(cudaMalloc(&J.kmem, H.ksize));
        J.reqcap = 64u << 10; J.incap = 4u << 20;
        PCK(cudaMalloc(&J.reqbuf, J.reqcap)); PCK(cudaMalloc(&J.inbuf, J.incap));
        PCK(cudaMalloc(&J.obuf[0], H.ocap)); PCK(cudaMalloc(&J.obuf[1], H.ocap));
    }
    PyJob *dj; PCK(cudaMalloc(&dj, sizeof(PyJob) * nslots));
    PCK(cudaMemcpy(dj, jobs.data(), sizeof(PyJob) * nslots, cudaMemcpyHostToDevice));
    H.jobs = dj;
    PCK(cudaMalloc(&g_dctl, sizeof(PyCtl)));
    PCK(cudaMemcpy(g_dctl, &H, sizeof(PyCtl), cudaMemcpyHostToDevice));
    g_nslots = nslots;
    // load the kernel now (CUDA 12 lazy loading would wait for an idle device behind the resident loop)
    cudaFuncAttributes fa; PCK(cudaFuncGetAttributes(&fa, pyvm_kernel));
    const char *cub = getenv("AGENTD_PY_CUBIN");
    if (cub && *cub) {
        FILE *cf = fopen(cub, "rb");
        std::vector<char> img;
        if (cf) { fseek(cf, 0, SEEK_END); long cn = ftell(cf); fseek(cf, 0, SEEK_SET); img.resize(cn); if (fread(img.data(), 1, cn, cf) != (size_t)cn) img.clear(); fclose(cf); }
        CUmodule mod;
        if (img.empty() || cuModuleLoadData(&mod, img.data()) != CUDA_SUCCESS || cuModuleGetFunction(&g_jitfn, mod, "pyvm_kernel") != CUDA_SUCCESS) {
            fprintf(stderr, "pyvm: cannot load the JIT kernel %s; using the interpreter\n", cub);
            g_jitfn = nullptr;
        } else {
            int regs = 0, lmem = 0;
            cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, g_jitfn); cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, g_jitfn);
            fa.numRegs = regs; fa.localSizeBytes = (size_t)lmem;
        }
    }
    PCK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
    PCK(cudaDeviceSynchronize());
    fprintf(stderr, "pyvm: %s: %u job slots x %.0f MiB, zygote at %llu instructions, %u code words, /usr image %.1f MiB; "
                    "%s kernel %zu B local, %d regs\n", path, nslots, per / 1048576.0, (unsigned long long)H.icount, H.nwords,
            fsl / 1048576.0, g_jitfn ? "JIT" : "interpreter", fa.localSizeBytes, fa.numRegs);
    return g_dctl;
}

extern "C" int pyvm_set_stop(const uint32_t *dev_flag) {
    if (!g_dctl) return 0;
    return cudaMemcpy((uint8_t *)g_dctl + offsetof(PyCtl, stopp), &dev_flag, sizeof(dev_flag), cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

extern "C" int pyvm_fold(void *graph) {
    if (!g_dctl) return 0;
    void *args[] = {&g_dctl};
    if (g_jitfn) {
        CUDA_KERNEL_NODE_PARAMS kp = {};
        kp.func = g_jitfn; kp.gridDimX = g_nslots; kp.gridDimY = kp.gridDimZ = 1; kp.blockDimX = 128; kp.blockDimY = kp.blockDimZ = 1;
        kp.kernelParams = args;
        CUgraphNode n;
        if (cuGraphAddKernelNode(&n, (CUgraph)graph, nullptr, 0, &kp) != CUDA_SUCCESS) { fprintf(stderr, "pyvm: fold failed\n"); return -1; }
        return 0;
    }
    cudaKernelNodeParams kp = {};
    kp.func = (void *)pyvm_kernel; kp.gridDim = dim3(g_nslots); kp.blockDim = dim3(128); kp.sharedMemBytes = 0; kp.kernelParams = args;
    cudaGraphNode_t n;
    if (cudaGraphAddKernelNode(&n, (cudaGraph_t)graph, nullptr, 0, &kp) != cudaSuccess) { fprintf(stderr, "pyvm: fold failed\n"); return -1; }
    return 0;
}

extern "C" int pyvm_launch(void *) {
    if (!g_dctl) return 0;
    if (g_jitfn) {
        void *args[] = {&g_dctl};
        return cuLaunchKernel(g_jitfn, g_nslots, 1, 1, 128, 1, 1, 0, (CUstream)g_stream, args, nullptr) == CUDA_SUCCESS ? 0 : -1;
    }
    pyvm_kernel<<<g_nslots, 128, 0, g_stream>>>(g_dctl);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// stop (host): the kernel's blocks exit at their next check (a running call ends with PY_STOPPED)
extern "C" void pyvm_stop() {
    if (!g_dctl) return;
    uint32_t one = 1;
    cudaMemcpyAsync((uint8_t *)g_dctl + offsetof(PyCtl, stop), &one, 4, cudaMemcpyHostToDevice, g_stream);
}
