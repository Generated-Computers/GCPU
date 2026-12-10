#ifndef RVVM_FETCH
#define RVVM_FETCH 4   // micro-ops fetched per memory access in the mode-0 interpreter
#endif
// rvvm GPU tiers: many-hart interpreter kernels and the batch runner (also drives the JIT tier).
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include "gpu_rt.h"
#include "jit.h"
#include "vm.h"

namespace rv {

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
    } while (0)

__device__ __forceinline__ UOp ldu(const UOp* p) {
    uint2 w = __ldg((const uint2*)p);
    UOp u;
    u.op = (uint8_t)w.x; u.rd = (uint8_t)(w.x >> 8); u.rs1 = (uint8_t)(w.x >> 16); u.rs2 = (uint8_t)(w.x >> 24);
    u.imm = w.y;
    return u;
}

// MODE 0: every thread fetches and dispatches its own instruction (plain SIMT interpreter).
// MODE 1: per warp, the lanes whose (program, pc) equals the warp minimum run one whole basic
//         block together; the others wait. Fetch and dispatch are then warp-uniform, and lanes that
//         drifted apart re-converge (the lagging lanes catch up), like hardware SIMT re-convergence.
template <int MODE, int LAYOUT, int BLOCK>
__global__ void __launch_bounds__(BLOCK) k_interp(DevBatch d) {
    __shared__ uint32_t sregs[33 * BLOCK];
    const uint32_t tid = threadIdx.x, t = blockIdx.x * BLOCK + tid;
    const uint32_t h = t;
    const bool exists = t < d.n;
    GHart<LAYOUT, BLOCK> s;
    s.R = sregs + tid;
    s.R[0] = 0;
    uint32_t st = ST_EXITED;
    ProgDev P = {0, 0, 0, 0};
    unsigned long long lim = 0;
    if (exists) {
        s.load_state(d, h);
        st = d.status[h];
#pragma unroll 4
        for (int i = 1; i < 32; i++) s.x(i) = d.regs[(size_t)i * d.n + h];
        P = d.progs[d.prog[h]];
        lim = s.icount + d.slice;
        if (lim > d.budget) lim = d.budget;
    }
    const unsigned long long ic0 = s.icount;
    bool live = exists && st == ST_RUNNING;
    if (MODE == 0) {
        const UOp* code = d.code + P.code_off;
        while (live && s.icount < lim) {
            uint32_t off = s.pc - P.text_lo, idx = (off >> 2) | (off << 30);  // misaligned -> out of range
            UOp u;
            if (idx < P.nwords && !(s.flags & HF_SMC)) {
                // fetch RVVM_FETCH micro-ops with one memory latency and run them while control falls
                // through (code[nwords] is the SENTINEL: never fast, so the run stops there)
                UOp v[RVVM_FETCH];
#pragma unroll
                for (int j = 0; j < RVVM_FETCH; j++) v[j] = ldu(code + min(idx + j, P.nwords));
                bool slow = false;
#pragma unroll
                for (int j = 0; j < RVVM_FETCH; j++) {
                    if (!fast_exec(v[j], s)) { u = v[j]; slow = true; break; }
                    s.icount++;
                    if (is_term(v[j].op) || s.icount >= lim) break;
                }
                if (!slow) continue;
            } else if (!slow_fetch(s, u)) { st = ST_FAULT; break; }
            else if (fast_exec(u, s)) { s.icount++; continue; }
            int ev = exec_cold(u, s);
            if (ev == EV_OK) { s.icount++; continue; }
            if (on_event_reg(ev, s, st)) break;
        }
    } else {
        for (;;) {
            bool want = live && s.icount < lim;
            uint32_t off = s.pc - P.text_lo, idx = (off >> 2) | (off << 30);
            bool fast = idx < P.nwords && !(s.flags & HF_SMC);
            uint32_t key = !want ? 0xffffffffu : fast ? P.code_off + idx : 0xfffffffeu;
            uint32_t m = __reduce_min_sync(0xffffffffu, key);
            if (m == 0xffffffffu) break;
            if (key != m) continue;
            if (fast) {
                const UOp* c = d.code + key;
                for (;;) {
                    UOp u = ldu(c++);
                    int ev = exec(u, s);
                    if (ev == EV_OK) {
                        s.icount++;
                        if (is_term(u.op) || s.icount >= lim) break;
                        continue;
                    }
                    if (on_event_reg(ev, s, st)) live = false;
                    break;
                }
            } else {
                UOp u;
                if (!slow_fetch(s, u)) { st = ST_FAULT; live = false; continue; }
                int ev = exec(u, s);
                if (ev == EV_OK) s.icount++;
                else if (on_event_reg(ev, s, st)) live = false;
            }
        }
    }
    if (exists) {
        s.store_state(d, st);
        for (int i = 1; i < 32; i++) d.regs[(size_t)i * d.n + h] = s.x(i);
        if (st == ST_RUNNING && s.icount < d.budget) atomicAdd(d.live, 1u);
        if (s.icount != ic0) atomicAdd(d.retired, s.icount - ic0);
    }
}

// Initialise all harts' RAM: program image, zeros, and per-hart input bytes.
template <int LAYOUT>
__global__ void k_init_ram(uint8_t* ram, uint32_t n, uint32_t ram_words, const uint32_t* prog, const uint32_t* img,
                           const uint32_t* img_off, const uint32_t* img_words, const uint8_t* inbuf,
                           const unsigned long long* in_off, const uint32_t* in_addr, const uint32_t* in_len) {
    unsigned long long total = (unsigned long long)n * ram_words;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < total;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        uint32_t h = LAYOUT == 1 ? (uint32_t)(i % n) : (uint32_t)(i / ram_words);
        uint32_t w = LAYOUT == 1 ? (uint32_t)(i / n) : (uint32_t)(i % ram_words);
        uint32_t p = prog[h], v = 0;
        if (w < img_words[p]) v = img[img_off[p] + w];
        uint32_t a = w * 4, ia = in_addr[h], il = in_len[h];
        if (il && a + 4 > ia && a < ia + il) {
            for (uint32_t k = 0; k < 4; k++)
                if (a + k >= ia && a + k < ia + il)
                    v = (v & ~(0xffu << (8 * k))) | ((uint32_t)inbuf[in_off[h] + (a + k - ia)] << (8 * k));
        }
        ((uint32_t*)ram)[i] = v;
    }
}

namespace {

template <int MODE, int LAYOUT>
void launch_b(int block, DevBatch& d, uint32_t nthreads) {
    uint32_t grid = (nthreads + block - 1) / block;
    // single-thread latency bound: prefer L1 over shared memory (the runtime still reserves what the kernel needs)
    static bool carve = false;
    if (!carve) {
        carve = true;
        cudaFuncSetAttribute(k_interp<MODE, LAYOUT, 32>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1);
        cudaFuncSetAttribute(k_interp<MODE, LAYOUT, 64>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1);
        cudaFuncSetAttribute(k_interp<MODE, LAYOUT, 128>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1);
        cudaFuncSetAttribute(k_interp<MODE, LAYOUT, 256>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1);
    }
    switch (block) {
    case 32: k_interp<MODE, LAYOUT, 32><<<grid, 32>>>(d); break;
    case 64: k_interp<MODE, LAYOUT, 64><<<grid, 64>>>(d); break;
    case 128: k_interp<MODE, LAYOUT, 128><<<grid, 128>>>(d); break;
    case 256: k_interp<MODE, LAYOUT, 256><<<grid, 256>>>(d); break;
    default: throw std::runtime_error("block must be 32, 64, 128 or 256");
    }
}

void launch_interp(const GpuOptions& o, DevBatch& d) {
    if (o.mode == 0 && o.layout == 0) launch_b<0, 0>(o.block_threads, d, d.n);
    else if (o.mode == 0) launch_b<0, 1>(o.block_threads, d, d.n);
    else if (o.layout == 0) launch_b<1, 0>(o.block_threads, d, d.n);
    else launch_b<1, 1>(o.block_threads, d, d.n);
}

template <class T>
T* dalloc(size_t count, std::vector<void*>& owned) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
    owned.push_back(p);
    return (T*)p;
}
template <class T>
T* dupload(const std::vector<T>& v, std::vector<void*>& owned) {
    T* p = dalloc<T>(v.size(), owned);
    if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

}  // namespace

GpuStats run_gpu(Batch& b, uint64_t budget, const GpuOptions& opt) {
    GpuStats stats;
    GpuOptions o = opt;
    if (o.jit_mode < 0) o.jit_mode = b.n() <= 64 ? 0 : 2;  // single/few harts: direct chaining
    double t0 = now_sec();
    CK(cudaSetDevice(o.device));
    const uint32_t n = b.n();
    if (b.ram_size % 4 || b.ram_size < 4096) throw std::runtime_error("ram size must be a multiple of 4 and >= 4 KiB");
    if (b.ring_cap & (b.ring_cap - 1)) throw std::runtime_error("ring size must be a power of two");
    std::vector<void*> owned;

    // programs: concatenated pre-decoded code (+ sentinel) and flat RAM images
    std::vector<UOp> code;
    std::vector<ProgDev> pd;
    std::vector<uint32_t> img, img_off, img_words;
    for (Program* p : b.progs) {
        ProgDev e;
        e.code_off = (uint32_t)code.size(); e.text_lo = p->text_lo; e.nwords = (uint32_t)p->code.size(); e.entry = p->entry;
        pd.push_back(e);
        code.insert(code.end(), p->code.begin(), p->code.end());
        UOp sent = {SENTINEL, 0, 0, 0, 0};
        code.push_back(sent);
        uint32_t words = (p->image_end + 3) / 4;
        if (p->image_end > b.ram_size) throw std::runtime_error(p->name + ": image larger than hart RAM");
        img_off.push_back((uint32_t)img.size());
        img_words.push_back(words);
        std::vector<uint32_t> w(words, 0);
        for (auto& s : p->segs) memcpy((uint8_t*)w.data() + s.addr, s.data.data(), s.data.size());
        img.insert(img.end(), w.begin(), w.end());
    }

    // hart initial state
    std::vector<uint32_t> regs((size_t)32 * n, 0), pc(n), zeros(n, 0), resv(n, 1), brk(n), brk_lo(n), brk_hi(n);
    std::vector<uint32_t> in_addr(n), in_len(n), cause(n, C_NONE);
    std::vector<unsigned long long> in_off(n, 0);
    std::vector<uint8_t> inbuf;
    std::vector<unsigned long long> icount0(n, b.snap ? b.snap->icount : 0ull);
    for (uint32_t h = 0; h < n; h++) {
        HartInit hi = hart_init(b, h);
        pc[h] = hi.pc;
        regs[(size_t)2 * n + h] = hi.sp; regs[(size_t)10 * n + h] = h;
        regs[(size_t)11 * n + h] = hi.a1; regs[(size_t)12 * n + h] = hi.a2;
        brk[h] = brk_lo[h] = hi.brk_lo; brk_hi[h] = hi.brk_hi;
        if (b.snap) {
            pc[h] = b.snap->pc;
            for (int r = 1; r < 32; r++) regs[(size_t)r * n + h] = b.snap->regs[r];
            brk[h] = b.snap->brk; brk_lo[h] = b.snap->brk_lo; brk_hi[h] = b.snap->brk_hi;
        }
        in_addr[h] = hi.a1; in_len[h] = hi.a2; in_off[h] = inbuf.size();
        if (hi.a2) inbuf.insert(inbuf.end(), b.input[h].begin(), b.input[h].end());
    }
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    size_t ram_bytes = (size_t)n * b.ram_size;
    if (ram_bytes + (64ull << 20) > free_b)
        throw std::runtime_error("not enough GPU memory for " + std::to_string(ram_bytes >> 20) + " MiB of hart RAM");

    DevBatch d;
    memset(&d, 0, sizeof d);
    d.n = n; d.ram_size = b.ram_size; d.ring_cap = b.ring_cap; d.nprogs = (uint32_t)b.progs.size();
    d.regs = dupload(regs, owned);
    d.pc = dupload(pc, owned);
    d.status = dupload(zeros, owned);
    d.cause = dupload(cause, owned);
    d.tval = dupload(zeros, owned);
    d.exit_code = dupload(zeros, owned);
    d.resv = dupload(resv, owned);
    d.mscratch = dupload(zeros, owned);
    d.brk = dupload(brk, owned);
    d.brk_lo = dupload(brk_lo, owned);
    d.brk_hi = dupload(brk_hi, owned);
    d.flags = dupload(zeros, owned);
    d.wpos = dupload(zeros, owned);
    d.prog = dupload(b.prog_of, owned);
    d.out_head = dupload(zeros, owned);
    d.out_tail = dupload(zeros, owned);
    d.out_part = dupload(zeros, owned);
    d.icount = dupload(icount0, owned);
    d.code = dupload(code, owned);
    d.progs = dupload(pd, owned);
    d.live = dalloc<unsigned int>(1, owned);
    d.retired = dalloc<unsigned long long>(1, owned);
    d.ram = dalloc<uint8_t>(ram_bytes, owned);
    d.ksize = b.kernel_size;
    d.fs = b.fs_image.empty() ? nullptr : dupload(b.fs_image, owned);
    d.kmem = nullptr; d.hio = nullptr;
    if (b.kernel_size) {
        d.kmem = dalloc<uint8_t>((size_t)n * b.kernel_size, owned);
        CK(cudaMemset(d.kmem, 0, (size_t)n * b.kernel_size));
        if (b.snap)
            for (uint32_t h = 0; h < n; h++)
                CK(cudaMemcpy(d.kmem + (size_t)h * b.kernel_size, b.snap->kmem.data(), std::min<size_t>(b.kernel_size, b.snap->kmem.size()),
                              cudaMemcpyHostToDevice));
    }
    // per-hart I/O: device copies of the requests, stdin, output buffers and the workspace
    std::vector<lx::HartIO> dio;
    if (!b.hio.empty()) {
        const lx::WsVfs* dws = nullptr;
        if (b.ws) {
            lx::WsVfs v = b.ws->v;
            v.ino = dupload(b.ws->ino, owned); v.htab = dupload(b.ws->htab, owned);
            v.paths = dupload(b.ws->paths, owned); v.data = dupload(b.ws->data, owned);
            std::vector<lx::WsVfs> one(1, v);
            dws = dupload(one, owned);
        }
        dio = b.hio;
        for (uint32_t h = 0; h < n && h < b.hio.size(); h++) {
            const lx::HartIO& io = b.hio[h];
            lx::HartIO& e = dio[h];
            if (io.req) e.req = dupload(std::vector<uint8_t>(io.req, io.req + io.req_n), owned);
            if (io.in) e.in = dupload(std::vector<uint8_t>(io.in, io.in + io.in_n), owned);
            for (int k = 0; k < 2; k++) if (io.ocap) e.out[k] = dalloc<uint8_t>(io.ocap, owned);
            e.on[0] = e.on[1] = 0;
            if (io.ws) e.ws = dws;
        }
        d.hio = dupload(dio, owned);
    }
    d.budget = budget ? budget + (b.snap ? b.snap->icount : 0) : ~0ull;
    d.slice = o.slice ? o.slice : ~0ull;
    // stdout rings in mapped, pinned host memory (word-interleaved across harts)
    void* hring = nullptr;
    size_t ring_bytes = std::max<size_t>((size_t)n * b.ring_cap, 4);
    if (b.ring_cap && b.ring_cap < 16) throw std::runtime_error("ring size must be 0 or >= 16");
    CK(cudaHostAlloc(&hring, ring_bytes, cudaHostAllocMapped));
    const uint8_t* hrdata = (const uint8_t*)hring;
    void* dring = nullptr;
    CK(cudaHostGetDevicePointer(&dring, hring, 0));
    d.rdata = (uint32_t*)dring;

    {
        uint32_t* dimg = dupload(img, owned);
        uint32_t* dimg_off = dupload(img_off, owned);
        uint32_t* dimg_words = dupload(img_words, owned);
        uint8_t* dinbuf = dupload(inbuf, owned);
        unsigned long long* din_off = dupload(in_off, owned);
        uint32_t* din_addr = dupload(in_addr, owned);
        uint32_t* din_len = dupload(in_len, owned);
        if (o.layout == 0)
            k_init_ram<0><<<1080, 256>>>(d.ram, n, b.ram_size / 4, d.prog, dimg, dimg_off, dimg_words, dinbuf, din_off, din_addr, din_len);
        else
            k_init_ram<1><<<1080, 256>>>(d.ram, n, b.ram_size / 4, d.prog, dimg, dimg_off, dimg_words, dinbuf, din_off, din_addr, din_len);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    }

    std::vector<JitKernel> jits;
    if (o.jit) {
        double tc = now_sec();
        jits = jit_build_all(b.progs, o, b.ram_size);
        stats.compile_seconds = now_sec() - tc;
    }
    stats.init_seconds = now_sec() - t0 - stats.compile_seconds;

    b.res.assign(n, HartResult());
    std::vector<uint32_t> heads(n, 0), tails(n, 0);
    auto drain = [&]() {  // between launches: copy new bytes out of the rings, return the space
        if (!b.ring_cap) return;
        CK(cudaMemcpy(heads.data(), d.out_head, n * 4, cudaMemcpyDeviceToHost));
        bool any = false;
        const uint32_t wmask = b.ring_cap / 4 - 1;
        for (uint32_t h = 0; h < n; h++) {
            uint32_t head = heads[h], tail = tails[h];
            if (head == tail) continue;
            any = true;
            HartResult& r = b.res[h];
            for (; tail != head; tail++)
                if (r.out.size() < b.keep_out)
                    r.out.push_back((char)hrdata[(((size_t)((tail >> 2) & wmask) * n + h) << 2) + (tail & 3)]);
            tails[h] = tail;
        }
        if (any) CK(cudaMemcpy(d.out_tail, tails.data(), n * 4, cudaMemcpyHostToDevice));
    };

    double t1 = now_sec();
    for (;;) {
        CK(cudaMemset(d.live, 0, 4));
        CK(cudaMemset(d.retired, 0, 8));
        double tl = now_sec();
        if (o.jit) jit_launch(jits, d, o);
        else launch_interp(o, d);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        tl = now_sec() - tl;
        stats.launches++;
        drain();
        unsigned int live = 0;
        unsigned long long retired = 0;
        CK(cudaMemcpy(&live, d.live, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&retired, d.retired, 8, cudaMemcpyDeviceToHost));
        if (o.verbose)
            fprintf(stderr, "launch %d: live=%u retired=%llu (%.1f Minstr/s) t=%.3fs\n", stats.launches, live, retired,
                    retired / tl / 1e6, now_sec() - t1);
        if (!live) break;
    }
    stats.seconds = now_sec() - t1;

    // results
    std::vector<uint32_t> st(n), ex(n), ca(n), tv(n), oh(n);
    std::vector<unsigned long long> ic(n);
    CK(cudaMemcpy(regs.data(), d.regs, regs.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pc.data(), d.pc, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(st.data(), d.status, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ex.data(), d.exit_code, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ca.data(), d.cause, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tv.data(), d.tval, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(oh.data(), d.out_head, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ic.data(), d.icount, n * 8, cudaMemcpyDeviceToHost));
    for (uint32_t h = 0; h < n; h++) {
        HartResult& r = b.res[h];
        r.status = st[h]; r.exit_code = ex[h]; r.pc = pc[h]; r.icount = ic[h]; r.out_bytes = oh[h];
        r.cause = st[h] >= ST_BREAK ? ca[h] : C_NONE;
        r.tval = st[h] >= ST_BREAK ? tv[h] : 0;
        for (int i = 1; i < 32; i++) r.regs[i] = regs[(size_t)i * n + h];
    }
    if (!b.hio.empty()) {   // outputs back into the host buffers
        std::vector<lx::HartIO> got(dio.size());
        CK(cudaMemcpy(got.data(), d.hio, got.size() * sizeof(lx::HartIO), cudaMemcpyDeviceToHost));
        for (uint32_t h = 0; h < n && h < b.hio.size(); h++) {
            lx::HartIO& io = b.hio[h];
            io.on[0] = got[h].on[0]; io.on[1] = got[h].on[1];
            for (int k = 0; k < 2; k++)
                if (io.ocap) CK(cudaMemcpy(io.out[k], got[h].out[k], std::min(io.on[k], io.ocap), cudaMemcpyDeviceToHost));
        }
    }
    for (auto& j : jits) jit_free(j);
    for (void* p : owned) cudaFree(p);
    cudaFreeHost(hring);
    return stats;
}

}  // namespace rv
