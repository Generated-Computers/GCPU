// pyvm_kern.h - the pyvm persistent kernel (one block per job slot). pv_run(), which runs a forked hart until it
// stops, is defined by the includer: the interpreter (sandbox/csrc/pyvm.cu) or a JIT translation (jit.cpp).
#pragma once
#include "pyvm_abi.h"
#include "gpu_rt.h"

namespace rv {

#define PVU32(x) (*(volatile uint32_t *)&(x))
__device__ __forceinline__ uint32_t pv_ld_acq(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void pv_st_rel(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t pv_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ bool pv_stopping(const PyCtl *c) {
    return PVU32(c->stop) || (c->stopp && *(volatile const uint32_t *)c->stopp);
}

// the hart accessor of exec.h / linux.h: contiguous RAM, registers in a local array
struct PHart {
    uint32_t *R;
    uint32_t pc, ram_size, hart, mscratch, resv, cause, tval, exit_code, brk, brk_lo, brk_hi, wpos, flags;
    unsigned long long icount;
    uint8_t *ram, *kmem;
    const uint8_t *fs;
    lx::HartIO *io;
    __device__ __forceinline__ uint32_t &x(int i) { return R[i]; }
    __device__ __forceinline__ uint8_t *p(uint32_t a) { return ram + a; }
    __device__ __forceinline__ uint32_t out_free() { return 0x7fffffffu; }   // outputs go to io (never the ring)
    __device__ __forceinline__ void out_put(uint8_t) {}
    __device__ __forceinline__ void out_commit() {}
    __device__ __forceinline__ void init(const PyCtl *c, PyJob *J, uint32_t k, uint32_t *xr) {
        R = xr; xr[0] = 0; xr[32] = 0;
        for (int i = 1; i < 32; i++) xr[i] = c->regs[i];
        pc = c->pc; ram_size = c->ram_size; hart = k; mscratch = 0; resv = 1; cause = C_NONE; tval = 0; exit_code = 0;
        brk = c->brk; brk_lo = c->brk_lo; brk_hi = c->brk_hi; wpos = 0; flags = 0; icount = c->icount;
        ram = J->ram; kmem = J->kmem; fs = c->fs; io = &J->io;
    }
    __device__ __forceinline__ void finish(const PyCtl *c, PyJob *J, uint32_t end) {
        J->end = end; J->exit_code = exit_code; J->cause = cause; J->tval = tval; J->pc = pc; J->icount = icount - c->icount;
    }
};

__device__ __noinline__ void pv_run(PyCtl *c, PyJob *J, uint32_t k);

extern "C" __global__ void __launch_bounds__(128) pyvm_kernel(PyCtl *c) {
    const uint32_t k = blockIdx.x, t = threadIdx.x;
    __shared__ uint32_t go, stop;
    if (k >= c->nslots) return;
    PyJob *J = &c->jobs[k];
    for (;;) {
        if (t == 0) {
            uint32_t st;
            for (;;) {
                stop = pv_stopping(c);
                st = pv_ld_acq(&J->state);
                if (stop || st == PJ_RUN) break;
                __nanosleep(20000);
            }
            go = st == PJ_RUN;
            if (go) { PVU32(J->state) = PJ_BUSY; J->t_start = pv_ns(); }
        }
        __syncthreads();
        if (stop && !go) break;
        {   // fork: the zygote's RAM and kernel area into the slot (all threads, 16-byte words)
            const uint4 *src = (const uint4 *)c->snap_ram;
            uint4 *dst = (uint4 *)J->ram;
            for (uint32_t i = t; i < c->ram_size / 16; i += blockDim.x) dst[i] = src[i];
            const uint4 *ks = (const uint4 *)c->snap_kmem;
            uint4 *kd = (uint4 *)J->kmem;
            for (uint32_t i = t; i < c->ksize / 16; i += blockDim.x) kd[i] = ks[i];
        }
        __threadfence_block();
        __syncthreads();
        if (t == 0) {
            J->pad = (uint32_t)((pv_ns() - J->t_start) / 1000);   // fork copy, microseconds
            pv_run(c, J, k);
            J->t_end = pv_ns();
            atomicAdd(&c->calls, 1ull); atomicAdd(&c->instr, (unsigned long long)J->icount);
            atomicAdd(&c->run_ns, (unsigned long long)(J->t_end - J->t_start));
            atomicAdd(&c->wait_ns, (unsigned long long)(J->t_start - J->t_post));
            __threadfence();
            pv_st_rel(&J->state, PJ_DONE);
        }
        __syncthreads();
    }
}

}  // namespace rv
