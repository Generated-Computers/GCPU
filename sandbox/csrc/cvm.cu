// cvm.cu - the GPU side of GCPU's C toolchain (protocol: cvm.h / vm/src/cvm_abi.h). A persistent kernel, one block
// per job slot, a root node of the resident graph next to the engine loop, agentd and pyvm. Block k waits for
// slot k to be posted, zeroes the slot's RAM and kernel area, loads the program (a pre-decoded system program of
// the /usr image such as the C compiler, or an executable from the agent's workspace, decoded here by all
// threads), then thread 0 builds the Linux stack and runs the hart with rvvm's RV64 interpreter (rv64.h + lx64.h)
// until it exits, faults or runs out of budget, and marks the slot DONE. No host code runs for any of it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include "cvm.h"
#include <cuda.h>

using namespace rv;
using namespace rv::cvm;

namespace {

#define CVU32(x) (*(volatile uint32_t *)&(x))
__device__ __forceinline__ uint32_t cv_ld_acq(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cv_st_rel(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t cv_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ bool cv_stopping(const Ctl *c) {
    return CVU32(c->stop) || (c->stopp && *(volatile const uint32_t *)c->stopp);
}
__device__ __forceinline__ r64::UOp cv_ldu(const r64::UOp *p) {
    uint2 w = __ldg((const uint2 *)p);
    r64::UOp u;
    u.op = (uint8_t)w.x; u.rd = (uint8_t)(w.x >> 8); u.rs1 = (uint8_t)(w.x >> 16); u.rs2 = (uint8_t)(w.x >> 24);
    u.imm = w.y;
    return u;
}

// agentd's host-visible slot mirror (cvm_set_mirror): state, phase, pc, icount
__device__ __forceinline__ void cv_mirror(Ctl *c, uint32_t k, uint32_t state, uint32_t phase, uint64_t pc, uint64_t icount) {
    if (!c->mirror || k >= c->mirror_n) return;
    uint32_t *m = (uint32_t *)(c->mirror + (size_t)k * c->mirror_stride);
    *(volatile uint32_t *)&m[0] = state; *(volatile uint32_t *)&m[1] = phase; *(volatile uint32_t *)&m[2] = (uint32_t)pc;
    *(volatile unsigned long long *)(m + 4) = icount;
}

// The hart of a slot: integer registers in shared memory (thread 0 of the block is the only user), the rest local.
struct HartS {
    uint64_t *X;
    uint64_t F[32];
    uint64_t pc, mscratch, resv;
    uint32_t fcsr, ram_size, hart, cause, tval, exit_code, brk, brk_lo, brk_hi, wpos, flags;
    unsigned long long icount;
    uint8_t *ram, *kmem;
    const uint8_t *fs;
    lx::HartIO *io;
    __device__ __forceinline__ uint64_t &x(int i) { return X[i]; }
    __device__ __forceinline__ uint64_t &f(int i) { return F[i]; }
    __device__ __forceinline__ uint8_t *p(uint32_t a) { return ram + a; }
    __device__ __forceinline__ uint32_t out_free() { return 0x7fffffffu; }
    __device__ __forceinline__ void out_put(uint8_t) {}
    __device__ __forceinline__ void out_commit() {}
};

// Slow path: one instruction through the generic semantics (rv64.h) and system calls (lx64.h).
// Returns 0 to continue, else how the job ended (CE_*).
__device__ __noinline__ uint32_t cv_slow(HartS &h, const r64::UOp u, uint32_t &nw) {
    const int ev = r64::exec(u, h);
    if (ev == EV_OK) { h.icount++; return 0; }
    if (ev == EV_ECALL) {
        const int rc = r64::linux_syscall64(h);
        h.icount++;
        return rc == 1 ? CE_EXITED : 0;
    }
    if (ev == EV_FENCE_I) { h.icount++; nw = 0; return 0; }   // self-modifying code: decode from RAM from now on
    return ev == EV_EBREAK ? CE_BREAK : CE_FAULT;
}

// The inline fast path: runs the common integer instructions with everything in registers (no calls) until an
// instruction it does not handle (returned in uo: SENTINEL if pc is outside the pre-decoded text) or until stop_at
// instructions (returns false). Dispatch is on four classes (rv64.h's op layout), the next micro-op is fetched
// while the current one executes, and loads/stores go through the aligned 8-byte word that holds them.
__device__ __forceinline__ bool cv_fast(uint64_t *X, uint8_t *const ram, const uint32_t rs, const r64::UOp *code, const uint32_t lo,
                                        const uint32_t nw, uint64_t &pc_, unsigned long long &ic_, const unsigned long long stop_at,
                                        r64::UOp &uo) {
    uint64_t pc = pc_;
    unsigned long long ic = ic_;
    uint32_t idx = (((uint32_t)pc - lo) >> 2) | (((uint32_t)pc - lo) << 30);
    if (idx >= nw) { uo.op = r64::SENTINEL; return true; }
    r64::UOp u = cv_ldu(code + idx);
    for (;;) {
        if (ic >= stop_at) { pc_ = pc; ic_ = ic; return false; }
        if (u.op >= r64::FAST_END) break;
        const r64::UOp nx = cv_ldu(code + idx + 1);     // the sequential successor (code[nw] is a SENTINEL)
        const uint64_t a = X[u.rs1], b = X[u.rs2];
        const uint64_t imm = (uint64_t)(int64_t)(int32_t)u.imm;
        const uint32_t cls = u.op >> 4, f = u.op & 15;
        uint64_t npc = pc + 4;
        if (cls == 0) {                                    // register-immediate ALU
            uint64_t r;
            if (f == 0) r = a + imm;                       // ADDI
            else if (f == 9) r = imm;                      // LI
            else switch (f) {
            case 1: r = (int64_t)a < (int64_t)imm; break;
            case 2: r = a < imm; break;
            case 3: r = a ^ imm; break;
            case 4: r = a | imm; break;
            case 5: r = a & imm; break;
            case 6: r = a << u.imm; break;
            case 7: r = a >> u.imm; break;
            case 8: r = (uint64_t)((int64_t)a >> u.imm); break;
            case 10: r = (uint64_t)(int64_t)(int32_t)(uint32_t)(a + imm); break;
            case 11: r = (uint64_t)(int64_t)(int32_t)((uint32_t)a << u.imm); break;
            case 12: r = (uint64_t)(int64_t)(int32_t)((uint32_t)a >> u.imm); break;
            case 13: r = (uint64_t)(int64_t)((int32_t)(uint32_t)a >> u.imm); break;
            default: r = X[32]; break;                     // NOP (rd is the sink)
            }
            X[u.rd] = r;
        } else if (cls == 1) {                             // register-register ALU
            uint64_t r;
            if (f == 0) r = a + b;                         // ADD
            else switch (f) {
            case 1: r = a - b; break;
            case 2: r = a << (b & 63); break;
            case 3: r = (int64_t)a < (int64_t)b; break;
            case 4: r = a < b; break;
            case 5: r = a ^ b; break;
            case 6: r = a >> (b & 63); break;
            case 7: r = (uint64_t)((int64_t)a >> (b & 63)); break;
            case 8: r = a | b; break;
            case 9: r = a & b; break;
            case 10: r = (uint64_t)(int64_t)(int32_t)(uint32_t)(a + b); break;
            case 11: r = (uint64_t)(int64_t)(int32_t)(uint32_t)(a - b); break;
            case 12: r = (uint64_t)(int64_t)(int32_t)((uint32_t)a << (b & 31)); break;
            case 13: r = (uint64_t)(int64_t)(int32_t)((uint32_t)a >> (b & 31)); break;
            case 14: r = (uint64_t)(int64_t)((int32_t)(uint32_t)a >> (b & 31)); break;
            default: r = a * b; break;                     // MUL
            }
            X[u.rd] = r;
        } else if (cls == 2) {                             // loads (f < 8) and stores (f >= 8)
            const uint64_t ea = a + imm;
            const uint32_t lg = f & 3, n = 1u << lg;        // LB LH LW LD (f 0..3), LBU LHU LWU (f 4..6), SB SH SW SD (f 8..11)
            if ((ea & (n - 1)) || ea - 4096 >= rs - 4096) { uo = u; break; }   // misaligned, outside RAM or the null page: slow path
            uint64_t *wp = (uint64_t *)(ram + (ea & ~7ull));
            const uint32_t shb = ((uint32_t)ea & 7) * 8;
            const uint64_t m = lg == 3 ? ~0ull : ((1ull << (8 * n)) - 1);
            if (f < 8) {
                uint64_t v = (*wp >> shb) & m;
                if (f < 3) { const uint32_t k = 64 - 8 * n; v = (uint64_t)((int64_t)(v << k) >> k); }   // sign-extend LB LH LW
                X[u.rd] = v;
            } else {
                *wp = lg == 3 ? b : ((*wp & ~(m << shb)) | ((b & m) << shb));
            }
        } else {                                           // branches, JAL, JALR
            const bool eq = a == b, lt = (int64_t)a < (int64_t)b, ltu = a < b;
            if (f < 6) {
                const bool c = f == 0 ? eq : f == 1 ? !eq : f == 2 ? lt : f == 3 ? !lt : f == 4 ? ltu : !ltu;
                if (c) npc = u.imm;
            } else {
                X[u.rd] = pc + 4;
                npc = f == 6 ? (uint64_t)u.imm : ((a + imm) & ~1ull);
            }
        }
        ic++;
        if (npc == pc + 4) { pc = npc; idx++; u = nx; }
        else {
            pc = npc;
            idx = (((uint32_t)pc - lo) >> 2) | (((uint32_t)pc - lo) << 30);
            if (idx >= nw) { u.op = r64::SENTINEL; break; }
            u = cv_ldu(code + idx);
        }
    }
    if (u.op >= r64::FAST_END) uo = u;
    pc_ = pc; ic_ = ic;
    return true;
}

// Run the loaded program of slot k (thread 0). Returns how it ended (CE_*). The common integer instructions run
// inline with pc and the instruction count in registers; everything else goes through cv_slow.
__device__ __noinline__ uint32_t cv_run(Ctl *c, Job *J, uint32_t k, const r64::ElfInfo &I, const uint8_t *elf,
                                        const r64::UOp *code, uint32_t lo, uint32_t nw) {
    __shared__ uint64_t X[33];
    HartS h;
    h.X = X;
    for (int i = 0; i < 33; i++) X[i] = 0;
    for (int i = 0; i < 32; i++) h.F[i] = 0;
    h.pc = I.entry; h.mscratch = 0; h.resv = ~0ull; h.fcsr = 0; h.ram_size = c->ram_size; h.hart = k;
    h.cause = C_NONE; h.tval = 0; h.exit_code = 0; h.wpos = 0; h.flags = 0; h.icount = 0;
    h.ram = J->ram; h.kmem = J->kmem; h.fs = c->fs; h.io = &J->io;
    const uint32_t top = c->ram_size - r64::SCRATCH;
    h.brk_lo = h.brk = (I.end + 4095) & ~4095u; h.brk_hi = top - CVM_STACK;
    const uint32_t sp = r64::build_stack(h, I, elf, top, J->args, J->argc, J->envc, J->args_len, J->seq * 2654435761u + k);
    if (!sp) return CE_TOOBIG;
    X[2] = sp;
    lx::kinit(h);
    uint32_t n = J->ncwd < lx::CWD_MAX - 1 ? J->ncwd : 1;
    if (!n) { n = 1; J->cwd[0] = '/'; }
    lx::kw(h, lx::K_CWDLEN, n);
    for (uint32_t q = 0; q < n; q++) h.kmem[lx::K_CWD + q] = (uint8_t)J->cwd[q];
    const unsigned long long lim = J->budget ? J->budget : c->budget;
    uint32_t end = 0;
    for (;;) {
        if (h.icount >= lim) { end = CE_BUDGET; break; }
        if (cv_stopping(c)) { end = CE_STOPPED; break; }
        {   // watchdog (every slice: at most 2^20 instructions): wall-clock deadline, or the worker gave up
            const uint64_t now = cv_ns();
            J->live_pc = h.pc; J->live_icount = h.icount; J->live_ns = now; CVU32(J->phase) = CP_RUN;
            cv_mirror(c, k, CJ_BUSY, CP_RUN, h.pc, h.icount);
            const uint64_t dl = *(volatile uint64_t *)&J->deadline;      // (the worker moves it when the task is cancelled)
            if ((dl && now > dl) || CVU32(J->state) == CJ_ABANDONED) {
                end = CE_TIMEOUT;
                c->wd.t = now; c->wd.pc = h.pc; c->wd.icount = h.icount; c->wd.slot = k; c->wd.state = CVU32(J->state);
                c->wd.phase = CP_RUN; c->wd.where = 1; atomicAdd((unsigned long long *)&c->wd.count, 1ull);
                break;
            }
        }
        const unsigned long long stop_at = lim - h.icount < (1u << 20) ? lim : h.icount + (1u << 20);
        r64::UOp u;
        if (!cv_fast(X, J->ram, c->ram_size, code, lo, nw, h.pc, h.icount, stop_at, u)) continue;   // a slice done
        if (u.op == r64::SENTINEL) {   // outside the pre-decoded text
            if ((h.pc & 3) || h.pc + 4 > h.ram_size) { h.cause = C_FETCH_FAULT; h.tval = (uint32_t)h.pc; end = CE_FAULT; break; }
            u = r64::decode(*(const uint32_t *)(J->ram + (uint32_t)h.pc), (uint32_t)h.pc);
        }
        if (u.op == r64::ECALL) CVU32(J->phase) = CP_SYSCALL;
        end = cv_slow(h, u, nw);
        if (end) break;
    }
    J->exit_code = h.exit_code; J->cause = h.cause; J->tval = h.tval; J->pc = h.pc; J->icount = h.icount;
    return end;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) cvm_kernel(Ctl *c) {
    const uint32_t k = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    __shared__ uint32_t go, stop, lerr, lo, nw;
    __shared__ r64::ElfInfo I;
    __shared__ const uint8_t *elf;
    __shared__ const r64::UOp *code;
    if (k >= c->nslots) return;
    Job *J = &c->jobs[k];
    for (;;) {
        if (t == 0) {
            uint32_t st;
            for (;;) {
                stop = cv_stopping(c);
                st = cv_ld_acq(&J->state);
                if (st == CJ_ABANDONED) { cv_st_rel(&J->state, CJ_FREE); continue; }   // given up before it started
                // RUN -> BUSY atomically: the worker may give up at the same moment (RUN -> ABANDONED)
                if (st == CJ_RUN) { if (atomicCAS(&J->state, CJ_RUN, CJ_BUSY) == CJ_RUN) break; continue; }
                if (stop || c->oneshot) break;
                __nanosleep(20000);
            }
            go = st == CJ_RUN;
            if (go) { J->t_start = cv_ns(); CVU32(J->phase) = CP_LOAD; cv_mirror(c, k, CJ_BUSY, CP_LOAD, 0, 0); }
            else stop = 1;
        }
        __syncthreads();
        if (stop && !go) break;
        {   // fresh process memory
            uint4 *r = (uint4 *)J->ram;
            const uint4 z = make_uint4(0, 0, 0, 0);
            for (uint32_t i = t; i < c->ram_size / 16; i += nt) r[i] = z;
            uint4 *km = (uint4 *)J->kmem;
            for (uint32_t i = t; i < lx::KSIZE / 16; i += nt) km[i] = z;
        }
        if (t == 0) {
            const bool sys = J->sys >= 0 && (uint32_t)J->sys < c->nsys;
            elf = sys ? c->sys[J->sys].elf : J->elf;
            const uint32_t len = sys ? c->sys[J->sys].len : J->elf_len;
            lerr = elf ? (uint32_t)r64::elf_parse(elf, len, c->ram_size - r64::SCRATCH - CVM_STACK - (1u << 20), I) : 1u;
            if (!lerr && sys) { code = c->sys[J->sys].code; lo = c->sys[J->sys].lo; nw = c->sys[J->sys].nw; }
            else if (!lerr) {
                code = J->code; lo = I.text_lo; nw = (I.text_hi - I.text_lo) / 4;
                if (nw > J->code_cap) nw = 0;     // too much text to pre-decode: decode from RAM as it runs
            }
            J->load_err = lerr;
        }
        __syncthreads();
        if (!lerr) {
            r64::elf_copy(elf, I, J->ram, t, nt);
            __syncthreads();
            if (code == J->code)
                for (uint32_t i = t; i <= nw; i += nt) {
                    const uint32_t a = lo + 4 * i;
                    J->code[i] = i < nw ? r64::decode(*(const uint32_t *)(J->ram + a), a) : r64::UOp{r64::SENTINEL, 0, 0, 0, 0};
                }
        }
        __threadfence();
        __syncthreads();
        if (t == 0) {
            J->setup_us = (uint32_t)((cv_ns() - J->t_start) / 1000);
            J->end = lerr ? (lerr == 3 ? CE_TOOBIG : CE_NOEXEC) : cv_run(c, J, k, I, elf, code, lo, nw);
            J->t_end = cv_ns();
            atomicAdd(&c->calls, 1ull); atomicAdd(&c->instr, (unsigned long long)J->icount);
            atomicAdd(&c->run_ns, (unsigned long long)(J->t_end - J->t_start));
            atomicAdd(&c->wait_ns, (unsigned long long)(J->t_start - J->t_post));
            __threadfence();
            CVU32(J->phase) = CP_DONE;
            cv_mirror(c, k, CJ_DONE, CP_DONE, J->pc, J->icount);
            // BUSY -> DONE; if the worker gave up meanwhile (ABANDONED), nobody reads the results: free the slot
            if (atomicCAS(&J->state, CJ_BUSY, CJ_DONE) != CJ_BUSY) cv_st_rel(&J->state, CJ_FREE);
        }
        __syncthreads();
        if (c->oneshot) {   // test mode: run every posted slot once, then exit
            if (t == 0) stop = 1;
            __syncthreads();
            break;
        }
    }
}

// ------------------------------------------------------------------ host side
static Ctl *g_dctl = nullptr;
static uint32_t g_nslots = 0;
static cudaStream_t g_stream = nullptr;

#define CCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cvm: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return nullptr; } } while (0)

namespace {
struct ImgView { const uint8_t *fs; };
int32_t img_find(const std::vector<uint8_t> &img, const char *path) {
    // the RVFS hash (linux.h): fnv1a32(path) & (hcap - 1), linear probing
    uint32_t hcap, hash_off;
    memcpy(&hcap, &img[8], 4); memcpy(&hash_off, &img[16], 4);
    const uint32_t n = (uint32_t)strlen(path);
    uint32_t s = lx::fnv32(path, n) & (hcap - 1);
    for (uint32_t probe = 0; probe < hcap; probe++) {
        uint32_t e; memcpy(&e, &img[hash_off + 4 * s], 4);
        if (!e) return -1;
        const uint32_t i = e - 1;
        if (lx::ent(img.data(), i, lx::E_PLEN) == n && !memcmp(lx::ent_path(img.data(), i), path, n)) return (int32_t)i;
        s = (s + 1) & (hcap - 1);
    }
    return -1;
}
}  // namespace

extern "C" int cvm_enabled() { return g_dctl != nullptr; }

// AGENTD_CC_FS: the /usr image (RVFS, `rv64run --mkfs`) holding /usr/bin/tcc and its headers and libraries.
// AGENTD_CC_RAM: guest RAM per slot (default 64 MiB).
extern "C" void *cvm_prepare_ex(uint32_t nslots, uint64_t budget, int oneshot) {
    const char *path = getenv("AGENTD_CC_FS");
    if (!path || !*path || !nslots) return nullptr;
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cvm: cannot open %s: the C toolchain stays unavailable\n", path); return nullptr; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> img(n);
    if (fread(img.data(), 1, n, f) != (size_t)n) { fclose(f); return nullptr; }
    fclose(f);
    uint32_t magic; memcpy(&magic, img.data(), 4);
    if (magic != lx::FS_MAGIC) { fprintf(stderr, "cvm: %s is not an RVFS image\n", path); return nullptr; }
    Ctl H; memset(&H, 0, sizeof H);
    const char *rs = getenv("AGENTD_CC_RAM");
    H.magic = CVM_MAGIC; H.nslots = nslots; H.ram_size = rs ? (uint32_t)strtoul(rs, nullptr, 0) : 64u << 20;
    H.ocap = 1u << 20; H.budget = budget; H.oneshot = (uint32_t)oneshot;
    {   // the watchdog: wall-clock seconds per job (cvm_abi.h)
        const char *to = getenv("AGENTD_CC_TIMEOUT");
        const double sec = to ? atof(to) : 300.0;
        H.timeout_ns = sec > 0 ? (uint64_t)(sec * 1e9) : 0;
    }
    uint8_t *p;
    CCK(cudaMalloc(&p, img.size())); CCK(cudaMemcpy(p, img.data(), img.size(), cudaMemcpyHostToDevice)); H.fs = p;
    // system programs: pre-decoded once
    static const char *sysp[] = {"/usr/bin/tcc"};
    for (const char *sp : sysp) {
        int32_t e = img_find(img, sp);
        if (e < 0) { fprintf(stderr, "cvm: %s missing from %s\n", sp, path); return nullptr; }
        const uint8_t *eb = lx::ent_data(img.data(), (uint32_t)e);
        const uint32_t el = lx::ent(img.data(), (uint32_t)e, lx::E_SIZE);
        r64::ElfInfo I;
        if (r64::elf_parse(eb, el, H.ram_size - r64::SCRATCH - CVM_STACK - (1u << 20), I)) { fprintf(stderr, "cvm: %s is not a static riscv64 executable that fits\n", sp); return nullptr; }
        Sys &S = H.sys[H.nsys++];
        S.elf = H.fs + (eb - img.data()); S.len = el; S.lo = I.text_lo; S.nw = (I.text_hi - I.text_lo) / 4;
        std::vector<r64::UOp> code(S.nw + 1);
        for (uint32_t i = 0; i < S.nw; i++) {
            const uint32_t a = S.lo + 4 * i;
            uint32_t w = 0;
            for (uint32_t k = 0; k < I.nseg; k++) {
                const r64::ElfSeg &g = I.seg[k];
                if (a >= g.vaddr && a + 4 <= g.vaddr + g.filesz) { memcpy(&w, eb + g.off + (a - g.vaddr), 4); break; }
            }
            code[i] = r64::decode(w, a);
        }
        code[S.nw] = r64::UOp{r64::SENTINEL, 0, 0, 0, 0};
        CCK(cudaMalloc(&p, code.size() * sizeof(r64::UOp)));
        CCK(cudaMemcpy(p, code.data(), code.size() * sizeof(r64::UOp), cudaMemcpyHostToDevice));
        S.code = (const r64::UOp *)p;
    }
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    const uint32_t code_cap = 1u << 18;   // 1 MiB of text per workspace program
    const size_t per = (size_t)H.ram_size + lx::KSIZE + code_cap * sizeof(r64::UOp) + (64u << 10) + (4u << 20) + 2 * (size_t)H.ocap;
    if (per * nslots + (256ull << 20) > fr) { fprintf(stderr, "cvm: not enough device memory (%.0f MiB needed)\n", per * nslots / 1048576.0); return nullptr; }
    std::vector<Job> jobs(nslots);
    memset(jobs.data(), 0, sizeof(Job) * nslots);
    for (uint32_t k = 0; k < nslots; k++) {
        Job &J = jobs[k];
        CCK(cudaMalloc(&J.ram, H.ram_size)); CCK(cudaMalloc(&J.kmem, lx::KSIZE));
        CCK(cudaMalloc(&J.code, (code_cap + 1) * sizeof(r64::UOp))); J.code_cap = code_cap;
        J.args_cap = 64u << 10; J.incap = 4u << 20;
        CCK(cudaMalloc(&J.args, J.args_cap)); CCK(cudaMalloc(&J.inbuf, J.incap));
        CCK(cudaMalloc(&J.obuf[0], H.ocap)); CCK(cudaMalloc(&J.obuf[1], H.ocap));
    }
    Job *dj; CCK(cudaMalloc(&dj, sizeof(Job) * nslots));
    CCK(cudaMemcpy(dj, jobs.data(), sizeof(Job) * nslots, cudaMemcpyHostToDevice));
    H.jobs = dj;
    CCK(cudaMalloc(&g_dctl, sizeof(Ctl)));
    CCK(cudaMemcpy(g_dctl, &H, sizeof(Ctl), cudaMemcpyHostToDevice));
    g_nslots = nslots;
    cudaFuncAttributes fa; CCK(cudaFuncGetAttributes(&fa, cvm_kernel));   // load now (lazy loading would wait behind the resident loop)
    CCK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
    CCK(cudaDeviceSynchronize());
    fprintf(stderr, "cvm: %s: %u job slots x %.0f MiB, /usr image %.1f MiB, tcc %u code words; kernel %zu B local, %d regs\n", path,
            nslots, per / 1048576.0, img.size() / 1048576.0, H.sys[0].nw, fa.localSizeBytes, fa.numRegs);
    return g_dctl;
}
extern "C" void *cvm_prepare(uint32_t nslots, uint64_t budget) { return cvm_prepare_ex(nslots, budget, 0); }

extern "C" int cvm_set_mirror(void *dev_ptr, uint32_t stride, uint32_t nslots) {
    if (!g_dctl) return 0;
    uint8_t *p = (uint8_t *)dev_ptr; const uint32_t n = nslots < g_nslots ? nslots : g_nslots;
    if (cudaMemcpy((uint8_t *)g_dctl + offsetof(Ctl, mirror), &p, sizeof p, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy((uint8_t *)g_dctl + offsetof(Ctl, mirror_stride), &stride, 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    return cudaMemcpy((uint8_t *)g_dctl + offsetof(Ctl, mirror_n), &n, 4, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

extern "C" int cvm_set_stop(const uint32_t *dev_flag) {
    if (!g_dctl) return 0;
    return cudaMemcpy((uint8_t *)g_dctl + offsetof(Ctl, stopp), &dev_flag, sizeof(dev_flag), cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

extern "C" int cvm_fold(void *graph) {
    if (!g_dctl) return 0;
    void *args[] = {&g_dctl};
    cudaKernelNodeParams kp = {};
    kp.func = (void *)cvm_kernel; kp.gridDim = dim3(g_nslots); kp.blockDim = dim3(128); kp.sharedMemBytes = 0; kp.kernelParams = args;
    cudaGraphNode_t nd;
    if (cudaGraphAddKernelNode(&nd, (cudaGraph_t)graph, nullptr, 0, &kp) != cudaSuccess) { fprintf(stderr, "cvm: fold failed\n"); return -1; }
    return 0;
}

extern "C" int cvm_launch(void *) {
    if (!g_dctl) return 0;
    cvm_kernel<<<g_nslots, 128, 0, g_stream>>>(g_dctl);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Debug dump of the job slots and the last watchdog event (text into out). Reads device memory on cvm's own
// non-blocking stream, so it works while the persistent kernel runs. Returns the length.
extern "C" int cvm_dump(char *out, int cap) {
    if (!g_dctl || cap <= 0) return 0;
    // its own stream: ds holds the persistent kernel, a copy queued there would wait for it forever
    static cudaStream_t ds = nullptr;
    if (!ds && cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking) != cudaSuccess) return 0;
    Ctl h; std::vector<Job> jobs(g_nslots);
    if (cudaMemcpyAsync(&h, g_dctl, sizeof h, cudaMemcpyDeviceToHost, ds) != cudaSuccess) return 0;
    if (cudaStreamSynchronize(ds) != cudaSuccess) return 0;
    if (cudaMemcpyAsync(jobs.data(), h.jobs, sizeof(Job) * g_nslots, cudaMemcpyDeviceToHost, ds) != cudaSuccess) return 0;
    if (cudaStreamSynchronize(ds) != cudaSuccess) return 0;
    uint64_t now = 0;
    int n = snprintf(out, cap, "cvm: %u slots, %llu jobs, timeout %.0f s; watchdog events %llu (last: where %u slot %d state %u phase %u pc 0x%llx icount %llu)\n",
                     g_nslots, (unsigned long long)h.calls, h.timeout_ns / 1e9, (unsigned long long)h.wd.count, h.wd.where, (int)h.wd.slot,
                     h.wd.state, h.wd.phase, (unsigned long long)h.wd.pc, (unsigned long long)h.wd.icount);
    for (uint32_t k = 0; k < g_nslots && n < cap; k++) {
        const Job &J = jobs[k];
        if (J.live_ns > now) now = J.live_ns;
        n += snprintf(out + n, cap - n, "  slot %u: state %u phase %u end %u pc 0x%llx icount %llu (live pc 0x%llx icount %llu at %llu ns) posted %llu deadline %llu\n",
                      k, J.state, J.phase, J.end, (unsigned long long)J.pc, (unsigned long long)J.icount, (unsigned long long)J.live_pc,
                      (unsigned long long)J.live_icount, (unsigned long long)J.live_ns, (unsigned long long)J.t_post, (unsigned long long)J.deadline);
    }
    return n < cap ? n : cap;
}

extern "C" void cvm_stop() {
    if (!g_dctl) return;
    uint32_t one = 1;
    static cudaStream_t ss = nullptr;     // not g_stream: that one holds the persistent kernel
    if (!ss && cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking) != cudaSuccess) return;
    cudaMemcpyAsync((uint8_t *)g_dctl + offsetof(Ctl, stop), &one, 4, cudaMemcpyHostToDevice, ss);
    cudaStreamSynchronize(ss);
}
