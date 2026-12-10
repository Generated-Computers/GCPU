// rvvm GPU runtime: device batch layout and the per-thread hart accessor. Shared by the
// interpreter kernels (gpu.cu, nvcc) and the generated JIT kernels (NVRTC).
#pragma once
#ifndef RVVM_NVRTC
#include <cstddef>
#endif
#include "exec.h"

namespace rv {

struct ProgDev { uint32_t code_off, text_lo, nwords, entry; };

// Structure-of-arrays hart state in device memory; stdout rings in mapped host memory.
struct DevBatch {
    uint32_t n, ram_size, ring_cap, nprogs;
    uint32_t *regs;  // [32][n]: x_r of hart h at regs[r * n + h] (row 0 unused)
    uint32_t *pc, *status, *cause, *tval, *exit_code, *resv, *mscratch, *brk, *brk_lo, *brk_hi, *flags, *prog;
    uint32_t *wpos;             // progress of a write() blocked on a full ring
    uint32_t *out_head;         // bytes written so far
    uint32_t *out_tail;         // bytes drained by the host (uploaded between launches)
    uint32_t *out_part;         // bytes of the current, partially filled ring word
    unsigned long long *icount;
    uint8_t *ram;               // n * ram_size bytes, layout chosen at compile time
    const UOp *code;            // pre-decoded code of all programs (+1 SENTINEL each)
    const ProgDev *progs;
    uint32_t *rdata;            // ring words, interleaved across harts (mapped host memory)
    unsigned long long budget;  // absolute per-hart limit (~0 = none)
    unsigned long long slice;   // max instructions per hart in one launch
    const uint8_t *fs;          // Linux mode: shared read-only file-system image (or null)
    uint8_t *kmem;              // Linux mode: kernel areas, ksize bytes per hart (null = off)
    lx::HartIO *hio;            // optional per-hart I/O (null = none)
    uint32_t ksize;
    unsigned int *live;         // out: harts still runnable after the launch
    unsigned long long *retired;  // out: instructions retired during the launch
};

enum : uint32_t { HF_SMC = 1 };

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)  // hart flag: fetch/decode from RAM (after FENCE.I)

// LAYOUT 0: hart h's RAM is the contiguous range [h * ram_size, (h+1) * ram_size).
// LAYOUT 1: word-interleaved, word w of hart h at index w * n + h, so harts running the same
//           code touch adjacent words (coalesced stack/global accesses).
template <int LAYOUT, int STRIDE>
struct GHart {
    uint32_t* R;  // register file: x_i at R[i * STRIDE] (shared memory or local array)
    uint32_t pc, ram_size, hart, mscratch, resv, cause, tval, exit_code, brk, brk_lo, brk_hi, flags, wpos;
    uint8_t* kmem;
    const uint8_t* fs;
    lx::HartIO* io;
    unsigned long long icount;
    uint8_t* base;
    size_t stride4;  // n * 4 (LAYOUT 1)
    uint32_t ohead, otail, opart, ocap, nh;
    uint32_t* rdata;  // this hart's first ring word; word j at rdata[j * nh]

    __device__ __forceinline__ uint32_t& x(int i) { return R[i * STRIDE]; }
    __device__ __forceinline__ uint8_t* p(uint32_t a) {
        return LAYOUT == 0 ? base + a : base + (size_t)(a >> 2) * stride4 + (a & 3);
    }
    // free bytes, keeping a 4-byte margin so a partial-word store never clobbers undrained data
    __device__ __forceinline__ uint32_t out_free() {
        if (!ocap) return 0x7fffffffu;
        uint32_t used = ohead - otail + 4;
        return used >= ocap ? 0u : ocap - used;
    }
    __device__ __forceinline__ void out_put(uint8_t c) {
        opart |= (uint32_t)c << (8 * (ohead & 3));
        ohead++;
        if (ocap && (ohead & 3) == 0) {
            rdata[(size_t)(((ohead - 4) >> 2) & ((ocap >> 2) - 1)) * nh] = opart;
            opart = 0;
        } else if ((ohead & 3) == 0) opart = 0;
    }
    __device__ __forceinline__ void out_commit() {  // publish a partially filled last word
        if (ocap && (ohead & 3)) rdata[(size_t)((ohead >> 2) & ((ocap >> 2) - 1)) * nh] = opart;
    }

    __device__ __forceinline__ void load_state(const DevBatch& d, uint32_t h) {
        hart = h; ram_size = d.ram_size;
        pc = d.pc[h]; mscratch = d.mscratch[h]; resv = d.resv[h]; cause = d.cause[h]; tval = d.tval[h];
        exit_code = d.exit_code[h]; brk = d.brk[h]; brk_lo = d.brk_lo[h]; brk_hi = d.brk_hi[h]; flags = d.flags[h]; wpos = d.wpos[h];
        icount = d.icount[h];
        kmem = d.kmem ? d.kmem + (size_t)h * d.ksize : nullptr; fs = d.fs; io = d.hio ? d.hio + h : nullptr;
        base = LAYOUT == 0 ? d.ram + (size_t)h * d.ram_size : d.ram + (size_t)h * 4;
        stride4 = (size_t)d.n * 4;
        ohead = d.out_head[h]; otail = d.out_tail[h]; opart = d.out_part[h]; ocap = d.ring_cap; nh = d.n;
        rdata = d.rdata + h;
    }
    __device__ __forceinline__ void store_state(const DevBatch& d, uint32_t st) {
        uint32_t h = hart;
        d.pc[h] = pc; d.mscratch[h] = mscratch; d.resv[h] = resv; d.cause[h] = cause; d.tval[h] = tval;
        d.exit_code[h] = exit_code; d.brk[h] = brk; d.flags[h] = flags; d.wpos[h] = wpos; d.icount[h] = icount;
        d.out_head[h] = ohead; d.out_part[h] = opart; d.status[h] = st;
    }
};

// Fetch for pcs outside the pre-decoded text (or after FENCE.I): decode from the hart's RAM.
template <class H>
__device__ __forceinline__ bool slow_fetch(H& s, UOp& u) {
    if (s.pc & 3) { s.cause = C_FETCH_MISALIGNED; s.tval = s.pc; return false; }
    if (s.pc > s.ram_size - 4) { s.cause = C_FETCH_FAULT; s.tval = s.pc; return false; }
    u = decode(*(const uint32_t*)s.p(s.pc), s.pc);
    return true;
}

// Handle a non-EV_OK event. Returns true if the hart must stop for this launch; st is updated
// for terminal states (a blocked hart stays ST_RUNNING and is retried after the host drains).
template <class H>
__device__ __forceinline__ bool on_event(int ev, H& s, uint32_t& st) {
    switch (ev) {
    case EV_ECALL: {
        int r = syscall(s);
        if (r == SC_BLOCK) return true;
        s.icount++;
        if (r == SC_EXIT) { st = ST_EXITED; return true; }
        return false;
    }
    case EV_FENCE_I: s.flags |= HF_SMC; s.icount++; return false;
    case EV_REDISPATCH: return false;
    case EV_BLOCK: return true;
    case EV_EBREAK: st = ST_BREAK; return true;
    default: st = ST_FAULT; return true;
    }
}

// Cold path: the hart is copied into a local object, so the hot interpreter state of the
// caller never has its address taken (linux_syscall is noinline and takes H&: passing the live
// hart would demote pc/icount/base/... to local memory for every instruction).
template <class H>
__device__ __noinline__ bool on_event_cold(int ev, H& s, uint32_t& st) { return on_event(ev, s, st); }
template <class H>
__device__ __forceinline__ bool on_event_reg(int ev, H& s, uint32_t& st) {
    H t = s; bool r = on_event_cold(ev, t, st); s = t; return r;
}

// Hot path of the GPU interpreters: the common RV32IM ops with few, short branches (a single GPU
// thread has no branch prediction and a small instruction cache, so exec()'s 70-way switch tree
// costs ~200 cycles per guest instruction). Returns false, with nothing changed, for anything
// else (CSR, AMO, ECALL, faults, misaligned or non-RAM accesses, ...): the caller then runs exec().
template <class H>
__device__ __forceinline__ bool fast_exec(const UOp u, H& h) {
    const uint32_t imm = u.imm, pc = h.pc;
    const uint32_t a = h.x(u.rs1), b = h.x(u.rs2);
    uint32_t r, npc = pc + 4, addr = a + imm;
#define RD(v) do { h.x(u.rd) = (v); h.pc = npc; return true; } while (0)
#define BR(c) do { h.pc = (c) ? imm : npc; return true; } while (0)
    switch (u.op) {
    case NOP: h.pc = npc; return true;
    case LI: RD(imm);
    case ADDI: RD(a + imm);
    case SLTI: RD((uint32_t)((int32_t)a < (int32_t)imm));
    case SLTIU: RD((uint32_t)(a < imm));
    case XORI: RD(a ^ imm);
    case ORI: RD(a | imm);
    case ANDI: RD(a & imm);
    case SLLI: RD(a << imm);
    case SRLI: RD(a >> imm);
    case SRAI: RD((uint32_t)((int32_t)a >> imm));
    case ADD: RD(a + b);
    case SUB: RD(a - b);
    case SLL: RD(a << (b & 31));
    case SLT: RD((uint32_t)((int32_t)a < (int32_t)b));
    case SLTU: RD((uint32_t)(a < b));
    case XOR: RD(a ^ b);
    case SRL: RD(a >> (b & 31));
    case SRA: RD((uint32_t)((int32_t)a >> (b & 31)));
    case OR: RD(a | b);
    case AND: RD(a & b);
    case MUL: RD(a * b);
    case MULHU: RD(__umulhi(a, b));
    case MULH: RD((uint32_t)__mulhi((int32_t)a, (int32_t)b));
    case LW: if ((addr & 3) || addr > h.ram_size - 4) return false; r = *(const uint32_t*)h.p(addr); RD(r);
    case LBU: if (addr >= h.ram_size) return false; r = *h.p(addr); RD(r);
    case LB: if (addr >= h.ram_size) return false; r = (uint32_t)(int32_t)(int8_t)*h.p(addr); RD(r);
    case LHU: if ((addr & 1) || addr > h.ram_size - 2) return false; r = *(const uint16_t*)h.p(addr); RD(r);
    case LH: if ((addr & 1) || addr > h.ram_size - 2) return false; r = (uint32_t)(int32_t)*(const int16_t*)h.p(addr); RD(r);
    case SW: if ((addr & 3) || addr > h.ram_size - 4) return false; *(uint32_t*)h.p(addr) = b; h.pc = npc; return true;
    case SB: if (addr >= h.ram_size) return false; *h.p(addr) = (uint8_t)b; h.pc = npc; return true;
    case SH: if ((addr & 1) || addr > h.ram_size - 2) return false; *(uint16_t*)h.p(addr) = (uint16_t)b; h.pc = npc; return true;
    case BEQ: BR(a == b);
    case BNE: BR(a != b);
    case BLT: BR((int32_t)a < (int32_t)b);
    case BGE: BR((int32_t)a >= (int32_t)b);
    case BLTU: BR(a < b);
    case BGEU: BR(a >= b);
    case JAL: h.x(u.rd) = npc; h.pc = imm; return true;
    case JALR: h.x(u.rd) = npc; h.pc = (a + imm) & ~1u; return true;
    default: return false;
    }
#undef RD
#undef BR
}

// exec() for the rare ops, out of line (on a local copy of the hart, see on_event_reg)
template <class H>
__device__ __noinline__ int exec_cold_(const UOp u, H& s) { return exec(u, s); }
template <class H>
__device__ __forceinline__ int exec_cold(const UOp u, H& s) { H t = s; int r = exec_cold_(u, t); s = t; return r; }

#endif  // device code

}  // namespace rv
