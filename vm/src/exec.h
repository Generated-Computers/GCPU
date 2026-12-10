// rvvm: execution semantics of one micro-op, shared by the CPU interpreter, the GPU
// interpreter and the JIT's fallback path. Parameterised over a hart accessor H:
//   uint32_t& x(int i)      register file (index 0 always reads 0; index 32 is a write sink)
//   uint32_t pc, ram_size, hart, mscratch, resv, cause, tval, exit_code, brk, brk_lo, brk_hi, wpos
//   uint64_t icount
//   uint8_t* p(uint32_t a)  pointer to guest byte a (a < ram_size); layout is the accessor's choice
//   uint32_t out_free()     free bytes in the stdout ring;  void out_put(uint8_t); void out_commit()
//   uint8_t* kmem           Linux mode (linux.h) if non-null: the hart's kernel area (not guest memory)
//   const uint8_t* fs       read-only file-system image shared by the batch (Linux mode)
//   lx::HartIO* io          optional per-hart I/O (zygote request, stdin, stdout/stderr buffers, workspace)
#pragma once
#include "rv.h"
#include "linux.h"

namespace rv {

// EV_BLOCK: not retired because the stdout ring is full (UART store); retry after a drain.
// EV_REDISPATCH: SENTINEL reached (pc left the pre-decoded text); nothing happened.
enum Ev : int { EV_OK = 0, EV_ECALL, EV_FAULT, EV_EBREAK, EV_FENCE_I, EV_BLOCK, EV_REDISPATCH };
enum Sc : int { SC_CONT = 0, SC_EXIT, SC_BLOCK };

template <class H>
RV_HD bool load(H& h, uint32_t a, uint8_t op, uint32_t& v) {
    uint32_t n = op == LW ? 4u : (op == LH || op == LHU) ? 2u : 1u;
    if (a <= h.ram_size - n) {
        if ((a & (n - 1)) == 0) {
            v = n == 4 ? *(const uint32_t*)h.p(a) : n == 2 ? *(const uint16_t*)h.p(a) : *h.p(a);
        } else {  // misaligned: emulated byte by byte (RAM only)
            v = 0;
            for (uint32_t i = 0; i < n; i++) v |= (uint32_t)*h.p(a + i) << (8 * i);
        }
    } else if (a - UART_BASE < UART_SIZE) {
        v = (a - UART_BASE == 5) ? 0x20u : 0u;
    } else {
        h.cause = C_LOAD_FAULT; h.tval = a; return false;
    }
    if (op == LB) v = (uint32_t)(int32_t)(int8_t)v;
    else if (op == LH) v = (uint32_t)(int32_t)(int16_t)v;
    return true;
}

template <class H>
RV_HD int store(H& h, uint32_t a, uint8_t op, uint32_t v) {  // returns 0 ok, 1 fault, 2 uart-blocked
    uint32_t n = op == SW ? 4u : op == SH ? 2u : 1u;
    if (a <= h.ram_size - n) {
        if ((a & (n - 1)) == 0) {
            if (n == 4) *(uint32_t*)h.p(a) = v;
            else if (n == 2) *(uint16_t*)h.p(a) = (uint16_t)v;
            else *h.p(a) = (uint8_t)v;
        } else {
            for (uint32_t i = 0; i < n; i++) *h.p(a + i) = (uint8_t)(v >> (8 * i));
        }
        return 0;
    }
    if (a - UART_BASE < UART_SIZE) {
        if (a == UART_BASE) {
            if (h.out_free() == 0) return 2;
            h.out_put((uint8_t)v);
            h.out_commit();
        }
        return 0;
    }
    h.cause = C_STORE_FAULT; h.tval = a; return 1;
}

template <class H>
RV_HD bool csr_read(H& h, uint32_t csr, uint32_t& v) {
    switch (csr) {
    case CSR_CYCLE: case CSR_TIME: case CSR_INSTRET: case CSR_MCYCLE: case CSR_MINSTRET:
        v = (uint32_t)h.icount; return true;
    case CSR_CYCLEH: case CSR_TIMEH: case CSR_INSTRETH: case CSR_MCYCLEH: case CSR_MINSTRETH:
        v = (uint32_t)(h.icount >> 32); return true;
    case CSR_MHARTID: v = h.hart; return true;
    case CSR_MSCRATCH: v = h.mscratch; return true;
    }
    return false;
}

// Execute u at h.pc. On EV_OK the instruction retired and h.pc is the next pc. EV_ECALL leaves
// pc unchanged (the caller runs the syscall). EV_FENCE_I retired (pc advanced). EV_FAULT /
// EV_EBREAK did not retire; cause/tval are set.
template <class H>
RV_HD int exec(const UOp u, H& h) {
    const uint32_t a = h.x(u.rs1), b = h.x(u.rs2), imm = u.imm, pc = h.pc;
    uint32_t npc = pc + 4;
    switch (u.op) {
    case NOP: break;
    case LI: h.x(u.rd) = imm; break;
    case ADDI: h.x(u.rd) = a + imm; break;
    case SLTI: h.x(u.rd) = (int32_t)a < (int32_t)imm; break;
    case SLTIU: h.x(u.rd) = a < imm; break;
    case XORI: h.x(u.rd) = a ^ imm; break;
    case ORI: h.x(u.rd) = a | imm; break;
    case ANDI: h.x(u.rd) = a & imm; break;
    case SLLI: h.x(u.rd) = a << imm; break;
    case SRLI: h.x(u.rd) = a >> imm; break;
    case SRAI: h.x(u.rd) = (uint32_t)((int32_t)a >> imm); break;
    case ADD: h.x(u.rd) = a + b; break;
    case SUB: h.x(u.rd) = a - b; break;
    case SLL: h.x(u.rd) = a << (b & 31); break;
    case SLT: h.x(u.rd) = (int32_t)a < (int32_t)b; break;
    case SLTU: h.x(u.rd) = a < b; break;
    case XOR: h.x(u.rd) = a ^ b; break;
    case SRL: h.x(u.rd) = a >> (b & 31); break;
    case SRA: h.x(u.rd) = (uint32_t)((int32_t)a >> (b & 31)); break;
    case OR: h.x(u.rd) = a | b; break;
    case AND: h.x(u.rd) = a & b; break;
    case MUL: h.x(u.rd) = a * b; break;
    case MULH: h.x(u.rd) = (uint32_t)(((int64_t)(int32_t)a * (int64_t)(int32_t)b) >> 32); break;
    case MULHSU: h.x(u.rd) = (uint32_t)(((int64_t)(int32_t)a * (int64_t)(uint64_t)b) >> 32); break;
    case MULHU: h.x(u.rd) = (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32); break;
    case DIV:
        h.x(u.rd) = b == 0 ? 0xffffffffu : (a == 0x80000000u && b == 0xffffffffu) ? a
                  : (uint32_t)((int32_t)a / (int32_t)b);
        break;
    case DIVU: h.x(u.rd) = b == 0 ? 0xffffffffu : a / b; break;
    case REM:
        h.x(u.rd) = b == 0 ? a : (a == 0x80000000u && b == 0xffffffffu) ? 0u
                  : (uint32_t)((int32_t)a % (int32_t)b);
        break;
    case REMU: h.x(u.rd) = b == 0 ? a : a % b; break;
    case LB: case LH: case LW: case LBU: case LHU: {
        uint32_t v;
        if (!load(h, a + imm, u.op, v)) return EV_FAULT;
        h.x(u.rd) = v;
        break;
    }
    case SB: case SH: case SW: {
        int r = store(h, a + imm, u.op, b);
        if (r == 1) return EV_FAULT;
        if (r == 2) return EV_BLOCK;
        break;
    }
    case LR_W: case SC_W: case AMOSWAP: case AMOADD: case AMOXOR: case AMOAND: case AMOOR:
    case AMOMIN: case AMOMAX: case AMOMINU: case AMOMAXU: {
        if ((a & 3) || a > h.ram_size - 4) {
            h.cause = (a & 3) ? (u.op == LR_W ? C_LOAD_MISALIGNED : C_STORE_MISALIGNED)
                              : (u.op == LR_W ? C_LOAD_FAULT : C_STORE_FAULT);
            h.tval = a;
            return EV_FAULT;
        }
        uint32_t* m = (uint32_t*)h.p(a);
        uint32_t old = *m, nv = 0;
        bool wr = true;
        switch (u.op) {
        case LR_W: h.resv = a; wr = false; break;
        case SC_W: wr = h.resv == a; old = wr ? 0u : 1u; nv = b; h.resv = 1; break;
        case AMOSWAP: nv = b; break;
        case AMOADD: nv = old + b; break;
        case AMOXOR: nv = old ^ b; break;
        case AMOAND: nv = old & b; break;
        case AMOOR: nv = old | b; break;
        case AMOMIN: nv = (int32_t)old < (int32_t)b ? old : b; break;
        case AMOMAX: nv = (int32_t)old > (int32_t)b ? old : b; break;
        case AMOMINU: nv = old < b ? old : b; break;
        default: nv = old > b ? old : b; break;
        }
        if (wr) *m = nv;
        h.x(u.rd) = old;
        break;
    }
    case CSRRW: case CSRRS: case CSRRC: case CSRRWI: case CSRRSI: case CSRRCI: {
        uint32_t old;
        if (!csr_read(h, imm, old)) { h.cause = C_ILLEGAL; h.tval = 0; return EV_FAULT; }
        bool is_imm = u.op >= CSRRWI;
        uint32_t src = is_imm ? (uint32_t)u.rs1 : a;
        uint8_t kind = is_imm ? (uint8_t)(u.op - CSRRWI) : (uint8_t)(u.op - CSRRW);  // 0 W, 1 S, 2 C
        if (kind == 0 || u.rs1 != 0) {
            if (imm != CSR_MSCRATCH) { h.cause = C_ILLEGAL; h.tval = 0; return EV_FAULT; }
            h.mscratch = kind == 0 ? src : kind == 1 ? (old | src) : (old & ~src);
        }
        h.x(u.rd) = old;
        break;
    }
    case BEQ: if (a == b) npc = imm; break;
    case BNE: if (a != b) npc = imm; break;
    case BLT: if ((int32_t)a < (int32_t)b) npc = imm; break;
    case BGE: if ((int32_t)a >= (int32_t)b) npc = imm; break;
    case BLTU: if (a < b) npc = imm; break;
    case BGEU: if (a >= b) npc = imm; break;
    case JAL: h.x(u.rd) = npc; npc = imm; break;
    case JALR: h.x(u.rd) = npc; npc = (a + imm) & ~1u; break;
    case ECALL: return EV_ECALL;
    case EBREAK: h.cause = C_BREAKPOINT; h.tval = pc; return EV_EBREAK;
    case FENCE_I: h.pc = npc; return EV_FENCE_I;
    case SENTINEL: return EV_REDISPATCH;
    default: h.cause = C_ILLEGAL; h.tval = imm; return EV_FAULT;
    }
    h.pc = npc;
    return EV_OK;
}

// ECALL. SC_CONT: retired, a0 = result, pc advanced. SC_EXIT: retired, hart stops.
// SC_BLOCK: not retired (stdout ring full); the same ecall resumes after the host drains the ring.
template <class H>
RV_HD int syscall(H& h) {
    if (h.kmem) return lx::linux_syscall(h);
    const uint32_t n = h.x(17), a0 = h.x(10), a1 = h.x(11), a2 = h.x(12);
    int32_t ret = 0;
    switch (n) {
    case SYS_EXIT: case SYS_EXIT_GROUP:
        h.exit_code = a0; h.pc += 4; return SC_EXIT;
    case SYS_PUTCHAR:  // gcpu-compatible: a0 is left unchanged
        if (h.out_free() == 0) return SC_BLOCK;
        h.out_put((uint8_t)a0); h.out_commit(); h.pc += 4; return SC_CONT;
    case SYS_WRITE:  // always completes in full; if the ring fills up the hart blocks with the
                     // progress kept in h.wpos and resumes the same ecall after the host drains
        if (a0 != 1 && a0 != 2) { ret = E_BADF; break; }
        if (a2 > h.ram_size || a1 > h.ram_size - a2) { ret = E_FAULT; break; }
        {
            uint32_t done = h.wpos, k = h.out_free();
            if (k > a2 - done) k = a2 - done;
            for (uint32_t i = 0; i < k; i++) h.out_put(*h.p(a1 + done + i));
            h.out_commit();
            done += k;
            if (done < a2) { h.wpos = done; return SC_BLOCK; }
            h.wpos = 0;
            ret = (int32_t)a2;
        }
        break;
    case SYS_READ: ret = a0 == 0 ? 0 : E_BADF; break;
    case SYS_BRK:
        if (a0 >= h.brk_lo && a0 <= h.brk_hi) h.brk = a0;
        ret = (int32_t)h.brk;
        break;
    default: ret = E_NOSYS; break;
    }
    h.x(10) = (uint32_t)ret;
    h.pc += 4;
    return SC_CONT;
}

}  // namespace rv
