// rvvm: shared definitions for every tier (CPU, GPU interpreter, JIT runtime).
// Guest ABI, micro-op format and the RV32IMA+Zicsr decoder. Compiles as C++17 host code,
// CUDA device code and NVRTC source (no standard headers needed under NVRTC).
#pragma once
#ifndef RVVM_NVRTC
#include <cstdint>
#endif

#ifdef __CUDACC__
#define RV_HD __host__ __device__ __forceinline__
#else
#define RV_HD inline
#endif

namespace rv {

// ---------------------------------------------------------------- guest ABI
// Entry state: pc = ELF entry, a0 = hart index, a1 = address of this hart's input bytes,
// a2 = input length, sp = 16-byte aligned address just below the input block. Other regs 0.
// RAM is [0, ram_size) per hart. Code is fetched from the pre-decoded image of the ELF's
// executable segment; after FENCE.I (or for pcs outside it) a hart decodes from its own RAM.
enum : uint32_t {
    UART_BASE = 0x10000000u,  // byte store at +0 -> stdout ring; load at +5 returns 0x20 (THR empty)
    UART_SIZE = 8,
};
enum : uint32_t {  // ecall numbers (a7), Linux-compatible where they exist
    SYS_PUTCHAR = 1,     // a0 = byte (gcpu-compatible)
    SYS_READ = 63,       // always EOF (input is passed in RAM)
    SYS_WRITE = 64,      // fd 1/2 -> stdout ring; returns bytes written (short write if ring full)
    SYS_EXIT = 93,
    SYS_EXIT_GROUP = 94,
    SYS_BRK = 214,
};
enum : int32_t { E_BADF = -9, E_FAULT = -14, E_NOSYS = -38 };

enum Status : uint32_t {
    ST_RUNNING = 0,  // runnable (also: stopped by budget at an instruction boundary)
    ST_EXITED = 1,   // exit/exit_group; exit_code valid
    ST_BREAK = 2,    // ebreak
    ST_FAULT = 3,    // cause/tval valid; pc = faulting instruction
};
enum Cause : uint32_t {  // RISC-V mcause numbering
    C_NONE = 0xffffffffu,
    C_FETCH_MISALIGNED = 0, C_FETCH_FAULT = 1, C_ILLEGAL = 2, C_BREAKPOINT = 3,
    C_LOAD_MISALIGNED = 4, C_LOAD_FAULT = 5, C_STORE_MISALIGNED = 6, C_STORE_FAULT = 7,
};

// ---------------------------------------------------------------- micro-ops
// One 8-byte record per guest instruction. Branch/JAL targets and AUIPC results are absolute
// (pre-computed at decode). rd == 0 is redirected to sink register 32 so x0 is never written.
enum Op : uint8_t {
    // straight-line ops
    NOP, LI,  // LI covers LUI and AUIPC
    ADDI, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI,
    ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND,
    MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU,
    LB, LH, LW, LBU, LHU, SB, SH, SW,
    LR_W, SC_W, AMOSWAP, AMOADD, AMOXOR, AMOAND, AMOOR, AMOMIN, AMOMAX, AMOMINU, AMOMAXU,
    CSRRW, CSRRS, CSRRC, CSRRWI, CSRRSI, CSRRCI,
    // block terminators (everything >= FIRST_TERM ends a basic block)
    BEQ, FIRST_TERM = BEQ, BNE, BLT, BGE, BLTU, BGEU, JAL, JALR,
    ECALL, EBREAK, FENCE_I, ILLEGAL,
    SENTINEL,  // appended after each program's code on the GPU: ends a block, never retires
    NUM_OPS
};

struct UOp {
    uint8_t op, rd, rs1, rs2;
    uint32_t imm;
};

RV_HD bool is_term(uint8_t op) { return op >= FIRST_TERM; }

RV_HD int32_t sx(uint32_t v, int bits) { return (int32_t)(v << (32 - bits)) >> (32 - bits); }

// Decode one 32-bit instruction at guest address pc.
RV_HD UOp decode(uint32_t in, uint32_t pc) {
    UOp u;
    uint32_t opc = in & 0x7f, rd = (in >> 7) & 31, f3 = (in >> 12) & 7, rs1 = (in >> 15) & 31,
             rs2 = (in >> 20) & 31, f7 = in >> 25;
    int32_t imm_i = (int32_t)in >> 20;
    int32_t imm_s = ((int32_t)in >> 25 << 5) | (int32_t)rd;
    int32_t imm_b = ((int32_t)in >> 31 << 12) | (int32_t)(((in >> 7) & 1) << 11) |
                    (int32_t)(((in >> 25) & 0x3f) << 5) | (int32_t)(((in >> 8) & 0xf) << 1);
    int32_t imm_j = ((int32_t)in >> 31 << 20) | (int32_t)(((in >> 12) & 0xff) << 12) |
                    (int32_t)(((in >> 20) & 1) << 11) | (int32_t)(((in >> 21) & 0x3ff) << 1);
    u.op = ILLEGAL; u.rd = (uint8_t)(rd ? rd : 32); u.rs1 = (uint8_t)rs1; u.rs2 = (uint8_t)rs2; u.imm = in;
    bool wr = true;  // op writes rd (ALU ops with rd==0 become NOP)
    switch (opc) {
    case 0x37: u.op = LI; u.imm = in & 0xfffff000u; break;
    case 0x17: u.op = LI; u.imm = pc + (in & 0xfffff000u); break;
    case 0x6f: u.op = JAL; u.imm = pc + (uint32_t)imm_j; wr = false; break;
    case 0x67: if (f3 == 0) { u.op = JALR; u.imm = (uint32_t)imm_i; } wr = false; break;
    case 0x63:
        u.op = f3 == 0 ? BEQ : f3 == 1 ? BNE : f3 == 4 ? BLT : f3 == 5 ? BGE : f3 == 6 ? BLTU : f3 == 7 ? BGEU : ILLEGAL;
        u.imm = pc + (uint32_t)imm_b; wr = false; break;
    case 0x03:  // loads keep rd (they may fault even when rd == x0)
        u.op = f3 == 0 ? LB : f3 == 1 ? LH : f3 == 2 ? LW : f3 == 4 ? LBU : f3 == 5 ? LHU : ILLEGAL;
        u.imm = (uint32_t)imm_i; wr = false; break;
    case 0x23:
        u.op = f3 == 0 ? SB : f3 == 1 ? SH : f3 == 2 ? SW : ILLEGAL;
        u.imm = (uint32_t)imm_s; wr = false; break;
    case 0x13:
        u.imm = (uint32_t)imm_i;
        switch (f3) {
        case 0: u.op = ADDI; break;
        case 2: u.op = SLTI; break;
        case 3: u.op = SLTIU; break;
        case 4: u.op = XORI; break;
        case 6: u.op = ORI; break;
        case 7: u.op = ANDI; break;
        case 1: if (f7 == 0) { u.op = SLLI; u.imm = rs2; } break;
        case 5: if (f7 == 0) { u.op = SRLI; u.imm = rs2; } else if (f7 == 0x20) { u.op = SRAI; u.imm = rs2; } break;
        }
        break;
    case 0x33:
        if (f7 == 0) {
            switch (f3) { case 0: u.op = ADD; break; case 1: u.op = SLL; break; case 2: u.op = SLT; break;
                case 3: u.op = SLTU; break; case 4: u.op = XOR; break; case 5: u.op = SRL; break;
                case 6: u.op = OR; break; default: u.op = AND; }
        } else if (f7 == 0x20) {
            if (f3 == 0) u.op = SUB; else if (f3 == 5) u.op = SRA;
        } else if (f7 == 1) {
            u.op = (uint8_t)(MUL + f3);  // MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU are consecutive
        }
        break;
    case 0x0f:
        if (f3 == 0) u.op = NOP;            // FENCE (single hart, in-order: no-op)
        else if (f3 == 1) u.op = FENCE_I;   // switches the hart to decode-from-RAM
        wr = false; break;
    case 0x73:
        wr = false;
        if (in == 0x00000073u) u.op = ECALL;
        else if (in == 0x00100073u) u.op = EBREAK;
        else if (f3 != 0 && f3 != 4) {  // CSRRW..CSRRC, CSRRWI..CSRRCI are consecutive
            u.op = (uint8_t)(f3 < 4 ? CSRRW + (f3 - 1) : CSRRWI + (f3 - 5));
            u.imm = in >> 20;  // csr number; rs1 field = register or zimm
        }
        break;
    case 0x2f:
        wr = false;
        if (f3 == 2) {
            switch (in >> 27) {
            case 0x02: if (rs2 == 0) u.op = LR_W; break;
            case 0x03: u.op = SC_W; break;
            case 0x01: u.op = AMOSWAP; break;
            case 0x00: u.op = AMOADD; break;
            case 0x04: u.op = AMOXOR; break;
            case 0x0c: u.op = AMOAND; break;
            case 0x08: u.op = AMOOR; break;
            case 0x10: u.op = AMOMIN; break;
            case 0x14: u.op = AMOMAX; break;
            case 0x18: u.op = AMOMINU; break;
            case 0x1c: u.op = AMOMAXU; break;
            }
        }
        break;
    }
    if (u.op == ILLEGAL) { u.rd = 0; u.rs1 = 0; u.rs2 = 0; u.imm = in; }
    else if (wr && rd == 0) u.op = NOP;  // ALU op writing x0: no architectural effect
    return u;
}

// CSRs: user counters (cycle/time/instret all report retired instructions, so runs are
// deterministic), mhartid, and one scratch register. Anything else is an illegal instruction.
enum : uint32_t {
    CSR_CYCLE = 0xC00, CSR_TIME = 0xC01, CSR_INSTRET = 0xC02,
    CSR_CYCLEH = 0xC80, CSR_TIMEH = 0xC81, CSR_INSTRETH = 0xC82,
    CSR_MCYCLE = 0xB00, CSR_MINSTRET = 0xB02, CSR_MCYCLEH = 0xB80, CSR_MINSTRETH = 0xB82,
    CSR_MSCRATCH = 0x340, CSR_MHARTID = 0xF14,
};

// --------------------------------------------------------- per-hart output ring
// GPU tiers: each hart's stdout ring (ring_cap bytes, a power of two) lives in mapped, pinned
// host memory. Ring words are interleaved across harts (word j of hart h at word j * n + h), so
// harts printing in lockstep produce coalesced PCIe writes; bytes are packed into 32-bit stores.
// Head/tail counters stay in device memory; the host drains between launch slices.

}  // namespace rv
