// rvvm RV64: decoder and semantics of RV64IMAFD + Zicsr (fflags/frm/fcsr, counters) for GCPU's C toolchain
// (tcc for riscv64 and the programs it builds run on the GPU in this ISA; see sandbox/csrc/cvm.h).
// Separate from the RV32IMA core (rv.h / exec.h), which CPython uses, and shared by the GPU interpreter
// (cvm.cu), the host test runner (rv64run.cpp) and nothing else. LP64D ABI, no compressed instructions
// (the guest toolchain is built without RVC). Guest RAM is [0, ram_size) with ram_size < 2 GiB, so addresses
// and pcs fit in 32 bits; registers are 64-bit.
//
// Hart accessor H: uint64_t &x(int i) (index 0 reads 0, 32 is a write sink), uint64_t &f(int i), uint32_t fcsr,
// uint64_t pc, uint32_t ram_size, resv(64-bit), cause, tval, uint8_t *p(uint32_t a), unsigned long long icount,
// uint32_t hart, mscratch(64-bit).
#pragma once
#include "exec.h"   // EV_* events, linux.h
#if !defined(__CUDACC_RTC__)
#include <cstring>
#include <cmath>
#if !defined(__CUDA_ARCH__)
#include <cfenv>
#endif
#endif

namespace rv {
namespace r64 {

// The interpreter's fast path (sandbox/csrc/cvm.cu) dispatches on op >> 4 for ops below FAST_END:
// 0 register-immediate ALU, 1 register-register ALU, 2 loads (32..38) and stores (40..43), 3 branches and jumps.
enum Op : uint8_t {
    ADDI = 0, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI, LI, ADDIW, SLLIW, SRLIW, SRAIW, NOP,
    ADD = 16, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND, ADDW, SUBW, SLLW, SRLW, SRAW, MUL,
    LB = 32, LH, LW, LD, LBU, LHU, LWU,
    SB = 40, SH, SW, SD,
    BEQ = 48, BNE, BLT, BGE, BLTU, BGEU, JAL, JALR,
    FAST_END,
    MULH = FAST_END, MULHSU, MULHU, DIV, DIVU, REM, REMU, MULW, DIVW, DIVUW, REMW, REMUW,
    FLW, FLD, FSW, FSD,
    AMO_W, AMO_D,                                   // imm = funct5 (LR = 2, SC = 3, ...)
    CSRRW, CSRRS, CSRRC, CSRRWI, CSRRSI, CSRRCI,    // imm = csr
    // floating point: imm = rm | rs3 << 8
    FADD_S, FSUB_S, FMUL_S, FDIV_S, FSQRT_S, FSGNJ_S, FSGNJN_S, FSGNJX_S, FMIN_S, FMAX_S, FEQ_S, FLT_S, FLE_S,
    FCLASS_S, FMV_X_W, FMV_W_X, FCVT_W_S, FCVT_WU_S, FCVT_L_S, FCVT_LU_S, FCVT_S_W, FCVT_S_WU, FCVT_S_L, FCVT_S_LU,
    FMADD_S, FMSUB_S, FNMSUB_S, FNMADD_S,
    FADD_D, FSUB_D, FMUL_D, FDIV_D, FSQRT_D, FSGNJ_D, FSGNJN_D, FSGNJX_D, FMIN_D, FMAX_D, FEQ_D, FLT_D, FLE_D,
    FCLASS_D, FMV_X_D, FMV_D_X, FCVT_W_D, FCVT_WU_D, FCVT_L_D, FCVT_LU_D, FCVT_D_W, FCVT_D_WU, FCVT_D_L, FCVT_D_LU,
    FMADD_D, FMSUB_D, FNMSUB_D, FNMADD_D,
    FCVT_S_D, FCVT_D_S,
    ECALL, EBREAK, FENCE_I, ILLEGAL,
    SENTINEL,
    NUM_OPS
};
struct UOp { uint8_t op, rd, rs1, rs2; uint32_t imm; };


// Decode one 32-bit instruction at pc (< 2^31). LI immediates are stored as int32 (sign-extended at use).
RV_HD UOp decode(uint32_t in, uint32_t pc) {
    UOp u;
    const uint32_t opc = in & 0x7f, rd = (in >> 7) & 31, f3 = (in >> 12) & 7, rs1 = (in >> 15) & 31,
                   rs2 = (in >> 20) & 31, f7 = in >> 25;
    const int32_t imm_i = (int32_t)in >> 20;
    const int32_t imm_s = ((int32_t)in >> 25 << 5) | (int32_t)rd;
    const int32_t imm_b = ((int32_t)in >> 31 << 12) | (int32_t)(((in >> 7) & 1) << 11) |
                          (int32_t)(((in >> 25) & 0x3f) << 5) | (int32_t)(((in >> 8) & 0xf) << 1);
    const int32_t imm_j = ((int32_t)in >> 31 << 20) | (int32_t)(((in >> 12) & 0xff) << 12) |
                          (int32_t)(((in >> 20) & 1) << 11) | (int32_t)(((in >> 21) & 0x3ff) << 1);
    u.op = ILLEGAL; u.rd = (uint8_t)(rd ? rd : 32); u.rs1 = (uint8_t)rs1; u.rs2 = (uint8_t)rs2; u.imm = in;
    bool wr = true;    // integer op writing rd (rd == x0: NOP)
    switch (opc) {
    case 0x37: u.op = LI; u.imm = in & 0xfffff000u; break;
    case 0x17: u.op = LI; u.imm = pc + (in & 0xfffff000u); break;
    case 0x6f: u.op = JAL; u.imm = pc + (uint32_t)imm_j; wr = false; break;
    case 0x67: if (f3 == 0) { u.op = JALR; u.imm = (uint32_t)imm_i; } wr = false; break;
    case 0x63:
        u.op = f3 == 0 ? BEQ : f3 == 1 ? BNE : f3 == 4 ? BLT : f3 == 5 ? BGE : f3 == 6 ? BLTU : f3 == 7 ? BGEU : ILLEGAL;
        u.imm = pc + (uint32_t)imm_b; wr = false; break;
    case 0x03:
        u.op = f3 == 0 ? LB : f3 == 1 ? LH : f3 == 2 ? LW : f3 == 3 ? LD : f3 == 4 ? LBU : f3 == 5 ? LHU : f3 == 6 ? LWU : ILLEGAL;
        u.imm = (uint32_t)imm_i; wr = false; break;
    case 0x23:
        u.op = f3 == 0 ? SB : f3 == 1 ? SH : f3 == 2 ? SW : f3 == 3 ? SD : ILLEGAL;
        u.imm = (uint32_t)imm_s; wr = false; break;
    case 0x07:
        u.op = f3 == 2 ? FLW : f3 == 3 ? FLD : ILLEGAL; u.rd = (uint8_t)rd; u.imm = (uint32_t)imm_i; wr = false; break;
    case 0x27:
        u.op = f3 == 2 ? FSW : f3 == 3 ? FSD : ILLEGAL; u.imm = (uint32_t)imm_s; wr = false; break;
    case 0x13:
        u.imm = (uint32_t)imm_i;
        switch (f3) {
        case 0: u.op = ADDI; break;
        case 2: u.op = SLTI; break;
        case 3: u.op = SLTIU; break;
        case 4: u.op = XORI; break;
        case 6: u.op = ORI; break;
        case 7: u.op = ANDI; break;
        case 1: if ((in >> 26) == 0) { u.op = SLLI; u.imm = (in >> 20) & 63; } break;
        case 5:
            if ((in >> 26) == 0) { u.op = SRLI; u.imm = (in >> 20) & 63; }
            else if ((in >> 26) == 0x10) { u.op = SRAI; u.imm = (in >> 20) & 63; }
            break;
        }
        break;
    case 0x1b:
        u.imm = (uint32_t)imm_i;
        if (f3 == 0) u.op = ADDIW;
        else if (f3 == 1 && f7 == 0) { u.op = SLLIW; u.imm = rs2; }
        else if (f3 == 5 && f7 == 0) { u.op = SRLIW; u.imm = rs2; }
        else if (f3 == 5 && f7 == 0x20) { u.op = SRAIW; u.imm = rs2; }
        break;
    case 0x33:
        if (f7 == 0) {
            switch (f3) { case 0: u.op = ADD; break; case 1: u.op = SLL; break; case 2: u.op = SLT; break;
                case 3: u.op = SLTU; break; case 4: u.op = XOR; break; case 5: u.op = SRL; break;
                case 6: u.op = OR; break; default: u.op = AND; }
        } else if (f7 == 0x20) {
            if (f3 == 0) u.op = SUB; else if (f3 == 5) u.op = SRA;
        } else if (f7 == 1) u.op = f3 == 0 ? (uint8_t)MUL : (uint8_t)(MULH + f3 - 1);
        break;
    case 0x3b:
        if (f7 == 0) { if (f3 == 0) u.op = ADDW; else if (f3 == 1) u.op = SLLW; else if (f3 == 5) u.op = SRLW; }
        else if (f7 == 0x20) { if (f3 == 0) u.op = SUBW; else if (f3 == 5) u.op = SRAW; }
        else if (f7 == 1) { if (f3 == 0) u.op = MULW; else if (f3 == 4) u.op = DIVW; else if (f3 == 5) u.op = DIVUW;
                            else if (f3 == 6) u.op = REMW; else if (f3 == 7) u.op = REMUW; }
        break;
    case 0x0f:
        if (f3 == 0) u.op = NOP; else if (f3 == 1) u.op = FENCE_I;
        wr = false; break;
    case 0x73:
        wr = false;
        if (in == 0x00000073u) u.op = ECALL;
        else if (in == 0x00100073u) u.op = EBREAK;
        else if (f3 != 0 && f3 != 4) { u.op = (uint8_t)(f3 < 4 ? CSRRW + (f3 - 1) : CSRRWI + (f3 - 5)); u.imm = in >> 20; }
        break;
    case 0x2f: {
        wr = false;
        const uint32_t f5 = in >> 27;
        const bool ok = f5 == 2 ? rs2 == 0 : (f5 == 3 || f5 == 1 || f5 == 0 || f5 == 4 || f5 == 0xc || f5 == 8 ||
                                              f5 == 0x10 || f5 == 0x14 || f5 == 0x18 || f5 == 0x1c);
        if (ok && (f3 == 2 || f3 == 3)) { u.op = f3 == 2 ? AMO_W : AMO_D; u.imm = f5; }
        break;
    }
    case 0x43: case 0x47: case 0x4b: case 0x4f: {
        wr = false;
        const uint32_t fmt = (in >> 25) & 3, k = (opc - 0x43) >> 2;
        if (fmt == 0) u.op = (uint8_t)(FMADD_S + k); else if (fmt == 1) u.op = (uint8_t)(FMADD_D + k);
        u.rd = (uint8_t)rd; u.imm = f3 | ((in >> 27) << 8);
        break;
    }
    case 0x53: {
        wr = false;
        const bool d = f7 & 1;
        const uint8_t B = d ? (uint8_t)FADD_D : (uint8_t)FADD_S;   // same layout for S and D
        bool frd = true;                                             // rd is an FP register
        switch (f7 >> 1) {
        case 0x00: u.op = B + 0; break;                                   // FADD
        case 0x02: u.op = B + 1; break;                                   // FSUB
        case 0x04: u.op = B + 2; break;                                   // FMUL
        case 0x06: u.op = B + 3; break;                                   // FDIV
        case 0x16: if (rs2 == 0) u.op = B + 4; break;                     // FSQRT
        case 0x08: if (f3 <= 2) u.op = (uint8_t)(B + 5 + f3); break;      // FSGNJ, FSGNJN, FSGNJX
        case 0x0a: if (f3 <= 1) u.op = (uint8_t)(B + 8 + f3); break;      // FMIN, FMAX
        case 0x28: frd = false; if (f3 <= 2) u.op = (uint8_t)(B + (f3 == 2 ? 10 : f3 == 1 ? 11 : 12)); break;  // FEQ FLT FLE
        case 0x38: frd = false;
            if (rs2 == 0 && f3 == 1) u.op = B + 13;                       // FCLASS
            else if (rs2 == 0 && f3 == 0) u.op = B + 14;                  // FMV.X.W / FMV.X.D
            break;
        case 0x3c: if (rs2 == 0 && f3 == 0) u.op = B + 15; break;         // FMV.W.X / FMV.D.X
        case 0x30: frd = false; if (rs2 <= 3) u.op = (uint8_t)(B + 16 + rs2); break;  // FCVT.{W,WU,L,LU}.fmt
        case 0x34: if (rs2 <= 3) u.op = (uint8_t)(B + 20 + rs2); break;   // FCVT.fmt.{W,WU,L,LU}
        case 0x10: if (!d && rs2 == 1) u.op = FCVT_S_D; else if (d && rs2 == 0) u.op = FCVT_D_S; break;
        }
        if (frd) u.rd = (uint8_t)rd;
        if (u.op != ILLEGAL) u.imm = f3;
        break;
    }
    }
    if (u.op == ILLEGAL) { u.rd = 0; u.rs1 = 0; u.rs2 = 0; u.imm = in; }
    else if (wr && rd == 0) u.op = NOP;
    return u;
}

enum : uint32_t { FL_NX = 1, FL_UF = 2, FL_OF = 4, FL_DZ = 8, FL_NV = 16 };
enum : uint32_t { CSR_FFLAGS = 0x001, CSR_FRM = 0x002, CSR_FCSR = 0x003 };
enum : uint64_t { BOX = 0xffffffff00000000ull, CNAN_D = 0x7ff8000000000000ull };
enum : uint32_t { CNAN_S = 0x7fc00000u };

// ---------------------------------------------------------------- FP helpers
RV_HD double d_of(uint64_t v) { double d; memcpy(&d, &v, 8); return d; }
RV_HD uint64_t b_of(double d) { uint64_t v; memcpy(&v, &d, 8); return v; }
RV_HD float s_of(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
RV_HD uint32_t sb_of(float f) { uint32_t v; memcpy(&v, &f, 4); return v; }
RV_HD uint32_t unbox(uint64_t v) { return (v >> 32) == 0xffffffffu ? (uint32_t)v : CNAN_S; }
RV_HD bool isnan_d(uint64_t v) { return (v & 0x7fffffffffffffffull) > 0x7ff0000000000000ull; }
RV_HD bool isnan_s(uint32_t v) { return (v & 0x7fffffffu) > 0x7f800000u; }
RV_HD bool snan_d(uint64_t v) { return isnan_d(v) && !(v & 0x0008000000000000ull); }
RV_HD bool snan_s(uint32_t v) { return isnan_s(v) && !(v & 0x00400000u); }
RV_HD bool isinf_d(uint64_t v) { return (v & 0x7fffffffffffffffull) == 0x7ff0000000000000ull; }
RV_HD bool isinf_s(uint32_t v) { return (v & 0x7fffffffu) == 0x7f800000u; }

#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
#define R64_DEV 1
#else
using std::isinf; using std::trunc; using std::floor; using std::ceil; using std::round; using std::fmod;
#endif

// rounding: 0 RNE, 1 RTZ, 2 RDN, 3 RUP, 4 RMM (approximated by RNE in arithmetic; exact in conversions)
#ifdef R64_DEV
RV_HD double dadd(double a, double b, int r) { return r == 1 ? __dadd_rz(a, b) : r == 2 ? __dadd_rd(a, b) : r == 3 ? __dadd_ru(a, b) : __dadd_rn(a, b); }
RV_HD double dsub(double a, double b, int r) { return r == 1 ? __dsub_rz(a, b) : r == 2 ? __dsub_rd(a, b) : r == 3 ? __dsub_ru(a, b) : __dsub_rn(a, b); }
RV_HD double dmul(double a, double b, int r) { return r == 1 ? __dmul_rz(a, b) : r == 2 ? __dmul_rd(a, b) : r == 3 ? __dmul_ru(a, b) : __dmul_rn(a, b); }
RV_HD double ddiv(double a, double b, int r) { return r == 1 ? __ddiv_rz(a, b) : r == 2 ? __ddiv_rd(a, b) : r == 3 ? __ddiv_ru(a, b) : __ddiv_rn(a, b); }
RV_HD double dsqrt(double a, int r) { return r == 1 ? __dsqrt_rz(a) : r == 2 ? __dsqrt_rd(a) : r == 3 ? __dsqrt_ru(a) : __dsqrt_rn(a); }
RV_HD double dfma(double a, double b, double c, int r) { return r == 1 ? __fma_rz(a, b, c) : r == 2 ? __fma_rd(a, b, c) : r == 3 ? __fma_ru(a, b, c) : __fma_rn(a, b, c); }
RV_HD float sadd(float a, float b, int r) { return r == 1 ? __fadd_rz(a, b) : r == 2 ? __fadd_rd(a, b) : r == 3 ? __fadd_ru(a, b) : __fadd_rn(a, b); }
RV_HD float ssub(float a, float b, int r) { return r == 1 ? __fsub_rz(a, b) : r == 2 ? __fsub_rd(a, b) : r == 3 ? __fsub_ru(a, b) : __fsub_rn(a, b); }
RV_HD float smul(float a, float b, int r) { return r == 1 ? __fmul_rz(a, b) : r == 2 ? __fmul_rd(a, b) : r == 3 ? __fmul_ru(a, b) : __fmul_rn(a, b); }
RV_HD float sdiv(float a, float b, int r) { return r == 1 ? __fdiv_rz(a, b) : r == 2 ? __fdiv_rd(a, b) : r == 3 ? __fdiv_ru(a, b) : __fdiv_rn(a, b); }
RV_HD float ssqrt(float a, int r) { return r == 1 ? __fsqrt_rz(a) : r == 2 ? __fsqrt_rd(a) : r == 3 ? __fsqrt_ru(a) : __fsqrt_rn(a); }
RV_HD float sfma(float a, float b, float c, int r) { return r == 1 ? __fmaf_rz(a, b, c) : r == 2 ? __fmaf_rd(a, b, c) : r == 3 ? __fmaf_ru(a, b, c) : __fmaf_rn(a, b, c); }
RV_HD float d2s(double a, int r) { return r == 1 ? __double2float_rz(a) : r == 2 ? __double2float_rd(a) : r == 3 ? __double2float_ru(a) : __double2float_rn(a); }
RV_HD double l2d(int64_t a, int r) { return r == 1 ? __ll2double_rz(a) : r == 2 ? __ll2double_rd(a) : r == 3 ? __ll2double_ru(a) : __ll2double_rn(a); }
RV_HD double ul2d(uint64_t a, int r) { return r == 1 ? __ull2double_rz(a) : r == 2 ? __ull2double_rd(a) : r == 3 ? __ull2double_ru(a) : __ull2double_rn(a); }
RV_HD float l2s(int64_t a, int r) { return r == 1 ? __ll2float_rz(a) : r == 2 ? __ll2float_rd(a) : r == 3 ? __ll2float_ru(a) : __ll2float_rn(a); }
RV_HD float ul2s(uint64_t a, int r) { return r == 1 ? __ull2float_rz(a) : r == 2 ? __ull2float_rd(a) : r == 3 ? __ull2float_ru(a) : __ull2float_rn(a); }
#else
// host (test runner only): the C library under the requested rounding mode
struct RoundGuard {
    int old;
    explicit RoundGuard(int r) : old(fegetround()) {
        if (r) fesetround(r == 1 ? FE_TOWARDZERO : r == 2 ? FE_DOWNWARD : r == 3 ? FE_UPWARD : FE_TONEAREST);
    }
    ~RoundGuard() { fesetround(old); }
};
#define R64_H(expr) { RoundGuard g_(r); volatile auto v_ = (expr); return v_; }
inline double dadd(double a, double b, int r) R64_H(a + b)
inline double dsub(double a, double b, int r) R64_H(a - b)
inline double dmul(double a, double b, int r) R64_H(a * b)
inline double ddiv(double a, double b, int r) R64_H(a / b)
inline double dsqrt(double a, int r) R64_H(std::sqrt(a))
inline double dfma(double a, double b, double c, int r) R64_H(std::fma(a, b, c))
inline float sadd(float a, float b, int r) R64_H(a + b)
inline float ssub(float a, float b, int r) R64_H(a - b)
inline float smul(float a, float b, int r) R64_H(a * b)
inline float sdiv(float a, float b, int r) R64_H(a / b)
inline float ssqrt(float a, int r) R64_H(std::sqrt(a))
inline float sfma(float a, float b, float c, int r) R64_H(std::fma(a, b, c))
inline float d2s(double a, int r) R64_H((float)a)
inline double l2d(int64_t a, int r) R64_H((double)a)
inline double ul2d(uint64_t a, int r) R64_H((double)a)
inline float l2s(int64_t a, int r) R64_H((float)a)
inline float ul2s(uint64_t a, int r) R64_H((float)a)
#undef R64_H
#endif

// round a finite double to an integral value under mode r
RV_HD double rint_mode(double x, int r) {
    switch (r) {
    case 1: return trunc(x);
    case 2: return floor(x);
    case 3: return ceil(x);
    case 4: return round(x);
    default: {   // ties to even, independent of the host's current mode
        double f = floor(x), d = x - f;
        if (d > 0.5) return f + 1.0;
        if (d < 0.5) return f;
        return fmod(f, 2.0) == 0.0 ? f : f + 1.0;
    }
    }
}
#define INT32_MIN_C (-2147483647 - 1)
// FP -> integer (RISC-V saturating semantics). kind: 0 W, 1 WU, 2 L, 3 LU. Result as the 64-bit register value.
RV_HD uint64_t f2i(double x, bool nan, int kind, int r, uint32_t& fl) {
    if (nan) { fl |= FL_NV; return kind == 0 ? 0x7fffffffull : kind == 2 ? 0x7fffffffffffffffull : ~0ull; }
    const double y = isinf(x) ? x : rint_mode(x, r);
    switch (kind) {
    case 0:
        if (y < -2147483648.0) { fl |= FL_NV; return (uint64_t)(int64_t)INT32_MIN_C; }
        if (y > 2147483647.0) { fl |= FL_NV; return 0x7fffffffull; }
        if (y != x) fl |= FL_NX;
        return (uint64_t)(int64_t)(int32_t)y;
    case 1:
        if (y < 0.0) { fl |= FL_NV; return 0; }
        if (y > 4294967295.0) { fl |= FL_NV; return ~0ull; }
        if (y != x) fl |= FL_NX;
        return (uint64_t)(int64_t)(int32_t)(uint32_t)y;
    case 2:
        if (y < -9223372036854775808.0) { fl |= FL_NV; return 0x8000000000000000ull; }
        if (y >= 9223372036854775808.0) { fl |= FL_NV; return 0x7fffffffffffffffull; }
        if (y != x) fl |= FL_NX;
        return (uint64_t)(int64_t)y;
    default:
        if (y < 0.0) { fl |= FL_NV; return 0; }
        if (y >= 18446744073709551616.0) { fl |= FL_NV; return ~0ull; }
        if (y != x) fl |= FL_NX;
        return (uint64_t)y;
    }
}

RV_HD uint32_t fclass_d(uint64_t v) {
    const bool neg = v >> 63; const uint64_t e = (v >> 52) & 0x7ff, m = v & 0xfffffffffffffull;
    if (e == 0x7ff) return m ? ((m >> 51) ? 1u << 9 : 1u << 8) : (neg ? 1u : 1u << 7);
    if (e == 0) return m ? (neg ? 1u << 2 : 1u << 5) : (neg ? 1u << 3 : 1u << 4);
    return neg ? 1u << 1 : 1u << 6;
}
RV_HD uint32_t fclass_s(uint32_t v) {
    const bool neg = v >> 31; const uint32_t e = (v >> 23) & 0xff, m = v & 0x7fffff;
    if (e == 0xff) return m ? ((m >> 22) ? 1u << 9 : 1u << 8) : (neg ? 1u : 1u << 7);
    if (e == 0) return m ? (neg ? 1u << 2 : 1u << 5) : (neg ? 1u << 3 : 1u << 4);
    return neg ? 1u << 1 : 1u << 6;
}
// flags of a double result r from finite inputs (approximate tininess); exact: the operation was exact
RV_HD uint32_t dflags(double r, bool exact) {
    uint32_t fl = 0;
    const uint64_t b = b_of(r);
    if (isinf_d(b)) fl |= FL_OF | FL_NX;
    else if (!exact) { fl |= FL_NX; if (((b >> 52) & 0x7ff) == 0) fl |= FL_UF; }
    return fl;
}
RV_HD uint32_t sflags(float r, bool exact) {
    uint32_t fl = 0;
    const uint32_t b = sb_of(r);
    if (isinf_s(b)) fl |= FL_OF | FL_NX;
    else if (!exact) { fl |= FL_NX; if (((b >> 23) & 0xff) == 0) fl |= FL_UF; }
    return fl;
}

// ---------------------------------------------------------------- memory
// the first page is never mapped (null-pointer accesses fault, like Linux's mmap_min_addr)
template <class H> RV_HD bool ld(H& h, uint64_t a, uint32_t n, uint64_t& v) {
    if (a > (uint64_t)h.ram_size - n || a < 4096) { h.cause = C_LOAD_FAULT; h.tval = (uint32_t)a; return false; }
    const uint32_t x = (uint32_t)a;
    if ((x & (n - 1)) == 0) {
        v = n == 8 ? *(const uint64_t*)h.p(x) : n == 4 ? *(const uint32_t*)h.p(x) : n == 2 ? *(const uint16_t*)h.p(x) : *h.p(x);
    } else {
        v = 0;
        for (uint32_t i = 0; i < n; i++) v |= (uint64_t)*h.p(x + i) << (8 * i);
    }
    return true;
}
template <class H> RV_HD bool st(H& h, uint64_t a, uint32_t n, uint64_t v) {
    if (a > (uint64_t)h.ram_size - n || a < 4096) { h.cause = C_STORE_FAULT; h.tval = (uint32_t)a; return false; }
    const uint32_t x = (uint32_t)a;
    if ((x & (n - 1)) == 0) {
        if (n == 8) *(uint64_t*)h.p(x) = v; else if (n == 4) *(uint32_t*)h.p(x) = (uint32_t)v;
        else if (n == 2) *(uint16_t*)h.p(x) = (uint16_t)v; else *h.p(x) = (uint8_t)v;
    } else {
        for (uint32_t i = 0; i < n; i++) *h.p(x + i) = (uint8_t)(v >> (8 * i));
    }
    return true;
}

template <class H> RV_HD bool csr_rd(H& h, uint32_t csr, uint64_t& v) {
    switch (csr) {
    case CSR_FFLAGS: v = h.fcsr & 31; return true;
    case CSR_FRM: v = (h.fcsr >> 5) & 7; return true;
    case CSR_FCSR: v = h.fcsr & 0xff; return true;
    case CSR_CYCLE: case CSR_TIME: case CSR_INSTRET: case CSR_MCYCLE: case CSR_MINSTRET: v = h.icount; return true;
    case CSR_MHARTID: v = h.hart; return true;
    case CSR_MSCRATCH: v = h.mscratch; return true;
    }
    return false;
}
template <class H> RV_HD bool csr_wr(H& h, uint32_t csr, uint64_t v) {
    switch (csr) {
    case CSR_FFLAGS: h.fcsr = (h.fcsr & ~31u) | (uint32_t)(v & 31); return true;
    case CSR_FRM: h.fcsr = (h.fcsr & 31u) | (uint32_t)((v & 7) << 5); return true;
    case CSR_FCSR: h.fcsr = (uint32_t)(v & 0xff); return true;
    case CSR_MSCRATCH: h.mscratch = v; return true;
    }
    return false;
}

#ifdef __CUDACC__
#define R64_NOINL __host__ __device__ __noinline__
#else
#define R64_NOINL inline
#endif

// Floating point (out of line: the integer fast path stays small). False: illegal (reserved rounding mode).
template <class H>
R64_NOINL bool exec_fp(const UOp u, H& h) {
    int rm = (int)(u.imm & 7);
    if (rm == 7) rm = (int)((h.fcsr >> 5) & 7);
    if (rm > 4) return false;
    uint32_t fl = 0;
    const uint8_t op = u.op;
    const uint64_t A = h.f(u.rs1), Bv = h.f(u.rs2);
    const uint64_t SGN = 0x8000000000000000ull;
    if (op >= FADD_D && op <= FNMADD_D) {
        const double x = d_of(A), y = d_of(Bv);
        switch (op) {
        case FADD_D: case FSUB_D: case FMUL_D: case FDIV_D: {
            const bool nanin = isnan_d(A) || isnan_d(Bv);
            if (snan_d(A) || snan_d(Bv)) fl |= FL_NV;
            double r;
            if (op == FADD_D) r = dadd(x, y, rm);
            else if (op == FSUB_D) r = dsub(x, y, rm);
            else if (op == FMUL_D) r = dmul(x, y, rm);
            else r = ddiv(x, y, rm);
            uint64_t rb = b_of(r);
            if (isnan_d(rb)) { if (!nanin) fl |= FL_NV; rb = CNAN_D; }
            else if (!nanin && !isinf_d(A) && !isinf_d(Bv)) {
                if (op == FDIV_D && y == 0.0) { if (x != 0.0) fl |= FL_DZ; }
                else {
                    bool exact;
                    if (op == FADD_D || op == FSUB_D) {
                        const double yy = op == FADD_D ? y : -y, s = dadd(x, yy, 0), bb = dsub(s, x, 0);
                        exact = dadd(dsub(x, dsub(s, bb, 0), 0), dsub(yy, bb, 0), 0) == 0.0 && s == r;
                    } else if (op == FMUL_D) exact = dfma(x, y, -r, 0) == 0.0;
                    else exact = dfma(-r, y, x, 0) == 0.0;
                    fl |= dflags(r, exact);
                }
            }
            h.f(u.rd) = rb;
            break;
        }
        case FSQRT_D: {
            uint64_t rb;
            if (isnan_d(A)) { if (snan_d(A)) fl |= FL_NV; rb = CNAN_D; }
            else if (x < 0.0) { fl |= FL_NV; rb = CNAN_D; }
            else { const double r = dsqrt(x, rm); rb = b_of(r); if (!isinf_d(A) && dfma(-r, r, x, 0) != 0.0) fl |= FL_NX; }
            h.f(u.rd) = rb;
            break;
        }
        case FSGNJ_D: h.f(u.rd) = (A & ~SGN) | (Bv & SGN); break;
        case FSGNJN_D: h.f(u.rd) = (A & ~SGN) | (~Bv & SGN); break;
        case FSGNJX_D: h.f(u.rd) = A ^ (Bv & SGN); break;
        case FMIN_D: case FMAX_D: {
            if (snan_d(A) || snan_d(Bv)) fl |= FL_NV;
            uint64_t rb;
            if (isnan_d(A) && isnan_d(Bv)) rb = CNAN_D;
            else if (isnan_d(A)) rb = Bv;
            else if (isnan_d(Bv)) rb = A;
            else if (x == y) rb = op == FMIN_D ? ((A >> 63) ? A : Bv) : ((A >> 63) ? Bv : A);
            else rb = (op == FMIN_D) == (x < y) ? A : Bv;
            h.f(u.rd) = rb;
            break;
        }
        case FEQ_D: case FLT_D: case FLE_D: {
            const bool nan = isnan_d(A) || isnan_d(Bv);
            if (op == FEQ_D ? (snan_d(A) || snan_d(Bv)) : nan) fl |= FL_NV;
            h.x(u.rd) = nan ? 0 : op == FEQ_D ? x == y : op == FLT_D ? x < y : x <= y;
            break;
        }
        case FCLASS_D: h.x(u.rd) = fclass_d(A); break;
        case FMV_X_D: h.x(u.rd) = A; break;
        case FMV_D_X: h.f(u.rd) = h.x(u.rs1); break;
        case FCVT_W_D: case FCVT_WU_D: case FCVT_L_D: case FCVT_LU_D:
            h.x(u.rd) = f2i(x, isnan_d(A), op - FCVT_W_D, rm, fl); break;
        case FCVT_D_W: h.f(u.rd) = b_of((double)(int32_t)h.x(u.rs1)); break;
        case FCVT_D_WU: h.f(u.rd) = b_of((double)(uint32_t)h.x(u.rs1)); break;
        case FCVT_D_L: {
            const int64_t v = (int64_t)h.x(u.rs1);
            const double r = l2d(v, rm);
            if (r >= 9223372036854775808.0 || (int64_t)r != v) fl |= FL_NX;
            h.f(u.rd) = b_of(r); break;
        }
        case FCVT_D_LU: {
            const uint64_t v = h.x(u.rs1);
            const double r = ul2d(v, rm);
            if (r >= 18446744073709551616.0 || (uint64_t)r != v) fl |= FL_NX;
            h.f(u.rd) = b_of(r); break;
        }
        default: {   // FMADD_D, FMSUB_D, FNMSUB_D, FNMADD_D
            const uint64_t C = h.f(u.imm >> 8);
            const double z = d_of(C);
            if (snan_d(A) || snan_d(Bv) || snan_d(C)) fl |= FL_NV;
            if ((isinf_d(A) && y == 0.0 && !isnan_d(Bv)) || (isinf_d(Bv) && x == 0.0 && !isnan_d(A))) fl |= FL_NV;
            const double xa = (op == FNMSUB_D || op == FNMADD_D) ? -x : x;
            const double zc = (op == FMSUB_D || op == FNMADD_D) ? -z : z;
            const double r = dfma(xa, y, zc, rm);
            uint64_t rb = b_of(r);
            const bool nanin = isnan_d(A) || isnan_d(Bv) || isnan_d(C);
            if (isnan_d(rb)) { if (!nanin) fl |= FL_NV; rb = CNAN_D; }
            else if (isinf_d(rb) && !isinf_d(A) && !isinf_d(Bv) && !isinf_d(C)) fl |= FL_OF | FL_NX;
            h.f(u.rd) = rb;
            break;
        }
        }
    } else if (op >= FADD_S && op <= FNMADD_S) {
        const uint32_t As = unbox(A), Bs = unbox(Bv);
        const float x = s_of(As), y = s_of(Bs);
        switch (op) {
        case FADD_S: case FSUB_S: case FMUL_S: case FDIV_S: {
            const bool nanin = isnan_s(As) || isnan_s(Bs);
            if (snan_s(As) || snan_s(Bs)) fl |= FL_NV;
            float r;
            if (op == FADD_S) r = sadd(x, y, rm);
            else if (op == FSUB_S) r = ssub(x, y, rm);
            else if (op == FMUL_S) r = smul(x, y, rm);
            else r = sdiv(x, y, rm);
            uint32_t rb = sb_of(r);
            if (isnan_s(rb)) { if (!nanin) fl |= FL_NV; rb = CNAN_S; }
            else if (!nanin && !isinf_s(As) && !isinf_s(Bs)) {
                if (op == FDIV_S && y == 0.0f) { if (x != 0.0f) fl |= FL_DZ; }
                else {
                    bool exact;
                    if (op == FADD_S) exact = (double)r == (double)x + (double)y;
                    else if (op == FSUB_S) exact = (double)r == (double)x - (double)y;
                    else if (op == FMUL_S) exact = (double)r == (double)x * (double)y;
                    else exact = sfma(-r, y, x, 0) == 0.0f;
                    fl |= sflags(r, exact);
                }
            }
            h.f(u.rd) = BOX | rb;
            break;
        }
        case FSQRT_S: {
            uint32_t rb;
            if (isnan_s(As)) { if (snan_s(As)) fl |= FL_NV; rb = CNAN_S; }
            else if (x < 0.0f) { fl |= FL_NV; rb = CNAN_S; }
            else { const float r = ssqrt(x, rm); rb = sb_of(r); if (!isinf_s(As) && (double)r * (double)r != (double)x) fl |= FL_NX; }
            h.f(u.rd) = BOX | rb;
            break;
        }
        case FSGNJ_S: h.f(u.rd) = BOX | ((As & 0x7fffffffu) | (Bs & 0x80000000u)); break;
        case FSGNJN_S: h.f(u.rd) = BOX | ((As & 0x7fffffffu) | (~Bs & 0x80000000u)); break;
        case FSGNJX_S: h.f(u.rd) = BOX | (As ^ (Bs & 0x80000000u)); break;
        case FMIN_S: case FMAX_S: {
            if (snan_s(As) || snan_s(Bs)) fl |= FL_NV;
            uint32_t rb;
            if (isnan_s(As) && isnan_s(Bs)) rb = CNAN_S;
            else if (isnan_s(As)) rb = Bs;
            else if (isnan_s(Bs)) rb = As;
            else if (x == y) rb = op == FMIN_S ? ((As >> 31) ? As : Bs) : ((As >> 31) ? Bs : As);
            else rb = (op == FMIN_S) == (x < y) ? As : Bs;
            h.f(u.rd) = BOX | rb;
            break;
        }
        case FEQ_S: case FLT_S: case FLE_S: {
            const bool nan = isnan_s(As) || isnan_s(Bs);
            if (op == FEQ_S ? (snan_s(As) || snan_s(Bs)) : nan) fl |= FL_NV;
            h.x(u.rd) = nan ? 0 : op == FEQ_S ? x == y : op == FLT_S ? x < y : x <= y;
            break;
        }
        case FCLASS_S: h.x(u.rd) = fclass_s(As); break;
        case FMV_X_W: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)(uint32_t)A; break;
        case FMV_W_X: h.f(u.rd) = BOX | (uint32_t)h.x(u.rs1); break;
        case FCVT_W_S: case FCVT_WU_S: case FCVT_L_S: case FCVT_LU_S:
            h.x(u.rd) = f2i((double)x, isnan_s(As), op - FCVT_W_S, rm, fl); break;
        case FCVT_S_W: case FCVT_S_WU: case FCVT_S_L: case FCVT_S_LU: {
            const uint64_t v = h.x(u.rs1);
            float r;
            bool exact;
            if (op == FCVT_S_W) { r = l2s((int64_t)(int32_t)v, rm); exact = (double)r == (double)(int32_t)v; }
            else if (op == FCVT_S_WU) { r = ul2s((uint64_t)(uint32_t)v, rm); exact = (double)r == (double)(uint32_t)v; }
            else if (op == FCVT_S_L) { r = l2s((int64_t)v, rm); const double d = (double)r; exact = d < 9223372036854775808.0 && (int64_t)d == (int64_t)v; }
            else { r = ul2s(v, rm); const double d = (double)r; exact = d < 18446744073709551616.0 && (uint64_t)d == v; }
            if (!exact) fl |= FL_NX;
            h.f(u.rd) = BOX | sb_of(r);
            break;
        }
        default: {   // FMADD_S ...
            const uint32_t Cs = unbox(h.f(u.imm >> 8));
            const float z = s_of(Cs);
            if (snan_s(As) || snan_s(Bs) || snan_s(Cs)) fl |= FL_NV;
            if ((isinf_s(As) && y == 0.0f && !isnan_s(Bs)) || (isinf_s(Bs) && x == 0.0f && !isnan_s(As))) fl |= FL_NV;
            const float xa = (op == FNMSUB_S || op == FNMADD_S) ? -x : x;
            const float zc = (op == FMSUB_S || op == FNMADD_S) ? -z : z;
            const float r = sfma(xa, y, zc, rm);
            uint32_t rb = sb_of(r);
            const bool nanin = isnan_s(As) || isnan_s(Bs) || isnan_s(Cs);
            if (isnan_s(rb)) { if (!nanin) fl |= FL_NV; rb = CNAN_S; }
            else if (isinf_s(rb) && !isinf_s(As) && !isinf_s(Bs) && !isinf_s(Cs)) fl |= FL_OF | FL_NX;
            else if (!nanin && !isinf_s(rb)) {
                const double e = (double)xa * (double)y + (double)zc;   // exact product; the sum may round
                if ((double)r != e) fl |= FL_NX;
            }
            h.f(u.rd) = BOX | rb;
            break;
        }
        }
    } else if (op == FCVT_S_D) {
        uint32_t rb;
        if (isnan_d(A)) { if (snan_d(A)) fl |= FL_NV; rb = CNAN_S; }
        else {
            const double x = d_of(A);
            const float r = d2s(x, rm);
            rb = sb_of(r);
            if (!isinf_d(A)) fl |= sflags(r, (double)r == x);
        }
        h.f(u.rd) = BOX | rb;
    } else if (op == FCVT_D_S) {
        const uint32_t As = unbox(A);
        if (isnan_s(As)) { if (snan_s(As)) fl |= FL_NV; h.f(u.rd) = CNAN_D; }
        else h.f(u.rd) = b_of((double)s_of(As));
    } else return false;
    h.fcsr |= fl;
    return true;
}

// Execute u at h.pc (same contract as exec.h's exec).
template <class H>
RV_HD int exec(const UOp u, H& h) {
    const uint64_t a = h.x(u.rs1), b = h.x(u.rs2);
    const uint64_t imm = (uint64_t)(int64_t)(int32_t)u.imm;
    const uint64_t pc = h.pc;
    uint64_t npc = pc + 4;
    switch (u.op) {
    case NOP: break;
    case LI: h.x(u.rd) = imm; break;
    case ADDI: h.x(u.rd) = a + imm; break;
    case SLTI: h.x(u.rd) = (int64_t)a < (int64_t)imm; break;
    case SLTIU: h.x(u.rd) = a < imm; break;
    case XORI: h.x(u.rd) = a ^ imm; break;
    case ORI: h.x(u.rd) = a | imm; break;
    case ANDI: h.x(u.rd) = a & imm; break;
    case SLLI: h.x(u.rd) = a << u.imm; break;
    case SRLI: h.x(u.rd) = a >> u.imm; break;
    case SRAI: h.x(u.rd) = (uint64_t)((int64_t)a >> u.imm); break;
    case ADDIW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)(uint32_t)(a + imm); break;
    case SLLIW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)((uint32_t)a << u.imm); break;
    case SRLIW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)((uint32_t)a >> u.imm); break;
    case SRAIW: h.x(u.rd) = (uint64_t)(int64_t)((int32_t)(uint32_t)a >> u.imm); break;
    case ADD: h.x(u.rd) = a + b; break;
    case SUB: h.x(u.rd) = a - b; break;
    case SLL: h.x(u.rd) = a << (b & 63); break;
    case SLT: h.x(u.rd) = (int64_t)a < (int64_t)b; break;
    case SLTU: h.x(u.rd) = a < b; break;
    case XOR: h.x(u.rd) = a ^ b; break;
    case SRL: h.x(u.rd) = a >> (b & 63); break;
    case SRA: h.x(u.rd) = (uint64_t)((int64_t)a >> (b & 63)); break;
    case OR: h.x(u.rd) = a | b; break;
    case AND: h.x(u.rd) = a & b; break;
    case ADDW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)(uint32_t)(a + b); break;
    case SUBW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)(uint32_t)(a - b); break;
    case SLLW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)((uint32_t)a << (b & 31)); break;
    case SRLW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)((uint32_t)a >> (b & 31)); break;
    case SRAW: h.x(u.rd) = (uint64_t)(int64_t)((int32_t)(uint32_t)a >> (b & 31)); break;
    case MUL: h.x(u.rd) = a * b; break;
#ifdef R64_DEV
    case MULH: h.x(u.rd) = (uint64_t)__mul64hi((long long)a, (long long)b); break;
    case MULHU: h.x(u.rd) = (uint64_t)__umul64hi((unsigned long long)a, (unsigned long long)b); break;
    case MULHSU: {
        uint64_t hi = __umul64hi((unsigned long long)a, (unsigned long long)b);
        if ((int64_t)a < 0) hi -= b;
        h.x(u.rd) = hi; break;
    }
#else
    case MULH: h.x(u.rd) = (uint64_t)(((__int128)(int64_t)a * (__int128)(int64_t)b) >> 64); break;
    case MULHU: h.x(u.rd) = (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) >> 64); break;
    case MULHSU: h.x(u.rd) = (uint64_t)(((__int128)(int64_t)a * (__int128)(unsigned __int128)b) >> 64); break;
#endif
    case DIV:
        h.x(u.rd) = b == 0 ? ~0ull : (a == 0x8000000000000000ull && b == ~0ull) ? a : (uint64_t)((int64_t)a / (int64_t)b);
        break;
    case DIVU: h.x(u.rd) = b == 0 ? ~0ull : a / b; break;
    case REM: h.x(u.rd) = b == 0 ? a : (a == 0x8000000000000000ull && b == ~0ull) ? 0 : (uint64_t)((int64_t)a % (int64_t)b); break;
    case REMU: h.x(u.rd) = b == 0 ? a : a % b; break;
    case MULW: h.x(u.rd) = (uint64_t)(int64_t)(int32_t)((uint32_t)a * (uint32_t)b); break;
    case DIVW: {
        const int32_t x = (int32_t)a, y = (int32_t)b;
        h.x(u.rd) = (uint64_t)(int64_t)(y == 0 ? -1 : (x == INT32_MIN_C && y == -1) ? x : x / y); break;
    }
    case DIVUW: {
        const uint32_t x = (uint32_t)a, y = (uint32_t)b;
        h.x(u.rd) = (uint64_t)(int64_t)(int32_t)(y == 0 ? 0xffffffffu : x / y); break;
    }
    case REMW: {
        const int32_t x = (int32_t)a, y = (int32_t)b;
        h.x(u.rd) = (uint64_t)(int64_t)(y == 0 ? x : (x == INT32_MIN_C && y == -1) ? 0 : x % y); break;
    }
    case REMUW: {
        const uint32_t x = (uint32_t)a, y = (uint32_t)b;
        h.x(u.rd) = (uint64_t)(int64_t)(int32_t)(y == 0 ? x : x % y); break;
    }
    case LB: case LH: case LW: case LD: case LBU: case LHU: case LWU: {
        const uint32_t n = (u.op == LB || u.op == LBU) ? 1 : (u.op == LH || u.op == LHU) ? 2 : (u.op == LW || u.op == LWU) ? 4 : 8;
        uint64_t v;
        if (!ld(h, a + imm, n, v)) return EV_FAULT;
        if (u.op == LB) v = (uint64_t)(int64_t)(int8_t)v;
        else if (u.op == LH) v = (uint64_t)(int64_t)(int16_t)v;
        else if (u.op == LW) v = (uint64_t)(int64_t)(int32_t)v;
        h.x(u.rd) = v;
        break;
    }
    case SB: case SH: case SW: case SD: {
        const uint32_t n = u.op == SB ? 1 : u.op == SH ? 2 : u.op == SW ? 4 : 8;
        if (!st(h, a + imm, n, b)) return EV_FAULT;
        break;
    }
    case FLW: { uint64_t v; if (!ld(h, a + imm, 4, v)) return EV_FAULT; h.f(u.rd) = BOX | v; break; }
    case FLD: { uint64_t v; if (!ld(h, a + imm, 8, v)) return EV_FAULT; h.f(u.rd) = v; break; }
    case FSW: if (!st(h, a + imm, 4, h.f(u.rs2))) return EV_FAULT; break;
    case FSD: if (!st(h, a + imm, 8, h.f(u.rs2))) return EV_FAULT; break;
    case AMO_W: case AMO_D: {
        const uint32_t n = u.op == AMO_W ? 4 : 8, f5 = u.imm;
        if ((a & (n - 1)) || a > (uint64_t)h.ram_size - n || a < 4096) {
            h.cause = (a & (n - 1)) ? (f5 == 2 ? C_LOAD_MISALIGNED : C_STORE_MISALIGNED) : (f5 == 2 ? C_LOAD_FAULT : C_STORE_FAULT);
            h.tval = (uint32_t)a; return EV_FAULT;
        }
        uint8_t* m = h.p((uint32_t)a);
        uint64_t old = n == 4 ? (uint64_t)(int64_t)*(int32_t*)m : *(uint64_t*)m, nv = 0, bb = n == 4 ? (uint64_t)(int64_t)(int32_t)b : b;
        bool w = true;
        switch (f5) {
        case 2: h.resv = a; w = false; break;                                         // LR
        case 3: w = h.resv == a; old = w ? 0 : 1; nv = b; h.resv = ~0ull; break;      // SC
        case 1: nv = b; break;
        case 0: nv = old + b; break;
        case 4: nv = old ^ b; break;
        case 0xc: nv = old & b; break;
        case 8: nv = old | b; break;
        case 0x10: nv = (int64_t)old < (int64_t)bb ? old : bb; break;
        case 0x14: nv = (int64_t)old > (int64_t)bb ? old : bb; break;
        case 0x18: nv = (n == 4 ? (uint32_t)old < (uint32_t)b : old < b) ? old : bb; break;
        default: nv = (n == 4 ? (uint32_t)old > (uint32_t)b : old > b) ? old : bb; break;
        }
        if (w) { if (n == 4) *(uint32_t*)m = (uint32_t)nv; else *(uint64_t*)m = nv; }
        h.x(u.rd) = old;
        break;
    }
    case CSRRW: case CSRRS: case CSRRC: case CSRRWI: case CSRRSI: case CSRRCI: {
        uint64_t old;
        if (!csr_rd(h, u.imm, old)) { h.cause = C_ILLEGAL; h.tval = 0; return EV_FAULT; }
        const bool isi = u.op >= CSRRWI;
        const uint64_t src = isi ? (uint64_t)u.rs1 : a;
        const int kind = isi ? u.op - CSRRWI : u.op - CSRRW;
        if (kind == 0 || u.rs1 != 0) {
            if (!csr_wr(h, u.imm, kind == 0 ? src : kind == 1 ? (old | src) : (old & ~src))) { h.cause = C_ILLEGAL; h.tval = 0; return EV_FAULT; }
        }
        h.x(u.rd) = old;
        break;
    }
    case BEQ: if (a == b) npc = u.imm; break;
    case BNE: if (a != b) npc = u.imm; break;
    case BLT: if ((int64_t)a < (int64_t)b) npc = u.imm; break;
    case BGE: if ((int64_t)a >= (int64_t)b) npc = u.imm; break;
    case BLTU: if (a < b) npc = u.imm; break;
    case BGEU: if (a >= b) npc = u.imm; break;
    case JAL: h.x(u.rd) = npc; npc = u.imm; break;
    case JALR: h.x(u.rd) = npc; npc = (a + imm) & ~1ull; break;
    case ECALL: return EV_ECALL;
    case EBREAK: h.cause = C_BREAKPOINT; h.tval = (uint32_t)pc; return EV_EBREAK;
    case FENCE_I: h.pc = npc; return EV_FENCE_I;
    case SENTINEL: return EV_REDISPATCH;
    default:
        if (u.op >= FADD_S && u.op <= FCVT_D_S) {
            if (!exec_fp(u, h)) { h.cause = C_ILLEGAL; h.tval = u.imm; return EV_FAULT; }
            break;
        }
        h.cause = C_ILLEGAL; h.tval = u.imm; return EV_FAULT;
    }
    h.pc = npc;
    return EV_OK;
}

}  // namespace r64
}  // namespace rv
