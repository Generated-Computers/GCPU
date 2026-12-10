// rvvm JIT tier. A whole guest program is translated ahead of time into one CUDA C kernel:
//  - every basic block becomes a label; guest registers x1..x31 become C locals (GPU registers);
//  - direct branches/jumps become gotos; indirect jumps go through a switch over block leaders;
//  - ALU ops, LUI/AUIPC, M-extension ops and aligned in-RAM loads/stores are emitted inline;
//  - everything else (ecall, CSR, AMO, fence.i, ebreak, misaligned or MMIO accesses, faults,
//    jumps to non-leaders) drops into the shared interpreter (exec.h) until the next leader.
// The retired count is updated once per block; a block that would cross the budget is interpreted
// instead, so budget stops are exact.
// jit_mode 0: blocks chain directly (hardware handles warp divergence).
// jit_mode 1: every block ends in a warp scheduler that runs the lanes at the minimum pc,
//             forcing divergent lanes to re-converge at block boundaries (like MODE 1 interp).
// jit_mode 2: hybrid. While every live lane of the warp runs the same block, uniform branches
//             (and uniform indirect jumps) chain directly; otherwise blocks end in the scheduler.
#include "jit.h"
#include <cuda.h>
#include <nvrtc.h>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <set>
#include <algorithm>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>
#include <sstream>
#include <stdexcept>
#include <string>

#ifndef RVVM_BUILD_DIR
#define RVVM_BUILD_DIR "."
#endif

// rv.h, exec.h and gpu_rt.h, embedded at build time (see Makefile)
static const char* const kHeaders[][2] = {
#include "jit_headers.inc"
};
static const int kNumHeaders = sizeof(kHeaders) / sizeof(kHeaders[0]);

namespace rv {

static void cu_check(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(r, &s);
        throw std::runtime_error(std::string(what) + ": " + (s ? s : "?"));
    }
}

static const char* kPrelude = R"(
#define RVVM_NVRTC 1
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef signed char int8_t; typedef short int16_t; typedef int int32_t;
typedef long long int64_t;
#include "gpu_rt.h"
using namespace rv;
)";

static const char* kPreludePy = R"(
#define RVVM_NVRTC 1
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef signed char int8_t; typedef short int16_t; typedef int int32_t;
typedef long long int64_t;
#include "pyvm_kern.h"
using namespace rv;
)";

std::string jit_source(const Program& p, uint32_t prog_index, const GpuOptions& o, uint32_t ram_size, uint32_t* nblocks) {
    const uint32_t nw = (uint32_t)p.code.size(), lo = p.text_lo;
    auto in_text = [&](uint32_t a) { return a >= lo && a < lo + 4 * nw && !(a & 3); };
    // ---- reachable code and block leaders. Roots: the entry point and code addresses found in
    // data (function pointers, jump tables). Successors: fall-through, branch/jal targets, and the
    // return point after calls and fallback-only instructions. Unreachable words (data in the
    // text segment, padding) are not translated; if reached through an indirect jump they run on
    // the fallback interpreter.
    std::vector<uint8_t> lead(nw + 1, 0), reach(nw + 1, 0);
    std::vector<uint32_t> work;
    auto root = [&](uint32_t a, bool is_lead) {
        if (!in_text(a)) return;
        uint32_t i = (a - lo) / 4;
        if (is_lead) lead[i] = 1;
        if (!reach[i]) { reach[i] = 1; work.push_back(i); }
    };
    root(p.entry, true);
    for (auto& s : p.segs)
        for (size_t k = 0; k + 4 <= s.data.size(); k += 4) {
            uint32_t v; memcpy(&v, &s.data[k], 4);
            root(v, true);
        }
    while (!work.empty()) {
        uint32_t i = work.back();
        work.pop_back();
        const UOp& u = p.code[i];
        uint32_t pc = lo + 4 * i;
        bool simple = u.op < LR_W || (u.op >= LB && u.op <= SW);
        if (u.op >= BEQ && u.op <= BGEU) { root(u.imm, true); root(pc + 4, true); }
        else if (u.op == JAL) { root(u.imm, true); root(pc + 4, true); }
        else if (u.op == JALR) root(pc + 4, true);
        else if (u.op == EBREAK || u.op == ILLEGAL) {}  // the hart stops here
        else if (!simple) root(pc + 4, true);  // continue after a fallback-only instruction
        else root(pc + 4, false);
    }
    // ---- which blocks to translate. Without a profile: all reachable blocks (whole program).
    // With an execution profile (Program::prof, per-instruction counts from the CPU tier): the
    // hottest blocks until o.jit_cover of the profiled instructions (or o.jit_max_instr
    // translated instructions) are covered; everything else runs on the fallback interpreter.
    std::vector<uint8_t> xl(lead);
    if (!p.prof.empty() && p.prof.size() == nw) {
        struct Blk { uint64_t w; uint32_t i, k; };
        std::vector<Blk> bl;
        uint64_t total = 0;
        for (uint32_t i = 0; i < nw; i++) {
            if (!lead[i]) continue;
            uint32_t end = i;
            while (!is_term(p.code[end].op) && end + 1 < nw && !lead[end + 1] && reach[end + 1]) end++;
            uint64_t w = 0;
            for (uint32_t k = i; k <= end; k++) w += p.prof[k];
            total += w;
            if (w) bl.push_back({w, i, end - i + 1});
        }
        std::sort(bl.begin(), bl.end(), [](const Blk& a, const Blk& b) { return a.w > b.w; });
        std::fill(xl.begin(), xl.end(), 0);
        uint64_t cov = 0, ins = 0;
        for (auto& b : bl) {
            if (cov >= o.jit_cover * (double)total || ins + b.k > o.jit_max_instr) break;
            xl[b.i] = 1; cov += b.w; ins += b.k;
        }
        if (o.verbose)
            fprintf(stderr, "jit: profile: %zu executed blocks, translating %llu instructions covering %.4f of %llu profiled\n",
                    bl.size(), (unsigned long long)ins, total ? (double)cov / total : 0.0, (unsigned long long)total);
    }
    const bool pow2 = (ram_size & (ram_size - 1)) == 0;
    const int mode = o.jit_mode;
    std::ostringstream c;
    const int layout = o.pyvm ? 0 : o.layout;
    if (o.pyvm) c << kPreludePy; else c << kPrelude;
    c << "#define RAMSZ " << ram_size << "u\n#define LAYOUT " << layout << "\n";
    // leader bitmap for the fallback interpreter
    c << "__device__ const uint32_t LEAD[] = {";
    for (uint32_t i = 0; i < nw; i += 32) {
        uint32_t w = 0;
        for (uint32_t k = 0; k < 32 && i + k < nw; k++) w |= (uint32_t)xl[i + k] << k;
        c << w << "u,";
    }
    c << "0u};\n";
    c << "#define TEXT_LO " << lo << "u\n#define TEXT_NW " << nw << "u\n";
    c << "__device__ __forceinline__ bool is_leader(uint32_t pc) { uint32_t i = (pc - TEXT_LO) >> 2;"
         " return !(pc & 3) && i < TEXT_NW && ((LEAD[i >> 5] >> (i & 31)) & 1); }\n";
    // memory access helpers: fast path = aligned and inside RAM
    if (pow2) {
        c << "#define OK1(a) (((a) & ~(RAMSZ - 1u)) == 0u)\n#define OK2(a) (((a) & (~(RAMSZ - 1u) | 1u)) == 0u)\n"
             "#define OK4(a) (((a) & (~(RAMSZ - 1u) | 3u)) == 0u)\n";
    } else {
        c << "#define OK1(a) ((a) < RAMSZ)\n#define OK2(a) ((a) <= RAMSZ - 2u && !((a) & 1u))\n"
             "#define OK4(a) ((a) <= RAMSZ - 4u && !((a) & 3u))\n";
    }
    // MA4: word-aligned address (no byte offset); S4 = n * 4 fits 32 bits -> one IMAD.WIDE.U32
    c << "#if LAYOUT == 0\n#define MA(a) (mb + (a))\n#define MA4(a) (mb + (a))\n#else\n"
         "#define MA(a) (mb + (unsigned long long)((a) >> 2) * S4 + ((a) & 3u))\n"
         "#define MA4(a) (mb + (unsigned long long)((a) >> 2) * S4)\n#endif\n";
    if (o.pyvm) {   // GCPU pyvm: pv_run() of a forked python3 hart (pyvm_kern.h), one thread, contiguous RAM
        c << "__device__ __noinline__ void rv::pv_run(PyCtl* c, PyJob* J, uint32_t k) {\n"
             "  uint32_t st = ST_RUNNING; bool alive = true; (void)alive;\n"
             "  uint32_t xr[33]; PHart s; s.init(c, J, k, xr);\n"
             "  struct { uint32_t text_lo, nwords; } P = {c->text_lo, c->nwords};\n"
             "  const UOp* code = c->code;\n"
             "  uint8_t* const mb = s.ram; const uint32_t S4 = 4u; (void)S4;\n"
             "  const unsigned long long lim_all = c->icount + (J->budget ? J->budget : c->budget);\n"
             "  unsigned long long ic = s.icount, lim = ic + 0x4000000ull < lim_all ? ic + 0x4000000ull : lim_all;\n"
             "  int left = (int)(lim - ic < 0x40000000ull ? lim - ic : 0x40000000ull); unsigned long long icb = ic + (unsigned)left;\n"
             "  uint32_t pc = s.pc;\n";
        for (int i = 1; i < 32; i++) c << "  uint32_t x" << i << " = xr[" << i << "];\n";
    } else {
        const char* minb = getenv("RVVM_JIT_MINB");  // optional occupancy hint (min resident blocks per SM)
        c << "extern \"C\" __global__ void __launch_bounds__(" << o.block_threads << (minb ? std::string(", ") + minb : std::string())
          << ") jit_main(DevBatch d) {\n"
             "  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;\n"
             "  const uint32_t h = t;\n"
             "  uint32_t st = ST_EXITED;\n"
             "  bool alive = t < d.n && d.prog[h] == " << prog_index << "u && d.status[h] == ST_RUNNING;\n";
        if (mode == 0) c << "  if (!alive) return;\n";
        c << "  uint32_t hh = alive ? h : 0u;\n"
             "  GHart<LAYOUT, 1> s; uint32_t xr[33]; s.R = xr;\n"
             "  s.load_state(d, hh);\n"
             "  st = alive ? d.status[hh] : ST_EXITED;\n"
             "  const ProgDev P = d.progs[" << prog_index << "];\n"
             "  const UOp* code = d.code + P.code_off;\n"
             "  uint8_t* const mb = s.base; const uint32_t S4 = (uint32_t)s.stride4; (void)S4;\n"
             "  unsigned long long ic = s.icount, lim = ic + d.slice; if (lim > d.budget) lim = d.budget;\n"
             "  const unsigned long long ic0 = ic;\n"
             "  // 32-bit countdown of the remaining budget: retired count ic == icb - left\n"
             "  int left = (int)(lim - ic < 0x40000000ull ? lim - ic : 0x40000000ull); unsigned long long icb = ic + (unsigned)left;\n"
             "  uint32_t pc = s.pc;\n";
        for (int i = 1; i < 32; i++) c << "  uint32_t x" << i << " = d.regs[" << i << "u * d.n + hh];\n";
    }
    c << "  const uint32_t x0 = 0u; uint32_t xsink = 0u; (void)xsink; unsigned lm_ = 0u; (void)lm_;\n";
    if (mode == 0) c << "  goto dispatch;\n";
    else c << "  goto sched;\n";
    auto R = [](int r) { return "x" + std::to_string(r); };
    auto W = [](int r) -> std::string { return r == 32 ? std::string("xsink = ") : "x" + std::to_string(r) + " = "; };
    auto hexs = [](uint32_t v) { char b[16]; snprintf(b, sizeof b, "0x%08xu", v); return std::string(b); };
    auto label = [&](uint32_t a) { char b[16]; snprintf(b, sizeof b, "B_%x", a); return std::string(b); };
    auto jump = [&](uint32_t tgt) -> std::string {
        if (in_text(tgt) && xl[(tgt - lo) / 4]) {
            if (mode != 1) return "goto " + label(tgt) + ";";
            return "{ pc = " + hexs(tgt) + "; goto sched; }";
        }
        return "{ pc = " + hexs(tgt) + "; goto slow; }";
    };
    // ---- blocks
    uint32_t blocks = 0;
    std::vector<uint32_t> leaders;
    for (uint32_t i = 0; i < nw; i++) {
        if (!xl[i]) continue;
        blocks++;
        uint32_t start = lo + 4 * i;
        leaders.push_back(start);
        uint32_t end = i;  // block = [i, end]: up to a terminator, the end of text, or before the next leader
        while (!is_term(p.code[end].op) && end + 1 < nw && !lead[end + 1] && reach[end + 1]) end++;
        uint32_t K = end - i + 1;
        c << label(start) << ":\n";
        // exact budget: a block that would cross the limit is run by the interpreter, which stops
        // after exactly `lim` retired instructions
        c << "  if (left < " << K << ") { pc = " << hexs(start) << "; goto slow; }\n";
        c << "  left -= " << K << ";\n";
        bool ended = false;
        for (uint32_t k = 0; k < K; k++) {
            const UOp& u = p.code[i + k];
            uint32_t pc = start + 4 * k;
            std::string a = R(u.rs1), b2 = R(u.rs2), im = hexs(u.imm), w = W(u.rd);
            std::string bail = "{ pc = " + hexs(pc) + "; left += " + std::to_string(K - k) + "; goto slow; }";
            c << "  ";
            switch (u.op) {
            case NOP: c << ";"; break;
            case LI: c << w << im << ";"; break;
            case ADDI: c << w << a << " + " << im << ";"; break;
            case SLTI: c << w << "(uint32_t)((int32_t)" << a << " < (int32_t)" << im << ");"; break;
            case SLTIU: c << w << "(uint32_t)(" << a << " < " << im << ");"; break;
            case XORI: c << w << a << " ^ " << im << ";"; break;
            case ORI: c << w << a << " | " << im << ";"; break;
            case ANDI: c << w << a << " & " << im << ";"; break;
            case SLLI: c << w << a << " << " << u.imm << ";"; break;
            case SRLI: c << w << a << " >> " << u.imm << ";"; break;
            case SRAI: c << w << "(uint32_t)((int32_t)" << a << " >> " << u.imm << ");"; break;
            case ADD: c << w << a << " + " << b2 << ";"; break;
            case SUB: c << w << a << " - " << b2 << ";"; break;
            case SLL: c << w << a << " << (" << b2 << " & 31u);"; break;
            case SLT: c << w << "(uint32_t)((int32_t)" << a << " < (int32_t)" << b2 << ");"; break;
            case SLTU: c << w << "(uint32_t)(" << a << " < " << b2 << ");"; break;
            case XOR: c << w << a << " ^ " << b2 << ";"; break;
            case SRL: c << w << a << " >> (" << b2 << " & 31u);"; break;
            case SRA: c << w << "(uint32_t)((int32_t)" << a << " >> (" << b2 << " & 31u));"; break;
            case OR: c << w << a << " | " << b2 << ";"; break;
            case AND: c << w << a << " & " << b2 << ";"; break;
            case MUL: c << w << a << " * " << b2 << ";"; break;
            case MULH: c << w << "(uint32_t)__mulhi((int)" << a << ", (int)" << b2 << ");"; break;
            case MULHU: c << w << "__umulhi(" << a << ", " << b2 << ");"; break;
            case MULHSU: c << w << "(uint32_t)(((int64_t)(int32_t)" << a << " * (int64_t)(uint64_t)" << b2 << ") >> 32);"; break;
            case DIV: c << "{ uint32_t p_ = " << a << ", q_ = " << b2 << "; " << w
                        << "q_ == 0u ? 0xffffffffu : (p_ == 0x80000000u && q_ == 0xffffffffu) ? p_ : (uint32_t)((int32_t)p_ / (int32_t)q_); }"; break;
            case DIVU: c << "{ uint32_t p_ = " << a << ", q_ = " << b2 << "; " << w << "q_ == 0u ? 0xffffffffu : p_ / q_; }"; break;
            case REM: c << "{ uint32_t p_ = " << a << ", q_ = " << b2 << "; " << w
                        << "q_ == 0u ? p_ : (p_ == 0x80000000u && q_ == 0xffffffffu) ? 0u : (uint32_t)((int32_t)p_ % (int32_t)q_); }"; break;
            case REMU: c << "{ uint32_t p_ = " << a << ", q_ = " << b2 << "; " << w << "q_ == 0u ? p_ : p_ % q_; }"; break;
            case LW: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK4(a_)) { " << w << "*(const uint32_t*)MA4(a_); } else " << bail << " }"; break;
            case LH: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK2(a_)) { " << w << "(uint32_t)(int32_t)*(const int16_t*)MA(a_); } else " << bail << " }"; break;
            case LHU: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK2(a_)) { " << w << "(uint32_t)*(const uint16_t*)MA(a_); } else " << bail << " }"; break;
            case LB: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK1(a_)) { " << w << "(uint32_t)(int32_t)*(const int8_t*)MA(a_); } else " << bail << " }"; break;
            case LBU: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK1(a_)) { " << w << "(uint32_t)*(const uint8_t*)MA(a_); } else " << bail << " }"; break;
            case SW: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK4(a_)) *(uint32_t*)MA4(a_) = " << b2 << "; else " << bail << " }"; break;
            case SH: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK2(a_)) *(uint16_t*)MA(a_) = (uint16_t)" << b2 << "; else " << bail << " }"; break;
            case SB: c << "{ uint32_t a_ = " << a << " + " << im << "; if (OK1(a_)) *(uint8_t*)MA(a_) = (uint8_t)" << b2 << "; else " << bail << " }"; break;
            case BEQ: case BNE: case BLT: case BGE: case BLTU: case BGEU: {
                const char* cmp = u.op == BEQ ? "==" : u.op == BNE ? "!=" : (u.op == BLT || u.op == BLTU) ? "<" : ">=";
                bool sg = u.op == BLT || u.op == BGE;
                std::string l = sg ? "(int32_t)" + a : a, r = sg ? "(int32_t)" + b2 : b2;
                if (mode == 2)  // whole live warp here and branch uniform: chain; otherwise re-converge
                    c << "{ bool c_ = " << l << " " << cmp << " " << r << "; unsigned am_ = __activemask();"
                      << " if (am_ == lm_) { unsigned v_ = __ballot_sync(am_, c_); if (v_ == am_) " << jump(u.imm)
                      << " if (v_ == 0u) " << jump(pc + 4) << " } pc = c_ ? " << hexs(u.imm) << " : " << hexs(pc + 4)
                      << "; goto sched; }";
                else
                    c << "if (" << l << " " << cmp << " " << r << ") " << jump(u.imm) << " " << jump(pc + 4);
                ended = true;
                break;
            }
            case JAL:
                if (u.rd != 32) c << W(u.rd) << hexs(pc + 4) << "; ";
                c << jump(u.imm);
                ended = true;
                break;
            case JALR:
                c << "{ uint32_t t_ = (" << a << " + " << im << ") & ~1u; " << (u.rd != 32 ? W(u.rd) + hexs(pc + 4) + "; " : "")
                  << "pc = t_; ";
                if (mode == 2)
                    c << "unsigned am_ = __activemask(); if (am_ == lm_ && __reduce_min_sync(am_, t_) == __reduce_max_sync(am_, t_)) goto dispatch; ";
                c << "goto " << (mode == 0 ? "dispatch" : "sched") << "; }";
                ended = true;
                break;
            default:  // ecall, csr, amo, fence.i, ebreak, illegal: shared interpreter
                c << bail;
                ended = true;
                break;
            }
            c << "\n";
        }
        if (!ended) c << "  " << jump(start + 4 * K) << "\n";
    }
    // ---- dispatch, fallback interpreter, scheduler, exit
    // (the fallback keeps exec()/on_event(): gpu_rt.h's fast_exec/exec_cold there measured 2.5x slower in pyvm, since
    // the inlined fast path cost the translated code its registers: 96 vs 72 regs, 2.4 vs 6.0 M instr/s)
    // harts that executed FENCE.I decode from RAM for good: never enter translated code again
    c << "dispatch:\n  if (s.flags & HF_SMC) goto slow;\n  switch (pc) {\n";
    for (uint32_t a : leaders) c << "  case " << hexs(a) << ": goto " << label(a) << ";\n";
    c << "  default: goto slow;\n  }\n";
    c << "slow: {\n"
         "  xr[0] = 0u;";
    for (int i = 1; i < 32; i++) c << " xr[" << i << "] = x" << i << ";";
    c << "\n  ic = icb - (unsigned)left; s.pc = pc; s.icount = ic; bool stop = false;\n"
         "  for (;;) {\n"
         "    if (s.icount >= lim) break;\n"
         "    uint32_t off = s.pc - P.text_lo, idx = (off >> 2) | (off << 30);\n"
         "    UOp u;\n"
         "    if (idx < P.nwords && !(s.flags & HF_SMC)) u = code[idx];\n"
         "    else if (!slow_fetch(s, u)) { st = ST_FAULT; stop = true; break; }\n"
         "    int ev = exec(u, s);\n"
         "    if (ev == EV_OK) s.icount++;\n"
         "    else if (on_event(ev, s, st)) { stop = true; break; }\n"
         "    if (!(s.flags & HF_SMC) && is_leader(s.pc)) break;\n"
         "  }\n";
    for (int i = 1; i < 32; i++) c << " x" << i << " = xr[" << i << "];";
    c << "\n  pc = s.pc; ic = s.icount;\n"
         "  left = (int)(lim - ic < 0x40000000ull ? lim - ic : 0x40000000ull); icb = ic + (unsigned)left;\n";
    if (mode == 0) c << "  if (stop || ic >= lim) goto out;\n  goto dispatch;\n}\n";
    else c << "  if (stop || ic >= lim) alive = false;\n  goto sched;\n}\n";
    if (mode != 0) {
        c << "sched: {\n"
             "  uint32_t key = alive ? pc : 0xffffffffu;\n"
             "  uint32_t m = __reduce_min_sync(0xffffffffu, key);\n"
             "  if (m == 0xffffffffu) goto out;\n"
             "  lm_ = __ballot_sync(0xffffffffu, alive);\n"
             "  if (key != m) goto sched;\n"
             "  goto dispatch;\n}\n";
    }
    c << "out:\n";
    if (o.pyvm) {   // a slice ended: continue (checking the stop flag), or the call is over
        c << "  ic = icb - (unsigned)left; s.pc = pc; s.icount = ic;\n"
             "  if (st == ST_RUNNING && ic < lim_all && !pv_stopping(c)) {\n"
             "    lim = ic + 0x4000000ull < lim_all ? ic + 0x4000000ull : lim_all;\n"
             "    left = (int)(lim - ic < 0x40000000ull ? lim - ic : 0x40000000ull); icb = ic + (unsigned)left; goto dispatch;\n  }\n"
             "  s.finish(c, J, st == ST_EXITED ? PY_EXITED : st == ST_BREAK ? PY_BREAK : st == ST_FAULT ? PY_FAULT : ic >= lim_all ? PY_BUDGET : PY_STOPPED);\n}\n";
        if (nblocks) *nblocks = blocks;
        return c.str();
    }
    if (mode != 0) c << "  if (!(t < d.n && d.prog[h] == " << prog_index << "u && d.status[h] == ST_RUNNING)) return;\n";
    c << "  ic = icb - (unsigned)left; s.pc = pc; s.icount = ic; s.store_state(d, st);\n";
    for (int i = 1; i < 32; i++) c << "  d.regs[" << i << "u * d.n + h] = x" << i << ";\n";
    c << "  if (st == ST_RUNNING && ic < d.budget) atomicAdd(d.live, 1u);\n"
         "  if (ic != ic0) atomicAdd(d.retired, ic - ic0);\n}\n";
    if (nblocks) *nblocks = blocks;
    return c.str();
}

static uint64_t fnv(uint64_t h, const std::string& s) {
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ull; }
    return h;
}
static std::string read_file(const std::string& fn) {
    FILE* f = fopen(fn.c_str(), "rb");
    if (!f) return "";
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

// NVRTC: source -> cubin. Thread-safe; results are cached on disk by a hash of the source, the
// embedded runtime headers and the target architecture ($RVVM_JIT_CACHE, default build/jitcache).
static std::string cache_file(const std::string& src, const std::string& arch) {
    static const std::string hdrs = [] {
        std::string s;
        for (int i = 0; i < kNumHeaders; i++) s += kHeaders[i][1];
        return s;
    }();
    const char* cd = getenv("RVVM_JIT_CACHE");
    std::string dir = cd ? cd : std::string(RVVM_BUILD_DIR) + "/jitcache";
    char key[40];
    const char* extra = getenv("RVVM_NVRTC_OPT");
    snprintf(key, sizeof key, "%016llx", (unsigned long long)fnv(fnv(fnv(1469598103934665603ull, src), hdrs), arch + (extra ? extra : "")));
    return dir + "/" + key + ".cubin";
}
static bool cache_has(const std::string& src, const std::string& arch) {
    FILE* f = fopen(cache_file(src, arch).c_str(), "rb");
    if (f) fclose(f);
    return f != nullptr;
}

static std::string compile_cubin(const std::string& src, const std::string& arch, bool* cached) {
    std::string fn = cache_file(src, arch);
    std::string dir = fn.substr(0, fn.find_last_of('/'));
    std::string hit = read_file(fn);
    if (!hit.empty()) { *cached = true; return hit; }
    *cached = false;
    nvrtcProgram prog;
    const char* hsrc[8];
    const char* hname[8];
    for (int i = 0; i < kNumHeaders; i++) { hname[i] = kHeaders[i][0]; hsrc[i] = kHeaders[i][1]; }
    if (nvrtcCreateProgram(&prog, src.c_str(), "rvvm_jit.cu", kNumHeaders, hsrc, hname) != NVRTC_SUCCESS)
        throw std::runtime_error("nvrtcCreateProgram failed");
    const char* extra = getenv("RVVM_NVRTC_OPT");  // e.g. -Xptxas=-O1 (experiments; part of the cache key)
    const char* opts[] = {arch.c_str(), "-std=c++17", "-default-device", "-diag-suppress=177,550,128", "-w", extra};
    nvrtcResult r = nvrtcCompileProgram(prog, extra && *extra ? 6 : 5, opts);
    size_t logn = 0;
    nvrtcGetProgramLogSize(prog, &logn);
    std::string log(logn, '\0');
    nvrtcGetProgramLog(prog, &log[0]);
    if (r != NVRTC_SUCCESS) {
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error("NVRTC compile failed:\n" + log.substr(0, 4000));
    }
    size_t n = 0;
    nvrtcGetCUBINSize(prog, &n);
    std::string cubin(n, '\0');
    nvrtcGetCUBIN(prog, &cubin[0]);
    nvrtcDestroyProgram(&prog);
    if (system(("mkdir -p '" + dir + "'").c_str()) == 0) {
        std::string tmp = fn + ".tmp" + std::to_string((unsigned long long)(uintptr_t)&cubin);
        FILE* f = fopen(tmp.c_str(), "wb");
        if (f) {
            fwrite(cubin.data(), 1, cubin.size(), f);
            fclose(f);
            rename(tmp.c_str(), fn.c_str());
        }
    }
    return cubin;
}

std::string jit_compile(const std::string& src, const std::string& arch, bool* cached) { return compile_cubin(src, arch, cached); }

std::vector<JitKernel> jit_build_all(const std::vector<Program*>& progs, const GpuOptions& o, uint32_t ram_size) {
    int major = 8, minor = 0;
    CUdevice dev;
    cu_check(cuCtxGetDevice(&dev), "cuCtxGetDevice");
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
    size_t n = progs.size();
    std::vector<JitKernel> ks(n);
    std::vector<std::string> srcs(n), cubins(n), errs(n);
    std::vector<char> cached(n, 0);
    for (size_t i = 0; i < n; i++) {
        ks[i].prog = (uint32_t)i;
        srcs[i] = jit_source(*progs[i], (uint32_t)i, o, ram_size, &ks[i].nblocks);
        if (getenv("RVVM_JIT_DUMP")) {
            std::string fn = std::string(getenv("RVVM_JIT_DUMP")) + "_p" + std::to_string(i) + ".cu";
            FILE* f = fopen(fn.c_str(), "w");
            if (f) { fwrite(srcs[i].data(), 1, srcs[i].size(), f); fclose(f); }
        }
    }
    // NVRTC serialises compilations inside one process, so cache misses are compiled by forked
    // child processes (they only run NVRTC and write the cache, never touch CUDA), then loaded.
    {
        std::vector<size_t> todo;
        for (size_t i = 0; i < n; i++) {
            if (!cache_has(srcs[i], arch)) todo.push_back(i);
        }
        size_t np = std::min<size_t>(todo.size(), std::max(1u, std::thread::hardware_concurrency() / 2));
        if (np > 1) {
            std::vector<pid_t> kids;
            for (size_t p = 0; p < np; p++) {
                pid_t pid = fork();
                if (pid == 0) {
                    int rc = 0;
                    for (size_t k = p; k < todo.size(); k += np) {
                        try { bool c; compile_cubin(srcs[todo[k]], arch, &c); } catch (...) { rc = 1; }
                    }
                    _exit(rc);
                }
                if (pid > 0) kids.push_back(pid);
            }
            for (pid_t pid : kids) { int st; waitpid(pid, &st, 0); }
        }
    }
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (size_t i; (i = next++) < n;) {
            try { bool c = false; cubins[i] = compile_cubin(srcs[i], arch, &c); cached[i] = c; }
            catch (std::exception& e) { errs[i] = e.what(); }
        }
    };
    std::vector<std::thread> ts;
    size_t nt = std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency() / 2));
    for (size_t i = 0; i < nt; i++) ts.emplace_back(worker);
    for (auto& t : ts) t.join();
    for (size_t i = 0; i < n; i++) {
        if (!errs[i].empty()) throw std::runtime_error(errs[i]);
        CUmodule mod;
        CUfunction fn;
        cu_check(cuModuleLoadData(&mod, cubins[i].data()), "cuModuleLoadData");
        cu_check(cuModuleGetFunction(&fn, mod, "jit_main"), "cuModuleGetFunction");
        ks[i].module = mod; ks[i].function = fn;
        if (o.verbose) {
            int regs = 0, lmem = 0;
            cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
            cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
            fprintf(stderr, "jit: prog %zu: %u blocks, %zu source bytes, %d regs, %d B local%s\n", i, ks[i].nblocks,
                    srcs[i].size(), regs, lmem, cached[i] ? " (cached)" : "");
        }
    }
    return ks;
}

// One kernel per program; with several programs they run concurrently on separate streams
// (each kernel only touches the harts of its own program). The caller synchronises the device.
void jit_launch(const std::vector<JitKernel>& ks, DevBatch& d, const GpuOptions& o) {
    static std::vector<CUstream> streams;
    uint32_t grid = (d.n + o.block_threads - 1) / o.block_threads;
    const size_t ns = std::min<size_t>(ks.size(), 16);
    while (ks.size() > 1 && streams.size() < ns) {
        CUstream s;
        cu_check(cuStreamCreate(&s, CU_STREAM_DEFAULT), "cuStreamCreate");  // ordered after the legacy default stream
        streams.push_back(s);
    }
    for (size_t i = 0; i < ks.size(); i++) {
        void* args[] = {&d};
        CUstream s = ks.size() > 1 ? streams[i % ns] : nullptr;
        cu_check(cuLaunchKernel((CUfunction)ks[i].function, grid, 1, 1, o.block_threads, 1, 1, 0, s, args, nullptr),
                 "cuLaunchKernel");
    }
}

void jit_free(JitKernel& k) {
    if (k.module) cuModuleUnload((CUmodule)k.module);
    k.module = k.function = nullptr;
}

}  // namespace rv
