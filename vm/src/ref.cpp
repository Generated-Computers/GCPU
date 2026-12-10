// Reference interpreter: deliberately independent of rv.h's decoder and exec.h. It decodes the
// raw instruction bits on every step from the hart's own RAM (so it also defines the semantics
// of self-modifying code after FENCE.I) and has its own memory and syscall code. Slow and simple.
#include <cstring>
#include <thread>
#include <atomic>
#include "vm.h"

namespace rv {
namespace {

struct Ref {
    std::vector<uint8_t> ram;
    uint32_t x[32] = {0}, pc = 0, hart = 0, mscratch = 0, resv = 1, brk = 0, brk_lo = 0, brk_hi = 0;
    uint64_t ic = 0;
    HartResult* r = nullptr;
    uint32_t size() const { return (uint32_t)ram.size(); }

    bool rd_mem(uint32_t a, int n, uint32_t& v) {
        if ((uint64_t)a + n <= size()) {
            v = 0;
            for (int i = 0; i < n; i++) v |= (uint32_t)ram[a + i] << (8 * i);
            return true;
        }
        if (a >= UART_BASE && a < UART_BASE + UART_SIZE) { v = a == UART_BASE + 5 ? 0x20 : 0; return true; }
        return false;
    }
    bool wr_mem(uint32_t a, int n, uint32_t v) {
        if ((uint64_t)a + n <= size()) {
            for (int i = 0; i < n; i++) ram[a + i] = (uint8_t)(v >> (8 * i));
            return true;
        }
        if (a >= UART_BASE && a < UART_BASE + UART_SIZE) {
            if (a == UART_BASE) put((uint8_t)v);
            return true;
        }
        return false;
    }
    uint64_t keep = 0;
    void put(uint8_t c) { if (r->out_bytes++ < keep) r->out.push_back((char)c); }
    void stop(uint32_t st, uint32_t cause, uint32_t tval) { r->status = st; r->cause = cause; r->tval = tval; }

    // returns false when the hart stopped
    bool step() {
        if (pc & 3) { stop(ST_FAULT, C_FETCH_MISALIGNED, pc); return false; }
        uint32_t in;
        if ((uint64_t)pc + 4 > size()) { stop(ST_FAULT, C_FETCH_FAULT, pc); return false; }
        memcpy(&in, &ram[pc], 4);
        uint32_t opc = in & 0x7f, rd = (in >> 7) & 31, f3 = (in >> 12) & 7, f7 = in >> 25;
        uint32_t a = x[(in >> 15) & 31], b = x[(in >> 20) & 31];
        int32_t ii = (int32_t)in >> 20;
        uint32_t np = pc + 4, val = 0;
        bool w = false;
        auto ill = [&]() { stop(ST_FAULT, C_ILLEGAL, in); return false; };
        switch (opc) {
        case 0x37: val = in & 0xfffff000; w = true; break;
        case 0x17: val = pc + (in & 0xfffff000); w = true; break;
        case 0x6f: {
            int32_t off = (int32_t)(((in >> 31) << 20) | (((in >> 12) & 0xff) << 12) | (((in >> 20) & 1) << 11) |
                                    (((in >> 21) & 0x3ff) << 1));
            off = (off << 11) >> 11;
            val = pc + 4; w = true; np = pc + off; break;
        }
        case 0x67: if (f3) return ill(); val = pc + 4; w = true; np = (a + ii) & ~1u; break;
        case 0x63: {
            int32_t off = (int32_t)(((in >> 31) << 12) | (((in >> 7) & 1) << 11) | (((in >> 25) & 0x3f) << 5) |
                                    (((in >> 8) & 0xf) << 1));
            off = (off << 19) >> 19;
            bool t;
            switch (f3) {
            case 0: t = a == b; break;
            case 1: t = a != b; break;
            case 4: t = (int32_t)a < (int32_t)b; break;
            case 5: t = (int32_t)a >= (int32_t)b; break;
            case 6: t = a < b; break;
            case 7: t = a >= b; break;
            default: return ill();
            }
            if (t) np = pc + off;
            break;
        }
        case 0x03: {
            uint32_t ad = a + ii, v;
            int n = (f3 & 3) == 0 ? 1 : (f3 & 3) == 1 ? 2 : 4;
            if (f3 == 3 || f3 > 5) return ill();
            if (!rd_mem(ad, n, v)) { stop(ST_FAULT, C_LOAD_FAULT, ad); return false; }
            if (f3 == 0) v = (uint32_t)(int8_t)v;
            if (f3 == 1) v = (uint32_t)(int16_t)v;
            val = v; w = true; break;
        }
        case 0x23: {
            int32_t is = (int32_t)(((in >> 25) << 5) | ((in >> 7) & 31));
            is = (is << 20) >> 20;
            uint32_t ad = a + is;
            if (f3 > 2) return ill();
            if (!wr_mem(ad, 1 << f3, b)) { stop(ST_FAULT, C_STORE_FAULT, ad); return false; }
            break;
        }
        case 0x13: {
            uint32_t sh = (in >> 20) & 31;
            w = true;
            switch (f3) {
            case 0: val = a + ii; break;
            case 2: val = (int32_t)a < ii; break;
            case 3: val = a < (uint32_t)ii; break;
            case 4: val = a ^ ii; break;
            case 6: val = a | ii; break;
            case 7: val = a & ii; break;
            case 1: if (f7) return ill(); val = a << sh; break;
            case 5:
                if (f7 == 0) val = a >> sh;
                else if (f7 == 0x20) val = (uint32_t)((int32_t)a >> sh);
                else return ill();
                break;
            }
            break;
        }
        case 0x33: {
            w = true;
            int32_t sa = (int32_t)a, sb = (int32_t)b;
            if (f7 == 1) {
                switch (f3) {
                case 0: val = a * b; break;
                case 1: val = (uint32_t)(((int64_t)sa * sb) >> 32); break;
                case 2: val = (uint32_t)(((__int128)sa * (__int128)(uint64_t)b) >> 32); break;
                case 3: val = (uint32_t)(((uint64_t)a * b) >> 32); break;
                case 4: val = b == 0 ? ~0u : (sa == INT32_MIN && sb == -1) ? a : (uint32_t)(sa / sb); break;
                case 5: val = b == 0 ? ~0u : a / b; break;
                case 6: val = b == 0 ? a : (sa == INT32_MIN && sb == -1) ? 0 : (uint32_t)(sa % sb); break;
                case 7: val = b == 0 ? a : a % b; break;
                }
            } else if (f7 == 0 || (f7 == 0x20 && (f3 == 0 || f3 == 5))) {
                switch (f3) {
                case 0: val = f7 ? a - b : a + b; break;
                case 1: val = a << (b & 31); break;
                case 2: val = sa < sb; break;
                case 3: val = a < b; break;
                case 4: val = a ^ b; break;
                case 5: val = f7 ? (uint32_t)(sa >> (b & 31)) : a >> (b & 31); break;
                case 6: val = a | b; break;
                case 7: val = a & b; break;
                }
            } else return ill();
            break;
        }
        case 0x0f: if (f3 > 1) return ill(); break;  // fence / fence.i (this tier always fetches from RAM)
        case 0x73: {
            if (in == 0x73) {  // ecall
                uint32_t n = x[17], a0 = x[10], a1 = x[11], a2 = x[12];
                int32_t ret = 0;
                bool seta0 = true;
                if (n == SYS_EXIT || n == SYS_EXIT_GROUP) { r->exit_code = a0; ic++; pc += 4; r->status = ST_EXITED; return false; }
                if (n == SYS_PUTCHAR) { put((uint8_t)a0); seta0 = false; }
                else if (n == SYS_WRITE) {
                    if (a0 != 1 && a0 != 2) ret = E_BADF;
                    else if ((uint64_t)a1 + a2 > size()) ret = E_FAULT;
                    else { for (uint32_t i = 0; i < a2; i++) put(ram[a1 + i]); ret = (int32_t)a2; }
                } else if (n == SYS_READ) ret = a0 == 0 ? 0 : E_BADF;
                else if (n == SYS_BRK) { if (a0 >= brk_lo && a0 <= brk_hi) brk = a0; ret = (int32_t)brk; }
                else ret = E_NOSYS;
                if (seta0) x[10] = (uint32_t)ret;
                break;
            }
            if (in == 0x00100073) { stop(ST_BREAK, C_BREAKPOINT, pc); return false; }
            uint32_t csr = in >> 20, rs1 = (in >> 15) & 31, old;
            if (f3 == 0 || f3 == 4) return ill();
            auto cill = [&]() { stop(ST_FAULT, C_ILLEGAL, 0); return false; };  // CSR faults report tval 0
            switch (csr) {
            case CSR_CYCLE: case CSR_TIME: case CSR_INSTRET: case CSR_MCYCLE: case CSR_MINSTRET: old = (uint32_t)ic; break;
            case CSR_CYCLEH: case CSR_TIMEH: case CSR_INSTRETH: case CSR_MCYCLEH: case CSR_MINSTRETH: old = (uint32_t)(ic >> 32); break;
            case CSR_MHARTID: old = hart; break;
            case CSR_MSCRATCH: old = mscratch; break;
            default: return cill();
            }
            uint32_t src = (f3 & 4) ? rs1 : a;
            uint32_t kind = f3 & 3;  // 1 W, 2 S, 3 C
            if (kind == 1 || rs1 != 0) {
                if (csr != CSR_MSCRATCH) return cill();
                mscratch = kind == 1 ? src : kind == 2 ? (old | src) : (old & ~src);
            }
            val = old; w = true;
            break;
        }
        case 0x2f: {
            if (f3 != 2) return ill();
            uint32_t f5 = in >> 27, m;
            bool is_lr = f5 == 2;
            if (is_lr && ((in >> 20) & 31)) return ill();
            static const int ok[32] = {1,1,1,1,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0};
            if (!ok[f5]) return ill();
            if (a & 3) { stop(ST_FAULT, is_lr ? C_LOAD_MISALIGNED : C_STORE_MISALIGNED, a); return false; }
            if ((uint64_t)a + 4 > size()) { stop(ST_FAULT, is_lr ? C_LOAD_FAULT : C_STORE_FAULT, a); return false; }
            memcpy(&m, &ram[a], 4);
            uint32_t nv = m;
            bool st = true;
            val = m;
            switch (f5) {
            case 2: resv = a; st = false; break;
            case 3: st = resv == a; val = st ? 0 : 1; nv = b; resv = 1; break;
            case 1: nv = b; break;
            case 0: nv = m + b; break;
            case 4: nv = m ^ b; break;
            case 12: nv = m & b; break;
            case 8: nv = m | b; break;
            case 16: nv = (int32_t)m < (int32_t)b ? m : b; break;
            case 20: nv = (int32_t)m > (int32_t)b ? m : b; break;
            case 24: nv = m < b ? m : b; break;
            case 28: nv = m > b ? m : b; break;
            }
            if (st) memcpy(&ram[a], &nv, 4);
            w = true;
            break;
        }
        default: return ill();
        }
        if (w && rd) x[rd] = val;
        pc = np;
        ic++;
        return true;
    }
};

}  // namespace

void run_ref(Batch& b, uint64_t budget, int threads) {
    uint32_t n = b.n();
    b.res.assign(n, HartResult());
    std::atomic<uint32_t> next{0};
    auto worker = [&]() {
        for (uint32_t h; (h = next++) < n;) {
            Ref s;
            s.ram.assign(b.ram_size, 0);
            build_image(b, h, s.ram.data());
            HartInit hi = hart_init(b, h);
            s.pc = hi.pc; s.hart = h;
            s.x[2] = hi.sp; s.x[10] = h; s.x[11] = hi.a1; s.x[12] = hi.a2;
            s.brk = s.brk_lo = hi.brk_lo; s.brk_hi = hi.brk_hi;
            s.r = &b.res[h];
            s.keep = b.keep_out;
            while ((budget == 0 || s.ic < budget) && s.step()) {}
            HartResult& r = b.res[h];
            r.pc = s.pc; r.icount = s.ic;
            memcpy(r.regs, s.x, sizeof s.x);
        }
    };
    std::vector<std::thread> ts;
    for (int i = 0; i < (threads > 0 ? threads : 1); i++) ts.emplace_back(worker);
    for (auto& t : ts) t.join();
}

}  // namespace rv
