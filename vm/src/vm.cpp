// rvvm host side: program loading, hart initialisation and the multi-threaded CPU tier.
#include "vm.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <cstdlib>
#include "exec.h"

namespace rv {

double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void predecode(Program& p) {
    p.code.clear(); p.words.clear();
    for (uint32_t a = p.text_lo; a < p.text_hi; a += 4) {
        uint32_t w = 0;
        for (auto& s : p.segs)
            if (a >= s.addr && a + 4 <= s.addr + s.data.size()) memcpy(&w, &s.data[a - s.addr], 4);
        p.words.push_back(w);
        p.code.push_back(decode(w, a));
    }
}

Program load_elf(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), {});
    auto u16 = [&](size_t o) { if (o + 2 > d.size()) throw std::runtime_error("short ELF"); uint16_t v; memcpy(&v, &d[o], 2); return v; };
    auto u32 = [&](size_t o) { uint32_t v; if (o + 4 > d.size()) throw std::runtime_error("short ELF"); memcpy(&v, &d[o], 4); return v; };
    if (d.size() < 52 || memcmp(d.data(), "\x7f" "ELF", 4) || d[4] != 1 || d[5] != 1 || u16(18) != 243)
        throw std::runtime_error(path + ": not a little-endian ELF32 RISC-V file");
    if (u32(36) & 1) throw std::runtime_error(path + ": compressed (RVC) code is not supported");
    Program p;
    p.name = path;
    p.entry = u32(24);
    uint32_t phoff = u32(28), phentsize = u16(42), phnum = u16(44);
    p.phent = phentsize; p.phnum = phnum;
    p.text_lo = 0xffffffffu; p.text_hi = 0;
    for (uint32_t i = 0; i < phnum; i++) {
        size_t o = phoff + (size_t)i * phentsize;
        if (u32(o) == 6) p.phdr = u32(o + 8);  // PT_PHDR
        if (u32(o) != 1) continue;  // PT_LOAD
        if (u32(o + 4) == 0 && !p.phdr) p.phdr = u32(o + 8) + phoff;
        uint32_t off = u32(o + 4), va = u32(o + 8), fsz = u32(o + 16), msz = u32(o + 20), fl = u32(o + 24);
        if ((size_t)off + fsz > d.size()) throw std::runtime_error("bad PT_LOAD");
        Segment s; s.addr = va; s.memsz = msz; s.data.assign(d.begin() + off, d.begin() + off + fsz);
        p.segs.push_back(s);
        if (fl & 1) { p.text_lo = std::min(p.text_lo, va & ~3u); p.text_hi = std::max(p.text_hi, (va + fsz + 3) & ~3u); }
        p.image_end = std::max(p.image_end, va + msz);
    }
    if (p.text_hi == 0) p.text_lo = 0;
    predecode(p);
    return p;
}

Program load_flat(const std::vector<uint8_t>& blob, uint32_t base, uint32_t entry, const std::string& name) {
    Program p;
    p.name = name; p.entry = entry;
    Segment s; s.addr = base; s.memsz = (uint32_t)blob.size(); s.data = blob;
    p.segs.push_back(s);
    p.text_lo = base; p.text_hi = base + ((uint32_t)blob.size() & ~3u);
    p.image_end = base + (uint32_t)blob.size();
    predecode(p);
    return p;
}

HartInit hart_init(const Batch& b, uint32_t h) {
    const Program& p = *b.progs[b.prog_of[h]];
    uint32_t len = h < b.input.size() ? (uint32_t)b.input[h].size() : 0;
    const uint32_t top = b.ram_size;
    if (len + 64 > top) throw std::runtime_error("input does not fit in RAM");
    HartInit hi;
    hi.pc = p.entry;
    hi.a1 = len ? ((top - len) & ~15u) : (top & ~15u);
    hi.a2 = len;
    hi.sp = hi.a1 & ~15u;
    hi.brk_lo = (p.image_end + 4095) & ~4095u;
    hi.brk_hi = hi.sp;
    if (b.kernel_size && !b.snap) {  // Linux mode: stack below sp, mmap region below the stack
        if (hi.sp < b.stack_size + hi.brk_lo + (1u << 20)) throw std::runtime_error("RAM too small for Linux mode");
        hi.brk_hi = (hi.sp - b.stack_size) & ~4095u;
    }
    return hi;
}

void build_image(const Batch& b, uint32_t h, uint8_t* ram) {
    const Program& p = *b.progs[b.prog_of[h]];
    for (auto& s : p.segs) {
        if ((uint64_t)s.addr + std::max<size_t>(s.memsz, s.data.size()) > b.ram_size)
            throw std::runtime_error(p.name + ": segment does not fit in hart RAM");
        memcpy(ram + s.addr, s.data.data(), s.data.size());
    }
    if (h < b.input.size() && !b.input[h].empty()) {
        HartInit hi = hart_init(b, h);
        memcpy(ram + hi.a1, b.input[h].data(), b.input[h].size());
    }
}

// ------------------------------------------------------------------ CPU tier
namespace {
struct CpuHart {
    uint32_t xr[33] = {0};
    uint32_t pc = 0, ram_size = 0, hart = 0, mscratch = 0, resv = 1, cause = C_NONE, tval = 0, exit_code = 0;
    uint32_t brk = 0, brk_lo = 0, brk_hi = 0, wpos = 0;
    uint8_t* kmem = nullptr;
    lx::HartIO* io = nullptr;
    uint64_t icount = 0, keep = 0;
    uint8_t* ram = nullptr;
    const uint8_t* fs = nullptr;
    HartResult* r = nullptr;
    int strace = 0;
    void trace(uint32_t n, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int32_t ret) {
        if (!strace && ret != -38) return;
        char s[64] = "";
        if (n == 56 || n == 48 || n == 291 || n == 78 || n == 49 || n == 439 || n == 34 || n == 35) {  // path argument
            uint32_t pa = (n == 49) ? a0 : a1;
            for (int i = 0; i < 63 && pa + i < ram_size && ram[pa + i]; i++) s[i] = (char)ram[pa + i], s[i + 1] = 0;
        }
        fprintf(stderr, "[hart %u ic=%llu] sys %u(%#x, %#x, %#x, %#x) %s = %d\n", hart, (unsigned long long)icount, n, a0, a1, a2,
                a3, s, ret);
    }
    uint32_t& x(int i) { return xr[i]; }
    uint8_t* p(uint32_t a) { return ram + a; }
    uint32_t out_free() const { return 0x7fffffff; }
    void out_put(uint8_t c) { if (r->out_bytes++ < keep) r->out.push_back((char)c); }
    void out_commit() {}
};

void cpu_hart(Batch& b, uint32_t h, uint64_t budget) {
    const Program& P = *b.progs[b.prog_of[h]];
    std::vector<uint8_t> ram(b.ram_size, 0);
    build_image(b, h, ram.data());
    HartInit hi = hart_init(b, h);
    CpuHart s;
    s.ram = ram.data(); s.ram_size = b.ram_size; s.hart = h; s.r = &b.res[h]; s.keep = b.keep_out;
    s.pc = hi.pc; s.xr[2] = hi.sp; s.xr[10] = h; s.xr[11] = hi.a1; s.xr[12] = hi.a2;
    s.brk = s.brk_lo = hi.brk_lo; s.brk_hi = hi.brk_hi;
    std::vector<uint8_t> kmem;
    if (b.kernel_size) {
        kmem.assign(b.kernel_size, 0);
        s.kmem = kmem.data(); s.fs = b.fs_image.empty() ? nullptr : b.fs_image.data();
    }
    if (h < b.hio.size()) s.io = &b.hio[h];
    if (b.snap) {   // resume the parked zygote
        const Snapshot& z = *b.snap;
        s.pc = z.pc; for (int i = 1; i < 32; i++) s.xr[i] = z.regs[i];
        s.brk = z.brk; s.brk_lo = z.brk_lo; s.brk_hi = z.brk_hi; s.icount = z.icount;
        memcpy(kmem.data(), z.kmem.data(), std::min(kmem.size(), z.kmem.size()));
    }
    { const char* e = getenv("RVVM_STRACE"); s.strace = e ? atoi(e) : 0; }
    const UOp* code = P.code.data();
    const uint32_t lo = P.text_lo, nw = (uint32_t)P.code.size();
    uint64_t* prof = P.prof.size() == nw ? const_cast<uint64_t*>(P.prof.data()) : nullptr;  // (1 hart: no races)
    bool smc = false;
    uint32_t st = ST_RUNNING;
    const uint64_t lim = budget ? s.icount + budget : ~0ull;
    while (s.icount < lim) {
        uint32_t off = s.pc - lo, idx = (off >> 2) | (off << 30);  // misaligned pcs map out of range
        UOp u;
        if (idx < nw && !smc) u = code[idx];
        else {
            if (s.pc & 3) { s.cause = C_FETCH_MISALIGNED; s.tval = s.pc; st = ST_FAULT; break; }
            if (s.pc > s.ram_size - 4) { s.cause = C_FETCH_FAULT; s.tval = s.pc; st = ST_FAULT; break; }
            uint32_t w; memcpy(&w, s.ram + s.pc, 4);
            u = decode(w, s.pc);
        }
        if (prof && idx < nw) prof[idx]++;
        int ev = exec(u, s);
        if (ev == EV_OK) { s.icount++; continue; }
        if (ev == EV_ECALL) {
            int r = syscall(s);
            s.icount++;
            if (r == SC_EXIT) { st = ST_EXITED; break; }
            continue;
        }
        if (ev == EV_FENCE_I) { smc = true; s.icount++; continue; }
        st = ev == EV_EBREAK ? ST_BREAK : ST_FAULT;
        break;
    }
    HartResult& r = b.res[h];
    r.status = st; r.exit_code = s.exit_code; r.cause = st >= ST_BREAK ? s.cause : C_NONE;
    r.tval = st >= ST_BREAK ? s.tval : 0; r.pc = s.pc; r.icount = s.icount;
    for (int i = 0; i < 32; i++) r.regs[i] = s.xr[i];
    r.brk = s.brk; r.brk_lo = s.brk_lo; r.brk_hi = s.brk_hi;
    if (b.keep_state) { b.kmem_out[h] = std::move(kmem); b.ram_out[h] = std::move(ram); }
}
}  // namespace

void run_cpu(Batch& b, uint64_t budget, int threads) {
    uint32_t n = b.n();
    b.res.assign(n, HartResult());
    if (b.keep_state) { b.ram_out.assign(n, {}); b.kmem_out.assign(n, {}); }
    std::atomic<uint32_t> next{0};
    auto worker = [&]() { for (uint32_t h; (h = next++) < n;) cpu_hart(b, h, budget); };
    std::vector<std::thread> ts;
    for (int i = 0; i < (threads > 0 ? threads : 1); i++) ts.emplace_back(worker);
    for (auto& t : ts) t.join();
}

}  // namespace rv

namespace rv {
// Initial Linux process stack: argc, argv[], NULL, envp[], NULL, auxv pairs, AT_NULL, then the
// strings and AT_RANDOM bytes. Placed directly below the kernel area (the hart's input block).
void setup_linux(Batch& b, const std::vector<std::string>& argv, const std::vector<std::string>& envp) {
    if (b.ram_size % 4096) throw std::runtime_error("Linux mode needs RAM size a multiple of 4 KiB");
    if (b.ram_size > (512u << 20)) throw std::runtime_error("Linux mode supports at most 512 MiB of RAM per hart");
    b.kernel_size = lx::KSIZE;
    b.input.assign(b.n(), {});
    for (uint32_t h = 0; h < b.n(); h++) {
        const Program& p = *b.progs[b.prog_of[h]];
        std::string strs;
        std::vector<uint32_t> soff;
        for (auto& a : argv) { soff.push_back((uint32_t)strs.size()); strs += a; strs.push_back(0); }
        for (auto& e : envp) { soff.push_back((uint32_t)strs.size()); strs += e; strs.push_back(0); }
        uint32_t rnd_off = (uint32_t)strs.size();
        for (int i = 0; i < 16; i++) strs.push_back((char)(0x5a ^ (i * 37) ^ h));
        uint32_t plat_off = (uint32_t)strs.size();
        strs += "riscv32"; strs.push_back(0);
        const int naux = 13;
        uint32_t ptrs = 4 * (1 + (uint32_t)argv.size() + 1 + (uint32_t)envp.size() + 1 + 2 * naux);
        uint32_t len = (ptrs + (uint32_t)strs.size() + 15) & ~15u;
        uint32_t base = b.ram_size - len, sbase = base + ptrs;
        std::vector<uint32_t> w;
        w.push_back((uint32_t)argv.size());
        size_t k = 0;
        for (size_t i = 0; i < argv.size(); i++) w.push_back(sbase + soff[k++]);
        w.push_back(0);
        for (size_t i = 0; i < envp.size(); i++) w.push_back(sbase + soff[k++]);
        w.push_back(0);
        uint32_t aux[naux][2] = {{3, p.phdr}, {4, p.phent}, {5, p.phnum}, {6, 4096}, {7, 0}, {9, p.entry}, {11, 1000},
                                 {12, 1000}, {13, 1000}, {14, 1000}, {25, sbase + rnd_off}, {15, sbase + plat_off}, {0, 0}};
        for (auto& a : aux) { w.push_back(a[0]); w.push_back(a[1]); }
        std::vector<uint8_t> blob(len, 0);
        memcpy(blob.data(), w.data(), w.size() * 4);
        memcpy(blob.data() + ptrs, strs.data(), strs.size());
        b.input[h] = blob;
    }
}
}  // namespace rv

namespace rv {
Snapshot load_snapshot(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), {});
    if (d.size() < 64 + 8 + 128) throw std::runtime_error(path + ": short snapshot");
    uint32_t hdr[14];
    memcpy(hdr, d.data(), sizeof hdr);
    if (hdr[0] != 0x4e535950u || hdr[1] != 1) throw std::runtime_error(path + ": not a rvvm snapshot");
    Snapshot z;
    z.ram_size = hdr[2]; z.ksize = hdr[3]; z.pc = hdr[7]; z.brk = hdr[8]; z.brk_lo = hdr[9]; z.brk_hi = hdr[10];
    uint32_t nwords = hdr[5], npages = hdr[11], fsl = hdr[12];
    size_t o = sizeof hdr;
    memcpy(&z.icount, &d[o], 8); o += 8;
    memcpy(z.regs, &d[o], 128); o += 128;
    z.kmem.assign(d.begin() + o, d.begin() + o + z.ksize); o += z.ksize;
    Program& p = z.prog;
    p.name = path; p.entry = hdr[6]; p.text_lo = hdr[4]; p.text_hi = hdr[4] + 4 * nwords;
    p.code.resize(nwords);
    memcpy(p.code.data(), &d[o], (size_t)nwords * sizeof(UOp)); o += (size_t)nwords * sizeof(UOp);
    p.words.assign(nwords, 0);
    p.image_end = 0;
    for (uint32_t k = 0; k < npages; k++) {
        uint32_t pg; memcpy(&pg, &d[o], 4); o += 4;
        Segment s; s.addr = pg * 4096; s.memsz = 4096; s.data.assign(d.begin() + o, d.begin() + o + 4096); o += 4096;
        p.image_end = std::max(p.image_end, s.addr + 4096);
        p.segs.push_back(std::move(s));
    }
    // raw words of the text (the JIT's reachability pass reads code addresses from data segments)
    for (auto& s : p.segs)
        for (uint32_t a = std::max(s.addr, p.text_lo); a < std::min(s.addr + 4096, p.text_hi); a += 4) memcpy(&p.words[(a - p.text_lo) / 4], &s.data[a - s.addr], 4);
    z.fs.assign(d.begin() + o, d.begin() + o + fsl);
    return z;
}
}  // namespace rv
