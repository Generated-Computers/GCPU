// rvvm RV64 Linux mode (riscv64, musl, LP64D) for GCPU's C toolchain: the hart state, the ELF loader with the
// initial Linux stack, and the system calls. The system calls reuse linux.h (the riscv32 layer CPython uses: the
// same read-only /usr image, the agent's /workspace and /tmp, the per-process overlay, stdin/stdout buffers);
// only the riscv64 differences are handled here: 64-bit registers (results are sign-extended), the non-time64
// numbers, lseek, mmap's byte offset, struct stat (fstat / newfstatat), 16-byte iovecs and a few struct sizes.
// Arguments that must be rewritten for linux.h go through a 4 KiB scratch page at the top of guest RAM.
#pragma once
#include "rv64.h"
#ifdef RV_LX_HOST
#include <cstdio>
#endif

namespace rv {
namespace r64 {

enum : uint32_t { SCRATCH = 4096 };

struct Hart64 {
    uint64_t X[33];
    uint64_t F[32];
    uint64_t pc, mscratch, resv;
    uint32_t fcsr, ram_size, hart, cause, tval, exit_code, brk, brk_lo, brk_hi, wpos, flags;
    unsigned long long icount;
    uint8_t* ram;
    uint8_t* kmem;
    const uint8_t* fs;
    lx::HartIO* io;
#ifdef RV_LX_HOST
    int strace = 0;
    void trace(uint32_t n, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int32_t ret) {
        if (strace) fprintf(stderr, "[sys %u](%#x, %#x, %#x, %#x) = %d\n", n, a0, a1, a2, a3, ret);
    }
#endif
    RV_HD uint64_t& x(int i) { return X[i]; }
    RV_HD uint64_t& f(int i) { return F[i]; }
    RV_HD uint8_t* p(uint32_t a) { return ram + a; }
    RV_HD uint32_t out_free() { return 0x7fffffffu; }   // outputs go to io buffers
    RV_HD void out_put(uint8_t) {}
    RV_HD void out_commit() {}
};

template <class H> RV_HD uint64_t rd64(H& h, uint32_t a) { return (uint64_t)lx::rd32(h, a) | (uint64_t)lx::rd32(h, a + 4) << 32; }

// riscv64 numbers that differ from linux.h's riscv32 (time64) table
enum : uint32_t {
    N_fstat = 80, N_newfstatat = 79, N_lseek = 62, N_mmap = 222, N_readv = 65, N_writev = 66,
    N_clock_gettime = 113, N_clock_getres = 114, N_clock_nanosleep = 115, N_utimensat = 88, N_ppoll = 73, N_futex = 98,
    N_getrusage = 165, N_sysinfo = 179, N_rt_sigaction = 134, N_uname = 160, N_fadvise64 = 223, N_getrlimit = 163,
};

// stat (asm-generic, 64-bit) from the statx buffer at s
template <class H> RV_HD void statx_to_stat(H& h, uint32_t s, uint32_t d) {
    lx::uzero(h, d, 128);
    const uint64_t dev = ((uint64_t)lx::rd32(h, s + 136) << 8) | lx::rd32(h, s + 140);
    lx::wr64(h, d + 0, dev);
    lx::wr64(h, d + 8, rd64(h, s + 32));                                      // ino
    lx::wr32(h, d + 16, lx::rd8(h, s + 28) | lx::rd8(h, s + 29) << 8);        // mode
    lx::wr32(h, d + 20, lx::rd32(h, s + 16));                                 // nlink
    lx::wr32(h, d + 24, lx::rd32(h, s + 20)); lx::wr32(h, d + 28, lx::rd32(h, s + 24));
    lx::wr64(h, d + 48, rd64(h, s + 40));                                     // size
    lx::wr32(h, d + 56, lx::rd32(h, s + 4));                                  // blksize
    lx::wr64(h, d + 64, rd64(h, s + 48));                                     // blocks
    lx::wr64(h, d + 72, rd64(h, s + 64)); lx::wr64(h, d + 80, lx::rd32(h, s + 72));    // atime
    lx::wr64(h, d + 88, rd64(h, s + 112)); lx::wr64(h, d + 96, lx::rd32(h, s + 120));  // mtime
    lx::wr64(h, d + 104, rd64(h, s + 96)); lx::wr64(h, d + 112, lx::rd32(h, s + 104)); // ctime
}

template <class H> RV_HD int fail(H& h, int32_t e) { h.x(10) = (uint64_t)(int64_t)-e; h.pc += 4; return 0; }
// One ecall. Same results as lx::linux_syscall: 0 continue, 1 exit (or park), 2 block.
template <class H>
RV_NOINL int linux_syscall64(H& h) {
    const uint32_t n = (uint32_t)h.x(17);
    const uint32_t scr = h.ram_size - SCRATCH;
    lx::kinit(h);
    int64_t r = 0;
    bool done = true;
    switch (n) {
    case N_fstat: case N_newfstatat: {
        const bool fst = n == N_fstat;
        const uint32_t buf = (uint32_t)(fst ? h.x(11) : h.x(12));
        const uint32_t path = fst ? 0u : (uint32_t)h.x(11), flags = fst ? 0x1000u : (uint32_t)h.x(13);
        if (!lx::urange(h, buf, 128)) { r = -lx::XEFAULT; break; }
        r = lx::do_statx(h, (int32_t)h.x(10), path, flags, scr);
        if (r == 0) statx_to_stat(h, scr, buf);
        break;
    }
    case N_rt_sigaction: {
        const uint32_t old = (uint32_t)h.x(12);
        if (old && lx::urange(h, old, 32)) lx::uzero(h, old, 32);
        r = 0;
        break;
    }
    case N_getrusage: { const uint32_t b = (uint32_t)h.x(11); if (lx::urange(h, b, 144)) lx::uzero(h, b, 144); r = 0; break; }
    case N_sysinfo: { const uint32_t b = (uint32_t)h.x(10); if (lx::urange(h, b, 112)) lx::uzero(h, b, 112); r = 0; break; }
    case N_fadvise64: r = 0; break;
    case N_getrlimit: {
        const uint32_t b = (uint32_t)h.x(11), res = (uint32_t)h.x(10);
        if (!lx::urange(h, b, 16)) { r = -lx::XEFAULT; break; }
        const uint64_t v = res == 3 ? 8ull << 20 : res == 7 ? (uint64_t)lx::NFD : ~0ull;
        lx::wr64(h, b, v); lx::wr64(h, b + 8, v);
        r = 0;
        break;
    }
    default: done = false;
    }
    if (done) {
        h.x(10) = (uint64_t)r;
        h.pc += 4;
        return 0;
    }
    // pass through linux.h, with the arguments it expects
    const uint64_t s10 = h.x(10), s11 = h.x(11), s12 = h.x(12), s13 = h.x(13), s14 = h.x(14), s15 = h.x(15);
    uint32_t m = n;
    switch (n) {
    case N_clock_gettime: m = lx::NR_clock_gettime64; break;
    case N_clock_getres: m = lx::NR_clock_getres64; break;
    case N_clock_nanosleep: m = lx::NR_clock_nanosleep64; break;
    case N_utimensat: m = lx::NR_utimensat64; break;
    case N_ppoll: m = lx::NR_ppoll64; break;
    case N_futex: m = lx::NR_futex64; break;
    case N_lseek:   // (fd, off, whence) -> llseek(fd, hi, lo, &result, whence)
        h.x(11) = s11 >> 32; h.x(12) = (uint32_t)s11; h.x(13) = scr; h.x(14) = s12;
        break;
    // linux.h looks at the lower halves of the registers only: what does not fit must not look like something smaller
    case N_mmap:
        if (s11 >> 32) return fail(h, lx::XENOMEM);
        h.x(15) = s15 >> 12; break;            // byte offset -> pages (mmap2)
    case lx::NR_munmap: if (s10 >> 32 || s11 >> 32) return fail(h, lx::XEINVAL); break;
    case lx::NR_brk: if (s10 >> 32) h.x(10) = 0; break;
    case lx::NR_read: case lx::NR_write: case lx::NR_getrandom: case lx::NR_getdents64:
        if ((n == lx::NR_getrandom ? s10 : s11) >> 32 || (n == lx::NR_getrandom ? s11 : s12) >> 32) return fail(h, lx::XEFAULT);
        break;
    case lx::NR_pread64: case lx::NR_pwrite64:
        if (s11 >> 32 || s12 >> 32) return fail(h, lx::XEFAULT);
        h.x(14) = s13 >> 32; break;            // the offset in halves
    case lx::NR_ftruncate64: h.x(12) = s11 >> 32; break;
    case N_readv: case N_writev: {             // 16-byte iovecs -> 8-byte ones in the scratch page
        uint32_t cnt = (uint32_t)s12;
        if (cnt > SCRATCH / 8) cnt = SCRATCH / 8;
        if (s11 >> 32) return fail(h, lx::XEFAULT);
        if (!lx::urange(h, (uint32_t)s11, cnt * 16)) { h.x(10) = (uint64_t)(int64_t)-lx::XEFAULT; h.pc += 4; return 0; }
        for (uint32_t i = 0; i < cnt; i++) {
            lx::wr32(h, scr + 8 * i, (uint32_t)rd64(h, (uint32_t)s11 + 16 * i));
            lx::wr32(h, scr + 8 * i + 4, (uint32_t)rd64(h, (uint32_t)s11 + 16 * i + 8));
        }
        h.x(11) = scr; h.x(12) = cnt;
        break;
    }
    }
    h.x(17) = m;
    const uint64_t pc0 = h.pc;
    const int rc = lx::linux_syscall(h);
    h.x(17) = n;
    if (rc != 0) {   // exit / park / block: registers as they were (a block re-executes the ecall)
        h.x(10) = s10; h.x(11) = s11; h.x(12) = s12; h.x(13) = s13; h.x(14) = s14; h.x(15) = s15;
        if (rc == 2) h.pc = pc0;
        return rc;
    }
    int64_t res = (int64_t)(int32_t)(uint32_t)h.x(10);
    if (n == N_lseek && res == 0) res = (int64_t)rd64(h, scr);
    if (n == N_uname && res == 0) {
        const char* mach = "riscv64";
        for (int k = 0; k < 8; k++) lx::wr8(h, (uint32_t)s10 + 65 * 4 + k, (uint8_t)mach[k]);
    }
    h.x(10) = (uint64_t)res;
    h.x(11) = s11; h.x(12) = s12; h.x(13) = s13; h.x(14) = s14; h.x(15) = s15;
    return 0;
}

// ------------------------------------------------------------------ ELF loading and the initial stack
struct ElfSeg { uint32_t vaddr, off, filesz, memsz, flags; };
struct ElfInfo {
    uint32_t entry, phoff, phnum, phdr_va, nseg, text_lo, text_hi, end;
    ElfSeg seg[8];
};
RV_HD uint32_t le32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
RV_HD uint64_t le64(const uint8_t* p) { return le32(p) | (uint64_t)le32(p + 4) << 32; }
RV_HD uint32_t le16(const uint8_t* p) { return p[0] | p[1] << 8; }

// Parse a static riscv64 executable. Returns 0, or 1: not an ELF, 2: not riscv64 / not static / not executable,
// 3: does not fit (ram_limit: highest address segments may use).
RV_HD int elf_parse(const uint8_t* e, uint32_t n, uint32_t ram_limit, ElfInfo& I) {
    if (n < 64 || e[0] != 0x7f || e[1] != 'E' || e[2] != 'L' || e[3] != 'F') return 1;
    if (e[4] != 2 || e[5] != 1 || le16(e + 18) != 243 || le16(e + 16) != 2) return 2;   // ELF64, LE, RISC-V, ET_EXEC
    I.entry = (uint32_t)le64(e + 24); I.phoff = (uint32_t)le64(e + 32); I.phnum = le16(e + 56);
    if (le16(e + 54) != 56 || I.phoff + I.phnum * 56ull > n) return 2;
    I.nseg = 0; I.phdr_va = 0; I.text_lo = 0xffffffffu; I.text_hi = 0; I.end = 0;
    for (uint32_t i = 0; i < I.phnum; i++) {
        const uint8_t* ph = e + I.phoff + 56 * i;
        const uint32_t type = le32(ph);
        if (type == 3) return 2;   // PT_INTERP: dynamically linked
        if (type != 1) continue;   // PT_LOAD
        const uint64_t off = le64(ph + 8), va = le64(ph + 16), fsz = le64(ph + 32), msz = le64(ph + 40);
        if (I.nseg >= 8 || off + fsz > n || fsz > msz || va + msz > ram_limit || va < 4096) return 3;
        ElfSeg& s = I.seg[I.nseg++];
        s.vaddr = (uint32_t)va; s.off = (uint32_t)off; s.filesz = (uint32_t)fsz; s.memsz = (uint32_t)msz; s.flags = le32(ph + 4);
        if (I.phoff >= off && I.phoff + I.phnum * 56ull <= off + fsz) I.phdr_va = (uint32_t)(va + (I.phoff - off));
        if (s.flags & 1) { if (s.vaddr < I.text_lo) I.text_lo = s.vaddr; if (s.vaddr + s.filesz > I.text_hi) I.text_hi = s.vaddr + s.filesz; }
        if (s.vaddr + s.memsz > I.end) I.end = s.vaddr + s.memsz;
    }
    if (!I.nseg) return 2;
    if (I.text_lo > I.text_hi) I.text_lo = I.text_hi = 0;
    I.text_lo &= ~3u; I.text_hi = (I.text_hi + 3) & ~3u;
    return 0;
}
// Copy the segments' file bytes into zeroed RAM; part t of nt (threads of a block, or 0 of 1).
RV_HD void elf_copy(const uint8_t* e, const ElfInfo& I, uint8_t* ram, uint32_t t, uint32_t nt) {
    for (uint32_t k = 0; k < I.nseg; k++) {
        const ElfSeg& s = I.seg[k];
        for (uint32_t i = t; i < s.filesz; i += nt) ram[s.vaddr + i] = e[s.off + i];
    }
}

// Initial stack (argc, argv, envp, auxv; strings above) below top. args: NUL-separated strings (na argv, then ne
// environment entries). Returns sp (0 if it does not fit). The program headers are copied to the stack if no
// segment maps them.
template <class H>
RV_HD uint32_t build_stack(H& h, const ElfInfo& I, const uint8_t* e, uint32_t top, const uint8_t* args, uint32_t na, uint32_t ne,
                           uint32_t alen, uint32_t seed) {
    uint32_t p = top;
    p -= alen; const uint32_t sbase = p;
    for (uint32_t k = 0; k < alen; k++) h.p(sbase)[k] = args[k];
    p -= 16; const uint32_t rnd = p;
    for (uint32_t k = 0; k < 16; k++) h.p(rnd)[k] = (uint8_t)((seed * 0x9e3779b9u + k * 0x85ebca6bu) >> 13);
    uint32_t phdr = I.phdr_va;
    if (!phdr) { p -= I.phnum * 56; p &= ~7u; phdr = p; for (uint32_t k = 0; k < I.phnum * 56; k++) h.p(phdr)[k] = e[I.phoff + k]; }
    const uint32_t nwords = 1 + na + 1 + ne + 1 + 2 * 11;
    p -= nwords * 8; p &= ~15u;
    if (p < I.end + 65536) return 0;
    uint32_t w = p;
    auto put = [&](uint64_t v) { lx::wr64(h, w, v); w += 8; };
    put(na);
    uint32_t s = sbase;
    for (uint32_t k = 0; k < na + ne; k++) {
        if (k == na) put(0);
        put(s);
        while (h.p(s)[0]) s++;
        s++;
    }
    if (ne == 0) put(0);
    put(0);
    put(3); put(phdr); put(4); put(56); put(5); put(I.phnum); put(6); put(4096); put(9); put(I.entry);
    put(11); put(1000); put(12); put(1000); put(13); put(1000); put(14); put(1000);
    put(25); put(rnd);
    put(0); put(0);
    return p;
}

}  // namespace r64
}  // namespace rv
