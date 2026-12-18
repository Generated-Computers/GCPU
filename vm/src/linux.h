// rvvm: a small Linux (riscv32, musl, time64) system-call layer for real programs such as CPython.
// Shared by the CPU tier, the GPU interpreter, the JIT fallback and GCPU's agentd (pyvm): it is called from
// syscall() in exec.h when the hart runs in Linux mode, i.e. h.kmem != nullptr.
//
// State lives in four places:
//  * a read-only file-system image (RVFS, built on the host by fs.cpp from host directories), shared by all harts
//    of a batch: h.fs (host or device memory). Under GCPU it holds /usr (the Python stdlib);
//  * optionally the agent's VRAM workspace (h.io->ws, lx_sbx.h): /workspace and /tmp are the agent's files;
//  * a per-hart kernel area h.kmem (KSIZE bytes, NOT guest-addressable): fd table, cwd, page bitmaps, a writable
//    overlay (files created or modified by the guest; their contents live in pages of the guest's mmap region;
//    under GCPU, agentd commits the workspace part into the VFS after the guest exits), syscall statistics.
//    It is zero at start and initialised lazily on the first system call;
//  * optionally per-hart I/O (h.io, HartIO): a zygote request, stdin bytes, separate stdout/stderr buffers.
//
// Determinism: time is derived from the retired-instruction count (10 ns per instruction), getrandom is a
// per-hart xorshift, pid/uid are constants; all tiers therefore produce identical results. Threads, fork/exec,
// pipes, sockets and signals are not supported (ENOSYS or no-ops).
#pragma once
#include "rv.h"
#include "lx_sbx.h"

#if defined(__CUDACC__)
#define RV_NOINL __host__ __device__ __noinline__
#else
#define RV_NOINL inline
#endif
#if !defined(__CUDA_ARCH__) && !defined(__CUDACC_RTC__)
#define RV_LX_HOST 1
#endif

namespace rv {
namespace lx {

// Per-hart I/O beyond the stdout ring (all pointers in the memory the hart runs in).
struct HartIO {
    const uint8_t *req; uint32_t req_n;   // zygote request: read() of /dev/gcpu-request returns it (null: park)
    const uint8_t *in; uint32_t in_n;     // stdin bytes (null: EOF)
    uint8_t *out[2]; uint32_t ocap;       // stdout / stderr buffers (ocap = 0: use the hart's ring)
    uint32_t on[2];                       // bytes written per stream (may exceed ocap: the rest is dropped)
    uint32_t merged;                      // 1: stderr goes to out[0] too (the caller redirected 2>&1)
    const WsVfs *ws;                      // the agent's workspace (/workspace, /tmp) or null
    uint32_t seed;                        // mixed into getrandom's state at the first request read
};
enum : uint32_t { PARK_CODE = 0x5a59474bu };   // exit code of a hart parked on /dev/gcpu-request ("ZYGK")

// ------------------------------------------------------------------ RVFS image (little endian)
// header: u32 magic, nent, hcap, ent_off, hash_off, str_off, data_off, total, cwd_off, cwd_len
// entry (48 bytes): path_off, path_len, name_off(in path), data_off, size, mode, child_start,
//                   child_count, mtime, parent, 0, 0 ; entry 0 is "/". Children are contiguous.
// hash: hcap u32 slots, entry index + 1 (0 = empty), fnv1a32(path) & (hcap-1), linear probing.
enum : uint32_t { FS_MAGIC = 0x53465652u /* "RVFS" */, FS_HDR = 40, FS_ENT = 48 };
enum : uint32_t { KSIZE = 128u << 10, KMAGIC = 0x4c4e5856u };
// kernel area layout (offsets in h.kmem)
enum : uint32_t {
    K_MAGIC = 0, K_CWDLEN = 4, K_RNG0 = 8, K_RNG1 = 12, K_MLOW = 16, K_MTOP = 20, K_SINPOS = 24, K_NSYS = 28,
    K_REQDONE = 32, K_OVL_HI = 36,        // K_OVL_HI: 0 = legacy (scan NOVL), v >= 1 => v - 1 high-water overlay slots
    K_CWD = 64, CWD_MAX = 440,
    K_FD = 512, NFD = 64,                 // 16 bytes each: kind, ino, pos, flags
    K_STAT = 1536, NSTAT = 64,            // unknown syscalls: (nr + 1, count) pairs
    K_USED = 4096, K_DIRTY = 20480,       // page bitmaps, 16 KiB each -> up to 512 MiB of RAM
    K_OVL = 36864, NOVL = 256, OVL_SZ = 256, OVL_PATH = 232,  // writable overlay entries (64 KiB)
};
enum : uint32_t { FD_FREE = 0, FD_IMG = 1, FD_IMGDIR = 2, FD_STDIN = 3, FD_OUT = 4, FD_NULL = 5, FD_OVL = 6, FD_OVLDIR = 7,
                  FD_WS = 8, FD_WSDIR = 9, FD_REQ = 10 };
enum : uint32_t { OV_USED = 1, OV_DIR = 2, OV_WHITEOUT = 4 };
// overlay entry: flags, addr, size, cap, mtime, path_len, path at +24
enum : uint32_t { OF_FLAGS = 0, OF_ADDR = 4, OF_SIZE = 8, OF_CAP = 12, OF_MTIME = 16, OF_PLEN = 20, OF_PATH = 24 };
enum : uint32_t { PG = 4096 };
enum : uint32_t { WS_ROOT_INO = 0xfffffffeu };   // (as int32: -2; -1 means "not in the workspace")

enum : int32_t {
    XEPERM = 1, XENOENT = 2, XESRCH = 3, XEINTR = 4, XEIO = 5, XEBADF = 9, XECHILD = 10, XEAGAIN = 11, XENOMEM = 12, XEACCES = 13,
    XEFAULT = 14, XEEXIST = 17, XEXDEV = 18, XENOTDIR = 20, XEISDIR = 21, XEINVAL = 22, XEMFILE = 24, XENOTTY = 25, XEFBIG = 27, XENOSPC = 28,
    XESPIPE = 29, XEROFS = 30, XERANGE = 34, XENAMETOOLONG = 36, XENOSYS = 38, XENOTEMPTY = 39, XENOTSUP = 95, XEAFNOSUPPORT = 97,
};
enum : uint32_t { LS_IFDIR = 0040000, LS_IFREG = 0100000, LS_IFCHR = 0020000 };

// Linux riscv32 system call numbers (asm-generic, time64 only)
enum : uint32_t {
    NR_getcwd = 17, NR_dup = 23, NR_dup3 = 24, NR_fcntl64 = 25, NR_ioctl = 29, NR_mkdirat = 34, NR_unlinkat = 35,
    NR_renameat = 38, NR_ftruncate64 = 46, NR_faccessat = 48, NR_chdir = 49, NR_fchdir = 50, NR_fchmod = 52,
    NR_fchmodat = 53, NR_fchownat = 54, NR_openat = 56, NR_close = 57, NR_pipe2 = 59, NR_getdents64 = 61,
    NR_llseek = 62, NR_read = 63, NR_write = 64, NR_readv = 65, NR_writev = 66, NR_pread64 = 67, NR_pwrite64 = 68,
    NR_readlinkat = 78, NR_sync = 81, NR_fsync = 82, NR_fdatasync = 83, NR_exit = 93, NR_exit_group = 94,
    NR_set_tid_address = 96, NR_set_robust_list = 99, NR_sched_getaffinity = 123, NR_sched_yield = 124,
    NR_kill = 129, NR_tkill = 130, NR_tgkill = 131, NR_sigaltstack = 132, NR_rt_sigaction = 134,
    NR_rt_sigprocmask = 135, NR_setpgid = 154, NR_getpgid = 155, NR_setsid = 157, NR_uname = 160,
    NR_getrusage = 165, NR_umask = 166, NR_getpid = 172, NR_getppid = 173, NR_getuid = 174, NR_geteuid = 175,
    NR_getgid = 176, NR_getegid = 177, NR_gettid = 178, NR_sysinfo = 179, NR_socket = 198, NR_brk = 214,
    NR_munmap = 215, NR_mremap = 216, NR_clone = 220, NR_execve = 221, NR_mmap2 = 222, NR_mprotect = 226,
    NR_msync = 227, NR_madvise = 233, NR_wait4 = 260, NR_prlimit64 = 261, NR_renameat2 = 276, NR_getrandom = 278,
    NR_membarrier = 283, NR_statx = 291, NR_rseq = 293, NR_clock_gettime64 = 403, NR_clock_getres64 = 406,
    NR_clock_nanosleep64 = 407, NR_utimensat64 = 412, NR_ppoll64 = 414, NR_futex64 = 422, NR_faccessat2 = 439,
};

// ------------------------------------------------------------------ helpers
template <class H> RV_HD uint32_t rd8(H& h, uint32_t a) { return *h.p(a); }
template <class H> RV_HD void wr8(H& h, uint32_t a, uint32_t v) { *h.p(a) = (uint8_t)v; }
template <class H> RV_HD uint32_t rd32(H& h, uint32_t a) {
    if (!(a & 3)) return *(const uint32_t*)h.p(a);
    return rd8(h, a) | rd8(h, a + 1) << 8 | rd8(h, a + 2) << 16 | rd8(h, a + 3) << 24;
}
template <class H> RV_HD void wr32(H& h, uint32_t a, uint32_t v) {
    if (!(a & 3)) { *(uint32_t*)h.p(a) = v; return; }
    for (int i = 0; i < 4; i++) wr8(h, a + i, v >> (8 * i));
}
template <class H> RV_HD void wr64(H& h, uint32_t a, uint64_t v) { wr32(h, a, (uint32_t)v); wr32(h, a + 4, (uint32_t)(v >> 32)); }
// kernel area (not guest memory)
template <class H> RV_HD uint32_t kr(H& h, uint32_t off) { return *(const uint32_t*)(h.kmem + off); }
template <class H> RV_HD void kw(H& h, uint32_t off, uint32_t v) { *(uint32_t*)(h.kmem + off) = v; }
template <class H> RV_HD bool urange(H& h, uint32_t a, uint32_t n) { return n <= h.ram_size && a <= h.ram_size - n; }
struct alignas(16) u128 { uint64_t a, b; };
// The fast copies below need the guest's RAM as one block. It is one for every hart type but GHart<1> with more than one
// hart (gpu_rt.h: the harts' words interleaved); for those whose p() is ram + a this is true at compile time.
template <class H> RV_HD bool ucontig(H& h) { return h.p(4) == h.p(0) + 4; }
template <class H> RV_HD void uzero(H& h, uint32_t a, uint32_t n) {
    uint32_t i = 0;
    if (!ucontig(h)) {
        for (; i < n && ((a + i) & 3); i++) wr8(h, a + i, 0);
        for (; i + 4 <= n; i += 4) *(uint32_t*)h.p(a + i) = 0;
        for (; i < n; i++) wr8(h, a + i, 0);
        return;
    }
    uint8_t* d = h.p(a);
    if (n >= 16) {
        uint32_t lead = (uint32_t)((8u - ((uintptr_t)d & 7u)) & 7u);
        for (; i < lead; i++) d[i] = 0;
        if (i + 16 <= n && (((uintptr_t)(d + i)) & 15u) == 8u) { *(uint64_t*)(d + i) = 0; i += 8; }
        const u128 z{0, 0};
        for (; i + 64 <= n; i += 64) {
            u128* p = (u128*)(d + i);
            p[0] = z; p[1] = z; p[2] = z; p[3] = z;
        }
        for (; i + 16 <= n; i += 16) *(u128*)(d + i) = z;
        for (; i + 8 <= n; i += 8) *(uint64_t*)(d + i) = 0;
    }
    for (; i < n; i++) d[i] = 0;
}
// Fast alignment-safe byte copy with 4x MLP unrolling (hides GPU single-thread memory latency)
RV_HD void fast_cpy8(uint8_t* dst, const uint8_t* src, uint32_t n) {
    if (n < 16) {
        for (uint32_t i = 0; i < n; i++) dst[i] = src[i];
        return;
    }
    uint32_t lead = (uint32_t)((8u - ((uintptr_t)dst & 7u)) & 7u);
    for (uint32_t i = 0; i < lead; i++) dst[i] = src[i];
    dst += lead; src += lead; n -= lead;
    const uint32_t srem = (uint32_t)((uintptr_t)src & 7u);
    if (srem == 0) {
        if (n >= 32 && (((uintptr_t)dst ^ (uintptr_t)src) & 15u) == 0) {
            if ((uintptr_t)dst & 8u) { *(uint64_t*)dst = *(const uint64_t*)src; dst += 8; src += 8; n -= 8; }
            u128* d16 = (u128*)dst; const u128* s16 = (const u128*)src;
            uint32_t q = n >> 4, i = 0;
            for (; i + 4 <= q; i += 4) {
                u128 v0 = s16[i], v1 = s16[i + 1], v2 = s16[i + 2], v3 = s16[i + 3];
                d16[i] = v0; d16[i + 1] = v1; d16[i + 2] = v2; d16[i + 3] = v3;
            }
            for (; i < q; i++) d16[i] = s16[i];
            uint32_t done = q << 4; dst += done; src += done; n -= done;
        }
        uint64_t* d8 = (uint64_t*)dst; const uint64_t* s8 = (const uint64_t*)src;
        uint32_t q = n >> 3, i = 0;
        for (; i + 4 <= q; i += 4) {
            uint64_t v0 = s8[i], v1 = s8[i + 1], v2 = s8[i + 2], v3 = s8[i + 3];
            d8[i] = v0; d8[i + 1] = v1; d8[i + 2] = v2; d8[i + 3] = v3;
        }
        for (; i < q; i++) d8[i] = s8[i];
        uint32_t done = q << 3; dst += done; src += done; n -= done;
    } else if (n >= 16) {
        const uint64_t* s8 = (const uint64_t*)(src - srem);
        uint64_t* d8 = (uint64_t*)dst;
        const uint32_t shl = srem * 8u, shr = 64u - shl;
        uint64_t cur = s8[0];
        uint32_t q = (n - 8u) >> 3, i = 0;
        for (; i + 4 <= q; i += 4) {
            uint64_t a1 = s8[i + 1], a2 = s8[i + 2], a3 = s8[i + 3], a4 = s8[i + 4];
            d8[i]     = (cur >> shl) | (a1 << shr);
            d8[i + 1] = (a1  >> shl) | (a2 << shr);
            d8[i + 2] = (a2  >> shl) | (a3 << shr);
            d8[i + 3] = (a3  >> shl) | (a4 << shr);
            cur = a4;
        }
        for (; i < q; i++) {
            uint64_t nxt = s8[i + 1];
            d8[i] = (cur >> shl) | (nxt << shr);
            cur = nxt;
        }
        uint32_t done = q << 3; dst += done; src += done; n -= done;
    }
    for (uint32_t i = 0; i < n; i++) dst[i] = src[i];
}
// guest -> guest copy (non-overlapping)
template <class H> RV_HD void ucopy(H& h, uint32_t dst, uint32_t src, uint32_t n) {
    if (!n) return;
    if (ucontig(h)) { fast_cpy8(h.p(dst), h.p(src), n); return; }
    uint32_t i = 0;
    if (!((dst ^ src) & 3)) {
        for (; i < n && ((dst + i) & 3); i++) wr8(h, dst + i, rd8(h, src + i));
        for (; i + 4 <= n; i += 4) *(uint32_t*)h.p(dst + i) = *(const uint32_t*)h.p(src + i);
    }
    for (; i < n; i++) wr8(h, dst + i, rd8(h, src + i));
}
// memory (image, workspace) -> guest
template <class H> RV_HD void pcopy(H& h, uint32_t dst, const uint8_t* s, uint32_t n) {
    if (!n) return;
    if (ucontig(h)) { fast_cpy8(h.p(dst), s, n); return; }
    uint32_t i = 0;
    if (!((dst ^ (uint32_t)(unsigned long long)s) & 3)) {
        for (; i < n && ((dst + i) & 3); i++) wr8(h, dst + i, s[i]);
        for (; i + 4 <= n; i += 4) *(uint32_t*)h.p(dst + i) = *(const uint32_t*)(s + i);
    }
    for (; i < n; i++) wr8(h, dst + i, s[i]);
}

RV_HD uint32_t f32(const uint8_t* fs, uint32_t off) { return *(const uint32_t*)(fs + off); }
RV_HD uint32_t ent(const uint8_t* fs, uint32_t i, uint32_t field) { return f32(fs, f32(fs, 12) + i * FS_ENT + 4 * field); }
enum : uint32_t { E_PATH = 0, E_PLEN, E_NAME, E_DATA, E_SIZE, E_MODE, E_CHILD, E_NCHILD, E_MTIME, E_PARENT };
RV_HD const uint8_t* ent_path(const uint8_t* fs, uint32_t i) { return fs + f32(fs, 20) + ent(fs, i, E_PATH); }
RV_HD const uint8_t* ent_data(const uint8_t* fs, uint32_t i) { return fs + f32(fs, 24) + ent(fs, i, E_DATA); }

RV_HD uint32_t fnv32(const char* s, uint32_t n) {
    uint32_t x = 2166136261u;
    for (uint32_t i = 0; i < n; i++) { x ^= (uint8_t)s[i]; x *= 16777619u; }
    return x;
}
// image lookup of a normalized absolute path; -1 if absent
template <class H> RV_HD int32_t img_lookup(H& h, const char* p, uint32_t n) {
    const uint8_t* fs = h.fs;
    if (!fs) return -1;
    uint32_t hcap = f32(fs, 8), ho = f32(fs, 16);
    uint32_t i = fnv32(p, n) & (hcap - 1);
    for (uint32_t probe = 0; probe < hcap; probe++, i = (i + 1) & (hcap - 1)) {
        uint32_t e = f32(fs, ho + 4 * i);
        if (!e) return -1;
        uint32_t idx = e - 1;
        if (ent(fs, idx, E_PLEN) != n) continue;
        const uint8_t* q = ent_path(fs, idx);
        uint32_t k = 0;
        while (k < n && q[k] == (uint8_t)p[k]) k++;
        if (k == n) return (int32_t)idx;
    }
    return -1;
}

// copy a NUL-terminated guest string into buf (max cap-1 chars); returns length or -errno
template <class H> RV_HD int32_t ustr(H& h, uint32_t a, char* buf, uint32_t cap) {
    for (uint32_t i = 0; i < cap; i++) {
        if (a + i >= h.ram_size) return -XEFAULT;
        uint8_t c = (uint8_t)rd8(h, a + i);
        buf[i] = (char)c;
        if (!c) return (int32_t)i;
    }
    return -XENAMETOOLONG;
}

// Lexically normalise `in` (absolute or relative to base) into out (absolute, no trailing '/').
RV_HD int32_t norm(const char* base, uint32_t nb, const char* in, uint32_t ni, char* out, uint32_t cap) {
    uint32_t o = 0;
    if (ni == 0 || in[0] != '/') {
        for (uint32_t i = 0; i < nb && o < cap; i++) out[o++] = base[i];
        if (o == 1 && out[0] == '/') o = 0;  // root base
    }
    uint32_t i = 0;
    while (i < ni) {
        while (i < ni && in[i] == '/') i++;
        uint32_t s = i;
        while (i < ni && in[i] != '/') i++;
        uint32_t L = i - s;
        if (L == 0 || (L == 1 && in[s] == '.')) continue;
        if (L == 2 && in[s] == '.' && in[s + 1] == '.') {
            while (o > 0 && out[o - 1] != '/') o--;
            if (o > 0) o--;
            continue;
        }
        if (o + L + 1 >= cap) return -XENAMETOOLONG;
        out[o++] = '/';
        for (uint32_t k = 0; k < L; k++) out[o++] = in[s + k];
    }
    if (o == 0) out[o++] = '/';
    out[o] = 0;
    return (int32_t)o;
}

// ------------------------------------------------------------------ workspace (agent VFS) paths
template <class H> RV_HD const WsVfs* wsv(H& h) { return h.io ? h.io->ws : nullptr; }
// Map a normalized guest path to a workspace-relative path in rel (cap 260): /workspace[/x] -> "x" ("" = root),
// /tmp[/x] -> "\1tmp[/x]". Returns the length, or -1 if the path is not in the workspace (or there is none).
template <class H> RV_HD int32_t ws_rel(H& h, const char* p, uint32_t n, uint8_t* rel) {
    if (!wsv(h)) return -1;
    const char* W = "/workspace";
    if (n >= 10) {
        uint32_t k = 0;
        while (k < 10 && p[k] == W[k]) k++;
        if (k == 10 && (n == 10 || p[10] == '/')) {
            uint32_t m = n == 10 ? 0 : n - 11;
            if (m > 255) return -1;
            for (uint32_t j = 0; j < m; j++) rel[j] = (uint8_t)p[11 + j];
            return (int32_t)m;
        }
    }
    if (n >= 4 && p[0] == '/' && p[1] == 't' && p[2] == 'm' && p[3] == 'p' && (n == 4 || p[4] == '/')) {
        if (n > 255) return -1;
        rel[0] = WS_TMP_MARK;
        for (uint32_t j = 1; j < n; j++) rel[j] = (uint8_t)p[j];   // "\1tmp..." (drop the leading '/')
        return (int32_t)n;
    }
    return -1;
}
// guest path of a workspace inode (or of the root) into out; returns the length
template <class H> RV_HD uint32_t ws_guest_path(H& h, uint32_t ino, char* out) {
    const WsVfs* V = wsv(h);
    const char* W = "/workspace";
    uint32_t o = 0;
    if (ino == WS_ROOT_INO) { for (; o < 10; o++) out[o] = W[o]; return o; }
    const uint8_t* q = V->paths + V->ino[ino].path_off;
    uint32_t n = V->ino[ino].path_len;
    if (n && q[0] == WS_TMP_MARK) { out[o++] = '/'; for (uint32_t k = 1; k < n && o < 255; k++) out[o++] = (char)q[k]; return o; }
    for (; o < 10; o++) out[o] = W[o];
    out[o++] = '/';
    for (uint32_t k = 0; k < n && o < 255; k++) out[o++] = (char)q[k];
    return o;
}

// ------------------------------------------------------------------ overlay
RV_HD uint32_t ov(uint32_t i) { return K_OVL + i * OVL_SZ; }
RV_HD uint32_t ov_count_raw(uint32_t raw) {
    if (!raw) return NOVL;
    uint32_t n = raw - 1u;
    return n < NOVL ? n : NOVL;
}
template <class H> RV_HD uint32_t ov_hi(H& h) { return ov_count_raw(kr(h, K_OVL_HI)); }
template <class H> RV_HD bool ov_match(H& h, uint32_t i, const char* p, uint32_t n) {
    uint32_t e = ov(i);
    if (!(kr(h, e + OF_FLAGS) & OV_USED) || kr(h, e + OF_PLEN) != n) return false;
    const uint8_t* q = h.kmem + e + OF_PATH;
    for (uint32_t k = 0; k < n; k++)
        if (q[k] != (uint8_t)p[k]) return false;
    return true;
}
template <class H> RV_HD int32_t ov_lookup(H& h, const char* p, uint32_t n) {
    const uint32_t hi = ov_hi(h);
    for (uint32_t i = 0; i < hi; i++)
        if (ov_match(h, i, p, n)) return (int32_t)i;
    return -1;
}
template <class H> RV_HD int32_t ov_new(H& h, const char* p, uint32_t n, uint32_t flags) {
    if (n >= OVL_PATH) return -XENAMETOOLONG;
    for (uint32_t i = 0; i < NOVL; i++) {
        uint32_t e = ov(i);
        if (kr(h, e + OF_FLAGS) & OV_USED) continue;
        kw(h, e + OF_FLAGS, OV_USED | flags); kw(h, e + OF_ADDR, 0); kw(h, e + OF_SIZE, 0); kw(h, e + OF_CAP, 0);
        kw(h, e + OF_MTIME, (uint32_t)(h.icount / 100000000ull)); kw(h, e + OF_PLEN, n);
        for (uint32_t k = 0; k < n; k++) h.kmem[e + OF_PATH + k] = (uint8_t)p[k];
        const uint32_t cur = kr(h, K_OVL_HI);
        if (cur && i + 2u > cur) kw(h, K_OVL_HI, i + 2u);
        return (int32_t)i;
    }
    return -XENOSPC;
}

// ------------------------------------------------------------------ pages
template <class H> RV_HD bool pg_get(H& h, uint32_t base, uint32_t pg) {
    return (kr(h, base + (pg >> 5) * 4) >> (pg & 31)) & 1u;
}
template <class H> RV_HD void pg_set(H& h, uint32_t base, uint32_t pg, bool v) {
    uint32_t a = base + (pg >> 5) * 4, w = kr(h, a);
    kw(h, a, v ? (w | 1u << (pg & 31)) : (w & ~(1u << (pg & 31))));
}
// lowest address the heap (brk) may grow to: the mmap region is [K_MLOW, K_MTOP)
template <class H> RV_HD uint32_t heap_top(H& h) { return kr(h, K_MLOW); }
// Allocate n pages top-down from [page_up(brk), mtop); zeroes dirty pages. Returns address or 0.
template <class H> RV_HD uint32_t pg_alloc(H& h, uint32_t n) {
    uint32_t lo = (h.brk + PG - 1) / PG, top = kr(h, K_MTOP) / PG, run = 0;
    if (!n) return 0;
    for (uint32_t pg = top; pg > lo;) {
        pg--;
        // skip fully used 32-page words quickly
        if ((pg & 31) == 31 && pg >= lo + 31 && kr(h, K_USED + (pg >> 5) * 4) == 0xffffffffu) { run = 0; pg -= 31; continue; }
        if (pg_get(h, K_USED, pg)) { run = 0; continue; }
        if (++run == n) {
            for (uint32_t q = pg; q < pg + n; q++) {
                pg_set(h, K_USED, q, true);
                if (pg_get(h, K_DIRTY, q)) uzero(h, q * PG, PG);
                pg_set(h, K_DIRTY, q, true);
            }
            if (pg * PG < kr(h, K_MLOW)) kw(h, K_MLOW, pg * PG);
            return pg * PG;
        }
    }
    return 0;
}
template <class H> RV_HD void pg_free(H& h, uint32_t a, uint32_t len) {
    uint32_t top = kr(h, K_MTOP);
    for (uint32_t q = a / PG; q < (a + len + PG - 1) / PG && q * PG < top; q++) pg_set(h, K_USED, q, false);
}

// ------------------------------------------------------------------ init
template <class H> RV_HD void kinit(H& h) {
    if (kr(h, K_MAGIC) == KMAGIC) return;
    kw(h, K_MAGIC, KMAGIC);
    // cwd from the image (or "/")
    uint32_t n = 1;
    h.kmem[K_CWD] = '/';
    if (h.fs && f32(h.fs, 36)) {
        n = f32(h.fs, 36);
        if (n > CWD_MAX - 1) n = 1;
        else for (uint32_t k = 0; k < n; k++) h.kmem[K_CWD + k] = h.fs[f32(h.fs, 32) + k];
    }
    kw(h, K_CWDLEN, n);
    kw(h, K_RNG0, 0x9e3779b9u ^ (h.hart * 0x85ebca6bu)); kw(h, K_RNG1, 0x7f4a7c15u + h.hart);
    kw(h, K_MTOP, h.brk_hi & ~(PG - 1));
    kw(h, K_MLOW, h.brk_hi & ~(PG - 1));
    kw(h, K_OVL_HI, 1u);   // 0 active overlay slots (1-based; 0 reserved for legacy cubins)
    kw(h, K_FD + 0, FD_STDIN); kw(h, K_FD + 16, FD_OUT); kw(h, K_FD + 32, FD_OUT);
    kw(h, K_FD + 16 + 4, 1); kw(h, K_FD + 32 + 4, 2);       // stream ids
    kw(h, K_FD + 0 + 12, 0); kw(h, K_FD + 16 + 12, 1); kw(h, K_FD + 32 + 12, 1);
}

template <class H> RV_HD uint32_t rng(H& h) {
    uint32_t x = kr(h, K_RNG0), y = kr(h, K_RNG1);
    uint32_t t = x ^ (x << 11);
    x = y; y = y ^ (y >> 19) ^ t ^ (t >> 8);
    kw(h, K_RNG0, x); kw(h, K_RNG1, y);
    return y;
}

template <class H> RV_HD int32_t fd_alloc(H& h, uint32_t from) {
    for (uint32_t i = from; i < NFD; i++)
        if (kr(h, K_FD + 16 * i) == FD_FREE) return (int32_t)i;
    return -XEMFILE;
}
template <class H> RV_HD uint32_t fdk(H& h, uint32_t fd) { return fd < NFD ? kr(h, K_FD + 16 * fd) : FD_FREE; }
template <class H> RV_HD uint32_t fd_ino(H& h, uint32_t fd) { return fd < NFD ? kr(h, K_FD + 16 * fd + 4) : 0; }

// Resolve (dirfd, guest path) into an absolute normalized path in out. Returns length or -errno.
template <class H> RV_HD int32_t resolve(H& h, int32_t dirfd, uint32_t upath, char* out, uint32_t cap, bool empty_ok = false) {
    char in[256];
    int32_t ni = ustr(h, upath, in, sizeof in);
    if (ni < 0) return ni;
    if (ni == 0 && !empty_ok) return -XENOENT;
    char base[256];
    uint32_t nb = 0;
    if (ni && in[0] == '/') nb = 0;
    else if (dirfd == -100) {
        nb = kr(h, K_CWDLEN);
        for (uint32_t k = 0; k < nb; k++) base[k] = (char)h.kmem[K_CWD + k];
    } else {
        uint32_t k = fdk(h, (uint32_t)dirfd), ino = fd_ino(h, (uint32_t)dirfd);
        if (k == FD_IMGDIR) {
            nb = ent(h.fs, ino, E_PLEN);
            if (nb >= sizeof base) return -XENAMETOOLONG;
            const uint8_t* q = ent_path(h.fs, ino);
            for (uint32_t j = 0; j < nb; j++) base[j] = (char)q[j];
        } else if (k == FD_OVLDIR) {
            nb = kr(h, ov(ino) + OF_PLEN);
            for (uint32_t j = 0; j < nb; j++) base[j] = (char)h.kmem[ov(ino) + OF_PATH + j];
        } else if (k == FD_WSDIR) {
            nb = ws_guest_path(h, ino, base);
        } else if (k == FD_FREE) return -XEBADF;
        else return -XENOTDIR;
    }
    return norm(base, nb, in, (uint32_t)ni, out, cap);
}

// What a normalized path names: overlay entry (incl. whiteout) first, then the workspace or the image.
struct Node { int32_t ovl, img, ws; bool dir, exists, inws; uint32_t size, mode, mtime; };
RV_HD bool is_devnull(const char* p, uint32_t n) {
    const char* d = "/dev/null";
    if (n != 9) return false;
    for (uint32_t k = 0; k < 9; k++) if (p[k] != d[k]) return false;
    return true;
}
RV_HD bool is_reqdev(const char* p, uint32_t n) {
    const char* d = "/dev/gcpu-request";
    if (n != 17) return false;
    for (uint32_t k = 0; k < 17; k++) if (p[k] != d[k]) return false;
    return true;
}
template <class H> RV_HD Node node(H& h, const char* p, uint32_t n) {
    Node r; r.ovl = ov_lookup(h, p, n); r.img = -1; r.ws = -1; r.exists = false; r.dir = false; r.inws = false;
    r.size = 0; r.mode = 0; r.mtime = 0;
    uint8_t rel[260];
    int32_t rn = ws_rel(h, p, n, rel);
    r.inws = rn >= 0;
    if (r.ovl >= 0) {
        uint32_t f = kr(h, ov(r.ovl) + OF_FLAGS);
        if (f & OV_WHITEOUT) return r;
        r.exists = true; r.dir = (f & OV_DIR) != 0;
        r.size = r.dir ? 4096 : kr(h, ov(r.ovl) + OF_SIZE);
        r.mode = r.dir ? (LS_IFDIR | 0755) : (LS_IFREG | 0644);
        r.mtime = kr(h, ov(r.ovl) + OF_MTIME);
        return r;
    }
    if (rn >= 0) {
        const WsVfs* V = wsv(h);
        int32_t i = ws_lookup(V, rel, (uint32_t)rn);
        if (i == -2) { r.ws = (int32_t)WS_ROOT_INO; r.exists = true; r.dir = true; }
        else if (i >= 0) { r.ws = i; r.exists = true; r.dir = (V->ino[i].flags & WS_DIR) != 0; }
        if (r.exists) {
            r.mode = r.dir ? (LS_IFDIR | 0755) : (LS_IFREG | 0644);
            r.size = r.dir ? 4096 : V->ino[i].size;
            r.mtime = r.dir ? V->clock : V->ino[i].mtime;    // directories: always "changed" (import caches refresh)
        }
        return r;
    }
    r.img = img_lookup(h, p, n);
    if (r.img >= 0) {
        r.exists = true;
        r.mode = ent(h.fs, r.img, E_MODE); r.dir = (r.mode & 0170000) == LS_IFDIR;
        r.size = r.dir ? 4096 : ent(h.fs, r.img, E_SIZE);
        r.mtime = ent(h.fs, r.img, E_MTIME);
    }
    if (is_devnull(p, n)) { r.exists = true; r.mode = LS_IFCHR | 0666; r.size = 0; }
    return r;
}
// parent directory exists (as a directory)?
template <class H> RV_HD bool parent_ok(H& h, const char* p, uint32_t n) {
    uint32_t k = n;
    while (k > 0 && p[k - 1] != '/') k--;
    if (k <= 1) return true;
    Node d = node(h, p, k - 1);
    return d.exists && d.dir;
}

// make overlay file e hold at least need bytes
template <class H> RV_HD bool ov_reserve(H& h, uint32_t e, uint32_t need) {
    uint32_t cap = kr(h, e + OF_CAP);
    if (need <= cap) return true;
    if (need > h.ram_size) return false;
    uint32_t ncap = cap ? cap : PG;
    while (ncap < need) ncap *= 2;
    uint32_t na = pg_alloc(h, ncap / PG);
    if (!na) return false;
    uint32_t oa = kr(h, e + OF_ADDR), sz = kr(h, e + OF_SIZE);
    if (oa) { ucopy(h, na, oa, sz); pg_free(h, oa, cap); }
    kw(h, e + OF_ADDR, na); kw(h, e + OF_CAP, ncap);
    return true;
}
// bytes of a file node (image or workspace) for copy-up / mmap
template <class H> RV_HD const uint8_t* node_bytes(H& h, const Node& d) {
    if (d.ws >= 0 && d.ws != (int32_t)WS_ROOT_INO) return ws_data(wsv(h), (uint32_t)d.ws);
    if (d.img >= 0) return ent_data(h.fs, d.img);
    return nullptr;
}
// overlay copy of an existing file (image or workspace); returns the entry or -errno
template <class H> RV_HD int32_t copy_up(H& h, const char* p, uint32_t n, const Node& d) {
    int32_t o = ov_new(h, p, n, 0);
    if (o < 0) return o;
    const uint8_t* src = node_bytes(h, d);
    uint32_t sz = d.size, e = ov(o);
    if (src && sz) {
        if (!ov_reserve(h, e, sz)) { kw(h, e + OF_FLAGS, 0); return -XENOSPC; }
        pcopy(h, kr(h, e + OF_ADDR), src, sz);
    }
    kw(h, e + OF_SIZE, src ? sz : 0);
    return o;
}

// statx buffer (256 bytes)
template <class H> RV_HD void put_statx(H& h, uint32_t b, uint32_t mode, uint32_t size, uint32_t ino, uint32_t mtime) {
    uzero(h, b, 256);
    wr32(h, b + 0, 0x7ff);           // stx_mask: basic stats
    wr32(h, b + 4, 4096);            // blksize
    wr32(h, b + 16, (mode & 0170000) == LS_IFDIR ? 2 : 1);  // nlink
    wr32(h, b + 20, 1000); wr32(h, b + 24, 1000);
    wr8(h, b + 28, mode); wr8(h, b + 29, mode >> 8);
    wr64(h, b + 32, ino);
    wr64(h, b + 40, size);
    wr64(h, b + 48, (size + 511) / 512);
    wr64(h, b + 64, mtime); wr64(h, b + 80, mtime); wr64(h, b + 96, mtime); wr64(h, b + 112, mtime);
    wr32(h, b + 136, 0); wr32(h, b + 140, 1);  // dev 0:1
}

// time: 10 ns per retired instruction, from a fixed epoch (2026-01-01)
template <class H> RV_HD uint64_t now_ns(H& h, uint32_t clk) {
    uint64_t ns = h.icount * 10ull;
    return clk == 0 || clk == 5 || clk == 8 ? ns + 1767225600ull * 1000000000ull : ns;
}

template <class H> RV_HD void stat_count(H& h, uint32_t nr) {
    for (uint32_t i = 0; i < NSTAT; i++) {
        uint32_t a = K_STAT + 8 * i, v = kr(h, a);
        if (v == nr + 1) { kw(h, a + 4, kr(h, a + 4) + 1); return; }
        if (v == 0) { kw(h, a, nr + 1); kw(h, a + 4, 1); return; }
    }
}

// size and bytes of an open file
template <class H> RV_HD uint32_t fd_size(H& h, uint32_t k, uint32_t ino) {
    return k == FD_IMG ? ent(h.fs, ino, E_SIZE) : k == FD_OVL ? kr(h, ov(ino) + OF_SIZE) : k == FD_WS ? wsv(h)->ino[ino].size : 0;
}

// output to stdout/stderr (stream 1/2): returns bytes taken (0: the ring is full; the caller parks)
template <class H> RV_HD uint32_t out_bytes(H& h, uint32_t stream, uint32_t buf, uint32_t len) {
    HartIO* io = h.io;
    if (io && io->ocap) {
        uint32_t s = (io->merged || stream == 1) ? 0 : 1, have = io->on[s];
        uint8_t* d = io->out[s];
        if (have < io->ocap) {
            uint32_t take = io->ocap - have;
            if (len < take) take = len;
            if (take && ucontig(h)) fast_cpy8(d + have, h.p(buf), take);
            else for (uint32_t i = 0; i < take; i++) d[have + i] = (uint8_t)rd8(h, buf + i);
        }
        io->on[s] = have + len > have ? have + len : 0xffffffffu;
        return len;
    }
    uint32_t n = h.out_free();
    if (n > len) n = len;
    for (uint32_t i = 0; i < n; i++) h.out_put(*h.p(buf + i));
    h.out_commit();
    return n;
}

// read/write data for one fd; returns bytes or -errno. For FD_OUT, may return 0 when the ring is full.
template <class H> RV_HD int32_t fd_read(H& h, uint32_t fd, uint32_t buf, uint32_t len, bool use_pos, uint32_t pos) {
    uint32_t k = fdk(h, fd), fa = K_FD + 16 * fd;
    if (!urange(h, buf, len)) return -XEFAULT;
    if (k == FD_NULL) return 0;
    if (k == FD_STDIN) {
        if (!h.io || !h.io->in) return 0;
        uint32_t p = kr(h, K_SINPOS), n = p >= h.io->in_n ? 0 : (h.io->in_n - p < len ? h.io->in_n - p : len);
        pcopy(h, buf, h.io->in + p, n);
        kw(h, K_SINPOS, p + n);
        return (int32_t)n;
    }
    if (k == FD_IMGDIR || k == FD_OVLDIR || k == FD_WSDIR) return -XEISDIR;
    if (k == FD_OUT) return -XEBADF;
    if (k != FD_IMG && k != FD_OVL && k != FD_WS) return -XEBADF;
    if ((kr(h, fa + 12) & 3) == 1) return -XEBADF;  // O_WRONLY
    uint32_t ino = kr(h, fa + 4), p = use_pos ? pos : kr(h, fa + 8);
    uint32_t size = fd_size(h, k, ino);
    uint32_t n = p >= size ? 0 : (size - p < len ? size - p : len);
    if (n) {
        if (k == FD_IMG) pcopy(h, buf, ent_data(h.fs, ino) + p, n);
        else if (k == FD_WS) pcopy(h, buf, ws_data(wsv(h), ino) + p, n);
        else ucopy(h, buf, kr(h, ov(ino) + OF_ADDR) + p, n);
    }
    if (!use_pos) kw(h, fa + 8, p + n);
    return (int32_t)n;
}
template <class H> RV_HD int32_t fd_write(H& h, uint32_t fd, uint32_t buf, uint32_t len, bool use_pos, uint32_t pos) {
    uint32_t k = fdk(h, fd), fa = K_FD + 16 * fd;
    if (!urange(h, buf, len)) return -XEFAULT;
    if (k == FD_NULL) return (int32_t)len;
    if (k == FD_OUT) return (int32_t)out_bytes(h, kr(h, fa + 4), buf, len);
    if (k == FD_IMGDIR || k == FD_OVLDIR || k == FD_WSDIR) return -XEISDIR;
    if (k != FD_OVL || (kr(h, fa + 12) & 3) == 0) return -XEBADF;
    uint32_t e = ov(kr(h, fa + 4)), size = kr(h, e + OF_SIZE);
    uint32_t p = use_pos ? pos : ((kr(h, fa + 12) & 02000) ? size : kr(h, fa + 8));
    if (p + len < p) return -XEFAULT;
    if (!ov_reserve(h, e, p + len)) return -XENOSPC;
    uint32_t a = kr(h, e + OF_ADDR);
    if (p > size) uzero(h, a + size, p - size);
    ucopy(h, a + p, buf, len);
    if (p + len > size) kw(h, e + OF_SIZE, p + len);
    kw(h, e + OF_MTIME, (uint32_t)(h.icount / 100000000ull));
    if (!use_pos) kw(h, fa + 8, p + len);
    return (int32_t)len;
}

// getdents64 entry; name: memory bytes
template <class H> RV_HD bool dent(H& h, uint32_t buf, uint32_t cap, uint32_t& used, uint64_t ino, uint32_t off, uint32_t type,
                                   const uint8_t* name, uint32_t nl) {
    uint32_t rl = (19 + nl + 1 + 7) & ~7u;
    if (used + rl > cap) return false;
    uint32_t b = buf + used;
    wr64(h, b, ino); wr64(h, b + 8, off);
    wr8(h, b + 16, rl & 255); wr8(h, b + 17, rl >> 8); wr8(h, b + 18, type);
    for (uint32_t k = 0; k < nl; k++) wr8(h, b + 19 + k, name[k]);
    for (uint32_t k = 19 + nl; k < rl; k++) wr8(h, b + k, 0);
    used += rl;
    return true;
}

template <class H> RV_HD int32_t do_open(H& h, int32_t dirfd, uint32_t upath, uint32_t flags) {
    char p[256];
    int32_t n = resolve(h, dirfd, upath, p, sizeof p);
    if (n < 0) return n;
    int32_t fd = fd_alloc(h, 0);
    if (fd < 0) return fd;
    uint32_t acc = flags & 3, fa = K_FD + 16 * (uint32_t)fd;
    if (is_devnull(p, (uint32_t)n)) { kw(h, fa, FD_NULL); kw(h, fa + 4, 0); kw(h, fa + 8, 0); kw(h, fa + 12, flags); return fd; }
    if (is_reqdev(p, (uint32_t)n)) { kw(h, fa, FD_REQ); kw(h, fa + 4, 0); kw(h, fa + 8, 0); kw(h, fa + 12, flags); return fd; }
    Node d = node(h, p, (uint32_t)n);
    if (d.exists && (flags & 0x40) && (flags & 0x80)) return -XEEXIST;  // O_CREAT|O_EXCL
    if (!d.exists && !(flags & 0x40)) return -XENOENT;
    if (d.exists && d.dir) {
        if (acc != 0) return -XEISDIR;
        if (d.ovl >= 0) { kw(h, fa, FD_OVLDIR); kw(h, fa + 4, (uint32_t)d.ovl); }
        else if (d.ws != -1) { kw(h, fa, FD_WSDIR); kw(h, fa + 4, (uint32_t)d.ws); }
        else { kw(h, fa, FD_IMGDIR); kw(h, fa + 4, (uint32_t)d.img); }
        kw(h, fa + 8, 0); kw(h, fa + 12, flags);
        return fd;
    }
    if (flags & 0x10000) return d.exists ? -XENOTDIR : -XENOENT;  // O_DIRECTORY
    bool wr = acc != 0 || (flags & 0x200);  // write access or O_TRUNC
    if (!wr && d.exists && d.ovl < 0) {     // plain read of an image or workspace file
        if (d.ws >= 0) { kw(h, fa, FD_WS); kw(h, fa + 4, (uint32_t)d.ws); }
        else { kw(h, fa, FD_IMG); kw(h, fa + 4, (uint32_t)d.img); }
        kw(h, fa + 8, 0); kw(h, fa + 12, flags);
        return fd;
    }
    int32_t o = d.ovl;
    if (o >= 0 && (kr(h, ov(o) + OF_FLAGS) & OV_WHITEOUT)) {  // re-create over a deleted file
        kw(h, ov(o) + OF_FLAGS, OV_USED); kw(h, ov(o) + OF_SIZE, 0);
    } else if (o < 0) {                                         // create, or copy up an existing file
        if (!d.exists && !parent_ok(h, p, (uint32_t)n)) return -XENOENT;
        if (d.exists && !(flags & 0x200)) o = copy_up(h, p, (uint32_t)n, d);
        else o = ov_new(h, p, (uint32_t)n, 0);
        if (o < 0) return o;
    }
    if (flags & 0x200) kw(h, ov(o) + OF_SIZE, 0);
    kw(h, fa, FD_OVL); kw(h, fa + 4, (uint32_t)o); kw(h, fa + 8, 0); kw(h, fa + 12, flags);
    return fd;
}

template <class H> RV_HD int32_t do_statx(H& h, int32_t dirfd, uint32_t upath, uint32_t flags, uint32_t buf) {
    if (!urange(h, buf, 256)) return -XEFAULT;
    char tmp[2];
    bool empty = (flags & 0x1000) && (upath == 0 || ustr(h, upath, tmp, 2) == 0);
    if (empty) {  // the fd itself
        if (dirfd == -100) { upath = 0; }
        else {
            uint32_t k = fdk(h, (uint32_t)dirfd), ino = fd_ino(h, (uint32_t)dirfd);
            switch (k) {
            case FD_STDIN: case FD_OUT: case FD_NULL: case FD_REQ:
                put_statx(h, buf, LS_IFCHR | 0620, 0, 1000000 + (uint32_t)dirfd, 0); return 0;
            case FD_IMG: case FD_IMGDIR:
                put_statx(h, buf, ent(h.fs, ino, E_MODE), k == FD_IMG ? ent(h.fs, ino, E_SIZE) : 4096, ino + 2, ent(h.fs, ino, E_MTIME));
                return 0;
            case FD_OVL: case FD_OVLDIR:
                put_statx(h, buf, k == FD_OVL ? (LS_IFREG | 0644) : (LS_IFDIR | 0755), k == FD_OVL ? kr(h, ov(ino) + OF_SIZE) : 4096,
                          0x100000 + ino, kr(h, ov(ino) + OF_MTIME));
                return 0;
            case FD_WS:
                put_statx(h, buf, LS_IFREG | 0644, wsv(h)->ino[ino].size, 0x200000 + ino, wsv(h)->ino[ino].mtime);
                return 0;
            case FD_WSDIR:
                put_statx(h, buf, LS_IFDIR | 0755, 4096, ino == WS_ROOT_INO ? 0x1fffff : 0x200000 + ino, wsv(h)->clock);
                return 0;
            default: return -XEBADF;
            }
        }
    }
    char p[256];
    int32_t n;
    if (empty) {  // AT_FDCWD with an empty path: the cwd
        n = (int32_t)kr(h, K_CWDLEN);
        for (int32_t k = 0; k < n; k++) p[k] = (char)h.kmem[K_CWD + k];
        p[n] = 0;
    } else {
        n = resolve(h, dirfd, upath, p, sizeof p);
        if (n < 0) return n;
    }
    Node d = node(h, p, (uint32_t)n);
    if (!d.exists) return -XENOENT;
    uint32_t ino = d.ovl >= 0 ? 0x100000 + (uint32_t)d.ovl : d.ws == (int32_t)WS_ROOT_INO ? 0x1fffff : d.ws >= 0 ? 0x200000 + (uint32_t)d.ws
                 : (uint32_t)d.img + 2;
    put_statx(h, buf, d.mode, d.size, ino, d.mtime);
    return 0;
}

// directory listing: ".", "..", image or workspace children (not shadowed by the overlay), overlay children
template <class H> RV_HD int32_t do_getdents(H& h, uint32_t fd, uint32_t buf, uint32_t cap) {
    uint32_t k = fdk(h, fd), fa = K_FD + 16 * fd;
    if (k != FD_IMGDIR && k != FD_OVLDIR && k != FD_WSDIR) return k == FD_FREE ? -XEBADF : -XENOTDIR;
    if (!urange(h, buf, cap)) return -XEFAULT;
    uint32_t ino = kr(h, fa + 4), pos = kr(h, fa + 8), used = 0;
    char dp[256];
    uint32_t dn = 0, cs = 0, cc = 0, ws_head = 0;
    uint8_t drel[260]; int32_t dreln = -1;
    const WsVfs* V = wsv(h);
    if (k == FD_IMGDIR) {
        dn = ent(h.fs, ino, E_PLEN);
        const uint8_t* q = ent_path(h.fs, ino);
        if (dn > 255) dn = 255;
        for (uint32_t j = 0; j < dn; j++) dp[j] = (char)q[j];
        cs = ent(h.fs, ino, E_CHILD); cc = ent(h.fs, ino, E_NCHILD);
    } else if (k == FD_WSDIR) {
        dn = ws_guest_path(h, ino, dp);
        dreln = ws_rel(h, dp, dn, drel);
        cc = V ? V->n_ino : 0;
        if (V) ws_head = (ino == WS_ROOT_INO) ? V->root_head : (ino < V->n_ino ? V->ino[ino].child_head : 0u);
    } else {
        dn = kr(h, ov(ino) + OF_PLEN);
        for (uint32_t j = 0; j < dn; j++) dp[j] = (char)h.kmem[ov(ino) + OF_PATH + j];
        // an overlay directory that also exists in the workspace lists the workspace children too
        dreln = ws_rel(h, dp, dn, drel);
        if (dreln >= 0 && V) {
            int32_t wsi = ws_lookup(V, drel, (uint32_t)dreln);
            if (wsi != -1) {
                cc = V->n_ino;
                ws_head = (wsi == -2) ? V->root_head : V->ino[wsi].child_head;
                k = FD_WSDIR;
            }
        }
    }
    // Workspace dirs use pos = 2 + (1-based child inode), walking next_sib directly (O(degree) instead of O(n_ino)).
    const uint32_t ov_base = (k == FD_WSDIR) ? (3u + cc) : (2u + cc);
    const uint8_t dots[2] = {'.', '.'};
    for (;;) {
        if (pos < 2) {
            uint32_t nxt_pos = (pos == 1 && k == FD_WSDIR) ? (ws_head ? 2u + ws_head : ov_base) : pos + 1;
            if (!dent(h, buf, cap, used, 1, nxt_pos, 4, dots, pos + 1)) break;
            pos = nxt_pos;
            continue;
        }
        if (pos < ov_base) {
            const uint8_t* name = nullptr; uint32_t nl = 0; bool isd = false; uint64_t dino = 0;
            char cp[256]; uint32_t cpn = 0;
            uint32_t nxt_pos = pos + 1;
            if (k == FD_IMGDIR) {
                uint32_t c = cs + pos - 2;
                uint32_t pl = ent(h.fs, c, E_PLEN), no = ent(h.fs, c, E_NAME);
                const uint8_t* q = ent_path(h.fs, c);
                for (uint32_t j = 0; j < pl && j < 255; j++) cp[j] = (char)q[j];
                cpn = pl < 255 ? pl : 255; name = q + no; nl = pl - no; isd = (ent(h.fs, c, E_MODE) & 0170000) == LS_IFDIR; dino = c + 2;
            } else {
                if (pos == 2) { pos = ws_head ? 2u + ws_head : ov_base; continue; }
                uint32_t i = pos - 3;
                const WsInode& W = V->ino[i];
                nxt_pos = (W.next_sib && W.next_sib <= cc) ? (2u + W.next_sib) : ov_base;
                if ((W.flags & (WS_USED | WS_DEAD)) == WS_USED) {
                    uint32_t s = dreln > 0 ? (uint32_t)dreln + 1u : 0u;
                    if (W.path_len > s) {
                        const uint8_t* q = V->paths + W.path_off;
                        name = q + s; nl = W.path_len - s; isd = (W.flags & WS_DIR) != 0; dino = 0x200000 + i;
                        cpn = dn;
                        for (uint32_t j = 0; j < dn; j++) cp[j] = dp[j];
                        if (cpn + 1 + nl < 255) { cp[cpn++] = '/'; for (uint32_t j = 0; j < nl; j++) cp[cpn++] = (char)name[j]; }
                    }
                }
            }
            // hidden by an overlay whiteout (or replaced by an overlay entry, listed below)?
            if (name && ov_lookup(h, cp, cpn) < 0) {
                if (!dent(h, buf, cap, used, dino, nxt_pos, isd ? 4 : 8, name, nl)) break;
            }
            pos = nxt_pos;
            continue;
        }
        uint32_t slot = pos - ov_base;
        const uint32_t hi = ov_hi(h);
        if (slot >= hi) break;
        uint32_t e = ov(slot), f = kr(h, e + OF_FLAGS), pl = kr(h, e + OF_PLEN);
        bool child = (f & OV_USED) && !(f & OV_WHITEOUT) && pl > dn + 1;
        const uint8_t* q = h.kmem + e + OF_PATH;
        if (child) {  // direct child of dp?
            for (uint32_t j = 0; j < dn && child; j++) child = q[j] == (uint8_t)dp[j];
            uint32_t s = dn == 1 ? 1 : dn + 1;
            if (child && dn > 1) child = q[dn] == '/';
            for (uint32_t j = s; j < pl && child; j++) child = q[j] != '/';
            if (child) {
                if (!dent(h, buf, cap, used, 0x100000 + slot, pos + 1, (f & OV_DIR) ? 4 : 8, q + s, pl - s)) break;
            }
        }
        pos++;
    }
    kw(h, fa + 8, pos);
    if (used == 0 && pos < ov_base + ov_hi(h)) return -XEINVAL;  // buffer too small
    return (int32_t)used;
}

template <class H> RV_HD void ov_drop(H& h, uint32_t e) {
    if (kr(h, e + OF_ADDR)) pg_free(h, kr(h, e + OF_ADDR), kr(h, e + OF_CAP));
    kw(h, e + OF_ADDR, 0); kw(h, e + OF_CAP, 0); kw(h, e + OF_SIZE, 0);
}
// a path that exists below the overlay (workspace or image), i.e. whose removal needs a whiteout
template <class H> RV_HD bool below(H& h, const char* p, uint32_t n) {
    uint8_t rel[260];
    int32_t rn = ws_rel(h, p, n, rel);
    if (rn >= 0) return ws_lookup(wsv(h), rel, (uint32_t)rn) != -1;
    return img_lookup(h, p, n) >= 0;
}

// ------------------------------------------------------------------ dispatcher
// Returns SC_CONT / SC_EXIT / SC_BLOCK (values from exec.h: 0, 1, 2). A hart that reads /dev/gcpu-request
// without a request parks: it stops with exit code PARK_CODE, pc on the ecall (re-executed after a fork).
template <class H>
RV_NOINL int linux_syscall(H& h) {
    const uint32_t n = h.x(17), a0 = h.x(10), a1 = h.x(11), a2 = h.x(12), a3 = h.x(13), a4 = h.x(14);
    kinit(h);
    int32_t r = 0;
    switch (n) {
    case NR_exit: case NR_exit_group:
        h.exit_code = a0; h.pc += 4; return 1;
    case NR_read:
        if (fdk(h, a0) == FD_REQ) {   // the zygote's request
            if (!h.io || !h.io->req) { h.exit_code = PARK_CODE; return 1; }
            if (kr(h, K_REQDONE)) { r = 0; break; }
            if (!urange(h, a1, a2)) { r = -XEFAULT; break; }
            uint32_t m = h.io->req_n < a2 ? h.io->req_n : a2;
            pcopy(h, a1, h.io->req, m);
            kw(h, K_REQDONE, 1);
            kw(h, K_RNG0, kr(h, K_RNG0) ^ (h.io->seed * 0x9e3779b9u)); kw(h, K_RNG1, kr(h, K_RNG1) + h.io->seed);
            r = (int32_t)m;
            break;
        }
        r = fd_read(h, a0, a1, a2, false, 0);
        break;
    // file offsets come in two halves (low, high); files end below 2 GiB
    case NR_pread64: r = a4 >> 31 ? -XEINVAL : fd_read(h, a0, a1, a2, true, a4 || a3 >> 31 ? 0xffffffffu : a3); break;
    case NR_write: case NR_pwrite64: {
        if (fdk(h, a0) == FD_OUT) {  // stdout/stderr: completes in full, parking on a full ring
            if (!urange(h, a1, a2)) { r = -XEFAULT; break; }
            uint32_t done = h.wpos;
            done += out_bytes(h, kr(h, K_FD + 16 * a0 + 4), a1 + done, a2 - done);
            if (done < a2) { h.wpos = done; return 2; }
            h.wpos = 0;
            r = (int32_t)a2;
        } else if (n == NR_pwrite64 && (a4 || a3 >> 31)) r = a4 >> 31 ? -XEINVAL : -XEFBIG;
        else r = fd_write(h, a0, a1, a2, n == NR_pwrite64, a3);
        break;
    }
    case NR_readv: case NR_writev: {
        if (a2 > 1024) { r = -XEINVAL; break; }
        if (!urange(h, a1, a2 * 8)) { r = -XEFAULT; break; }
        int32_t tot = 0;
        for (uint32_t i = 0; i < a2; i++) {
            uint32_t b = rd32(h, a1 + 8 * i), l = rd32(h, a1 + 8 * i + 4);
            if (!l) continue;
            int32_t k = n == NR_readv ? fd_read(h, a0, b, l, false, 0) : fd_write(h, a0, b, l, false, 0);
            if (k < 0) { if (!tot) tot = k; break; }
            tot += k;
            if ((uint32_t)k < l) break;
        }
        if (tot == 0 && n == NR_writev && fdk(h, a0) == FD_OUT && h.out_free() == 0) {
            for (uint32_t i = 0; i < a2; i++) if (rd32(h, a1 + 8 * i + 4)) return 2;  // ring full: park
        }
        r = tot;
        break;
    }
    case NR_openat: r = do_open(h, (int32_t)a0, a1, a2); break;
    case NR_close:
        if (fdk(h, a0) == FD_FREE) r = -XEBADF;
        else { kw(h, K_FD + 16 * a0, FD_FREE); r = 0; }
        break;
    case NR_llseek: {  // (fd, off_hi, off_lo, &result, whence)
        uint32_t k = fdk(h, a0), fa = K_FD + 16 * a0;
        if (k == FD_FREE) { r = -XEBADF; break; }
        if (k == FD_OUT || k == FD_STDIN || k == FD_REQ) { r = -XESPIPE; break; }
        int64_t off = (int64_t)(((uint64_t)a1 << 32) | a2), base = 0;
        uint32_t size = fd_size(h, k, kr(h, fa + 4));
        if (a4 == 1) base = kr(h, fa + 8); else if (a4 == 2) base = size; else if (a4 != 0) { r = -XEINVAL; break; }
        int64_t np = base + off;
        if (np < 0 || np > 0x7fffffff) { r = -XEINVAL; break; }
        if ((k == FD_IMGDIR || k == FD_OVLDIR || k == FD_WSDIR) && np != 0) { r = -XEINVAL; break; }
        kw(h, fa + 8, (uint32_t)np);
        if (!urange(h, a3, 8)) { r = -XEFAULT; break; }
        wr64(h, a3, (uint64_t)np);
        r = 0;
        break;
    }
    case NR_statx: r = do_statx(h, (int32_t)a0, a1, a2, a4); break;
    case NR_getdents64: r = do_getdents(h, a0, a1, a2); break;
    case NR_faccessat: case NR_faccessat2: {
        char p[256];
        int32_t m = resolve(h, (int32_t)a0, a1, p, sizeof p);
        if (m < 0) { r = m; break; }
        Node d = node(h, p, (uint32_t)m);
        r = d.exists ? 0 : -XENOENT;
        break;
    }
    case NR_readlinkat: {
        char p[256];
        int32_t m = resolve(h, (int32_t)a0, a1, p, sizeof p);
        if (m < 0) { r = m; break; }
        r = node(h, p, (uint32_t)m).exists ? -XEINVAL : -XENOENT;  // no symlinks
        break;
    }
    case NR_getcwd: {
        uint32_t cl = kr(h, K_CWDLEN);
        if (a1 < cl + 1) { r = -XERANGE; break; }
        if (!urange(h, a0, cl + 1)) { r = -XEFAULT; break; }
        for (uint32_t k = 0; k < cl; k++) wr8(h, a0 + k, h.kmem[K_CWD + k]);
        wr8(h, a0 + cl, 0);
        r = (int32_t)(cl + 1);
        break;
    }
    case NR_chdir: case NR_fchdir: {
        char p[256];
        int32_t m;
        if (n == NR_chdir) m = resolve(h, -100, a0, p, sizeof p);
        else {
            uint32_t k = fdk(h, a0), ino = fd_ino(h, a0);
            if (k == FD_WSDIR) m = (int32_t)ws_guest_path(h, ino, p);
            else if (k == FD_IMGDIR) { m = (int32_t)ent(h.fs, ino, E_PLEN); if (m > 255) m = -XENAMETOOLONG; for (int32_t j = 0; j < m; j++) p[j] = (char)ent_path(h.fs, ino)[j]; }
            else if (k == FD_OVLDIR) { m = (int32_t)kr(h, ov(ino) + OF_PLEN); for (int32_t j = 0; j < m; j++) p[j] = (char)h.kmem[ov(ino) + OF_PATH + j]; }
            else { r = k == FD_FREE ? -XEBADF : -XENOTDIR; break; }
        }
        if (m < 0) { r = m; break; }
        if ((uint32_t)m >= CWD_MAX) { r = -XENAMETOOLONG; break; }
        Node d = node(h, p, (uint32_t)m);
        if (!d.exists) { r = -XENOENT; break; }
        if (!d.dir) { r = -XENOTDIR; break; }
        for (int32_t k = 0; k < m; k++) h.kmem[K_CWD + k] = (uint8_t)p[k];
        kw(h, K_CWDLEN, (uint32_t)m);
        r = 0;
        break;
    }
    case NR_mkdirat: {
        char p[256];
        int32_t m = resolve(h, (int32_t)a0, a1, p, sizeof p);
        if (m < 0) { r = m; break; }
        Node d = node(h, p, (uint32_t)m);
        if (d.exists) { r = -XEEXIST; break; }
        if (!parent_ok(h, p, (uint32_t)m)) { r = -XENOENT; break; }
        if (d.ovl >= 0) { kw(h, ov(d.ovl) + OF_FLAGS, OV_USED | OV_DIR); r = 0; break; }  // over a whiteout
        int32_t o = ov_new(h, p, (uint32_t)m, OV_DIR);
        r = o < 0 ? o : 0;
        break;
    }
    case NR_unlinkat: {
        char p[256];
        int32_t m = resolve(h, (int32_t)a0, a1, p, sizeof p);
        if (m < 0) { r = m; break; }
        Node d = node(h, p, (uint32_t)m);
        if (!d.exists) { r = -XENOENT; break; }
        bool rmdir = (a2 & 0x200) != 0;
        if (d.dir != rmdir) { r = d.dir ? -XEISDIR : -XENOTDIR; break; }
        if (d.dir) {  // must be empty: no live overlay children and no visible lower children
            bool empty = true;
            const uint32_t hi = ov_hi(h);
            for (uint32_t i = 0; i < hi && empty; i++) {
                uint32_t e = ov(i), f = kr(h, e + OF_FLAGS), pl = kr(h, e + OF_PLEN);
                if (!(f & OV_USED) || (f & OV_WHITEOUT) || pl <= (uint32_t)m + 1) continue;
                const uint8_t* q = h.kmem + e + OF_PATH;
                bool pre = q[m] == '/';
                for (int32_t j = 0; j < m && pre; j++) pre = q[j] == (uint8_t)p[j];
                if (pre) empty = false;
            }
            if (d.img >= 0 && ent(h.fs, d.img, E_NCHILD)) empty = false;  // (approximation: image dirs stay)
            uint8_t rel[260];
            int32_t rn = ws_rel(h, p, (uint32_t)m, rel);
            if (rn >= 0 && empty) {
                const WsVfs* V = wsv(h);
                int32_t wsi = ws_lookup(V, rel, (uint32_t)rn);
                uint32_t ce = (wsi == -2) ? V->root_head : (wsi >= 0 ? V->ino[wsi].child_head : 0u);
                for (; ce && ce <= V->n_ino && empty; ce = V->ino[ce - 1].next_sib) {
                    const WsInode& W = V->ino[ce - 1];
                    if ((W.flags & (WS_USED | WS_DEAD)) != WS_USED) continue;
                    uint32_t s = rn ? (uint32_t)rn + 1 : 0;
                    if (W.path_len <= s) continue;
                    // a lower child counts unless the overlay deleted it
                    char cp[256]; uint32_t cpn = (uint32_t)m;
                    for (uint32_t j = 0; j < cpn; j++) cp[j] = p[j];
                    const uint8_t* q = V->paths + W.path_off; uint32_t ql = W.path_len;
                    if (cpn + 1 + (ql - s) < 255) { cp[cpn++] = '/'; for (uint32_t j = s; j < ql; j++) cp[cpn++] = (char)q[j]; }
                    int32_t oi = ov_lookup(h, cp, cpn);
                    if (oi < 0 || !(kr(h, ov(oi) + OF_FLAGS) & OV_WHITEOUT)) empty = false;
                }
            }
            if (!empty) { r = -XENOTEMPTY; break; }
        }
        if (d.ovl >= 0) {
            uint32_t e = ov(d.ovl);
            ov_drop(h, e);
            kw(h, e + OF_FLAGS, below(h, p, (uint32_t)m) ? (OV_USED | OV_WHITEOUT) : 0);
        } else {
            int32_t o = ov_new(h, p, (uint32_t)m, OV_WHITEOUT);
            if (o < 0) { r = o; break; }
        }
        r = 0;
        break;
    }
    case NR_renameat: case NR_renameat2: {  // files (and empty overlay dirs) only
        char p[256], q[256];
        int32_t m = resolve(h, (int32_t)a0, a1, p, sizeof p);
        if (m < 0) { r = m; break; }
        int32_t m2 = resolve(h, (int32_t)a2, a3, q, sizeof q);
        if (m2 < 0) { r = m2; break; }
        if ((uint32_t)m2 >= OVL_PATH) { r = -XENAMETOOLONG; break; }
        Node s = node(h, p, (uint32_t)m), t = node(h, q, (uint32_t)m2);
        if (!s.exists) { r = -XENOENT; break; }
        if (s.dir && s.ovl < 0) { r = -XEXDEV; break; }
        if (!parent_ok(h, q, (uint32_t)m2)) { r = -XENOENT; break; }
        if (t.exists && t.dir) { r = -XEISDIR; break; }
        int32_t o = s.ovl;
        if (o < 0) {  // copy up the lower file first
            o = copy_up(h, p, (uint32_t)m, s);
            if (o < 0) { r = o; break; }
        }
        if (t.ovl >= 0 && t.ovl != o) { ov_drop(h, ov(t.ovl)); kw(h, ov(t.ovl) + OF_FLAGS, 0); }
        uint32_t e = ov(o);
        kw(h, e + OF_PLEN, (uint32_t)m2);
        for (int32_t k = 0; k < m2; k++) h.kmem[e + OF_PATH + k] = (uint8_t)q[k];
        kw(h, e + OF_MTIME, (uint32_t)(h.icount / 100000000ull));
        if (below(h, p, (uint32_t)m)) { int32_t w = ov_new(h, p, (uint32_t)m, OV_WHITEOUT); (void)w; }
        r = 0;
        break;
    }
    case NR_ftruncate64: {
        uint32_t k = fdk(h, a0);
        if (k != FD_OVL) { r = k == FD_FREE ? -XEBADF : -XEINVAL; break; }
        if (a2 || a1 >> 31) { r = a2 >> 31 ? -XEINVAL : -XEFBIG; break; }
        uint32_t e = ov(kr(h, K_FD + 16 * a0 + 4)), sz = kr(h, e + OF_SIZE);
        if (a1 > sz) { if (!ov_reserve(h, e, a1)) { r = -XENOSPC; break; } uzero(h, kr(h, e + OF_ADDR) + sz, a1 - sz); }
        kw(h, e + OF_SIZE, a1);
        r = 0;
        break;
    }
    case NR_dup: case NR_dup3: case NR_fcntl64: {
        uint32_t src = a0;
        if (fdk(h, src) == FD_FREE) { r = -XEBADF; break; }
        int32_t dst;
        if (n == NR_fcntl64) {
            if (a1 == 1 || a1 == 3) { r = a1 == 1 ? 0 : (int32_t)kr(h, K_FD + 16 * src + 12); break; }  // F_GETFD/F_GETFL
            if (a1 == 2 || a1 == 4) { r = 0; break; }                                                    // F_SETFD/F_SETFL
            if ((a1 >= 5 && a1 <= 7) || (a1 >= 12 && a1 <= 14)) {   // record locks (also the 64-bit 12..14): nobody to conflict with
                if ((a1 == 5 || a1 == 12) && urange(h, a2, 2)) { wr8(h, a2, 2); wr8(h, a2 + 1, 0); }  // F_GETLK: F_UNLCK
                r = 0; break;
            }
            if (a1 != 0 && a1 != 1030) { r = -XEINVAL; break; }                                          // F_DUPFD(_CLOEXEC)
            dst = fd_alloc(h, a2);
        } else if (n == NR_dup) dst = fd_alloc(h, 0);
        else { dst = a1 < NFD ? (int32_t)a1 : -XEBADF; if (a1 == a0) { r = -XEINVAL; break; } }
        if (dst < 0) { r = dst; break; }
        for (uint32_t k = 0; k < 16; k += 4) kw(h, K_FD + 16 * (uint32_t)dst + k, kr(h, K_FD + 16 * src + k));
        r = dst;
        break;
    }
    case NR_ioctl: r = fdk(h, a0) == FD_FREE ? -XEBADF : -XENOTTY; break;
    case NR_brk: {
        if (a0 >= h.brk_lo && a0 <= heap_top(h)) h.brk = a0;
        r = (int32_t)h.brk;
        break;
    }
    case NR_mmap2: {  // (addr, len, prot, flags, fd, pgoff)
        uint32_t len = (a1 + PG - 1) & ~(PG - 1), fl = a3;
        if (!len) { r = -XEINVAL; break; }
        uint32_t addr = 0;
        if (fl & 0x10) {  // MAP_FIXED: only inside the mmap region
            if ((a0 & (PG - 1)) || a0 < ((h.brk + PG - 1) & ~(PG - 1)) || len > kr(h, K_MTOP) || a0 > kr(h, K_MTOP) - len) { r = -XENOMEM; break; }
            addr = a0;
            for (uint32_t q = a0 / PG; q < (a0 + len) / PG; q++) {
                pg_set(h, K_USED, q, true);
                if (pg_get(h, K_DIRTY, q)) uzero(h, q * PG, PG);
                pg_set(h, K_DIRTY, q, true);
            }
            if (addr < kr(h, K_MLOW)) kw(h, K_MLOW, addr);
        } else addr = pg_alloc(h, len / PG);
        if (!addr) { r = -XENOMEM; break; }
        if (!(fl & 0x20)) {  // file mapping: private copy of the file contents
            uint32_t fd = h.x(14), k = fdk(h, fd), off = h.x(15) * PG;
            if (k == FD_IMG || k == FD_OVL || k == FD_WS) {
                uint32_t ino = kr(h, K_FD + 16 * fd + 4);
                uint32_t size = fd_size(h, k, ino);
                uint32_t m = off >= size ? 0 : (size - off < len ? size - off : len);
                if (k == FD_IMG) pcopy(h, addr, ent_data(h.fs, ino) + off, m);
                else if (k == FD_WS) pcopy(h, addr, ws_data(wsv(h), ino) + off, m);
                else ucopy(h, addr, kr(h, ov(ino) + OF_ADDR) + off, m);
            } else { pg_free(h, addr, len); r = -19; break; /* ENODEV */ }
        }
        r = (int32_t)addr;
        break;
    }
    case NR_munmap: if (a0 & (PG - 1)) r = -XEINVAL; else { pg_free(h, a0, a1); r = 0; } break;
    case NR_mremap: r = -XENOMEM; break;  // musl's realloc falls back to malloc+copy
    case NR_mprotect: case NR_madvise: case NR_msync: case NR_membarrier: r = 0; break;
    case NR_clock_gettime64: case NR_clock_getres64: {
        if (!a1) { r = 0; break; }
        if (!urange(h, a1, 16)) { r = -XEFAULT; break; }
        uint64_t t = n == NR_clock_getres64 ? 10 : now_ns(h, a0);
        wr64(h, a1, t / 1000000000ull); wr64(h, a1 + 8, t % 1000000000ull);
        r = 0;
        break;
    }
    case NR_clock_nanosleep64: r = 0; break;  // sleeping takes no virtual time
    case NR_getrandom: {
        if (!urange(h, a0, a1)) { r = -XEFAULT; break; }
        for (uint32_t i = 0; i < a1; i += 4) {
            uint32_t v = rng(h);
            for (uint32_t k = 0; k < 4 && i + k < a1; k++) wr8(h, a0 + i + k, v >> (8 * k));
        }
        r = (int32_t)a1;
        break;
    }
    case NR_uname: {
        if (!urange(h, a0, 390)) { r = -XEFAULT; break; }
        uzero(h, a0, 390);
        const char* f[5] = {"Linux", "gcpu", "6.1.0-rvvm", "#1", "riscv32"};
        for (int i = 0; i < 5; i++)
            for (int k = 0; f[i][k]; k++) wr8(h, a0 + 65 * i + k, (uint8_t)f[i][k]);
        r = 0;
        break;
    }
    case NR_set_tid_address: case NR_gettid: case NR_getpid: r = 42; break;
    case NR_getppid: r = 1; break;
    case NR_getuid: case NR_geteuid: case NR_getgid: case NR_getegid: r = 1000; break;
    case NR_getpgid: case NR_setsid: r = 42; break;
    case NR_setpgid: case NR_set_robust_list: case NR_sigaltstack: case NR_sched_yield: case NR_fsync: case NR_fdatasync:
    case NR_sync: case NR_fchmod: case NR_fchmodat: case NR_fchownat: case NR_utimensat64:
        r = 0; break;
    case NR_rt_sigaction: case NR_rt_sigprocmask:  // no signals are ever delivered
        if (a2 && urange(h, a2, n == NR_rt_sigaction ? 20 : 8)) uzero(h, a2, n == NR_rt_sigaction ? 20 : 8);
        r = 0;
        break;
    case NR_umask: r = 022; break;
    case NR_sched_getaffinity:
        if (a1 < 4 || !urange(h, a2, 4)) { r = -XEINVAL; break; }
        wr32(h, a2, 1); r = 4;
        break;
    case NR_prlimit64:
        if (a3) {
            if (!urange(h, a3, 16)) { r = -XEFAULT; break; }
            uint64_t v = a1 == 3 ? 8ull << 20 : a1 == 7 ? (uint64_t)NFD : ~0ull;  // STACK, NOFILE
            wr64(h, a3, v); wr64(h, a3 + 8, v);
        }
        r = 0;
        break;
    case NR_getrusage:
        if (urange(h, a1, 72)) uzero(h, a1, 72);
        r = 0;
        break;
    case NR_sysinfo:
        if (urange(h, a0, 64)) uzero(h, a0, 64);
        r = 0;
        break;
    case NR_ppoll64: r = (int32_t)a1; break;  // everything is always ready
    case NR_futex64: r = (a1 & 127) == 0 ? -XEAGAIN : 0; break;  // single thread: never wait
    case NR_kill: case NR_tkill: case NR_tgkill: {  // raise(): terminate like the default action
        uint32_t sig = n == NR_tgkill ? a2 : a1;
        if (sig == 0) { r = 0; break; }
        h.exit_code = 128 + sig; h.pc += 4; return 1;
    }
    case NR_wait4: r = -XECHILD; break;
    case NR_socket: r = -XEAFNOSUPPORT; break;
    default:
        stat_count(h, n);
        r = -XENOSYS;
        break;
    }
#ifdef RV_LX_HOST
    h.trace(n, a0, a1, a2, a3, r);
#endif
    h.x(10) = (uint32_t)r;
    h.pc += 4;
    return 0;
}

}  // namespace lx
}  // namespace rv
