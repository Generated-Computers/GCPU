// gcpu_rt.cpp - device runtime of GCPU's native programs (CPython compiled for nvptx64, musl-nvptx64 libc).
//
// Compiled as freestanding C++ for nvptx64 (not CUDA mode) into LLVM bitcode and linked into the same module as
// the program and its libc. It is the program's "kernel": sandbox_pass.cpp confines the program to its window of addresses
// (npyvm_abi.h); this file is not confined, its data is outside the window, and it checks the addresses it gets.
//  * __gcpu_syscall: musl's system calls (riscv32 numbers), served by rvvm's Linux layer (vm/src/linux.h) on the
//    same state a pyvm guest has: the read-only /usr image, the agent's VRAM workspace (/workspace, /tmp), a
//    per-process overlay and kernel area, stdin / stdout / stderr buffers, the zygote request. linux.h addresses
//    "guest memory" with 32-bit offsets into the process RAM and checks them. All of the program's memory is in that RAM.
//  * gcpu_entry, the kernel: INIT sets up the program's variables, starts libc and runs the program's init hook (CPython + the
//    zygote); CALL runs its call hook (one python3 command). Process exit ends the thread (PTX exit) after recording the code.
#include "npyvm_abi.h"
#include <stdint.h>
#include <stddef.h>
#define RVVM_NVRTC 1
#define __CUDACC_RTC__ 1
#include "../src/linux.h"

using namespace rv;

extern "C" {
// the control block of this module's process (host or the agentd side fills it; one process per module)
struct NCtl {
    uint64_t magic;                    // 'GCPUNATV'
    uint8_t *ram, *kmem;               // process RAM (heap, mmap, overlay data, scratch) and linux.h's kernel area
    const uint8_t *fs;                 // the /usr image
    lx::HartIO *io;                    // request, stdin, stdout/stderr buffers, workspace
    uint32_t ram_size, op;             // op: 1 INIT, 2 CALL
    uint32_t brk, brk_lo, brk_hi, hart;
    uint32_t state, exit_code;         // state: 0 running, 1 returned, 2 exited (exit / _exit), 3 crashed, 4 longjmp
    int32_t ret;                       // the hook's return value
    uint32_t nsys, pad;
    uint64_t t0, t1;                   // %globaltimer at start / end
    uint64_t icount0;                  // time base (linux.h derives the clock from an instruction count: 10 ns each)
    uint64_t sys_ns;                   // time spent in system calls
    char **envp;                       // INIT: environment (+ auxv after its NULL), argv0
    char *argv0;
    // gcpu_serve (agentd): the job being run and the executor thread's state
    void *job;                         // PyJob* of the call in progress (null: npy_run's single launches)
    uint64_t deadline;                 // %globaltimer ns at which the call is ended (PY_BUDGET)
    uint32_t exec_dead, killed;        // the executor thread left (exit / crash / kill); the watcher killed the call
    uint32_t breaker, left;            // offset in the RAM of CPython's eval_breaker (0: none), see __gcpu_poll; gcpu_entry is done
};
__attribute__((visibility("default"))) NCtl gcpu_ctl;
// Why the executor thread left without a word: a program that used a wrong address stores a function number here
// (sandbox_pass.cpp; 1: a call of something that is no function) and ends its thread.
__attribute__((visibility("default"))) uint32_t gcpu_fault;
// the program's second stack (sandbox_pass.cpp): its stack pointer, an offset in the window. In shared memory: only one thread of
// the block runs the program, and the program cannot address it.
__attribute__((address_space(3), visibility("default"))) uint32_t gcpu_usp;
// the upper half of every address of the window, set by the host (read it with win_hi(): the compiler takes the 0 for its value)
extern const __attribute__((address_space(4), visibility("default"))) uint32_t gcpu_win_hi = 0;
// the program's variables, made by sandbox_pass.cpp: their initial values, the places in it that need gcpu_win_hi, their end
extern const uint64_t gcpu_image[];
extern const uint32_t gcpu_rel[], gcpu_image_bytes, gcpu_rel_n, gcpu_data_end;

// The stack of a GPU thread grows down from GCPU_STACK_TOP in its local memory (sm_8x). The host sets the two limits from
// the stack size it gives the context (npyvm_abi.h); these values are for 64 KiB.
//   gcpu_stack_soft   below it, CPython raises RecursionError (pyport.h)
//   gcpu_stack_end    below it, the guard that ir_finish.py puts in every function sets gcpu_stack_over,
//                     and the thread leaves
extern const __attribute__((address_space(4), visibility("default"))) uint32_t gcpu_stack_soft = npy_stack_soft(64u << 10);
extern const __attribute__((address_space(4), visibility("default"))) uint32_t gcpu_stack_end = npy_stack_end(64u << 10);
extern const __attribute__((address_space(4), visibility("default"))) uint32_t gcpu_stack_top = GCPU_STACK_TOP;
__attribute__((visibility("default"))) uint32_t gcpu_stack_over;

int gcpu_main_init(void);   // the program's hooks (npy_glue.c)
int gcpu_main_call(void);
void __init_libc(char **envp, char *pn);
void __libc_start_init(void);
int fflush(void *);
}

static inline uint32_t win_hi() { uint32_t v; asm volatile("ld.const.u32 %0, [%1];" : "=r"(v) : "l"(&gcpu_win_hi)); return v; }
static inline uint32_t stack_top() { uint32_t v; asm volatile("ld.const.u32 %0, [%1];" : "=r"(v) : "l"(&gcpu_stack_top)); return v; }
struct uint4v { uint32_t x, y, z, w; } __attribute__((aligned(16)));
static inline void atomicAdd_u64(unsigned long long *p, uint64_t v) { __atomic_fetch_add(p, (unsigned long long)v, __ATOMIC_RELAXED); }
// The entry kernels reach the program only through gcpu_dispatch (one indirect call). (An attempt to hide the
// program from nvlink's stack-size analysis: it follows indirect calls to every address-taken function anyway;
// an explicit .calltargets list is lowered to compare-and-branch and traps on the real target.)
extern "C" int gcpu_dispatch(int op, char **envp, char *argv0);
static int (*volatile p_dispatch)(int, char **, char *) = gcpu_dispatch;
static __attribute__((noinline)) int dispatch(int op) { gcpu_usp = NPY_USTACK_TOP; return p_dispatch(op, gcpu_ctl.envp, gcpu_ctl.argv0); }
enum { D_INIT_LIBC = 1, D_MAIN_INIT = 2, D_MAIN_CALL = 3, D_FFLUSH = 4, D_LIBC_START = 5 };
static inline uint64_t gt_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
[[noreturn]] static inline void thread_exit() { asm volatile("exit;" ::: "memory"); __builtin_unreachable(); }

static void job_done(uint32_t end);   // gcpu_serve: complete the agentd job of the call in progress
static inline void finish(uint32_t st) {
    gcpu_ctl.state = st;
    gcpu_ctl.t1 = gt_ns();
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_store_n(&gcpu_ctl.left, 1u, __ATOMIC_RELEASE);
    if (gcpu_ctl.job && st != 1) {   // the executor thread leaves (exit, crash): the call ends here
        job_done(st == 2 ? (gcpu_ctl.killed ? 3u /* PY_BUDGET */ : 1u /* PY_EXITED */) : 2u /* PY_FAULT */);
        __atomic_store_n(&gcpu_ctl.exec_dead, 1u, __ATOMIC_RELEASE);
    }
}

// ------------------------------------------------------------------ the hart accessor of linux.h
struct NH {
    uint32_t R[33];
    uint32_t pc, ram_size, hart, brk, brk_lo, brk_hi, wpos, flags, exit_code;
    unsigned long long icount;
    uint8_t *ram, *kmem;
    const uint8_t *fs;
    lx::HartIO *io;
    uint32_t &x(int i) { return R[i]; }
    uint8_t *p(uint32_t a) { return ram + a; }
    uint32_t out_free() { return 0x7fffffffu; }
    void out_put(uint8_t) {}
    void out_commit() {}
};

// The offset in the RAM of n bytes of the program's memory, or BAD.
enum : uint32_t { BAD = 0xffffffffu };
static uint32_t off(const NH &h, const void *p, size_t n) {
    const uint64_t a = (uint64_t)p - (uint64_t)h.ram;
    return a < h.ram_size && n <= h.ram_size - a ? (uint32_t)a : BAD;
}

static void nh_load(NH &h) {
    NCtl &c = gcpu_ctl;
    h.R[0] = 0;
    h.pc = 0; h.ram_size = c.ram_size; h.hart = c.hart; h.brk = c.brk; h.brk_lo = c.brk_lo; h.brk_hi = c.brk_hi;
    h.wpos = 0; h.flags = 0; h.exit_code = 0;
    h.icount = c.icount0 + (gt_ns() - c.t0) / 10;
    h.ram = c.ram; h.kmem = c.kmem; h.fs = c.fs; h.io = c.io;
}

// one linux.h call on 32-bit arguments; returns the result (negative errno) or ends the process
static int32_t lx_call(NH &h, uint32_t n, uint32_t a0, uint32_t a1 = 0, uint32_t a2 = 0, uint32_t a3 = 0, uint32_t a4 = 0,
                       uint32_t a5 = 0) {
    h.R[17] = n; h.R[10] = a0; h.R[11] = a1; h.R[12] = a2; h.R[13] = a3; h.R[14] = a4; h.R[15] = a5;
    int k = lx::linux_syscall(h);
    gcpu_ctl.brk = h.brk;
    if (k == 1) {   // exit, exit_group, a fatal kill
        gcpu_ctl.exit_code = h.exit_code;
        finish(2);
        thread_exit();
    }
    return (int32_t)h.R[10];
}

struct NIov { void *base; size_t len; };

// What the watcher thread asks for is done here, by the executor: at every system call, and where CPython handles signals.
static inline void poll() {
    if (!__atomic_load_n(&gcpu_ctl.killed, __ATOMIC_RELAXED)) return;
    gcpu_ctl.exit_code = 137;
    finish(2);
    thread_exit();
}
extern "C" void __gcpu_poll(void) { poll(); }
// CPython looks at this word between bytecodes; the watcher sets it to get __gcpu_poll called.
extern "C" void __gcpu_set_breaker(int *p) {
    const uint64_t a = (uint64_t)p - (uint64_t)gcpu_ctl.ram;
    gcpu_ctl.breaker = a < gcpu_ctl.ram_size - 4 && !(a & 3) ? (uint32_t)a : 0;
}

extern "C" long __gcpu_syscall(long n, long a, long b_, long c, long d, long e, long f) {
    uint64_t ts = gt_ns();
    poll();
    NH h;
    nh_load(h);
    long r;
    const uint32_t N = (uint32_t)n;
    gcpu_ctl.nsys++;
    // an address argument: its offset, or the call fails with EFAULT
    #define OFF(v, p, len) uint32_t v = off(h, (const void *)(p), (size_t)(len)); if (v == BAD) { r = -14; break; }
    switch (N) {
    case lx::NR_read: case lx::NR_write: case lx::NR_pread64: case lx::NR_pwrite64: {
        if (!c) { r = lx_call(h, N, (uint32_t)a, 0, 0, (uint32_t)d, (uint32_t)e); break; }
        OFF(o, b_, c);
        r = lx_call(h, N, (uint32_t)a, o, (uint32_t)c, (uint32_t)d, (uint32_t)e);
        break;
    }
    case lx::NR_readv: case lx::NR_writev: {
        if (c < 0 || c > 1024) { r = -22; break; }
        if (off(h, (const void *)b_, (size_t)c * sizeof(NIov)) == BAD || (b_ & 7)) { r = -14; break; }
        const NIov *v = (const NIov *)b_;
        long tot = 0;
        for (long i = 0; i < c; i++) {
            const NIov w = {((const volatile NIov *)v)[i].base, ((const volatile NIov *)v)[i].len};
            if (!w.len) continue;
            const uint32_t o = off(h, w.base, w.len);
            long k = o == BAD ? -14 : lx_call(h, N == lx::NR_readv ? lx::NR_read : lx::NR_write, (uint32_t)a, o, (uint32_t)w.len);
            if (k < 0) { if (!tot) tot = k; break; }
            tot += k;
            if ((size_t)k < w.len) break;
        }
        r = tot;
        break;
    }
    case lx::NR_openat: case lx::NR_faccessat: case lx::NR_faccessat2: case lx::NR_mkdirat: case lx::NR_unlinkat: case lx::NR_fchmodat:
    case lx::NR_fchownat: {
        OFF(p, b_, 1);
        r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, (uint32_t)d); break;
    }
    case lx::NR_utimensat64: r = 0; break;
    case lx::NR_chdir: { OFF(p, a, 1); r = lx_call(h, N, p); break; }
    case lx::NR_readlinkat: {
        OFF(p, b_, 1);
        r = lx_call(h, N, (uint32_t)a, p, 0, (uint32_t)d); break;   // never fills the buffer (no symlinks)
    }
    case lx::NR_renameat: case lx::NR_renameat2: {
        OFF(p, b_, 1);
        OFF(q, d, 1);
        r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, q, (uint32_t)e); break;
    }
    case lx::NR_statx: { OFF(p, b_, 1); OFF(o, e, 256); r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, (uint32_t)d, o); break; }
    case lx::NR_getdents64: { OFF(o, b_, c); r = lx_call(h, N, (uint32_t)a, o, (uint32_t)c); break; }
    case lx::NR_getcwd: { OFF(o, a, b_); r = lx_call(h, N, o, (uint32_t)b_); break; }
    case lx::NR_llseek: { OFF(o, d, 8); r = lx_call(h, N, (uint32_t)a, (uint32_t)b_, (uint32_t)c, o, (uint32_t)e); break; }
    case lx::NR_fcntl64: {
        uint32_t cmd = (uint32_t)b_;
        if ((cmd >= 5 && cmd <= 7) || (cmd >= 12 && cmd <= 14)) { OFF(o, c, 32); r = lx_call(h, N, (uint32_t)a, cmd, o); }   // struct flock
        else r = lx_call(h, N, (uint32_t)a, cmd, (uint32_t)c);
        break;
    }
    case lx::NR_brk: {
        uint32_t o = a ? (uint32_t)((uintptr_t)a - (uintptr_t)h.ram) : 0;
        if (a && ((uintptr_t)a < (uintptr_t)h.ram || (uintptr_t)a > (uintptr_t)h.ram + h.ram_size)) o = 0;
        int32_t k = lx_call(h, N, o);
        r = (long)(uintptr_t)(h.ram + (uint32_t)k);
        break;
    }
    case lx::NR_mmap2: {   // (addr, len, prot, flags, fd, pgoff)
        uint32_t ad = 0;
        if (a) {
            if ((uintptr_t)a < (uintptr_t)h.ram || (uintptr_t)a >= (uintptr_t)h.ram + h.ram_size) {
                if (d & 0x10) { r = -12; break; }
            } else ad = (uint32_t)((uintptr_t)a - (uintptr_t)h.ram);
        }
        if ((unsigned long)b_ > 0xffff0000ul) { r = -12; break; }
        int32_t k = lx_call(h, N, ad, (uint32_t)b_, (uint32_t)c, (uint32_t)d, (uint32_t)e, (uint32_t)f);
        r = k < 0 && k > -4096 ? (long)k : (long)(uintptr_t)(h.ram + (uint32_t)k);
        break;
    }
    case lx::NR_munmap: {
        if ((uintptr_t)a < (uintptr_t)h.ram || (uintptr_t)a >= (uintptr_t)h.ram + h.ram_size || (unsigned long)b_ > 0xfffffffful) { r = -22; break; }
        r = lx_call(h, N, (uint32_t)((uintptr_t)a - (uintptr_t)h.ram), (uint32_t)b_);
        break;
    }
    case lx::NR_clock_gettime64: case lx::NR_clock_getres64: {
        if (!b_) { r = 0; break; }
        OFF(o, b_, 16);
        r = lx_call(h, N, (uint32_t)a, o);
        break;
    }
    case lx::NR_getrandom: { OFF(o, a, b_); r = lx_call(h, N, o, (uint32_t)b_, (uint32_t)c); break; }
    case lx::NR_uname: {
        OFF(o, a, 390);
        r = lx_call(h, N, o);
        const char *m = "nvptx64";   // utsname.machine
        if (r >= 0) for (int k = 0; k < 65; k++) h.ram[o + 65 * 4 + k] = k < 7 ? m[k] : 0;
        break;
    }
    case lx::NR_prlimit64: {   // (pid, res, new, old)
        if (!d) { r = 0; break; }
        OFF(o, d, 16);
        r = lx_call(h, N, (uint32_t)a, (uint32_t)b_, 0, o);
        break;
    }
    case lx::NR_getrusage: case lx::NR_sysinfo: case lx::NR_rt_sigaction: case lx::NR_rt_sigprocmask: {     // zeros
        const long p = N == lx::NR_getrusage ? b_ : N == lx::NR_sysinfo ? a : c;
        const uint32_t len = N == lx::NR_getrusage ? 144 : N == lx::NR_sysinfo ? 112 : N == lx::NR_rt_sigaction ? 24 : 8;
        if (p) { OFF(o, p, len); for (uint32_t k = 0; k < len; k++) h.ram[o + k] = 0; }
        r = 0;
        break;
    }
    case lx::NR_sched_getaffinity: {
        if (b_ < 4 || !c) { r = -22; break; }
        const uint32_t len = (size_t)b_ < 128 ? (uint32_t)b_ : 128;
        OFF(o, c, len);
        for (uint32_t k = 0; k < len; k++) h.ram[o + k] = k == 0;
        r = 4;
        break;
    }
    case lx::NR_set_tid_address: r = 42; break;
    case lx::NR_mremap: r = -12; break;
    case lx::NR_ppoll64: r = (long)b_; break;
    default:
        // linux.h checks what it uses as an address: an offset in the RAM, the lower half of the program's address
        r = lx_call(h, N, (uint32_t)a, (uint32_t)b_, (uint32_t)c, (uint32_t)d, (uint32_t)e, (uint32_t)f);
        if (N == lx::NR_getpid || N == lx::NR_gettid) r = 42;
        break;
    }
    #undef OFF
    gcpu_ctl.sys_ns += gt_ns() - ts;
    return r;
}

extern "C" void __gcpu_crash(void) {
    if (gcpu_ctl.job) { __atomic_store_n(&gcpu_fault, 1u, __ATOMIC_RELEASE); thread_exit(); }
    gcpu_ctl.exit_code = 134; finish(3); thread_exit();
}
extern "C" void __gcpu_longjmp(void) { gcpu_ctl.exit_code = 134; finish(4); thread_exit(); }

// ------------------------------------------------------------------ fast memory-safe string/memory ops (checked once at entry)
static inline void win_check_range(const void *p, size_t n) {
    const uint64_t a = (uint64_t)p;
    if ((uint32_t)(a >> 32) != win_hi() || n > (1ull << 32) - (uint32_t)a) {
        gcpu_fault = 1;
        thread_exit();
    }
}
static inline size_t win_rem(const void *p) {
    const uint64_t a = (uint64_t)p;
    if ((uint32_t)(a >> 32) != win_hi()) {
        gcpu_fault = 1;
        thread_exit();
    }
    return (size_t)((1ull << 32) - (uint32_t)a);
}

extern "C" void *__gcpu_memcpy(void *dst_, const void *src_, size_t n) {
    if (!n) return dst_;
    win_check_range(dst_, n);
    win_check_range(src_, n);
    uint8_t *d = (uint8_t *)dst_;
    const uint8_t *s = (const uint8_t *)src_;
    if (n < 16) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
        return dst_;
    }
    size_t lead = (8u - ((uintptr_t)d & 7u)) & 7u;
    for (size_t i = 0; i < lead; i++) d[i] = s[i];
    d += lead; s += lead; n -= lead;
    const size_t srem = (uintptr_t)s & 7u;
    if (srem == 0) {
        if (n >= 32 && (((uintptr_t)d ^ (uintptr_t)s) & 15u) == 0) {
            if ((uintptr_t)d & 8u) { *(uint64_t *)d = *(const uint64_t *)s; d += 8; s += 8; n -= 8; }
            uint4v *d16 = (uint4v *)d; const uint4v *s16 = (const uint4v *)s;
            size_t q = n >> 4, i = 0;
            for (; i + 4 <= q; i += 4) {
                uint4v v0 = s16[i], v1 = s16[i + 1], v2 = s16[i + 2], v3 = s16[i + 3];
                d16[i] = v0; d16[i + 1] = v1; d16[i + 2] = v2; d16[i + 3] = v3;
            }
            for (; i < q; i++) d16[i] = s16[i];
            size_t done = q << 4; d += done; s += done; n -= done;
        }
        uint64_t *d8 = (uint64_t *)d; const uint64_t *s8 = (const uint64_t *)s;
        size_t q = n >> 3, i = 0;
        for (; i + 4 <= q; i += 4) {
            uint64_t v0 = s8[i], v1 = s8[i + 1], v2 = s8[i + 2], v3 = s8[i + 3];
            d8[i] = v0; d8[i + 1] = v1; d8[i + 2] = v2; d8[i + 3] = v3;
        }
        for (; i < q; i++) d8[i] = s8[i];
        size_t done = q << 3; d += done; s += done; n -= done;
    } else if (n >= 16) {
        // s - srem is aligned to 8 and within [w - NPY_WIN_MARGIN, w + 4 GiB)
        const uint64_t *s8 = (const uint64_t *)(s - srem);
        uint64_t *d8 = (uint64_t *)d;
        const unsigned shl = (unsigned)(srem * 8u), shr = 64u - shl;
        uint64_t cur = s8[0];
        size_t q = (n - 8u) >> 3, i = 0;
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
        size_t done = q << 3; d += done; s += done; n -= done;
    }
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst_;
}

extern "C" void *__gcpu_memmove(void *dst_, const void *src_, size_t n) {
    if (!n || dst_ == src_) return dst_;
    win_check_range(dst_, n);
    win_check_range(src_, n);
    uint8_t *d = (uint8_t *)dst_;
    const uint8_t *s = (const uint8_t *)src_;
    if (d < s || (uintptr_t)(d - s) >= n) return __gcpu_memcpy(dst_, src_, n);
    // Overlapping backward copy
    if (n >= 16 && (((uintptr_t)d ^ (uintptr_t)s) & 7u) == 0) {
        while (n && (((uintptr_t)(d + n)) & 7u)) { n--; d[n] = s[n]; }
        size_t q = n >> 3;
        uint64_t *d8 = (uint64_t *)d; const uint64_t *s8 = (const uint64_t *)s;
        for (size_t i = q; i-- > 0;) d8[i] = s8[i];
        n &= 7u;
    }
    while (n--) d[n] = s[n];
    return dst_;
}

extern "C" void *__gcpu_memset(void *dst_, int c, size_t n) {
    if (!n) return dst_;
    win_check_range(dst_, n);
    uint8_t *d = (uint8_t *)dst_;
    const uint8_t b = (uint8_t)c;
    if (n < 16) {
        for (size_t i = 0; i < n; i++) d[i] = b;
        return dst_;
    }
    size_t lead = (8u - ((uintptr_t)d & 7u)) & 7u;
    for (size_t i = 0; i < lead; i++) d[i] = b;
    d += lead; n -= lead;
    const uint32_t w32 = (uint32_t)b * 0x01010101u;
    const uint64_t w64 = ((uint64_t)w32 << 32) | w32;
    if (n >= 16) {
        if ((uintptr_t)d & 8u) { *(uint64_t *)d = w64; d += 8; n -= 8; }
        uint4v *d16 = (uint4v *)d;
        const uint4v v16{w32, w32, w32, w32};
        size_t q = n >> 4, i = 0;
        for (; i + 4 <= q; i += 4) { d16[i] = v16; d16[i + 1] = v16; d16[i + 2] = v16; d16[i + 3] = v16; }
        for (; i < q; i++) d16[i] = v16;
        size_t done = q << 4; d += done; n -= done;
    }
    while (n >= 8) { *(uint64_t *)d = w64; d += 8; n -= 8; }
    for (size_t i = 0; i < n; i++) d[i] = b;
    return dst_;
}

extern "C" int __gcpu_memcmp(const void *a_, const void *b_, size_t n) {
    if (!n) return 0;
    win_check_range(a_, n);
    win_check_range(b_, n);
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    if (n >= 16 && (((uintptr_t)a ^ (uintptr_t)b) & 7u) == 0) {
        size_t lead = (8u - ((uintptr_t)a & 7u)) & 7u;
        for (size_t i = 0; i < lead; i++) if (a[i] != b[i]) return (int)a[i] - (int)b[i];
        a += lead; b += lead; n -= lead;
        const uint64_t *a8 = (const uint64_t *)a, *b8 = (const uint64_t *)b;
        size_t q = n >> 3;
        for (size_t i = 0; i < q; i++) {
            if (a8[i] != b8[i]) {
                const uint8_t *pa = (const uint8_t *)(a8 + i), *pb = (const uint8_t *)(b8 + i);
                for (size_t k = 0; k < 8; k++) if (pa[k] != pb[k]) return (int)pa[k] - (int)pb[k];
            }
        }
        size_t done = q << 3; a += done; b += done; n -= done;
    }
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) return (int)a[i] - (int)b[i];
    return 0;
}

extern "C" void *__gcpu_memchr(const void *s_, int c, size_t n) {
    if (!n) return nullptr;
    win_check_range(s_, n);
    const uint8_t *s = (const uint8_t *)s_;
    const uint8_t b = (uint8_t)c;
    while (n && ((uintptr_t)s & 7u)) {
        if (*s == b) return (void *)s;
        s++; n--;
    }
    if (n >= 8) {
        const uint64_t mask = (uint64_t)b * 0x0101010101010101ull;
        const uint64_t *s8 = (const uint64_t *)s;
        size_t q = n >> 3;
        for (size_t i = 0; i < q; i++) {
            uint64_t x = s8[i] ^ mask;
            if ((x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull) {
                const uint8_t *p = (const uint8_t *)(s8 + i);
                for (size_t k = 0; k < 8; k++) if (p[k] == b) return (void *)(p + k);
            }
        }
        size_t done = q << 3; s += done; n -= done;
    }
    for (size_t i = 0; i < n; i++) if (s[i] == b) return (void *)(s + i);
    return nullptr;
}

extern "C" size_t __gcpu_strlen(const char *s_) {
    size_t rem = win_rem(s_);
    const uint8_t *s = (const uint8_t *)s_, *p = s;
    while (rem && ((uintptr_t)p & 7u)) {
        if (!*p) return (size_t)(p - s);
        p++; rem--;
    }
    while (rem >= 8) {
        uint64_t w = *(const uint64_t *)p;
        if ((w - 0x0101010101010101ull) & ~w & 0x8080808080808080ull) {
            for (size_t k = 0; k < 8; k++) if (!p[k]) return (size_t)(p + k - s);
        }
        p += 8; rem -= 8;
    }
    while (rem--) {
        if (!*p) return (size_t)(p - s);
        p++;
    }
    gcpu_fault = 1;
    thread_exit();
}

extern "C" int __gcpu_strcmp(const char *a_, const char *b_) {
    size_t ra = win_rem(a_), rb = win_rem(b_);
    size_t rem = ra < rb ? ra : rb;
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    if ((((uintptr_t)a ^ (uintptr_t)b) & 7u) == 0) {
        while (rem && ((uintptr_t)a & 7u)) {
            if (*a != *b || !*a) return (int)*a - (int)*b;
            a++; b++; rem--;
        }
        while (rem >= 8) {
            uint64_t wa = *(const uint64_t *)a, wb = *(const uint64_t *)b;
            if (wa != wb || ((wa - 0x0101010101010101ull) & ~wa & 0x8080808080808080ull)) {
                for (size_t k = 0; k < 8; k++) if (a[k] != b[k] || !a[k]) return (int)a[k] - (int)b[k];
            }
            a += 8; b += 8; rem -= 8;
        }
    }
    while (rem--) {
        if (*a != *b || !*a) return (int)*a - (int)*b;
        a++; b++;
    }
    gcpu_fault = 1;
    thread_exit();
}

extern "C" int __gcpu_strncmp(const char *a_, const char *b_, size_t n) {
    if (!n) return 0;
    size_t ra = win_rem(a_), rb = win_rem(b_);
    size_t lim = ra < rb ? ra : rb;
    const bool hit_end = n > lim;
    size_t rem = hit_end ? lim : n;
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    if (rem >= 16 && (((uintptr_t)a ^ (uintptr_t)b) & 7u) == 0) {
        while (rem && ((uintptr_t)a & 7u)) {
            if (*a != *b || !*a) return (int)*a - (int)*b;
            a++; b++; rem--;
        }
        while (rem >= 8) {
            uint64_t wa = *(const uint64_t *)a, wb = *(const uint64_t *)b;
            if (wa != wb || ((wa - 0x0101010101010101ull) & ~wa & 0x8080808080808080ull)) {
                for (size_t k = 0; k < 8; k++) if (a[k] != b[k] || !a[k]) return (int)a[k] - (int)b[k];
            }
            a += 8; b += 8; rem -= 8;
        }
    }
    while (rem--) {
        if (*a != *b || !*a) return (int)*a - (int)*b;
        a++; b++;
    }
    if (hit_end) { gcpu_fault = 1; thread_exit(); }
    return 0;
}

// ------------------------------------------------------------------ the kernel
// The program's variables: their initial values into the window, with its addresses. The heap starts behind them.
static void load_image() {
    NCtl &c = gcpu_ctl;
    uint64_t *d = (uint64_t *)(c.ram + NPY_DATA_OFF);
    for (uint32_t i = 0; i < gcpu_image_bytes / 8; i++) d[i] = gcpu_image[i];
    const uint32_t hi = win_hi();
    for (uint32_t i = 0; i < gcpu_rel_n; i++) ((uint32_t *)d)[gcpu_rel[i] / 4] = hi;
    c.brk = c.brk_lo = (gcpu_data_end + 4095) & ~4095u;
}
// The second thread of gcpu_entry, if the host starts two (npy_run --deadline): it ends a call whose time is up.
static void stop_call(NCtl &c) {
    __atomic_store_n(&c.killed, 1u, __ATOMIC_RELAXED);
    if (c.breaker) __atomic_store_n((uint32_t *)(c.ram + c.breaker), 1u, __ATOMIC_RELAXED);    // (CPython may clear it: again each time)
}
static void watch_entry() {
    NCtl &c = gcpu_ctl;
    while (!__atomic_load_n(&c.left, __ATOMIC_ACQUIRE) && !__atomic_load_n(&gcpu_fault, __ATOMIC_ACQUIRE) && !__atomic_load_n(&gcpu_stack_over, __ATOMIC_ACQUIRE)) {
        if (gt_ns() > __atomic_load_n(&c.deadline, __ATOMIC_ACQUIRE)) stop_call(c);
        asm volatile("nanosleep.u32 %0;" :: "r"(100000) : "memory");
    }
}
extern "C" [[clang::nvptx_kernel]] void gcpu_probe_sp(uint32_t *out) {
    if (__nvvm_read_ptx_sreg_tid_x() == 0) {
        uint32_t sp;
        asm volatile("stacksave.u32 %0;" : "=r"(sp));
        *out = sp;
    }
}
extern "C" [[clang::nvptx_kernel]] void gcpu_entry() {
    if (__nvvm_read_ptx_sreg_tid_x() != 0) { watch_entry(); return; }
    NCtl &c = gcpu_ctl;
    c.t0 = gt_ns();
    const uint32_t stop = stack_top();
    uint32_t sp; asm volatile("stacksave.u32 %0;" : "=r"(sp));
    if (sp > stop || sp < stop - 4096) { c.state = 5; c.left = 1; return; }      // another layout: the guards would not work
    if ((uint32_t)(uint64_t)c.ram || (uint32_t)((uint64_t)c.ram >> 32) != win_hi()) { c.state = 6; c.left = 1; return; }   // no window
    c.state = 0; c.nsys = 0; c.sys_ns = 0; c.killed = 0; gcpu_fault = 0; gcpu_stack_over = 0;
    if (c.op == 1) {
        load_image();
        dispatch(D_INIT_LIBC);
        dispatch(D_LIBC_START);
        c.ret = dispatch(D_MAIN_INIT);
        // Scrub freed mmap pages once at the end of INIT and tighten K_MLOW so the snapshot starts with
        // clean zeroed free pages (avoiding single-thread page zeroing on every subsequent CALL).
        if (c.ret == 0 && *(const uint32_t *)(c.kmem + lx::K_MAGIC) == lx::KMAGIC) {
            const uint32_t top = *(const uint32_t *)(c.kmem + lx::K_MTOP) / lx::PG;
            const uint32_t lo = *(const uint32_t *)(c.kmem + lx::K_MLOW) / lx::PG;
            uint32_t new_lo = top;
            const uint4v z{0, 0, 0, 0};
            for (uint32_t pg = lo; pg < top; pg++) {
                const uint32_t w = (pg >> 5) * 4, bit = 1u << (pg & 31);
                const uint32_t used = *(const uint32_t *)(c.kmem + lx::K_USED + w);
                if (used & bit) { if (pg < new_lo) new_lo = pg; continue; }
                const uint32_t dirty = *(const uint32_t *)(c.kmem + lx::K_DIRTY + w);
                if (dirty & bit) {
                    uint4v *p = (uint4v *)(c.ram + pg * lx::PG);
                    for (uint32_t k = 0; k < lx::PG / 16; k++) p[k] = z;
                    *(uint32_t *)(c.kmem + lx::K_DIRTY + w) = dirty & ~bit;
                }
            }
            *(uint32_t *)(c.kmem + lx::K_MLOW) = new_lo * lx::PG;
        }
    } else {
        c.ret = dispatch(D_MAIN_CALL);
    }
    dispatch(D_FFLUSH);
    c.exit_code = (uint32_t)c.ret;
    finish(1);
}

// ------------------------------------------------------------------ gcpu_serve: python3 for agentd (pyvm protocol)
// One module per pyvm job slot (sandbox/csrc/pyvm.h), with its own window: this slot's interpreter. The host (npyvm.cu)
// runs INIT once per module at boot and snapshots the RAM and the kernel area; gcpu_serve is a
// persistent kernel (a root node of the resident graph) that, for each job posted to its slot, restores the
// snapshot with the whole block, then one thread (the executor) runs the call. exit()/_exit()/a crash end the
// executor thread (PTX exit) after completing the job; the next thread of the block takes over for later calls.
// A watcher thread ends calls past their deadline: it sets CPython's eval_breaker, and the executor leaves at its next
// __gcpu_poll (between bytecodes, where CPython's C code looks for signals, at a system call).
#include "../src/pyvm_abi.h"

struct NSlot {
    PyCtl *c; uint32_t k, again;       // again: the host starts this kernel again when its threads are used up
    const uint8_t *snap_ram, *snap_kmem;
    uint32_t lo_end, hi_start;         // the snapshot's data is in [0, lo_end) and [hi_start, ram_size) (its brk / mmap low)
    uint32_t snap_brk, nexec;          // snapshot brk; thread index of the current executor
    uint64_t calls, restore_ns;
    // rendezvous of the block's threads (here, not in module globals: the restore rewrites those)
    uint32_t go, arrived, done, stop_all, pad2, dead;
};

static void job_done(uint32_t end) {
    PyJob *J = (PyJob *)gcpu_ctl.job;
    J->end = end; J->exit_code = gcpu_ctl.exit_code; J->cause = 0; J->tval = 0; J->pc = 0;
    J->icount = (gt_ns() - gcpu_ctl.t0) / 10;  // "instructions": 10 ns each, like linux.h's clock
    J->t_end = gt_ns();
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_store_n(&J->state, (uint32_t)PJ_DONE, __ATOMIC_RELEASE);
    gcpu_ctl.job = nullptr;
}

// The executor left by itself: its stack was used up, or it was about to touch memory that is not its own. Complete the call
// for it (on the watcher thread).
static void left(const char *m) {
    __atomic_store_n(&gcpu_stack_over, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&gcpu_fault, 0u, __ATOMIC_RELAXED);
    PyJob *J = (PyJob *)gcpu_ctl.job;
    if (J) {
        const int s = J->io.merged ? 0 : 1;
        for (uint32_t n = J->io.on[s]; *m && n < J->io.ocap; m++) { J->io.out[s][n++] = (uint8_t)*m; J->io.on[s] = n; }
        gcpu_ctl.exit_code = 139;
        gcpu_ctl.state = 3; gcpu_ctl.t1 = gt_ns();
        job_done(1 /* PY_EXITED */);
    }
    __atomic_store_n(&gcpu_ctl.exec_dead, 1u, __ATOMIC_RELEASE);
}

static inline void nsleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" :: "r"(ns) : "memory"); }
static inline uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
static inline bool stopping(const PyCtl *c) {
    return __atomic_load_n(&c->stop, __ATOMIC_RELAXED) || (c->stopp && __atomic_load_n(c->stopp, __ATOMIC_RELAXED));
}


extern "C" [[clang::nvptx_kernel]] void gcpu_serve(NSlot *S) {
    const uint32_t t = __nvvm_read_ptx_sreg_tid_x(), nt = __nvvm_read_ptx_sreg_ntid_x();
    PyCtl *c = S->c;
    PyJob *J = &c->jobs[S->k];
    NCtl &g = gcpu_ctl;
    // Rounds r = 1, 2, ...: when the last call has been collected, the executor (thread S->nexec) publishes go = r; every live
    // thread restores its share and counts itself in arrived; the executor waits for a job and runs it; done = r when the call
    // ended (dead = 1: the executor thread exited, the next thread is the executor from now on).
    for (uint32_t r = 1;; r++) {
        const uint32_t ex = ld_acq(&S->nexec);
        if (t < ex) return;                                // (former executors have exited already)
        if (ex >= nt - 1) {                                // the last thread: nobody would watch it, so it runs no calls
            if (S->again || t != ex) return;
            for (;;) {                                     // the slot is retired: answer, so that nobody waits for it
                if (stopping(c)) return;
                if (ld_acq(&J->state) == PJ_RUN) { g.job = J; g.exit_code = 139; g.t0 = gt_ns(); job_done(2 /* PY_FAULT */); }
                nsleep(100000);
            }
        }
        if (t == ex) {
            while (ld_acq(&J->state) == PJ_DONE) {         // its caller still reads what the call left in the RAM
                if (stopping(c)) { st_rel(&S->stop_all, 1); st_rel(&S->go, r); return; }
                nsleep(5000);
            }
            S->arrived = 0; S->dead = 0; g.exec_dead = 0; gcpu_fault = 0; gcpu_stack_over = 0;
            st_rel(&S->go, r);
        } else {
            while (ld_acq(&S->go) < r) nsleep(20000);
            if (ld_acq(&S->stop_all)) return;
        }
        // ---- restore the snapshot (threads ex .. nt-1), all of the RAM and the window's aliased margins: a broken program can have written anywhere in them
        const uint32_t me = t - ex, nw = nt - ex;
        const uint64_t tr = gt_ns();
        for (uint32_t i = me; i < lx::KSIZE / 16; i += nw) ((uint4v *)J->kmem)[i] = ((const uint4v *)S->snap_kmem)[i];
        for (uint32_t i = me; i < S->lo_end / 16; i += nw) ((uint4v *)J->ram)[i] = ((const uint4v *)S->snap_ram)[i];
        // Streaming zeroing (evict-first) so wiping 240+ MiB does not evict CPython's code and snapshot from the 40 MiB L2 cache
        for (uint32_t i = S->lo_end / 16 + me; i < S->hi_start / 16; i += nw)
            asm volatile("st.global.cs.v4.u32 [%0], {0, 0, 0, 0};" :: "l"(((uint4v *)J->ram) + i) : "memory");
        for (uint32_t i = S->hi_start / 16 + me; i < c->ram_size / 16; i += nw) ((uint4v *)J->ram)[i] = ((const uint4v *)S->snap_ram)[i];
        uint4v *mar = (uint4v *)(J->ram - NPY_WIN_MARGIN);
        for (uint32_t i = me; i < (uint32_t)(NPY_WIN_MARGIN / 16); i += nw)
            asm volatile("st.global.cs.v4.u32 [%0], {0, 0, 0, 0};" :: "l"(mar + i) : "memory");
        uint4v *big = (uint4v *)(J->ram + (NPY_WIN_BYTES - NPY_WIN_BIG));
        for (uint32_t i = me; i < (uint32_t)(NPY_WIN_BIG / 16); i += nw)
            asm volatile("st.global.cs.v4.u32 [%0], {0, 0, 0, 0};" :: "l"(big + i) : "memory");
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        __atomic_fetch_add(&S->arrived, 1u, __ATOMIC_ACQ_REL);
        if (t == ex) {
            while (ld_acq(&S->arrived) < nw) nsleep(500);
            S->restore_ns += gt_ns() - tr;
            while (ld_acq(&J->state) != PJ_RUN) {
                if (stopping(c)) { st_rel(&S->stop_all, 1); st_rel(&S->go, r + 1); st_rel(&S->done, r); return; }
                nsleep(5000);
            }
            J->state = PJ_BUSY; J->t_start = gt_ns(); J->pad = 1;
            // ---- run the call
            g.ram = J->ram; g.kmem = J->kmem; g.fs = c->fs; g.io = &J->io; g.hart = S->k; g.ram_size = c->ram_size;
            g.brk = S->snap_brk; g.op = 2; g.state = 0; g.nsys = 0; g.sys_ns = 0; g.t0 = gt_ns();
            const uint64_t budget = J->budget ? J->budget : c->budget;     // guest instructions at ~6 per us
            g.deadline = g.t0 + budget * 1000ull / 6ull;
            g.killed = 0;
            g.job = J;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            g.ret = dispatch(D_MAIN_CALL);
            dispatch(D_FFLUSH);
            g.exit_code = (uint32_t)g.ret;
            g.t1 = gt_ns();
            S->calls++;
            atomicAdd_u64(&c->calls, 1); atomicAdd_u64(&c->instr, (g.t1 - g.t0) / 10);
            atomicAdd_u64(&c->run_ns, g.t1 - J->t_start); atomicAdd_u64(&c->wait_ns, J->t_start - J->t_post);
            job_done(1 /* PY_EXITED */);
            st_rel(&S->done, r);
            continue;
        }
        // ---- the others: thread ex+1 watches the deadline; all wait for the end of the call
        while (ld_acq(&S->done) < r) {
            if (ld_acq(&g.exec_dead) == 1) {                  // the executor exited inside the call (exit / crash / kill)
                if (t == ex + 1) { S->dead = 1; st_rel(&S->nexec, ex + 1); st_rel(&S->done, r); }
                else nsleep(5000);
                continue;
            }
            if (t == ex + 1 && ld_acq(&gcpu_stack_over)) { left("python3: killed: stack overflow (a recursion is too deep for this GPU system)\n"); continue; }
            if (t == ex + 1 && ld_acq(&gcpu_fault)) { left("Segmentation fault (python3 touched memory that is not its own)\n"); continue; }
            if (t == ex + 1 && __atomic_load_n(&g.job, __ATOMIC_ACQUIRE) && (gt_ns() > __atomic_load_n(&g.deadline, __ATOMIC_ACQUIRE) || stopping(c))) {
                stop_call(g);
            }
            nsleep(t == ex + 1 ? 100000 : 400000);
        }
    }
}

// The only program code in this file: it is confined like the rest of the program (and cannot see gcpu_ctl).
extern "C" __attribute__((noinline)) int gcpu_dispatch(int op, char **envp, char *argv0) {
    switch (op) {
    case D_INIT_LIBC: __init_libc(envp, argv0); return 0;
    case D_MAIN_INIT: return gcpu_main_init();
    case D_MAIN_CALL: return gcpu_main_call();
    case D_FFLUSH: return fflush(nullptr);
    case D_LIBC_START: __libc_start_init(); return 0;
    }
    return -1;
}

