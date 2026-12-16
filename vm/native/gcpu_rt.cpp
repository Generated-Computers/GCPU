// gcpu_rt.cpp - device runtime of GCPU's native programs (CPython compiled for nvptx64, musl-nvptx64 libc).
//
// Compiled as freestanding C++ for nvptx64 (not CUDA mode) into LLVM bitcode and linked into the same module as
// the program and its libc. It provides:
//  * __gcpu_syscall: musl's system calls (riscv32 numbers), served by rvvm's Linux layer (vm/src/linux.h) on the
//    same state a pyvm guest has: the read-only /usr image, the agent's VRAM workspace (/workspace, /tmp), a
//    per-process overlay and kernel area, stdin / stdout / stderr buffers, the zygote request. linux.h addresses
//    "guest memory" with 32-bit offsets into the process RAM: pointers into that RAM (the heap: malloc gets its
//    memory from brk/mmap there) pass through as offsets; other pointers (the C stack in local memory, globals)
//    are bounced through a scratch window at the top of the RAM.
//  * gcpu_entry, the kernel: INIT starts libc and runs the program's init hook (CPython + the zygote); CALL runs
//    its call hook (one python3 command). Process exit ends the thread (PTX exit) after recording the code.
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
};
__attribute__((visibility("default"))) NCtl gcpu_ctl;
// anchors whose addresses locate the module's .data / .bss (the snapshot copies both sections whole)
__attribute__((visibility("default"))) uint64_t gcpu_anchor_data = 0x4743505544415441ull;
__attribute__((visibility("default"))) uint64_t gcpu_anchor_bss;

// The stack of a GPU thread grows down from GCPU_STACK_TOP in its local memory (sm_8x). The host sets the two limits from
// the stack size it gives the context (npyvm_abi.h); these values are for 64 KiB.
//   gcpu_stack_soft   below it, CPython raises RecursionError (pyport.h)
//   gcpu_stack_end    below it, the guard that break_cycles.py --stack-guard puts in every function sets gcpu_stack_over,
//                     and the thread leaves
extern const __attribute__((address_space(4), visibility("default"))) uint32_t gcpu_stack_soft = npy_stack_soft(64u << 10);
extern const __attribute__((address_space(4), visibility("default"))) uint32_t gcpu_stack_end = npy_stack_end(64u << 10);
__attribute__((visibility("default"))) uint32_t gcpu_stack_over;

int gcpu_main_init(void);   // the program's hooks (npy_glue.c)
void __gcpu_init_cycles(void);   // initialisers of globals on reference cycles (break_cycles.py)
int gcpu_main_call(void);
void __init_libc(char **envp, char *pn);
void __libc_start_init(void);
int fflush(void *);
}

struct uint4v { uint32_t x, y, z, w; } __attribute__((aligned(16)));
static inline void atomicAdd_u64(unsigned long long *p, uint64_t v) { __atomic_fetch_add(p, (unsigned long long)v, __ATOMIC_RELAXED); }
// The entry kernels reach the program only through gcpu_dispatch (one indirect call). (An attempt to hide the
// program from nvlink's stack-size analysis: it follows indirect calls to every address-taken function anyway;
// an explicit .calltargets list is lowered to compare-and-branch and traps on the real target.)
extern "C" int gcpu_dispatch(int op);
static int (*volatile p_dispatch)(int) = gcpu_dispatch;
static __attribute__((noinline)) int dispatch(int op) { return p_dispatch(op); }
enum { D_INIT_LIBC = 1, D_MAIN_INIT = 2, D_MAIN_CALL = 3, D_FFLUSH = 4, D_KILL = 5 };
static inline uint64_t gt_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
[[noreturn]] static inline void thread_exit() { asm volatile("exit;" ::: "memory"); __builtin_unreachable(); }

static void job_done(uint32_t end);   // gcpu_serve: complete the agentd job of the call in progress
static inline void finish(uint32_t st) {
    gcpu_ctl.state = st;
    gcpu_ctl.t1 = gt_ns();
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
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

enum : uint32_t { SCR = 64u << 10 };    // the bounce window: the top SCR bytes of the RAM (above the mmap region)

struct Bounce {
    NH &h;
    uint32_t base, used;
    Bounce(NH &hh) : h(hh), base(hh.ram_size - SCR), used(0) {}
    bool in_ram(const void *p, size_t n) const {
        uintptr_t a = (uintptr_t)p, r = (uintptr_t)h.ram;
        return a >= r && a + n <= r + (h.ram_size - SCR) && a + n >= a;
    }
    uint32_t off(const void *p) const { return (uint32_t)((uintptr_t)p - (uintptr_t)h.ram); }
    // an argument buffer of n bytes: its offset (in RAM) or a scratch copy (copy_in: with its contents)
    uint32_t buf(const void *p, size_t n, bool copy_in) {
        if (!p) return 0;
        if (in_ram(p, n)) return off(p);
        n = (n + 7) & ~(size_t)7;
        if (used + n > SCR) return 0xffffffffu;
        uint32_t o = base + used;
        used += (uint32_t)n;
        if (copy_in) __builtin_memcpy(h.ram + o, p, n);
        return o;
    }
    uint32_t str(const char *s) {
        if (!s) return 0;
        size_t n = 0;
        while (s[n]) n++;
        if (in_ram(s, n + 1)) return off(s);
        if (used + n + 1 > SCR) return 0xffffffffu;
        uint32_t o = base + used;
        __builtin_memcpy(h.ram + o, s, n + 1);
        used += (uint32_t)((n + 8) & ~(size_t)7);
        return o;
    }
    void back(void *p, uint32_t o, size_t n) {   // copy a scratch buffer back to its owner
        if (p && o >= base && n) __builtin_memcpy(p, h.ram + o, n);
    }
};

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

#define EFAULT_ (-14)
#define CHK(o) do { if ((o) == 0xffffffffu) return EFAULT_; } while (0)

static long sys_rw(NH &h, uint32_t n, long fd, void *buf, size_t len, bool pos, uint64_t at) {
    Bounce b(h);
    const bool rd = n == lx::NR_read || n == lx::NR_pread64;
    if (b.in_ram(buf, len) || !len) {
        uint32_t o = len ? b.off(buf) : 0;
        return pos ? lx_call(h, n, (uint32_t)fd, o, (uint32_t)len, (uint32_t)at, (uint32_t)(at >> 32))
                   : lx_call(h, n, (uint32_t)fd, o, (uint32_t)len);
    }
    long tot = 0;
    while ((size_t)tot < len) {
        uint32_t m = (uint32_t)((len - tot) < SCR ? (len - tot) : SCR);
        if (!rd) __builtin_memcpy(h.ram + b.base, (const uint8_t *)buf + tot, m);
        uint64_t p = at + tot;
        int32_t r = pos ? lx_call(h, n, (uint32_t)fd, b.base, m, (uint32_t)p, (uint32_t)(p >> 32))
                        : lx_call(h, n, (uint32_t)fd, b.base, m);
        if (r < 0) return tot ? tot : r;
        if (rd) __builtin_memcpy((uint8_t *)buf + tot, h.ram + b.base, (size_t)r);
        tot += r;
        if ((uint32_t)r < m) break;
    }
    return tot;
}

struct NIov { void *base; size_t len; };

extern "C" long __gcpu_syscall(long n, long a, long b_, long c, long d, long e, long f) {
    uint64_t ts = gt_ns();
    NH h;
    nh_load(h);
    Bounce b(h);
    long r;
    const uint32_t N = (uint32_t)n;
    gcpu_ctl.nsys++;
    switch (N) {
    case lx::NR_read: case lx::NR_write:
        r = sys_rw(h, N, a, (void *)b_, (size_t)c, false, 0); break;
    case lx::NR_pread64: case lx::NR_pwrite64:
        r = sys_rw(h, N, a, (void *)b_, (size_t)c, true, (uint64_t)(uint32_t)d | ((uint64_t)(uint32_t)e << 32)); break;
    case lx::NR_readv: case lx::NR_writev: {
        const NIov *v = (const NIov *)b_;
        long tot = 0;
        r = 0;
        for (long i = 0; i < c; i++) {
            if (!v[i].len) continue;
            long k = sys_rw(h, N == lx::NR_readv ? lx::NR_read : lx::NR_write, a, v[i].base, v[i].len, false, 0);
            if (k < 0) { if (!tot) tot = k; break; }
            tot += k;
            if ((size_t)k < v[i].len) break;
        }
        r = tot;
        break;
    }
    case lx::NR_openat: { uint32_t p = b.str((const char *)b_); CHK(p); r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, (uint32_t)d); break; }
    case lx::NR_faccessat: case lx::NR_faccessat2: case lx::NR_mkdirat: case lx::NR_unlinkat: case lx::NR_fchmodat:
    case lx::NR_fchownat: {
        uint32_t p = b.str((const char *)b_); CHK(p);
        r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, (uint32_t)d); break;
    }
    case lx::NR_utimensat64: r = 0; break;
    case lx::NR_chdir: { uint32_t p = b.str((const char *)a); CHK(p); r = lx_call(h, N, p); break; }
    case lx::NR_readlinkat: {
        uint32_t p = b.str((const char *)b_); CHK(p);
        r = lx_call(h, N, (uint32_t)a, p, 0, (uint32_t)d); break;   // never fills the buffer (no symlinks)
    }
    case lx::NR_renameat: case lx::NR_renameat2: {
        uint32_t p = b.str((const char *)b_); CHK(p);
        uint32_t q = b.str((const char *)d); CHK(q);
        r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, q, (uint32_t)e); break;
    }
    case lx::NR_statx: {   // (dirfd, path, flags, mask, buf[256])
        uint32_t p = b.str((const char *)b_); CHK(p);
        uint32_t o = b.buf((void *)e, 256, false); CHK(o);
        r = lx_call(h, N, (uint32_t)a, p, (uint32_t)c, (uint32_t)d, o);
        if (r >= 0) b.back((void *)e, o, 256);
        break;
    }
    case lx::NR_getdents64: {
        size_t cap = (size_t)c < SCR - 64 ? (size_t)c : SCR - 64;
        uint32_t o = b.buf((void *)b_, cap, false); CHK(o);
        r = lx_call(h, N, (uint32_t)a, o, (uint32_t)cap);
        if (r > 0) b.back((void *)b_, o, (size_t)r);
        break;
    }
    case lx::NR_getcwd: {
        size_t cap = (size_t)b_ < 4096 ? (size_t)b_ : 4096;
        uint32_t o = b.buf((void *)a, cap, false); CHK(o);
        r = lx_call(h, N, o, (uint32_t)cap);
        if (r > 0) b.back((void *)a, o, (size_t)r);
        break;
    }
    case lx::NR_llseek: {   // (fd, hi, lo, &result, whence)
        uint32_t o = b.buf((void *)d, 8, false); CHK(o);
        r = lx_call(h, N, (uint32_t)a, (uint32_t)b_, (uint32_t)c, o, (uint32_t)e);
        if (r >= 0) b.back((void *)d, o, 8);
        break;
    }
    case lx::NR_fcntl64: {
        uint32_t cmd = (uint32_t)b_;
        if ((cmd >= 5 && cmd <= 7) || (cmd >= 12 && cmd <= 14)) {   // record locks: struct flock (same layout)
            uint32_t o = b.buf((void *)c, 32, true); CHK(o);
            r = lx_call(h, N, (uint32_t)a, cmd, o);
            if (r >= 0) b.back((void *)c, o, 32);
        } else r = lx_call(h, N, (uint32_t)a, cmd, (uint32_t)c);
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
        if ((uintptr_t)a < (uintptr_t)h.ram || (uintptr_t)a >= (uintptr_t)h.ram + h.ram_size) { r = -22; break; }
        r = lx_call(h, N, (uint32_t)((uintptr_t)a - (uintptr_t)h.ram), (uint32_t)b_);
        break;
    }
    case lx::NR_clock_gettime64: case lx::NR_clock_getres64: {
        if (!b_) { r = 0; break; }
        uint32_t o = b.buf((void *)b_, 16, false); CHK(o);
        r = lx_call(h, N, (uint32_t)a, o);
        if (r >= 0) b.back((void *)b_, o, 16);
        break;
    }
    case lx::NR_getrandom: {
        size_t len = (size_t)b_, done = 0;
        while (done < len) {
            uint32_t m = (uint32_t)((len - done) < 4096 ? (len - done) : 4096);
            int32_t k = lx_call(h, N, b.base, m, (uint32_t)c);
            if (k < 0) { r = k; goto out; }
            __builtin_memcpy((uint8_t *)a + done, h.ram + b.base, (size_t)k);
            done += (size_t)k;
        }
        r = (long)len;
        break;
    }
    case lx::NR_uname: {
        uint32_t o = b.buf((void *)a, 390, false); CHK(o);
        r = lx_call(h, N, o);
        if (r >= 0) {
            b.back((void *)a, o, 390);
            const char *m = "nvptx64";   // utsname.machine
            char *u = (char *)a + 65 * 4;
            for (int k = 0; k < 65; k++) u[k] = k < 7 ? m[k] : 0;
        }
        break;
    }
    case lx::NR_prlimit64: {   // (pid, res, new, old)
        if (!d) { r = 0; break; }
        uint32_t o = b.buf((void *)d, 16, false); CHK(o);
        r = lx_call(h, N, (uint32_t)a, (uint32_t)b_, 0, o);
        if (r >= 0) b.back((void *)d, o, 16);
        break;
    }
    case lx::NR_getrusage: if (b_) __builtin_memset((void *)b_, 0, 144); r = 0; break;
    case lx::NR_sysinfo: if (a) __builtin_memset((void *)a, 0, 112); r = 0; break;
    case lx::NR_rt_sigaction: if (c) __builtin_memset((void *)c, 0, 24); r = 0; break;
    case lx::NR_rt_sigprocmask: if (c) __builtin_memset((void *)c, 0, 8); r = 0; break;
    case lx::NR_sched_getaffinity: {
        if (b_ < 4 || !c) { r = -22; break; }
        __builtin_memset((void *)c, 0, (size_t)b_ < 128 ? (size_t)b_ : 128);
        *(uint32_t *)c = 1; r = 4;
        break;
    }
    case lx::NR_set_tid_address: r = 42; break;
    case lx::NR_mremap: r = -12; break;
    case lx::NR_ppoll64: r = (long)b_; break;
    default:
        // no pointer arguments (or none linux.h looks at)
        r = lx_call(h, N, (uint32_t)a, (uint32_t)b_, (uint32_t)c, (uint32_t)d, (uint32_t)e, (uint32_t)f);
        if (N == lx::NR_getpid || N == lx::NR_gettid) r = 42;
        break;
    }
out:
    gcpu_ctl.sys_ns += gt_ns() - ts;
    return r;
}

extern "C" void __gcpu_crash(void) { gcpu_ctl.exit_code = 134; finish(3); thread_exit(); }
extern "C" void __gcpu_longjmp(void) { gcpu_ctl.exit_code = 134; finish(4); thread_exit(); }

// ------------------------------------------------------------------ the kernel
extern "C" [[clang::nvptx_kernel]] void gcpu_entry() {
    if (__nvvm_read_ptx_sreg_tid_x() != 0 || __nvvm_read_ptx_sreg_ctaid_x() != 0) return;
    NCtl &c = gcpu_ctl;
    c.t0 = gt_ns();
    uint32_t sp; asm volatile("stacksave.u32 %0;" : "=r"(sp));
    if (sp > GCPU_STACK_TOP || sp < GCPU_STACK_TOP - 4096) { c.state = 5; return; }      // another layout: the guards would not work
    c.state = 0; c.nsys = 0; c.sys_ns = 0;
    if (c.op == 1) {
        __gcpu_init_cycles();
        dispatch(D_INIT_LIBC);
        __libc_start_init();
        c.ret = dispatch(D_MAIN_INIT);
    } else {
        c.ret = dispatch(D_MAIN_CALL);
    }
    dispatch(D_FFLUSH);
    c.exit_code = (uint32_t)c.ret;
    finish(1);
}

// ------------------------------------------------------------------ gcpu_serve: python3 for agentd (pyvm protocol)
// One module per pyvm job slot (sandbox/csrc/pyvm.h): its globals are this slot's interpreter. The host (npyvm.cu)
// runs INIT once per module at boot and snapshots the writable globals, the RAM and the kernel area; gcpu_serve is a
// persistent kernel (a root node of the resident graph) that, for each job posted to its slot, restores the
// snapshot with the whole block, then one thread (the executor) runs the call. exit()/_exit()/a crash end the
// executor thread (PTX exit) after completing the job; the next thread of the block takes over for later calls.
// A watcher thread ends calls past their deadline through Py_AddPendingCall (runs on the executor at the next
// eval-breaker check: pure-Python loops stop; long C loops only at their next system call).
#include "../src/pyvm_abi.h"
extern "C" int Py_AddPendingCall(int (*func)(void *), void *arg);

struct NSlot {
    PyCtl *c; uint32_t k, ntab;
    const uint64_t *tab;               // ntab x (dst, src, bytes): writable globals (not gcpu_ctl) <- their snapshot
    const uint8_t *snap_ram, *snap_kmem;
    uint32_t lo_end, hi_start;         // RAM restored: [0, lo_end) and [hi_start, ram_size) (snapshot brk / mmap low)
    uint32_t snap_brk, nexec;          // snapshot brk; thread index of the current executor
    uint64_t calls, restore_ns;
    // rendezvous of the block's threads (here, not in module globals: the restore rewrites those)
    uint32_t go, arrived, done, stop_all, call_brk, dead;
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

// The executor left because its stack was used up: complete the call for it (on the watcher thread).
static void stack_over() {
    __atomic_store_n(&gcpu_stack_over, 0u, __ATOMIC_RELAXED);
    PyJob *J = (PyJob *)gcpu_ctl.job;
    if (J) {
        const char *m = "python3: killed: stack overflow (a recursion is too deep for this GPU system)\n";
        const int s = J->io.merged ? 0 : 1;
        for (uint32_t n = J->io.on[s]; *m && n < J->io.ocap; m++) { J->io.out[s][n++] = (uint8_t)*m; J->io.on[s] = n; }
        gcpu_ctl.exit_code = 139;
        gcpu_ctl.state = 3; gcpu_ctl.t1 = gt_ns();
        job_done(1 /* PY_EXITED */);
    }
    __atomic_store_n(&gcpu_ctl.exec_dead, 1u, __ATOMIC_RELEASE);
}

static int kill_call(void *) {   // pending call on the executor: the call is over its deadline
    gcpu_ctl.killed = 1;
    gcpu_ctl.exit_code = 137;
    finish(2);
    thread_exit();
}

static inline void nsleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" :: "r"(ns)); }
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
    // Rounds r = 1, 2, ...: the executor (thread S->nexec) waits for a job and publishes go = r; every live thread
    // restores its share and counts itself in arrived; the executor runs the call; done = r when the call ended
    // (dead = 1: the executor thread exited, the next thread is the executor from now on).
    for (uint32_t r = 1;; r++) {
        const uint32_t ex = ld_acq(&S->nexec);
        if (t < ex) return;                                // (former executors have exited already)
        if (ex >= nt) return;                              // all threads used up: the slot is retired
        if (t == ex) {
            while (ld_acq(&J->state) != PJ_RUN) {
                if (stopping(c)) { st_rel(&S->stop_all, 1); st_rel(&S->go, r); return; }
                nsleep(20000);
            }
            J->state = PJ_BUSY; J->t_start = gt_ns();
            S->call_brk = g.brk; S->arrived = 0; S->dead = 0;
            st_rel(&S->go, r);
        } else {
            while (ld_acq(&S->go) < r) nsleep(20000);
            if (ld_acq(&S->stop_all)) return;
        }
        // ---- restore the snapshot (threads ex .. nt-1)
        const uint32_t me = t - ex, nw = nt - ex;
        const uint64_t tr = gt_ns();
        uint32_t *kd = (uint32_t *)(J->kmem + lx::K_DIRTY);
        const uint32_t *sd = (const uint32_t *)(S->snap_kmem + lx::K_DIRTY);
        for (uint32_t i = me; i < 4096; i += nw) kd[i] |= sd[i];   // pages the call dirtied stay dirty: zeroed when reused
        for (uint32_t i = me; i < lx::KSIZE / 16; i += nw) {
            const uint32_t o = i * 16;
            if (o >= lx::K_DIRTY && o < lx::K_DIRTY + 16384) continue;
            ((uint4v *)J->kmem)[i] = ((const uint4v *)S->snap_kmem)[i];
        }
        for (uint32_t i = me; i < S->lo_end / 16; i += nw) ((uint4v *)J->ram)[i] = ((const uint4v *)S->snap_ram)[i];
        for (uint32_t i = S->hi_start / 16 + me; i < c->ram_size / 16; i += nw) ((uint4v *)J->ram)[i] = ((const uint4v *)S->snap_ram)[i];
        const uint32_t cb = S->call_brk;
        if (cb > S->lo_end) for (uint32_t i = S->lo_end / 16 + me; i < (cb + 15) / 16; i += nw) ((uint4v *)J->ram)[i] = uint4v{0, 0, 0, 0};
        for (uint32_t e = me; e < S->ntab; e += nw) {
            uint64_t *d = (uint64_t *)S->tab[3 * e]; const uint64_t *s = (const uint64_t *)S->tab[3 * e + 1];
            const uint64_t n = S->tab[3 * e + 2];
            if (!((uintptr_t)d & 7) && !((uintptr_t)s & 7) && !(n & 7)) for (uint64_t b = 0; b < n / 8; b++) d[b] = s[b];
            else for (uint64_t b = 0; b < n; b++) ((uint8_t *)d)[b] = ((const uint8_t *)s)[b];
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        __atomic_fetch_add(&S->arrived, 1u, __ATOMIC_ACQ_REL);
        if (t == ex) {
            while (ld_acq(&S->arrived) < nw) nsleep(500);
            S->restore_ns += gt_ns() - tr;
            J->pad = (uint32_t)((gt_ns() - J->t_start) / 1000);
            // ---- run the call
            g.ram = J->ram; g.kmem = J->kmem; g.fs = c->fs; g.io = &J->io; g.hart = S->k; g.ram_size = c->ram_size;
            g.brk = S->snap_brk; g.op = 2; g.state = 0; g.nsys = 0; g.sys_ns = 0; g.t0 = gt_ns();
            const uint64_t budget = J->budget ? J->budget : c->budget;     // guest instructions at ~6 per us
            g.deadline = g.t0 + budget * 1000ull / 6ull;
            g.killed = 0; g.exec_dead = 0;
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
                continue;
            }
            if (t == ex + 1 && ld_acq(&gcpu_stack_over)) { stack_over(); continue; }
            if (t == ex + 1 && !g.killed && g.job && (gt_ns() > g.deadline || stopping(c))) {
                g.killed = 1;
                dispatch(D_KILL);
            }
            nsleep(t == ex + 1 ? 100000 : 400000);
        }
    }
}

extern "C" __attribute__((noinline)) int gcpu_dispatch(int op) {
    switch (op) {
    case D_INIT_LIBC: __init_libc(gcpu_ctl.envp, gcpu_ctl.argv0); return 0;
    case D_MAIN_INIT: return gcpu_main_init();
    case D_MAIN_CALL: return gcpu_main_call();
    case D_FFLUSH: return fflush(nullptr);
    case D_KILL: return Py_AddPendingCall(kill_call, nullptr);
    }
    return -1;
}

