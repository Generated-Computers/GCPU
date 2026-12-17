// Fuzz the Linux layer (src/linux.h) on the host: random system calls with random arguments, under AddressSanitizer and
// UndefinedBehaviorSanitizer. On the GPU this code runs outside the memory protection of the native python3
// (native/sandbox_pass.cpp) and gets its arguments from a program that may be broken or hostile: whatever it is asked for,
// it may touch only the process RAM, its own kernel area and the files it was given.
//
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -o /tmp/fuzz_syscalls tests/fuzz_syscalls.cpp src/fs.cpp
// With FUZZ64=1 in the environment: the riscv64 calls (src/lx64.h), which serve the C programs that agents compile.
//
//   /tmp/fuzz_syscalls [CALLS] [SEED] [DIR for /usr] [DIR for /workspace]      (in vm/)
#include "../src/lx64.h"
#include "../src/vm.h"
#include <signal.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using namespace rv;

template <class W> struct Hart {
    W R[33];
    W pc;
    uint32_t ram_size, hart, brk, brk_lo, brk_hi, wpos, flags, exit_code;
    unsigned long long icount;
    uint8_t *ram, *kmem;
    const uint8_t *fs;
    lx::HartIO *io;
    void trace(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, int32_t) {}
    W &x(int i) { return R[i]; }
    uint8_t *p(uint32_t a) { if (a > ram_size) { fprintf(stderr, "address %#x is outside the RAM\n", a); abort(); } return ram + a; }
    uint32_t out_free() { return 0x7fffffffu; }
    void out_put(uint8_t) {}
    void out_commit() {}
};

static unsigned long long cur[7];
static void say() { fprintf(stderr, "the call: %llu(%#llx, %#llx, %#llx, %#llx, %#llx, %#llx)\n", cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6]); }
static int call(Hart<uint32_t> &h) { return lx::linux_syscall(h); }
static int call(Hart<uint64_t> &h) { return r64::linux_syscall64(h); }
extern "C" void __asan_on_error() { say(); }
static void slow(int) { say(); fprintf(stderr, "it does not end\n"); _exit(2); }

template <class W> int fuzz(int argc, char **argv) {
    using H = Hart<W>;
    signal(SIGALRM, slow); signal(SIGABRT, [](int) { say(); _exit(3); });
    const uint64_t calls = argc > 1 ? strtoull(argv[1], 0, 0) : 1000000, seed = argc > 2 ? strtoull(argv[2], 0, 0) : 1;
    const std::string usr = argc > 3 ? argv[3] : "src", wsd = argc > 4 ? argv[4] : "tests";
    std::vector<uint8_t> fs = build_fs({{"/usr", usr}}, "/", false);
    WsHost ws; build_ws(ws, wsd);
    const uint32_t RAM = 4u << 20, OUT = 1u << 16;
    const char *paths[] = {"/", "/usr", "/usr/linux.h", "linux.h", "/workspace", "/workspace/a", "/workspace/d", "/workspace/d/b", "/workspace/fuzz.py", "/tmp/x", "/tmp",
                           "..", ".", "", "/dev/null", "/dev/urandom", "/dev/gcpu-request", "/dev/stdout", "/proc/self/exe", "/usr/../workspace/./a", "a/b/c", "//x//", "/workspace/fuzz.py/x"};
    const uint32_t nums[] = {lx::NR_getcwd, lx::NR_dup, lx::NR_dup3, lx::NR_fcntl64, lx::NR_ioctl, lx::NR_mkdirat, lx::NR_unlinkat, lx::NR_renameat, lx::NR_ftruncate64, lx::NR_faccessat,
        lx::NR_chdir, lx::NR_fchdir, lx::NR_fchmod, lx::NR_fchmodat, lx::NR_fchownat, lx::NR_openat, lx::NR_openat, lx::NR_openat, lx::NR_openat, lx::NR_close, lx::NR_pipe2, lx::NR_getdents64, lx::NR_llseek, lx::NR_read, lx::NR_read,
        lx::NR_write, lx::NR_write, lx::NR_readv, lx::NR_writev, lx::NR_pread64, lx::NR_pwrite64, lx::NR_readlinkat, lx::NR_sync, lx::NR_fsync, lx::NR_fdatasync, lx::NR_set_tid_address,
        lx::NR_set_robust_list, lx::NR_sched_getaffinity, lx::NR_sched_yield, lx::NR_kill, lx::NR_tkill, lx::NR_tgkill, lx::NR_sigaltstack, lx::NR_rt_sigaction, lx::NR_rt_sigprocmask, lx::NR_setpgid,
        lx::NR_getpgid, lx::NR_setsid, lx::NR_uname, lx::NR_getrusage, lx::NR_umask, lx::NR_getpid, lx::NR_sysinfo, lx::NR_socket, lx::NR_brk, lx::NR_munmap, lx::NR_mremap, lx::NR_clone,
        lx::NR_execve, lx::NR_mmap2, lx::NR_mmap2, lx::NR_mprotect, lx::NR_msync, lx::NR_madvise, lx::NR_wait4, lx::NR_prlimit64, lx::NR_renameat2, lx::NR_getrandom, lx::NR_membarrier, lx::NR_statx,
        lx::NR_rseq, 80, 79, 113, 114, 73, 98, 163, 223, lx::NR_clock_gettime64, lx::NR_clock_getres64, lx::NR_clock_nanosleep64, lx::NR_utimensat64, lx::NR_ppoll64, lx::NR_futex64, lx::NR_faccessat2};
    std::mt19937_64 g(seed);
    uint64_t done = 0, ok = 0, ends = 0;
    while (done < calls) {                                     // one process: up to 3000 calls
        H h; memset((void *)&h, 0, sizeof h);
        h.ram = (uint8_t *)malloc(RAM); h.kmem = (uint8_t *)calloc(1, lx::KSIZE);
        memset(h.ram, 0, RAM);
        for (uint32_t i = 0; i < 30000; i++) { uint64_t v = g(); memcpy(h.ram + g() % (RAM - 8), &v, 8); }
        uint8_t *out0 = (uint8_t *)malloc(OUT), *out1 = (uint8_t *)malloc(OUT), *in = (uint8_t *)malloc(777), *req = (uint8_t *)calloc(1, 99);
        lx::HartIO io; memset(&io, 0, sizeof io);
        io.out[0] = out0; io.out[1] = out1; io.ocap = OUT; io.merged = g() % 2; io.ws = g() % 8 ? &ws.v : nullptr; io.seed = (uint32_t)g();
        if (g() % 4) { io.in = in; io.in_n = 777; memset(in, 'i', 777); }
        if (g() % 4) { io.req = req; io.req_n = 99; }
        h.ram_size = RAM; h.brk_lo = h.brk = 1u << 20; h.brk_hi = RAM - 65536; h.fs = fs.data(); h.io = &io;
        std::vector<uint32_t> ps;
        for (uint32_t a = 4096; const char *q : paths) { strcpy((char *)h.ram + a, q); ps.push_back(a); a += 64; }
        memset(h.ram + 8192, 'p', 5000); h.ram[8192] = '/'; h.ram[8192 + 5000] = 0; ps.push_back(8192);      // a long path
        for (int k = 0; k < 40; k++) h.ram[8192 + 100 * k] = '/';
        memset(h.ram + RAM - 10, 'e', 10); ps.push_back(RAM - 10);                                         // a path without an end
        uint32_t last = 0;
        auto arg = [&]() -> uint32_t {
            switch (g() % 14) {
            case 0: return (uint32_t)(g() % 12);                   // file descriptors, small numbers
            case 1: return (uint32_t)-100;                         // AT_FDCWD
            case 2: case 3: case 4: return ps[g() % ps.size()];
            case 5: return (uint32_t)(g() % RAM);
            case 6: return RAM - (uint32_t)(g() % 300);
            case 7: return RAM + (uint32_t)(g() % 3) - 1;
            case 8: return (uint32_t)g();
            case 9: return 0u - (uint32_t)(g() % 300);
            case 10: return 1u << (g() % 32);
            case 11: return (uint32_t)(g() % 0x10000) * 4096u;
            case 12: return last;
            default: return (uint32_t)(g() % 4096);
            }
        };
        for (int k = 0; k < 3000 && done < calls; k++, done++) {
            h.R[17] = g() % 50 ? nums[g() % (sizeof nums / 4)] : (uint32_t)(g() % 500);
            for (int r = 10; r < 16; r++) { h.R[r] = arg(); if (sizeof(W) == 8) h.R[r] = g() % 8 ? (W)(int64_t)(int32_t)h.R[r] : (W)(h.R[r] | g() << 32); }
            if ((h.R[17] == lx::NR_pwrite64 || h.R[17] == lx::NR_pread64) && g() % 4) h.R[14] = 0;
            if (h.R[17] == lx::NR_ftruncate64 && g() % 4) h.R[12] = 0;
            if ((h.R[17] == lx::NR_openat || h.R[17] == lx::NR_mkdirat || h.R[17] == lx::NR_renameat) && g() % 4) { h.R[10] = (W)-100; h.R[11] = ps[g() % ps.size()]; h.R[12] = g() % 2 ? 0x42 : h.R[12]; }
            if (h.R[17] == lx::NR_mmap2 && g() % 2) { h.R[10] = 0; h.R[12] = 3; h.R[13] = 0x22; h.R[14] = ~0u; h.R[15] = 0; h.R[11] %= RAM; }
            if ((h.R[17] == lx::NR_kill || h.R[17] == lx::NR_tkill || h.R[17] == lx::NR_tgkill) && g() % 100) h.R[11] = h.R[12] = 0;     // (a signal ends the process)
            h.icount += g() % 10000;
            cur[0] = h.R[17]; for (int r = 0; r < 6; r++) cur[1 + r] = h.R[10 + r];
            if (k % 16 == 0) alarm(5);
            if (call(h) == 1) { ends++; break; }
            last = (uint32_t)h.R[10];
            ok += (int32_t)last >= 0;
            if (h.brk < h.brk_lo || h.brk > h.brk_hi) { fprintf(stderr, "brk %#x is outside its range\n", h.brk); abort(); }
        }
        free(h.ram); free(h.kmem); free(out0); free(out1); free(in); free(req);
    }
    printf("%llu system calls, %llu without an error, %llu processes ended by one: no bad access\n", (unsigned long long)done, (unsigned long long)ok, (unsigned long long)ends);
    return 0;
}

int main(int argc, char **argv) { return getenv("FUZZ64") ? fuzz<uint64_t>(argc, argv) : fuzz<uint32_t>(argc, argv); }
