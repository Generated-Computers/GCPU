/* GCPU nvptx64: system calls are a call into the device runtime (gcpu_rt), which serves them with rvvm's Linux
 * layer on the agent's VFS. Numbers are riscv32's (time64); 64-bit arguments are passed as (lo, hi) pairs. */
#define __SYSCALL_LL_E(x) (long)(unsigned)((unsigned long long)(x)), (long)(unsigned)((unsigned long long)(x) >> 32)
#define __SYSCALL_LL_O(x) __SYSCALL_LL_E((x))
long __gcpu_syscall(long, long, long, long, long, long, long);
static inline long __syscall0(long n) { return __gcpu_syscall(n, 0, 0, 0, 0, 0, 0); }
static inline long __syscall1(long n, long a) { return __gcpu_syscall(n, a, 0, 0, 0, 0, 0); }
static inline long __syscall2(long n, long a, long b) { return __gcpu_syscall(n, a, b, 0, 0, 0, 0); }
static inline long __syscall3(long n, long a, long b, long c) { return __gcpu_syscall(n, a, b, c, 0, 0, 0); }
static inline long __syscall4(long n, long a, long b, long c, long d) { return __gcpu_syscall(n, a, b, c, d, 0, 0); }
static inline long __syscall5(long n, long a, long b, long c, long d, long e) { return __gcpu_syscall(n, a, b, c, d, e, 0); }
static inline long __syscall6(long n, long a, long b, long c, long d, long e, long f) { return __gcpu_syscall(n, a, b, c, d, e, f); }
#define IPC_64 0
