/* GCPU nvptx64: cancellation points are plain system calls */
long __gcpu_syscall(long, long, long, long, long, long, long);
long __syscall_cp_asm(volatile int *c, long n, long a, long b, long cc, long d, long e, long f)
{
	(void)c;
	return __gcpu_syscall(n, a, b, cc, d, e, f);
}
/* labels of the cancellable-syscall asm on other archs (pthread_cancel.c compares a signal pc with them) */
__attribute__((visibility("hidden"))) const char __cp_begin[1], __cp_end[1], __cp_cancel[1];
__attribute__((visibility("hidden"))) const unsigned long _DYNAMIC[1];
/* no DNS on the GPU (res_msend.c needs VLAs and sockets) */
struct resolvconf;
int __res_msend_rc(int n, const unsigned char *const *q, const int *l, unsigned char *const *a, int *al, int as, const struct resolvconf *c) { return -1; }
int __res_msend(int n, const unsigned char *const *q, const int *l, unsigned char *const *a, int *al, int as) { return -1; }
