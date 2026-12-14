#include <setjmp.h>
int sigsetjmp(sigjmp_buf b, int s) { (void)b; (void)s; return 0; }
int __sigsetjmp(sigjmp_buf b, int s) { (void)b; (void)s; return 0; }
