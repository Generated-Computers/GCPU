/* GCPU nvptx64: no non-local jumps on the GPU. setjmp returns 0; longjmp ends the process (gcpu runtime). */
#include <setjmp.h>
void __gcpu_longjmp(void);
int setjmp(jmp_buf b) { (void)b; return 0; }
int _setjmp(jmp_buf b) { (void)b; return 0; }
int __setjmp(jmp_buf b) { (void)b; return 0; }
_Noreturn void longjmp(jmp_buf b, int v) { (void)b; (void)v; __gcpu_longjmp(); for (;;); }
_Noreturn void _longjmp(jmp_buf b, int v) { (void)b; (void)v; __gcpu_longjmp(); for (;;); }
