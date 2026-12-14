extern unsigned long __gcpu_tp;
static inline uintptr_t __get_tp() { return __gcpu_tp; }
#define MC_PC __gregs[0]
