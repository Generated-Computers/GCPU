/* GCPU nvptx64: one thread, its thread pointer in a global */
unsigned long __gcpu_tp;
int __set_thread_area(void *p) { __gcpu_tp = (unsigned long)p; return 0; }
