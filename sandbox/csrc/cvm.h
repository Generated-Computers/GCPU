// cvm.h - C programs on the GPU for agentd: the protocol between agentd's workers (the GPU shell's cc / gcc /
// make recipes / ./program) and the cvm kernel (cvm.cu), a persistent kernel of the same resident graph.
//
// Each job runs one static riscv64 program (rvvm RV64IMAFD, vm/src/rv64.h; Linux system calls through
// vm/src/lx64.h + linux.h, CPython's layer) from scratch: the C compiler (tcc, pre-decoded from the read-only /usr
// image at boot) or an executable that a compile wrote into the agent's workspace. The guest reads /usr from the
// shared image, /workspace and /tmp from the agent's VFS; its writes go to its overlay, which the worker commits
// into the VFS when the job ends. No host code runs for any of it.
#pragma once
#include <stdint.h>
#include "../../vm/src/cvm_abi.h"

// host side (cvm.cu): AGENTD_CC_FS = the /usr image (RVFS). Returns the device pointer of the cvm::Ctl, or null
// (no C toolchain: the shell then answers "not available on this GPU system" for cc / gcc / make's compiles).
// Weak: a build of agentd without cvm.o links, and simply has no C toolchain (the pointers are null).
#define CVM_WEAK __attribute__((weak))
extern "C" CVM_WEAK void *cvm_prepare(uint32_t nslots, uint64_t budget);
extern "C" CVM_WEAK void *cvm_prepare_ex(uint32_t nslots, uint64_t budget, int oneshot);   // oneshot: tests
extern "C" CVM_WEAK int cvm_fold(void *graph);       // a root node of the resident graph
extern "C" CVM_WEAK int cvm_launch(void *stream);    // or a launch on its own stream
extern "C" CVM_WEAK int cvm_enabled();
extern "C" CVM_WEAK int cvm_set_stop(const uint32_t *dev_flag);
extern "C" CVM_WEAK void cvm_stop();
extern "C" CVM_WEAK int cvm_dump(char *out, int cap);
// agentd's host-visible mirror (AgdCtrl.cmon): per slot {u32 state, phase, pc, pad; u64 icount}, written every slice
extern "C" CVM_WEAK int cvm_set_mirror(void *dev_ptr, uint32_t stride, uint32_t nslots);   // debug: slot states, live guest pc / icount, last watchdog event
