// npyvm_abi.h - the stack limits of the GPU-native python3, shared by its runtime (gcpu_rt.cpp) and the hosts that load it
// (sandbox/csrc/npyvm.cu, npyvm_mps.cu, npy_run.cpp). A thread that runs over its stack faults, and a fault ends every process
// that shares the GPU; so the program is told where the stack ends.
#pragma once
#include <stdint.h>

#define GCPU_STACK_TOP 0xFFFE00u       // local memory address where a thread's stack starts (sm_8x)

// the guards need 2 KiB below them: the frames of functions without a guard, and register saves
static constexpr uint32_t npy_stack_end(uint32_t bytes) { return GCPU_STACK_TOP - bytes + 2048u; }
// RecursionError: early enough for what may follow (the tokenizer, realpath and others need 17-20 KiB)
static constexpr uint32_t npy_stack_soft(uint32_t bytes) { return GCPU_STACK_TOP - bytes + (bytes >= (192u << 10) ? 48u << 10 : bytes / 6u); }

#ifdef __cuda_cuda_h__
// Tell a loaded program its stack size; before its first kernel. A program from before the guards has no such variables.
static inline void npy_set_stack(CUmodule m, size_t bytes) {
    CUdeviceptr p; size_t n;
    const uint32_t end = npy_stack_end((uint32_t)bytes), soft = npy_stack_soft((uint32_t)bytes);
    if (cuModuleGetGlobal(&p, &n, m, "gcpu_stack_end") == CUDA_SUCCESS) cuMemcpyHtoD(p, &end, 4);
    if (cuModuleGetGlobal(&p, &n, m, "gcpu_stack_soft") == CUDA_SUCCESS) cuMemcpyHtoD(p, &soft, 4);
}
#endif
