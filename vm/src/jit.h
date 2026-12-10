// rvvm JIT tier: translate a whole guest program to CUDA C, compile it with NVRTC, launch it.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "gpu_rt.h"
#include "vm.h"

namespace rv {
struct JitKernel {
    void* module = nullptr;    // CUmodule
    void* function = nullptr;  // CUfunction
    uint32_t prog = 0;
    uint32_t nblocks = 0;      // translated basic blocks
};
// Translate and compile all programs (in parallel, with an on-disk cubin cache) and load them.
std::vector<JitKernel> jit_build_all(const std::vector<Program*>& progs, const GpuOptions& o, uint32_t ram_size);
void jit_launch(const std::vector<JitKernel>& ks, DevBatch& d, const GpuOptions& o);
void jit_free(JitKernel& k);
// NVRTC-compile a translation (no GPU needed; uses the on-disk cache). Returns the cubin.
std::string jit_compile(const std::string& src, const std::string& arch, bool* cached);
std::string jit_source(const Program& p, uint32_t prog_index, const GpuOptions& o, uint32_t ram_size, uint32_t* nblocks);
}  // namespace rv
