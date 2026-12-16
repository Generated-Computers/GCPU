// pyvm.h - python3 on the GPU for agentd: the protocol between agentd's workers (the GPU shell's `python3`
// program) and the pyvm kernel (pyvm.cu), a persistent kernel of the same resident graph.
//
// Each python3 call is a fork of a zygote snapshot (vm/guests/python/_gcpu_zygote.py, built with
// `rvvm run --snapshot`): CPython 3.12 for riscv32, started, with unittest & co. imported, parked on its read of
// /dev/gcpu-request. A call copies the snapshot's RAM and kernel area into a free job slot, hands the request
// (cwd, argv, environment), stdin and the agent's workspace (sbx_vfs) to the slot, and the pyvm kernel resumes
// the hart there with rvvm's interpreter (vm/src/exec.h + linux.h). The guest reads /usr from the shared
// read-only image, /workspace and /tmp from the agent's VFS; its writes go to its overlay, which the worker
// commits into the VFS when the call ends. No host code runs for any of it.
//
// Job slot states (acquire/release): FREE -> SETUP (a worker claimed it) -> RUN (posted) -> BUSY (pyvm) -> DONE
// (pyvm) -> FREE (the worker, after reading the results).
#pragma once
#include <stdint.h>
#include "../../vm/src/pyvm_abi.h"

// host side (pyvm.cu): load the snapshot (AGENTD_PYTHON=path of python.snap) and carve the job slots. With
// AGENTD_PY_CUBIN (a JIT translation of the hot code, `rvvm jitc --pyvm`), its pyvm_kernel replaces the built-in
// interpreter kernel.
// Returns the device pointer of the PyCtl (or null: python3 is not installed; the shell then declines python3).
extern "C" void *pyvm_prepare(uint32_t nslots, uint64_t budget);
extern "C" int pyvm_fold(void *graph);       // a root node of the resident graph
extern "C" int pyvm_launch(void *stream);    // or a launch on its own stream
extern "C" int pyvm_enabled();
extern "C" __attribute__((weak)) size_t pyvm_stack_bytes();   // stack per thread that its kernels need in this context (0: none)
extern "C" int pyvm_set_stop(const uint32_t *dev_flag);
