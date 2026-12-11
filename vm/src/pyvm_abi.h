// pyvm_abi.h - job slots of GCPU's python3-on-the-GPU (agentd <-> the pyvm kernel). Shared by agentd.cu, the
// built-in pyvm kernel (sandbox/csrc/pyvm.cu) and the JIT-compiled pyvm kernel (jit.cpp, NVRTC). See
// sandbox/csrc/pyvm.h for the protocol.
#pragma once
#include "linux.h"

enum : uint32_t { PJ_FREE = 0, PJ_SETUP = 1, PJ_RUN = 2, PJ_BUSY = 3, PJ_DONE = 4 };
// how a call ended
enum : uint32_t { PY_EXITED = 1, PY_FAULT = 2, PY_BUDGET = 3, PY_STOPPED = 4, PY_BREAK = 5 };

struct PyJob {
    uint32_t state, end;             // PJ_*, PY_*
    uint32_t exit_code, cause, tval, pc;
    uint64_t icount, budget;         // retired instructions of this call; its limit
    uint64_t t_post, t_start, t_end; // %globaltimer ns: posted, started by pyvm, done
    rv::lx::HartIO io;               // req / in / out point at the buffers below; ws at the agent's VFS
    uint8_t *ram, *kmem;             // the hart's memory (ram_size) and kernel area (ksize): the overlay lives here
    uint8_t *reqbuf, *inbuf, *obuf[2];
    uint32_t reqcap, incap, seq, pad;
};

struct PyCtl {
    uint32_t magic, nslots, ram_size, ksize, ocap, text_lo, nwords, stop;
    uint32_t pc, brk, brk_lo, brk_hi;
    uint32_t regs[32];
    uint64_t icount;                 // the snapshot's retired count (calls continue from it)
    uint64_t budget;                 // default per-call instruction budget
    const uint8_t *snap_ram;         // full RAM image of the zygote (ram_size bytes)
    const uint8_t *snap_kmem;        // its kernel area (ksize bytes)
    const rv::UOp *code;             // pre-decoded text (+1 SENTINEL)
    const uint8_t *fs;               // the read-only /usr image
    PyJob *jobs;                     // [nslots]
    const uint32_t *stopp;           // agentd's stop flag (the whole graph ends together)
    unsigned long long calls, instr, run_ns, wait_ns;   // statistics
    uint32_t seq;
};
#define PY_MAGIC     0x4d565950u      // 'PYVM' (in-process pyvm / npyvm)
#define PY_MPS_MAGIC 0x53504d50u      // 'PMPS' (MPS-isolated cross-process npyvm bridge)
