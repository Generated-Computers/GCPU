// cvm_abi.h - job slots of GCPU's C toolchain on the GPU (agentd <-> the cvm kernel, sandbox/csrc/cvm.cu).
// A job runs one static riscv64 program (rvvm RV64, lx64.h) to completion: either a system program of the
// read-only /usr image (the C compiler, pre-decoded at boot) or an executable from the agent's workspace.
// Slot states (acquire/release), as pyvm: FREE -> SETUP (a worker claimed it) -> RUN (posted) -> BUSY -> DONE -> FREE.
#pragma once
#include "lx64.h"

namespace rv {
namespace cvm {

enum : uint32_t { CJ_FREE = 0, CJ_SETUP = 1, CJ_RUN = 2, CJ_BUSY = 3, CJ_DONE = 4,
                  CJ_ABANDONED = 5 };   // the worker gave up at its wall-clock deadline: the kernel frees the slot when it sees it
// Watchdog: every job has a %globaltimer deadline (Job.deadline). The kernel checks it at every slice of the run
// loop (and before starting); the worker checks it (plus a grace period) while it waits for a slot or for the job,
// so a call ends with status 124 even if the hart never retires another instruction.
// how a job ended
enum : uint32_t { CE_EXITED = 1, CE_FAULT = 2, CE_BUDGET = 3, CE_STOPPED = 4, CE_BREAK = 5, CE_NOEXEC = 6, CE_TOOBIG = 7,
                  CE_TIMEOUT = 8 };
// where a job is (debug: Job.phase), and the last watchdog event (Ctl.wd)
enum : uint32_t { CP_IDLE = 0, CP_LOAD = 1, CP_RUN = 2, CP_SYSCALL = 3, CP_DONE = 4 };
enum : uint32_t { CVM_MAGIC = 0x4d564343u /* 'CCVM' */, CVM_NSYS = 4, CVM_STACK = 8u << 20 };

struct Sys {                       // a pre-decoded system program (from the /usr image)
    const uint8_t *elf; uint32_t len, lo, nw, pad;
    const r64::UOp *code;          // nw micro-ops for [lo, lo + 4 nw) (+1 SENTINEL)
};

struct Job {
    uint32_t state, end, exit_code, cause, tval, load_err;
    uint64_t pc, icount, budget;            // retired instructions of this job; its limit (0: the default)
    uint64_t t_post, t_start, t_end;        // %globaltimer ns
    lx::HartIO io;                          // in / out / ws (req unused)
    uint8_t *ram, *kmem;                    // ram_size and lx::KSIZE bytes
    r64::UOp *code; uint32_t code_cap;      // decode buffer for workspace programs (micro-ops)
    int32_t sys;                            // >= 0: system program index; -1: elf/elf_len
    const uint8_t *elf; uint32_t elf_len;   // the executable's bytes (workspace file)
    uint8_t *args; uint32_t args_cap;       // argv strings then environment strings, NUL-terminated
    uint32_t args_len, argc, envc, ncwd;
    char cwd[256];                          // absolute guest path
    uint8_t *inbuf, *obuf[2]; uint32_t incap, seq;
    uint32_t setup_us;                      // zero + load + decode, microseconds
    uint32_t phase;                         // CP_*: where the kernel is with this job (debug, volatile)
    uint64_t deadline;                      // %globaltimer ns: the job ends with CE_TIMEOUT after this (0: none)
    uint64_t live_pc, live_icount, live_ns; // refreshed by the kernel at every slice (debug: where a slow job is)
};

struct Ctl {
    uint32_t magic, nslots, ram_size, ocap, stop, nsys, oneshot, pad;
    uint64_t budget;                        // default per-job instruction budget
    const uint8_t *fs;                      // the read-only /usr image (RVFS)
    Job *jobs;                              // [nslots]
    const uint32_t *stopp;                  // agentd's stop flag
    Sys sys[CVM_NSYS];
    unsigned long long calls, instr, run_ns, wait_ns;
    uint8_t *mirror; uint32_t mirror_stride, mirror_n;   // host-visible slot states (agentd's AgdCtrl.cmon), or null
    uint64_t timeout_ns;                    // wall-clock limit per job (AGENTD_CC_TIMEOUT seconds; default 300 s)
    struct Watchdog {                       // the last call that hit the watchdog (debug)
        uint64_t count, t, pc, icount;
        uint32_t slot, state, phase, where;  // where: 1 kernel deadline, 2 worker gave up on the job, 3 no free slot
    } wd;
};

}  // namespace cvm
}  // namespace rv
