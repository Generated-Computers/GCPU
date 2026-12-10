// sbx_cc_hooks.h - include before the GPU shell (sbx_agent.h / sbx_sh_exec.h): routes the shell's C toolchain
// programs (cc, gcc, ar, ... and workspace executables) to sbx_cc.h, which is included after the shell.
#pragma once
struct SbxSh; struct SbxArg; struct SbxIO;
__device__ __noinline__ int sbx_cc_run(SbxSh *S, int argc, SbxArg *av, SbxIO *io);    // noinline: off the shell's frames
__device__ __noinline__ int sbx_cc_exec(SbxSh *S, int idx, int argc, SbxArg *av, SbxIO *io);
#define SBX_CC_RUN(S, argc, av, io) sbx_cc_run(S, argc, av, io)
#define SBX_CC_EXEC(S, idx, argc, av, io) sbx_cc_exec(S, idx, argc, av, io)
