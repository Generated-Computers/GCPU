#include "sbx_sh_exec.h"
__global__ void k_sh(SbxSh *S, SbxCtx *C, const uint8_t *cmd, uint32_t n, int *st) { S->C = C; *st = sbx_sh_run(S, cmd, n); }
__global__ void k_grep(SbxCtx *C, const uint8_t *p, uint32_t n, int *st) { *st = sbx_tool_grep(C, p, n, p, 0, p, 0); }
