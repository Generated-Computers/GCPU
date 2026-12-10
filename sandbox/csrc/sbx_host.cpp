// Host build of the GPU workspace + tools + shell (same code as the device build) behind a C API, for
// differential tests from Python (ctypes) against real bash/coreutils in the jail and against traces.
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <stdio.h>
#include "sbx_sh_exec.h"

struct Ws {
    SbxVfs V;
    SbxArena A;
    SbxRe *re;
    int32_t *re_scratch;
    SbxBuf out;
};

extern "C" void *sbx_ws_new(uint32_t ino_cap, uint64_t data_cap, uint64_t arena_cap) {
    Ws *w = (Ws *)calloc(1, sizeof(Ws));
    w->V.ino_cap = ino_cap; w->V.ino = (SbxInode *)calloc(ino_cap, sizeof(SbxInode));
    w->V.hcap = 1; while (w->V.hcap < 2 * ino_cap) w->V.hcap *= 2;
    w->V.htab = (uint32_t *)calloc(w->V.hcap, 4);
    w->V.paths_cap = ino_cap * 128; w->V.paths = (uint8_t *)malloc(w->V.paths_cap);
    w->V.data_cap = data_cap; w->V.data = (uint8_t *)malloc(data_cap);
    w->A.cap = arena_cap; w->A.p = (uint8_t *)malloc(arena_cap + SBX_ARENA_RESERVE);
    w->re = (SbxRe *)calloc(1, sizeof(SbxRe));
    w->re_scratch = (int32_t *)calloc(8 * SBX_RE_MAXI + 64, 4);
    w->out.cap = 8u << 20; w->out.p = (uint8_t *)malloc(w->out.cap);
    sbx_vfs_init(&w->V);
    return w;
}
extern "C" void sbx_ws_free(void *h) {
    Ws *w = (Ws *)h;
    free(w->V.ino); free(w->V.htab); free(w->V.paths); free(w->V.data); free(w->A.p); free(w->re); free(w->re_scratch); free(w->out.p); free(w);
}
// tests: fill the read-only /usr/bin namespace and seal it, as agentd does at task start
extern "C" int sbx_ws_sysinit(void *h) { Ws *w = (Ws *)h; if (!sbx_sys_populate(&w->V)) return -1; w->V.sealed = 1; return 0; }
extern "C" int sbx_ws_put(void *h, const uint8_t *path, uint32_t np, const uint8_t *d, uint32_t n) {
    Ws *w = (Ws *)h; uint8_t rel[SBX_PATH_MAX];
    int r = sbx_path_norm((const uint8_t *)"", 0, path, np, rel);
    if (r <= 0) return -1;
    return sbx_vfs_write(&w->V, rel, (uint32_t)r, d, n);
}
extern "C" int sbx_ws_mkdir(void *h, const uint8_t *path, uint32_t np) {
    Ws *w = (Ws *)h; uint8_t rel[SBX_PATH_MAX];
    int r = sbx_path_norm((const uint8_t *)"", 0, path, np, rel);
    if (r <= 0) return -1;
    sbx_vfs_parents(&w->V, rel, (uint32_t)r);
    return sbx_vfs_get(&w->V, rel, (uint32_t)r, true);
}
// enumerate live files: returns count; for i < count, sbx_ws_file(i) gives path + data
extern "C" uint64_t sbx_ws_compact(void *h) {          // tests: VFS garbage collection
    Ws *w = (Ws *)h;
    std::vector<uint32_t> idx(w->V.n_ino + 1);
    return sbx_vfs_compact(&w->V, idx.data());
}
extern "C" uint64_t sbx_ws_data_used(void *h) { return ((Ws *)h)->V.data_used; }
extern "C" int sbx_ws_nino(void *h) { return (int)((Ws *)h)->V.n_ino; }
extern "C" int sbx_ws_ino(void *h, int i, const uint8_t **path, uint32_t *np, const uint8_t **data, uint32_t *n, uint32_t *flags) {
    Ws *w = (Ws *)h; const SbxInode &I = w->V.ino[i];
    *path = w->V.paths + I.path_off; *np = I.path_len; *data = w->V.data + I.data_off; *n = I.size; *flags = I.flags;
    return 0;
}

static SbxCtx ctx(Ws *w) {
    w->A.n = 0; w->A.oom = 0; w->out.n = 0; w->out.trunc = 0;
    SbxCtx C; C.V = &w->V; C.A = &w->A; C.out = &w->out; C.re = w->re; C.re_scratch = w->re_scratch;
    return C;
}
extern "C" const uint8_t *sbx_ws_out(void *h, uint32_t *n) { Ws *w = (Ws *)h; *n = w->out.n; return w->out.p; }

extern "C" int sbx_t_read(void *h, const uint8_t *p, uint32_t np, int off, int lim) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_tool_read(&C, p, np, off, lim); }
extern "C" int sbx_t_write(void *h, const uint8_t *p, uint32_t np, const uint8_t *d, uint32_t n) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_tool_write(&C, p, np, d, n); }
extern "C" int sbx_t_edit(void *h, const uint8_t *p, uint32_t np, const uint8_t *o, uint32_t no, const uint8_t *nw, uint32_t nn, int all) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_tool_edit(&C, p, np, o, no, nw, nn, all != 0); }
extern "C" int sbx_t_glob(void *h, const uint8_t *pat, uint32_t n, const uint8_t *p, uint32_t np) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_tool_glob(&C, pat, n, p, np); }
extern "C" int sbx_t_grep(void *h, const uint8_t *pat, uint32_t n, const uint8_t *p, uint32_t np, const uint8_t *inc, uint32_t ni) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_tool_grep(&C, pat, n, p, np, inc, ni); }
extern "C" int sbx_t_list(void *h, const uint8_t *p, uint32_t np) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_tool_list(&C, p, np); }
extern "C" int sbx_t_json(void *h, const uint8_t *s, uint32_t n) { Ws *w = (Ws *)h; SbxCtx C = ctx(w); return sbx_json_pretty(C.out, s, n); }

// Run a shell command at /workspace. Returns the exit status, or 1000 (unsupported: workspace rolled back).
static SbxSh *g_sh = 0;
extern "C" int sbx_sh(void *h, const uint8_t *cmd, uint32_t n, char *why, int nwhy) {
    Ws *w = (Ws *)h; SbxCtx C = ctx(w);
    if (!g_sh) g_sh = (SbxSh *)calloc(1, sizeof(SbxSh));
    SbxSh *S = g_sh;
    memset(S, 0, sizeof(SbxSh));
    S->C = &C; S->ncwd = 0;
    S->gpu_only = getenv("SBX_GPU_ONLY") != 0;     // tests: answer as a GPU-only system (which, type, stat times)
    sh_setvar(S, (const uint8_t *)"HOME", 4, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(S, (const uint8_t *)"PWD", 3, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(S, (const uint8_t *)"USER", 4, (const uint8_t *)"agent", 5);
    SbxMark M;
    if (!sbx_vfs_mark(&w->V, &w->A, &M)) return 1000;
    int st = sbx_sh_run(S, cmd, n);
    if (st == SBX_UNSUPPORTED) {
        sbx_vfs_rollback(&w->V, &M);
        w->out.n = 0;
        if (why && nwhy > 0) {
            const char *s = S->why ? S->why : "unsupported"; int k = 0; while (s[k] && k < nwhy - 1) { why[k] = s[k]; k++; }
            if (getenv("SBX_WHY_ARG") && S->why_arg.n) { const char *sep = ": "; for (int q = 0; sep[q] && k < nwhy - 1; q++) why[k++] = sep[q]; for (uint32_t q = 0; q < S->why_arg.n && k < nwhy - 1; q++) why[k++] = (char)S->why_arg.p[q]; }
            why[k] = 0;
        }
    }
    return st;
}

// ------------------------------------------------------------------ agent (host build) for tests / host driver
#include "sbx_agent.h"
static SbxTok g_tok; static std::vector<uint8_t> *g_tokimg = 0;
extern "C" int sbx_agent_tok_load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    g_tokimg = new std::vector<uint8_t>(n); if (fread(g_tokimg->data(), 1, n, f) != (size_t)n) return -2; fclose(f);
    return sbx_tok_load(&g_tok, g_tokimg->data(), n);
}
extern "C" void *sbx_agent_new(const uint32_t *flags, const char *allow_csv) {
    SbxPolicy P; memset(&P, 0, sizeof(P));
    P.gpu = flags[0]; P.jail = flags[1]; P.net = flags[2]; P.hostfs = flags[3]; P.device = flags[4]; P.attended = flags[5];
    P.max_calls = flags[6]; P.max_jail = flags[7]; P.max_net = flags[8]; P.max_turns = flags[9];
    P.gpu_only = !P.jail && !P.net && !P.attended;     // as agentd: a profile with no host execution at all
    for (const char *s = allow_csv; s && *s && P.nallow < 32;) {
        const char *e = s; while (*e && *e != ',') e++;
        uint32_t n = (uint32_t)(e - s); if (n > 63) n = 63;
        memcpy(P.allow[P.nallow], s, n); P.allow_len[P.nallow++] = n;
        s = *e ? e + 1 : e;
    }
    SbxAgentSizes z{1u << 14, 128ull << 20, 256ull << 20, 8ull << 20, 4ull << 20, 4ull << 20};
    uint8_t *base = (uint8_t *)aligned_alloc(256, (sbx_agent_bytes(z) + 255) & ~255ull);
    return sbx_agent_init(base, z, P);
}
extern "C" int sbx_agent_put(void *a, const uint8_t *path, uint32_t np, const uint8_t *d, uint32_t n) {
    SbxAgent *g = (SbxAgent *)a; uint8_t rel[SBX_PATH_MAX];
    int r = sbx_path_norm((const uint8_t *)"", 0, path, np, rel);
    if (r <= 0) return -1;
    return sbx_vfs_write(&g->V, rel, (uint32_t)r, d, n);
}
extern "C" int sbx_agent_unlink(void *a, const uint8_t *path, uint32_t np) {
    SbxAgent *g = (SbxAgent *)a; uint8_t rel[SBX_PATH_MAX];
    int r = sbx_path_norm((const uint8_t *)"", 0, path, np, rel);
    int i = r > 0 ? sbx_vfs_lookup(&g->V, rel, (uint32_t)r) : -1;
    if (i >= 0) sbx_vfs_unlink(&g->V, i);
    return i;
}
extern "C" int sbx_agent_nino(void *a) { return (int)((SbxAgent *)a)->V.n_ino; }
extern "C" int sbx_agent_ino(void *a, int i, const uint8_t **path, uint32_t *np, const uint8_t **data, uint32_t *n, uint32_t *flags) {
    SbxAgent *g = (SbxAgent *)a; const SbxInode &I = g->V.ino[i];
    *path = g->V.paths + I.path_off; *np = I.path_len; *data = g->V.data + I.data_off; *n = I.size; *flags = I.flags; return 0;
}
extern "C" int sbx_agent_begin_turn(void *a, const int32_t *ids, int n) { return sbx_agent_begin((SbxAgent *)a, g_tok, ids, n); }
extern "C" int sbx_agent_run(void *a) { return sbx_agent_step((SbxAgent *)a); }
extern "C" int sbx_agent_ask(void *a, int allow) { return sbx_agent_asked((SbxAgent *)a, allow != 0); }
extern "C" int sbx_agent_done(void *a, const uint8_t *out, uint32_t n, int exit) { return sbx_agent_escalation_done((SbxAgent *)a, out, n, exit); }
// the escalated call: tool id, its command/url, placement
extern "C" int sbx_agent_pending(void *a, const uint8_t **cmd, uint32_t *n, int *place) {
    SbxAgent *g = (SbxAgent *)a; const SbxCall &c = g->calls[g->next_call];
    const SbxParam *p = sbx_param(c, c.tool == TOOL_WEBFETCH ? "url" : "command");
    *cmd = p ? p->val : (const uint8_t *)""; *n = p ? p->nv : 0; *place = g->last_place[g->next_call];
    return c.tool;
}
extern "C" int sbx_agent_call_info(void *a, int k, const uint8_t **fn, uint32_t *nfn, int *place, int *verdict, int *exit,
                                   const uint8_t **res, uint32_t *nres) {
    SbxAgent *g = (SbxAgent *)a; if (k >= g->ncalls) return -1;
    *fn = g->calls[k].fn; *nfn = g->calls[k].nfn; *place = g->last_place[k]; *verdict = g->last_verdict[k]; *exit = g->last_exit[k];
    *res = g->res + g->res_off[k]; *nres = g->res_off[k + 1] - g->res_off[k];
    return g->calls[k].tool;
}
extern "C" int sbx_agent_resume_ids(void *a, int think, int32_t *ids, int cap) {
    SbxAgent *g = (SbxAgent *)a;
    std::vector<int32_t> scratch(SBX_BPE_SCRATCH(4 * g->res_n + 4096) + 64);
    std::vector<uint8_t> seg(8 * (size_t)g->res_n + 65536);
    return sbx_agent_resume(g, g_tok, think != 0, ids, cap, scratch.data(), seg.data());
}
extern "C" void sbx_agent_stats(void *a, uint32_t *o) {
    SbxAgent *g = (SbxAgent *)a;
    o[0] = g->turns; o[1] = g->n_calls; o[2] = g->n_gpu; o[3] = g->n_jail; o[4] = g->n_net; o[5] = g->n_denied; o[6] = g->n_invalid;
}
extern "C" int sbx_agent_param(void *a, int c, int k, const uint8_t **name, uint32_t *nn, const uint8_t **val, uint32_t *nv) {
    SbxAgent *g = (SbxAgent *)a; if (c >= g->ncalls || k >= g->calls[c].np) return -1;
    const SbxParam &p = g->calls[c].p[k]; *name = p.name; *nn = p.nn; *val = p.val; *nv = p.nv; return g->calls[c].np;
}
// PowerShell (host build) on a test workspace: returns 0/1 or 1000 (unsupported: rolled back)
static SbxPs *g_ps = 0;
extern "C" int sbx_pwsh(void *h, const uint8_t *cmd, uint32_t n, char *why, int nwhy) {
    Ws *w = (Ws *)h; SbxCtx C = ctx(w);
    if (!g_ps) g_ps = (SbxPs *)calloc(1, sizeof(SbxPs));
    memset(g_ps, 0, sizeof(SbxPs));
    g_ps->C = &C;
    SbxMark M;
    if (!sbx_vfs_mark(&w->V, &w->A, &M)) return 1000;
    int st = sbx_ps_run(g_ps, cmd, n);
    if (st == SBX_UNSUPPORTED) {
        sbx_vfs_rollback(&w->V, &M); w->out.n = 0;
        if (why && nwhy > 0) { const char *s = g_ps->why ? g_ps->why : "unsupported"; int k = 0; while (s[k] && k < nwhy - 1) { why[k] = s[k]; k++; } why[k] = 0; }
    }
    return st;
}
