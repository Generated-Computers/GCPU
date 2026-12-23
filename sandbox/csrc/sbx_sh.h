// sbx_sh.h - a bash subset executed on the GPU workspace (host- and device-compilable).
//
// Exactness rule: the shell runs what it implements with bash 5.0 / GNU coreutils / mawk / jq 1.6 semantics (the
// programs of the host jail), and returns SBX_UNSUPPORTED for anything else (background jobs, process
// substitution, traps, programs that are not builtins, ...). agentd then sends the call to the host jail instead
// (if the agent's policy allows it), so a GPU result is never an approximation.
//
// Language (sbx_sh_lang.h): words with '...' "..." $'...' \ escapes, parameter expansion ($x ${x} ${x:-w} ${x#p}
// ${x%p} ${x/p/r} ${#x} ${x:o:l} ${x^^} ..., $1.. $@ $* $# $? $0, indexed arrays), command substitution $(...) `...`,
// arithmetic $((...)) ((...)), ~, brace expansion, globs over the workspace and /tmp, IFS field splitting;
// pipelines, ! , && || ; newlines, { } ( ), if / for / for (( )) / while / until / case, functions with local and
// return, break / continue, [[ ]], redirections > >> < 2> 2>&1 &> <<EOF <<- <<<, set -e -u -o pipefail,
// shopt -s nullglob, `bash script.sh args`, `bash -c`, source, eval. Programs: the builtins of sh_run_argv().
// The executor (sbx_sh_exec.h) is a loop over an explicit frame stack in the arena, so shell nesting (loops,
// functions, substitutions, scripts) costs no GPU stack.
#pragma once
#ifndef __CUDA_ARCH__
#include <time.h>
#endif
#include "sbx_tools.h"
#include "sbx_num.h"

#define SBX_UNSUPPORTED 1000
#define SBX_PIPE_CAP (4u << 20)
#ifdef SBX_RDC
#define SBX_EXT
#else
#define SBX_EXT static
#endif

struct SbxArg { const uint8_t *p; uint32_t n; };
struct SbxVar { uint8_t name[32]; uint32_t nlen; const uint8_t *val; uint32_t vlen; };   // (PowerShell variables)

// ------------------------------------------------------------------ shell state
// Variables, functions and positional parameters live in the shell heap (allocated once per command line, never
// freed during it); everything else (AST, expansions, buffers) is arena memory released when its frame pops.
struct ShVar { const uint8_t *name; uint32_t nlen; const uint8_t *val; uint32_t vlen; uint32_t flags; };
#define SHV_EXPORT 1u
#define SHV_ARRAY 2u            // val: packed elements (u32 length, bytes)*, vlen = bytes
#define SHV_ASSOC 4u            // val: packed pairs (u32 klen, kbytes, u32 vlen, vbytes)*, vlen = bytes
#define SHV_ANY_ARR (SHV_ARRAY | SHV_ASSOC)
struct ShAst;
struct ShFunc { const uint8_t *name; uint32_t nlen; const ShAst *T; int node; };
struct ShOpts { uint8_t e, u, pipefail, nullglob, noglob, x; };
struct ShFrame;
struct ShFile;
#define SH_MAXVAR 160
#define SH_MAXFUNC 48
#define SH_MAXFR 96
#define SH_MAXFILES 8
#define SH_HEAP (1u << 20)

struct SbxSh {
    SbxCtx *C;
    uint8_t cwd[SBX_PATH_MAX]; uint32_t ncwd;
    ShVar *var; int nvar;
    ShFunc *fn; int nfn;
    SbxArg *pos; int npos; SbxArg arg0;
    uint8_t *heap; uint32_t heap_n, heap_cap;
    ShOpts o;
    int status;                 // $?
    int lineno;                 // line of the running command (bash -c: 0-based, script: 1-based)
    const uint8_t *pfx; uint32_t npfx;   // error message prefix: "bash" (bash -c) or the script path
    bool cmode;                 // the running code is a bash -c string (functions report "environment")
    int fdepth;                 // functions active since the last script boundary
    bool exited, unsup;
    const char *why;            // reason for SBX_UNSUPPORTED
    SbxArg why_arg;             // the program the GPU shell does not have (when that is the reason)
    bool gpu_only;              // the system has nothing but the GPU (which / command -v answer from this shell)
    bool host_ok;               // a declined command may run on the host (the profile grants the jail): agentd then
                                // moves a python3 call that runs long on the GPU there (AGENTD_PY_SPILL_MS)
    // executor
    ShFrame *fr; int nfr;
    int ctl, ctl_n, ctl_st;     // pending control transfer: break / continue / return / exit
    int ret;                    // status of the frame that just popped
    ShFile *files[SH_MAXFILES]; int nfiles;    // open output redirections (flushed before file-system access)
    uint64_t steps;
    int csub_st; bool csub_ran;  // status of the last command substitution of the current command
    SbxBuf nullb;               // /dev/null
    const uint8_t *srcname; uint32_t nsrcname;   // BASH_SOURCE[0] of the running script
    const SbxArg *psub; int psub_i;              // outputs of the process substitutions being applied
    bool prepped_next;                           // the next simple command's redirections are already applied
    uint8_t tmpnames[4][24]; int ntmp;           // mktemp names: a command whose output shows one declines
    uint64_t out0, data0, rng;
    SbxArg fdfile[4]; int nfd;                   // <(command) outputs of the running command: /dev/fd/63, 62, ...
    uintptr_t sp0;                               // stack position at sbx_sh_run (sbx_stack_low)
    uint32_t stack_room;                         // stack bytes the recursive parts may use (set by the caller; 0: default)
    // PIPESTATUS (sbx_tools2.h sh_pipestatus_sync): the last pipeline's statuses, valid while pst_seq == simple_seq
    int pst[16]; int npst; uint32_t pst_seq, simple_seq; int simple_st;
    const uint8_t *trap_exit; uint32_t ntrap_exit;   // trap ACTION EXIT of the running shell process (sbx_tools2b.h)
    SbxBuf *xerr;               // set -x: the stderr of the [[ ]] being traced
    uint64_t tmo_ns;            // `timeout DUR CMD` running: CMD's time budget in ns (0: none)
    uint64_t dl;                // when the running command must end (sbx_now_ns; 0: never): the tool call's deadline or
                                // an enclosing `timeout`, whichever comes first (sh_late)
    const uint32_t *stop;       // set to 1 by the runtime: end the running command now (the task was cancelled); 0: none
    int kill_to, kill_st;       // sh_loop: time is up, the frames from kill_to on are being ended with kill_st (-1: no)
    bool late, said;            // a program stopped itself because of sh_late; the user was told that the call was killed
    const void *net;            // GPU network grant: the agent's SbxPolicy (sbx_net.h); 0: no GPU network for this shell
};

// Wall clock in ns: the GPU's global timer on the device, CLOCK_MONOTONIC on the host build.
SBX_HD static SBX_NOINLINE uint64_t sbx_now_ns() {
#ifdef __CUDA_ARCH__
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}
SBX_HD static inline bool sh_stopped(const SbxSh *S) { return S->stop && *(const volatile uint32_t *)S->stop; }
SBX_HD static SBX_NOINLINE bool sh_late(const SbxSh *S) { return sh_stopped(S) || (S->dl && sbx_now_ns() > S->dl); }
#define SH_KILLED_MSG "killed: the tool call exceeded its wall-clock limit on this GPU system\n"

SBX_HD static inline void sh_utoa(int64_t v, uint8_t *t, uint32_t *n) {
    uint8_t r[24]; int k = 0; bool neg = v < 0; uint64_t u = neg ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    do { r[k++] = (uint8_t)('0' + u % 10); u /= 10; } while (u);
    uint32_t o = 0; if (neg) t[o++] = '-';
    while (k) t[o++] = r[--k];
    *n = o;
}

SBX_HD static inline bool sh_isname0(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; }
SBX_HD static inline bool sh_isname(uint8_t c) { return sh_isname0(c) || (c >= '0' && c <= '9'); }

SBX_HD static inline uint8_t *sh_halloc(SbxSh *S, uint32_t n) {
    uint32_t o = (S->heap_n + 7) & ~7u;
    if (!S->heap || o + n > S->heap_cap) { S->unsup = true; if (!S->why) S->why = "shell heap full"; return 0; }
    S->heap_n = o + n;
    return S->heap + o;
}
SBX_HD static inline const uint8_t *sh_hdup(SbxSh *S, const uint8_t *p, uint32_t n) {
    uint8_t *d = sh_halloc(S, n + 1);
    if (!d) return 0;
    for (uint32_t k = 0; k < n; k++) d[k] = p[k];
    d[n] = 0;
    return d;
}

// Error message prefix: "bash: line N: " (bash -c), "script.sh: line N: ", or "environment: line N: " in a function of
// a bash -c string (bash 5.0).
SBX_HD static inline void sh_errpfx(SbxSh *S, SbxBuf *b) {
    if (S->cmode && S->fdepth > 0) sb_s(b, "environment"); else sb_put(b, S->pfx, S->npfx);
    sb_s(b, ": line "); sb_i(b, S->lineno); sb_s(b, ": ");
}
// The prefix of the shell's own errors (redirections, running a file): the line only when it is > 0.
SBX_HD static inline void sh_errpfx2(SbxSh *S, SbxBuf *b) {
    if (S->cmode && S->fdepth > 0) sb_s(b, "environment"); else sb_put(b, S->pfx, S->npfx);
    if (S->lineno > 0) { sb_s(b, ": line "); sb_i(b, S->lineno); }
    sb_s(b, ": ");
}

// ------------------------------------------------------------------ variables
SBX_HD static inline int sh_var_find(const SbxSh *S, const uint8_t *name, uint32_t n) {
    for (int k = 0; k < S->nvar; k++) if (sbx_eq(S->var[k].name, S->var[k].nlen, name, n)) return k;
    return -1;
}
SBX_HD static inline const ShVar *sh_getvar(SbxSh *S, const uint8_t *name, uint32_t n) {
    int k = S->var ? sh_var_find(S, name, n) : -1;
    return k < 0 ? 0 : &S->var[k];
}
// Set a scalar (keeps the export flag). false: out of shell memory (the caller declines).
SBX_HD static inline bool sh_setvar_f(SbxSh *S, const uint8_t *name, uint32_t n, const uint8_t *v, uint32_t vn, uint32_t flags) {
    if (!S->var || n == 0) return false;
    int k = sh_var_find(S, name, n);
    const uint8_t *val = sh_hdup(S, v, vn);
    if (!val) return false;
    if (k < 0) {
        if (S->nvar >= SH_MAXVAR) { S->unsup = true; S->why = "too many shell variables"; return false; }
        const uint8_t *nm = sh_hdup(S, name, n);
        if (!nm) return false;
        k = S->nvar++; S->var[k].name = nm; S->var[k].nlen = n; S->var[k].flags = 0;
    }
    S->var[k].val = val; S->var[k].vlen = vn; S->var[k].flags = (S->var[k].flags & SHV_EXPORT) | flags;
    return true;
}
SBX_HD static inline bool sh_setvar(SbxSh *S, const uint8_t *name, uint32_t n, const uint8_t *v, uint32_t vn) {
    return sh_setvar_f(S, name, n, v, vn, 0);
}
SBX_HD static inline void sh_unsetvar(SbxSh *S, const uint8_t *name, uint32_t n) {
    int k = S->var ? sh_var_find(S, name, n) : -1;
    if (k >= 0) { for (int j = k; j + 1 < S->nvar; j++) S->var[j] = S->var[j + 1]; S->nvar--; }
}
// Indexed arrays: packed (u32 len, bytes)*. Element i of a packed value.
SBX_HD static inline bool sh_arr_get(const uint8_t *v, uint32_t vn, long i, SbxArg *out) {
    uint32_t o = 0; long k = 0;
    while (o + 4 <= vn) {
        uint32_t L; memcpy(&L, v + o, 4);
        if (k == i) { out->p = v + o + 4; out->n = L; return true; }
        o += 4 + L; k++;
    }
    return false;
}
SBX_HD static inline long sh_arr_len(const uint8_t *v, uint32_t vn) {
    uint32_t o = 0; long k = 0;
    while (o + 4 <= vn) { uint32_t L; memcpy(&L, v + o, 4); o += 4 + L; k++; }
    return k;
}
// Set an array from n elements (replacing the variable).
SBX_HD static inline bool sh_arr_set(SbxSh *S, const uint8_t *name, uint32_t nn, const SbxArg *el, int n) {
    uint32_t tot = 0;
    for (int i = 0; i < n; i++) tot += 4 + el[i].n;
    uint8_t *b = sh_halloc(S, tot + 1);
    if (!b) return false;
    uint32_t o = 0;
    for (int i = 0; i < n; i++) { memcpy(b + o, &el[i].n, 4); o += 4; for (uint32_t k = 0; k < el[i].n; k++) b[o++] = el[i].p[k]; }
    int k = sh_var_find(S, name, nn);
    if (k < 0) {
        if (S->nvar >= SH_MAXVAR) { S->unsup = true; S->why = "too many shell variables"; return false; }
        const uint8_t *nm = sh_hdup(S, name, nn);
        if (!nm) return false;
        k = S->nvar++; S->var[k].name = nm; S->var[k].nlen = nn; S->var[k].flags = 0;
    }
    S->var[k].val = b; S->var[k].vlen = tot; S->var[k].flags = (S->var[k].flags & SHV_EXPORT) | SHV_ARRAY;
    return true;
}
// Associative arrays (declare -A): packed (u32 klen, kbytes, u32 vlen, vbytes)*; bash 5.0 FNV-1a bucket order.
SBX_HD static inline uint32_t sh_assoc_fnv(const uint8_t *p, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) h = (h * 16777619u) ^ p[i];
    return h;
}
SBX_HD static inline bool sh_assoc_get(const uint8_t *v, uint32_t vn, const uint8_t *key, uint32_t kn, SbxArg *out) {
    uint32_t o = 0;
    while (o + 4 <= vn) {
        uint32_t kl; memcpy(&kl, v + o, 4); o += 4;
        if (o + kl + 4 > vn) break;
        const uint8_t *kp = v + o; o += kl;
        uint32_t vl; memcpy(&vl, v + o, 4); o += 4;
        if (o + vl > vn) break;
        if (sbx_eq(kp, kl, key, kn)) { out->p = v + o; out->n = vl; return true; }
        o += vl;
    }
    return false;
}
SBX_HD static inline long sh_assoc_len(const uint8_t *v, uint32_t vn) {
    uint32_t o = 0; long cnt = 0;
    while (o + 4 <= vn) {
        uint32_t kl; memcpy(&kl, v + o, 4); o += 4 + kl;
        if (o + 4 > vn) break;
        uint32_t vl; memcpy(&vl, v + o, 4); o += 4 + vl;
        cnt++;
    }
    return cnt;
}
SBX_HD static inline bool sh_assoc_init(SbxSh *S, const uint8_t *name, uint32_t nn, uint32_t flags) {
    int k = sh_var_find(S, name, nn);
    if (k >= 0) {
        if (S->var[k].flags & SHV_ASSOC) { S->var[k].flags |= flags; return true; }
        S->var[k].val = 0; S->var[k].vlen = 0; S->var[k].flags = (S->var[k].flags & SHV_EXPORT) | flags | SHV_ASSOC;
        return true;
    }
    if (S->nvar >= SH_MAXVAR) { S->unsup = true; S->why = "too many shell variables"; return false; }
    const uint8_t *nm = sh_hdup(S, name, nn);
    if (!nm) return false;
    k = S->nvar++; S->var[k].name = nm; S->var[k].nlen = nn;
    S->var[k].val = 0; S->var[k].vlen = 0; S->var[k].flags = flags | SHV_ASSOC;
    return true;
}
SBX_HD static SBX_NOINLINE bool sh_assoc_set_elem(SbxSh *S, const uint8_t *name, uint32_t nn,
                                                  const uint8_t *key, uint32_t kn, const uint8_t *val, uint32_t vn, bool append) {
    int k = sh_var_find(S, name, nn);
    if (k < 0 || !(S->var[k].flags & SHV_ASSOC)) return false;
    const uint8_t *old = S->var[k].val; uint32_t oldn = S->var[k].vlen;
    // compute new total size (replacing existing key if found, else appending)
    uint32_t tot = 0, o = 0; bool found = false;
    while (o + 4 <= oldn) {
        uint32_t kl; memcpy(&kl, old + o, 4);
        const uint8_t *kp = old + o + 4;
        uint32_t vl; memcpy(&vl, old + o + 4 + kl, 4);
        if (sbx_eq(kp, kl, key, kn)) { tot += 4 + kl + 4 + (append ? vl + vn : vn); found = true; }
        else tot += 4 + kl + 4 + vl;
        o += 4 + kl + 4 + vl;
    }
    if (!found) tot += 4 + kn + 4 + vn;
    uint8_t *b = sh_halloc(S, tot + 1);
    if (!b) return false;
    uint32_t w = 0; o = 0;
    while (o + 4 <= oldn) {
        uint32_t kl; memcpy(&kl, old + o, 4);
        const uint8_t *kp = old + o + 4;
        uint32_t vl; memcpy(&vl, old + o + 4 + kl, 4);
        const uint8_t *vp = old + o + 4 + kl + 4;
        if (sbx_eq(kp, kl, key, kn)) {
            uint32_t nvl = append ? vl + vn : vn;
            memcpy(b + w, &kl, 4); w += 4;
            for (uint32_t i = 0; i < kl; i++) b[w++] = kp[i];
            memcpy(b + w, &nvl, 4); w += 4;
            if (append) for (uint32_t i = 0; i < vl; i++) b[w++] = vp[i];
            for (uint32_t i = 0; i < vn; i++) b[w++] = val[i];
        } else {
            uint32_t rec = 4 + kl + 4 + vl;
            for (uint32_t i = 0; i < rec; i++) b[w++] = old[o + i];
        }
        o += 4 + kl + 4 + vl;
    }
    if (!found) {
        memcpy(b + w, &kn, 4); w += 4;
        for (uint32_t i = 0; i < kn; i++) b[w++] = key[i];
        memcpy(b + w, &vn, 4); w += 4;
        for (uint32_t i = 0; i < vn; i++) b[w++] = val[i];
    }
    S->var[k].val = b; S->var[k].vlen = w;
    return true;
}
SBX_HD static SBX_NOINLINE bool sh_assoc_del_elem(SbxSh *S, const uint8_t *name, uint32_t nn, const uint8_t *key, uint32_t kn) {
    int k = sh_var_find(S, name, nn);
    if (k < 0 || !(S->var[k].flags & SHV_ASSOC)) return false;
    const uint8_t *old = S->var[k].val; uint32_t oldn = S->var[k].vlen;
    uint8_t *b = sh_halloc(S, oldn + 1);
    if (!b) return false;
    uint32_t w = 0, o = 0;
    while (o + 4 <= oldn) {
        uint32_t kl; memcpy(&kl, old + o, 4);
        const uint8_t *kp = old + o + 4;
        uint32_t vl; memcpy(&vl, old + o + 4 + kl, 4);
        uint32_t rec = 4 + kl + 4 + vl;
        if (!sbx_eq(kp, kl, key, kn)) { for (uint32_t i = 0; i < rec; i++) b[w++] = old[o + i]; }
        o += rec;
    }
    S->var[k].val = b; S->var[k].vlen = w;
    return true;
}
// Collect keys or values of an associative array in bash 5.0's exact FNV-1a bucket order.
SBX_HD static SBX_NOINLINE int sh_assoc_elems(SbxSh *S, const uint8_t *v, uint32_t vn, bool keys, SbxArg **out_el) {
    int ne = (int)sh_assoc_len(v, vn);
    SbxArg *el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (ne + 1));
    if (!el) return -1;
    *out_el = el;
    if (ne == 0) return 0;
    // Collect raw entries (insertion order)
    SbxArg *ks = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * ne);
    SbxArg *vs = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * ne);
    uint32_t *hs = (uint32_t *)sbx_alloc(S->C->A, sizeof(uint32_t) * ne);
    if (!ks || !vs || !hs) return -1;
    uint32_t o = 0; int n = 0;
    while (o + 4 <= vn && n < ne) {
        uint32_t kl; memcpy(&kl, v + o, 4); o += 4;
        ks[n].p = v + o; ks[n].n = kl; o += kl;
        uint32_t vl; memcpy(&vl, v + o, 4); o += 4;
        vs[n].p = v + o; vs[n].n = vl; o += vl;
        hs[n] = sh_assoc_fnv(ks[n].p, ks[n].n);
        n++;
    }
    // Bash 5.0 assoc_create(0): 128 buckets, doubles when nentries > nbuckets * 2; prepend to bucket chain.
    uint32_t nb = 128;
    while ((uint32_t)n > nb * 2) nb <<= 1;
    uint32_t mask = nb - 1;
    int *head = (int *)sbx_alloc(S->C->A, sizeof(int) * nb);
    int *nxt = (int *)sbx_alloc(S->C->A, sizeof(int) * n);
    if (!head || !nxt) return -1;
    for (uint32_t b = 0; b < nb; b++) head[b] = -1;
    for (int i = 0; i < n; i++) {
        uint32_t b = hs[i] & mask;
        nxt[i] = head[b];
        head[b] = i;
    }
    int w = 0;
    for (uint32_t b = 0; b < nb; b++) {
        for (int idx = head[b]; idx >= 0; idx = nxt[idx]) el[w++] = keys ? ks[idx] : vs[idx];
    }
    return w;
}

SBX_HD static inline bool sh_num(const struct SbxArg &a, long *v);
// Brace expansion of a raw word (bash does it first, outside quotes): a{b,c}d -> abd acd; {1..3} {a..c}.
// Appends raw words to out. Returns -1 on overflow/unsupported forms.
SBX_HD static int sh_brace(SbxSh *S, const uint8_t *w, uint32_t n, SbxArg *out, int cap, int *no, int depth) {
    if (depth > 4) return -1;          // each level is ~300 B of GPU stack: 9 levels overflowed 6144 B (fuzz, compute-sanitizer)
    // find the first top-level unquoted '{' with a matching '}' that contains ',' or '..'
    int lb = -1, rb = -1; bool comma = false, dots = false;
    uint8_t q = 0;
    uint64_t steps = 0, budget = 4ull * n + 4096;    // the matching-brace scans (else quadratic in the word)
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = w[i];
        if (q) { if (c == q) q = 0; else if (c == '\\' && q == '"') i++; continue; }
        if (c == '\'' || c == '"') { q = c; continue; }
        if (c == '\\') { i++; continue; }
        if (c == '$' && i + 1 < n && w[i + 1] == '{') { while (i < n && w[i] != '}') i++; continue; }
        if (c == '{' && lb < 0) { lb = (int)i; int d = 0; uint8_t q2 = 0;
            for (uint32_t j = i; j < n; j++) {
                if (++steps > budget) return -1;
                uint8_t x = w[j];
                if (q2) { if (x == q2) q2 = 0; continue; }
                if (x == '\'' || x == '"') { q2 = x; continue; }
                if (x == '{') d++;
                else if (x == '}') { if (--d == 0) { rb = (int)j; break; } }
                else if (d == 1 && x == ',') comma = true;
                else if (d == 1 && x == '.' && j + 1 < n && w[j + 1] == '.') dots = true;
            }
            if (rb < 0 || (!comma && !dots)) { lb = -1; rb = -1; comma = dots = false; }
            else break;
        }
    }
    if (lb < 0) { if (*no >= cap) return -1; out[(*no)++] = SbxArg{w, n}; return 0; }
    auto emit = [&](const uint8_t *mid, uint32_t nm) -> int {
        uint32_t L = (uint32_t)lb + nm + (n - (uint32_t)rb - 1);
        uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, L + 1);
        if (!b) return -1;
        uint32_t o = 0;
        for (int k = 0; k < lb; k++) b[o++] = w[k];
        for (uint32_t k = 0; k < nm; k++) b[o++] = mid[k];
        for (uint32_t k = (uint32_t)rb + 1; k < n; k++) b[o++] = w[k];
        return sh_brace(S, b, o, out, cap, no, depth + 1);
    };
    if (comma) {
        int d = 0; uint32_t s0 = (uint32_t)lb + 1;
        for (uint32_t j = (uint32_t)lb + 1; j <= (uint32_t)rb; j++) {
            uint8_t x = w[j];
            if (x == '{') d++;
            else if (x == '}' && d > 0) { d--; continue; }
            if ((x == ',' && d == 0) || j == (uint32_t)rb) { if (emit(w + s0, j - s0) < 0) return -1; s0 = j + 1; }
        }
        return 0;
    }
    // {a..b}: integers or single characters
    const uint8_t *m = w + lb + 1; uint32_t nm = (uint32_t)(rb - lb - 1), dd = 0;
    while (dd + 1 < nm && !(m[dd] == '.' && m[dd + 1] == '.')) dd++;
    SbxArg A{m, dd}, B{m + dd + 2, nm - dd - 2};
    long x, y;
    if (sh_num(A, &x) && sh_num(B, &y)) {
        if ((x > y ? x - y : y - x) > 1000) return -1;
        for (long v = x;; v += (y >= x ? 1 : -1)) {
            uint8_t t[24]; int k = 0; long u = v < 0 ? -v : v;
            do { t[k++] = (uint8_t)('0' + u % 10); u /= 10; } while (u);
            if (v < 0) t[k++] = '-';
            for (int a2 = 0, b2 = k - 1; a2 < b2; a2++, b2--) { uint8_t z = t[a2]; t[a2] = t[b2]; t[b2] = z; }
            if (emit(t, (uint32_t)k) < 0) return -1;
            if (v == y) break;
        }
        return 0;
    }
    if (A.n == 1 && B.n == 1) {
        int a = A.p[0], b = B.p[0];
        for (int v = a;; v += (b >= a ? 1 : -1)) { uint8_t t = (uint8_t)v; if (emit(&t, 1) < 0) return -1; if (v == b) break; }
        return 0;
    }
    if (*no >= cap) return -1;
    out[(*no)++] = SbxArg{w, n};
    return 0;
}

// ------------------------------------------------------------------ builtins
struct SbxIO {
    const uint8_t *in; uint32_t nin;
    SbxBuf *out, *err;
    uint8_t took;               // set by a program that read stdin: 1 all of it, 2 maybe only a part (head, sed q)
};

// GNU quoting of file names in messages (gnulib quotearg): quotef quotes only names that need it (shell-
// special characters, ':' included: the "colon" variant), quoteaf always quotes; a name holding ' is
// double-quoted unless it also holds $ ` " \ , else written 'a'\''b'.
SBX_HD static inline void sb_quote_any(SbxBuf *b, const uint8_t *p, uint32_t n, bool always) {
    bool need = always || n == 0 || p[0] == '#' || p[0] == '~';
    bool sq = false, dqbad = false;
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = p[k];
        if (c == ' ' || c == '!' || c == '"' || c == '$' || c == '&' || c == '\'' || c == '(' || c == ')' || c == '*' ||
            c == ':' || c == ';' || c == '<' || c == '=' || c == '>' || c == '?' || c == '[' || c == '\\' || c == '^' ||
            c == '`' || c == '|' || c < 32 || c == 127) need = true;
        if (c == '\'') sq = true;
        if (c == '$' || c == '`' || c == '"' || c == '\\') dqbad = true;
    }
    if (!need) { sb_put(b, p, n); return; }
    if (sq && !dqbad) { sb_c(b, '"'); sb_put(b, p, n); sb_c(b, '"'); return; }
    sb_c(b, '\'');
    for (uint32_t k = 0; k < n; k++) { if (p[k] == '\'') sb_s(b, "'\\''"); else sb_c(b, (char)p[k]); }
    sb_c(b, '\'');
}

SBX_HD static inline void sh_err(SbxIO *io, const char *cmd, const uint8_t *arg, uint32_t na, const char *msg) {
    sb_s(io->err, cmd); sb_s(io->err, ": ");
    if (arg) { sb_put(io->err, arg, na); sb_s(io->err, ": "); }
    sb_s(io->err, msg); sb_c(io->err, '\n');
}

// workspace path of an argument (relative to cwd); -1 if outside: then the whole command is UNSUPPORTED
// (bash would see the host path; only the jail can answer that exactly)
SBX_HD static inline int sh_path(SbxSh *S, const SbxArg &a, uint8_t *rel) {
    int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
    if (r < 0 && !(a.n == 1 && a.p[0] == '-') && !sbx_eqs(a.p, a.n, "/dev/null")) { S->unsup = true; if (!S->why) S->why = "path outside workspace"; }
    return r;
}

SBX_HD static inline bool sh_readfile(SbxSh *S, SbxIO *io, const char *cmd, const SbxArg &a, const uint8_t **d, uint32_t *n) {
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    if (a.n == 1 && a.p[0] == '-') { *d = io->in; *n = io->nin; return true; }
    if (sbx_eqs(a.p, a.n, "/dev/null")) { *d = (const uint8_t *)""; *n = 0; return true; }
    if (S->gpu_only && sbx_eqs(a.p, a.n, "/proc/cpuinfo")) {
        static const char ci[] = "processor\t: 0\nvendor_id\t: GCPU\nmodel name\t: GCPU GPU-OS (CUDA resident worker)\ncpu cores\t: 1\n";
        *d = (const uint8_t *)ci; *n = sizeof(ci) - 1; return true;
    }
    if (a.n == 10 && sbx_eq(a.p, 8, (const uint8_t *)"/dev/fd/", 8)) {
        int fd = (a.p[8] - '0') * 10 + (a.p[9] - '0');
        int k = 63 - fd;
        if (k >= 0 && k < S->nfd) { *d = S->fdfile[k].p; *n = S->fdfile[k].n; return true; }
    }
    // GPU-only: nothing exists outside the system's directories (a missing file, not a decline)
    int r = S->gpu_only ? sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel) : sh_path(S, a, rel);
    int idx = r < 0 ? -1 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
    if (idx < 0 || (S->C->V->ino[idx].flags & SBX_I_DIR)) {
        const char *why = idx < 0 ? "No such file or directory" : "Is a directory";
        bool ht = cmd[0] == 'h' || (cmd[0] == 't' && cmd[1] == 'a');   // head, tail
        sb_s(io->err, cmd); sb_s(io->err, ": ");
        if (ht) { sb_s(io->err, idx < 0 ? "cannot open " : "error reading "); sb_quote_any(io->err, a.p, a.n, true); if (idx < 0) sb_s(io->err, " for reading"); }
        else if (cmd[0] == 's' && cmd[1] == 'e') { sb_s(io->err, idx < 0 ? "can't read " : "couldn't edit "); sb_put(io->err, a.p, a.n); if (idx >= 0) { sb_s(io->err, ": not a regular file\n"); return false; } }
        else if (cmd[0] == 'g') sb_put(io->err, a.p, a.n);
        else sb_quote_any(io->err, a.p, a.n, false);
        sb_s(io->err, ": "); sb_s(io->err, why); sb_c(io->err, '\n');
        return false;
    }
    *d = sbx_vfs_data(S->C->V, idx); *n = S->C->V->ino[idx].size;
    return true;
}

SBX_HD static inline bool sh_num(const SbxArg &a, long *v) {
    if (!a.n) return false;
    long x = 0; uint32_t i = 0; bool neg = false;
    if (a.p[0] == '-' || a.p[0] == '+') { neg = a.p[0] == '-'; i = 1; }
    if (i >= a.n || a.n - i > 18) return false;       // more than 18 digits may not fit a long
    for (; i < a.n; i++) { if (a.p[i] < '0' || a.p[i] > '9') return false; x = x * 10 + (a.p[i] - '0'); }
    *v = neg ? -x : x;
    return true;
}

SBX_HD static SBX_NOINLINE int bi_echo(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool nl = true, esc = false; int i = 1;
    for (; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n < 2 || a.p[0] != '-') break;
        bool ok = true;
        for (uint32_t k = 1; k < a.n; k++) if (a.p[k] != 'n' && a.p[k] != 'e' && a.p[k] != 'E') ok = false;
        if (!ok) break;
        for (uint32_t k = 1; k < a.n; k++) { if (a.p[k] == 'n') nl = false; else if (a.p[k] == 'e') esc = true; else esc = false; }
    }
    for (int k = i; k < argc; k++) {
        if (k > i) sb_c(io->out, ' ');
        if (!esc) { sb_put(io->out, av[k].p, av[k].n); continue; }
        for (uint32_t t = 0; t < av[k].n; t++) {
            uint8_t c = av[k].p[t];
            if (c == '\\' && t + 1 < av[k].n) {
                uint8_t e = av[k].p[++t];
                if (e == 'n') sb_c(io->out, '\n'); else if (e == 't') sb_c(io->out, '\t'); else if (e == '\\') sb_c(io->out, '\\');
                else if (e == 'r') sb_c(io->out, '\r'); else if (e == 'a') sb_c(io->out, '\a'); else if (e == 'e') sb_c(io->out, 27);
                else if (e == 'c') return 0;
                else { sb_c(io->out, '\\'); sb_c(io->out, (char)e); }
            } else sb_c(io->out, (char)c);
        }
    }
    if (nl) sb_c(io->out, '\n');
    return 0;
}

// bash's printf builtin: escapes (\n \t \\ \NNN \xHH \e ...), %d %i %o %u %x %X %c %s %b %e %f %g (from the
// decimal argument; ties that depend on the binary value decline), flags - + space # 0, width / precision, *.
SBX_HD static SBX_NOINLINE int sh_pf_esc(const uint8_t *f, uint32_t n, uint32_t *t, SbxBuf *o, bool b_mode, bool *stop) {
    // f[*t] == '\\'; consumes the escape, writes its byte(s)
    uint32_t i = *t + 1;
    if (i >= n) { sb_c(o, '\\'); *t = i; return 0; }
    uint8_t e = f[i];
    uint8_t c;
    switch (e) {
        case 'a': c = 7; break; case 'b': c = 8; break; case 'e': case 'E': c = 27; break; case 'f': c = 12; break;
        case 'n': c = '\n'; break; case 'r': c = '\r'; break; case 't': c = '\t'; break; case 'v': c = 11; break;
        case '\\': c = '\\'; break; case '"': c = '"'; break; case '\'': c = '\''; break; case '?': c = '?'; break;
        case 'c': if (b_mode) { *stop = true; *t = i + 1; return 0; } sb_c(o, '\\'); sb_c(o, 'c'); *t = i + 1; return 0;
        case 'x': {
            int v = 0, k = 0; uint32_t j = i + 1;
            while (k < 2 && j < n && ((f[j] >= '0' && f[j] <= '9') || ((f[j] | 32) >= 'a' && (f[j] | 32) <= 'f'))) { v = v * 16 + (f[j] <= '9' ? f[j] - '0' : (f[j] | 32) - 'a' + 10); j++; k++; }
            if (!k) { sb_c(o, '\\'); sb_c(o, 'x'); *t = i + 1; return 0; }
            sb_c(o, (char)v); *t = j; return 0;
        }
        case 'u': case 'U': return -1;
        default:
            if (e >= '0' && e <= '7') {
                // format: \NNN (1-3 digits); %b: \0NNN or \NNN
                uint32_t j = i; int v = 0, k = 0, maxd = 3;
                if (b_mode && e == '0') { j++; maxd = 3; }
                while (k < maxd && j < n && f[j] >= '0' && f[j] <= '7') { v = v * 8 + (f[j] - '0'); j++; k++; }
                sb_c(o, (char)(v & 255)); *t = j; return 0;
            }
            sb_c(o, '\\'); sb_c(o, (char)e); *t = i + 1; return 0;
    }
    sb_c(o, (char)c); *t = i + 1;
    return 0;
}
// integer argument (C constant: decimal, 0x hex, 0 octal, 'c); *bad: not entirely a number
SBX_HD static inline bool sh_pf_int(const SbxArg &a, int64_t *v, bool *bad, bool *range) {
    *bad = false; *range = false; *v = 0;
    if (a.n >= 2 && (a.p[0] == '\'' || a.p[0] == '"')) { if (a.p[1] >= 0x80) return false; *v = a.p[1]; return true; }
    uint32_t i = 0;
    while (i < a.n && (a.p[i] == ' ' || a.p[i] == '\t' || a.p[i] == '\n')) i++;
    bool neg = false;
    if (i < a.n && (a.p[i] == '+' || a.p[i] == '-')) { neg = a.p[i] == '-'; i++; }
    int base = 10;
    if (i + 1 < a.n && a.p[i] == '0' && (a.p[i + 1] | 32) == 'x') { base = 16; i += 2; }
    else if (i < a.n && a.p[i] == '0') base = 8;
    uint64_t x = 0; bool any = false;
    for (; i < a.n; i++) {
        uint8_t c = a.p[i]; int d;
        if (c >= '0' && c <= '9') d = c - '0'; else if ((c | 32) >= 'a' && (c | 32) <= 'f') d = (c | 32) - 'a' + 10; else break;
        if (d >= base) break;
        if (x > (0xFFFFFFFFFFFFFFFFull - d) / base) { *range = true; return true; }
        x = x * base + d; any = true;
    }
    if (i < a.n || (!any && a.n)) *bad = true;
    if (x > (neg ? 0x8000000000000000ull : 0x7FFFFFFFFFFFFFFFull)) { *range = true; return true; }
    *v = neg ? (int64_t)(0 - x) : (int64_t)x;
    return true;
}
SBX_HD static SBX_NOINLINE int bi_printf(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    int a0 = 1;
    if (argc > 1 && sbx_eqs(av[1].p, av[1].n, "--")) a0 = 2;
    if (argc > a0 && av[a0].n > 1 && av[a0].p[0] == '-' && av[a0].p[1] == 'v') { S->why = "printf -v"; return SBX_UNSUPPORTED; }
    if (argc <= a0) { sh_errpfx(S, io->err); sb_s(io->err, "printf: usage: printf [-v var] format [arguments]\n"); return 2; }
    const SbxArg &f = av[a0];
    int ai = a0 + 1, st = 0;
    bool stop = false;
    NumDec *D = (NumDec *)sbx_tmp(S->C->A, sizeof(NumDec) + 512);
    uint8_t *body = (uint8_t *)(D + 1);
    do {
        bool conv_seen = false;
        for (uint32_t t = 0; t < f.n && !stop;) {
            uint8_t c = f.p[t];
            if (c == '\\') { if (sh_pf_esc(f.p, f.n, &t, io->out, false, &stop) < 0) { S->why = "printf \\u"; return SBX_UNSUPPORTED; } continue; }
            if (c != '%') { sb_c(io->out, (char)c); t++; continue; }
            if (t + 1 < f.n && f.p[t + 1] == '%') { sb_c(io->out, '%'); t += 2; continue; }
            NumSpec sp; sp.left = sp.plus = sp.space = sp.alt = sp.zero = false; sp.width = 0; sp.prec = -1;
            uint32_t u = t + 1;
            for (; u < f.n; u++) { uint8_t x = f.p[u]; if (x == '-') sp.left = true; else if (x == '+') sp.plus = true; else if (x == ' ') sp.space = true; else if (x == '#') sp.alt = true; else if (x == '0') sp.zero = true; else break; }
            auto take_int = [&](int *out) -> bool {
                SbxArg a = ai < argc ? av[ai++] : SbxArg{(const uint8_t *)"", 0};
                int64_t v; bool bad, range;
                if (!sh_pf_int(a, &v, &bad, &range) || bad || range || v > 1000000 || v < -1000000) return false;
                *out = (int)v; return true;
            };
            if (u < f.n && f.p[u] == '*') { int w; if (!take_int(&w)) { S->why = "printf * width"; return SBX_UNSUPPORTED; } if (w < 0) { sp.left = true; w = -w; } sp.width = w; u++; }
            else while (u < f.n && f.p[u] >= '0' && f.p[u] <= '9') { sp.width = sp.width * 10 + (f.p[u] - '0'); if (sp.width > 1000000) { S->why = "printf width"; return SBX_UNSUPPORTED; } u++; }
            if (u < f.n && f.p[u] == '.') {
                u++; sp.prec = 0;
                if (u < f.n && f.p[u] == '*') { int pr; if (!take_int(&pr)) { S->why = "printf * precision"; return SBX_UNSUPPORTED; } sp.prec = pr < 0 ? -1 : pr; u++; }
                else while (u < f.n && f.p[u] >= '0' && f.p[u] <= '9') { sp.prec = sp.prec * 10 + (f.p[u] - '0'); if (sp.prec > 100000) { S->why = "printf precision"; return SBX_UNSUPPORTED; } u++; }
            }
            while (u < f.n && (f.p[u] == 'l' || f.p[u] == 'h' || f.p[u] == 'L' || f.p[u] == 'q' || f.p[u] == 'j' || f.p[u] == 'z' || f.p[u] == 't')) u++;
            if (u >= f.n) { sb_put(io->out, f.p + t, f.n - t); t = f.n; continue; }
            uint8_t cv = f.p[u];
            sp.conv = (char)cv;
            t = u + 1;
            conv_seen = true;
            SbxArg a = ai < argc ? av[ai++] : SbxArg{(const uint8_t *)"", 0};
            bool have = ai <= argc && a.p != (const uint8_t *)"";
            (void)have;
            switch (cv) {
            case 'd': case 'i': case 'o': case 'u': case 'x': case 'X': {
                int64_t v; bool bad, range;
                if (!sh_pf_int(a, &v, &bad, &range) || range) { S->why = "printf: number out of range"; return SBX_UNSUPPORTED; }
                if (bad) {
                    for (uint32_t k = 0; k < a.n; k++) if (a.p[k] == '\n') { S->why = "printf bad number with a newline"; return SBX_UNSUPPORTED; }
                    sh_errpfx(S, io->err); sb_s(io->err, "printf: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": invalid number\n"); st = 1;
                }
                if (cv == 'd' || cv == 'i') num_putint(io->out, sp, v < 0, v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v, 10, false);
                else { NumSpec g = sp; g.plus = g.space = false; num_putint(io->out, g, false, (uint64_t)v, cv == 'o' ? 8 : cv == 'u' ? 10 : 16, cv == 'X'); }
                break;
            }
            case 'c': { NumSpec g = sp; g.zero = g.plus = g.space = false; num_emit(io->out, g, false, a.p, a.n ? 1 : 0); break; }
            case 's': {
                uint32_t L = sp.prec >= 0 && (uint32_t)sp.prec < a.n ? (uint32_t)sp.prec : a.n;
                NumSpec g = sp; g.zero = g.plus = g.space = false;
                num_emit(io->out, g, false, a.p, (int)L);
                break;
            }
            case 'b': {
                SbxBuf tb; tb.p = (uint8_t *)sbx_alloc(S->C->A, (uint64_t)a.n + 1); tb.n = 0; tb.cap = a.n + 1; tb.trunc = 0;
                if (!tb.p) return SBX_UNSUPPORTED;
                for (uint32_t k = 0; k < a.n && !stop;) {
                    if (a.p[k] == '\\') { if (sh_pf_esc(a.p, a.n, &k, &tb, true, &stop) < 0) { S->why = "printf %b \\u"; return SBX_UNSUPPORTED; } continue; }
                    sb_c(&tb, (char)a.p[k]); k++;
                }
                uint32_t L = sp.prec >= 0 && (uint32_t)sp.prec < tb.n ? (uint32_t)sp.prec : tb.n;
                NumSpec g = sp; g.zero = g.plus = g.space = false;
                num_emit(io->out, g, false, tb.p, (int)L);
                break;
            }
            case 'e': case 'E': case 'f': case 'F': case 'g': case 'G': {
                // the argument as an exact decimal; a rounding tie of an inexact long double declines
                const uint8_t *p = a.p; uint32_t n = a.n;
                while (n && (*p == ' ' || *p == '\t')) { p++; n--; }
                if (n == 0) { p = (const uint8_t *)"0"; n = 1; }
                if (!num_dec_parse(p, n, D)) {
                    int64_t v; bool bad, range;
                    if (sh_pf_int(a, &v, &bad, &range) && !bad && !range && v > -(1ll << 53) && v < (1ll << 53)) {
                        uint8_t tmp[24]; uint32_t k; sh_utoa(v, tmp, &k); num_dec_parse(tmp, k, D);
                    } else { S->why = "printf float argument"; return SBX_UNSUPPORTED; }
                }
                if (D->nd > 18) { S->why = "printf float with many digits"; return SBX_UNSUPPORTED; }
                // would rounding hit an exact tie? (then it depends on the binary value unless the decimal is exact)
                int prec = sp.prec < 0 ? 6 : sp.prec;
                char lc = cv | 32;
                int keep = lc == 'f' ? D->dp + prec : lc == 'e' ? prec + 1 : (prec == 0 ? 1 : prec);
                if (keep >= 0 && keep < D->nd && D->d[keep] == 5 && keep + 1 == D->nd) {
                    // exact in binary iff the reduced denominator is a power of two: N divisible by 5^k
                    int k = D->nd - D->dp;
                    uint64_t N = 0; for (int q = 0; q < D->nd; q++) N = N * 10 + D->d[q];
                    if (k > 27) { S->why = "printf rounding tie"; return SBX_UNSUPPORTED; }
                    uint64_t p5 = 1; for (int q = 0; q < k; q++) p5 *= 5;
                    if (k > 0 && N % p5) { S->why = "printf rounding tie of an inexact value"; return SBX_UNSUPPORTED; }
                }
                if (lc == 'g' && keep >= 0 && keep < D->nd) {
                    // %g chooses its style after rounding; ties near the style boundary are covered by the check above
                }
                if (!num_fmt_dec(io->out, sp, D, body)) { S->why = "printf float format"; return SBX_UNSUPPORTED; }
                break;
            }
            default: S->why = "printf conversion"; return SBX_UNSUPPORTED;
            }
        }
        if (!conv_seen) break;
    } while (ai < argc && !stop);
    return st;
}

SBX_HD static SBX_NOINLINE int bi_cd(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    if (argc < 2 || sbx_eqs(av[1].p, av[1].n, "~")) { S->ncwd = 0; return 0; }
    bool root = av[1].n >= 1; for (uint32_t k = 0; k < av[1].n; k++) if (av[1].p[k] != '/') root = false;
    if (root) { S->cwd[0] = SBX_ROOTDIR_MARK; S->ncwd = 1; return 0; }        // cd /
    int r = sh_path(S, av[1], rel);
    int idx = r < 0 ? -1 : (r == 0 ? 0 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r));
    if (r < 0) { S->why = "cd outside the workspace"; return SBX_UNSUPPORTED; }
    if (r > 0 && (idx < 0 || !(S->C->V->ino[idx].flags & SBX_I_DIR))) {
        sh_errpfx(S, io->err); sb_s(io->err, "cd: "); sb_put(io->err, av[1].p, av[1].n);
        sb_s(io->err, idx < 0 ? ": No such file or directory\n" : ": Not a directory\n");
        return 1;
    }
    for (int k = 0; k < r; k++) S->cwd[k] = rel[k];
    S->ncwd = (uint32_t)r;
    return 0;
}

SBX_HD static inline void sh_pwd(SbxSh *S, SbxBuf *b) { sb_relpath(b, S->cwd, S->ncwd); }

// GNU cat: -A -b -e -E -n -s -t -T -u -v (numbering continues across files)
SBX_HD static SBX_NOINLINE int bi_cat(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool num = false, nonblank = false, ends = false, tabs = false, vis = false, squeeze = false;
    int nf = 0; int st = 0; long line = 1; bool bol = true; int blanks = 0;
    bool opts = true;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!opts || a.n < 2 || a.p[0] != '-') continue;
        if (sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
        if (a.p[1] == '-') {
            if (sbx_eqs(a.p, a.n, "--show-all")) { vis = ends = tabs = true; }
            else if (sbx_eqs(a.p, a.n, "--number")) num = true;
            else if (sbx_eqs(a.p, a.n, "--number-nonblank")) nonblank = true;
            else if (sbx_eqs(a.p, a.n, "--show-ends")) ends = true;
            else if (sbx_eqs(a.p, a.n, "--show-tabs")) tabs = true;
            else if (sbx_eqs(a.p, a.n, "--show-nonprinting")) vis = true;
            else if (sbx_eqs(a.p, a.n, "--squeeze-blank")) squeeze = true;
            else { S->why = "cat flag"; return SBX_UNSUPPORTED; }
            continue;
        }
        for (uint32_t k = 1; k < a.n; k++) {
            switch (a.p[k]) {
                case 'n': num = true; break; case 'b': nonblank = true; break; case 'E': ends = true; break;
                case 'T': tabs = true; break; case 'v': vis = true; break; case 's': squeeze = true; break; case 'u': break;
                case 'A': vis = ends = tabs = true; break; case 'e': vis = ends = true; break; case 't': vis = tabs = true; break;
                default: S->why = "cat flag"; return SBX_UNSUPPORTED;
            }
        }
    }
    if (nonblank) num = false;
    bool plain = !num && !nonblank && !ends && !tabs && !vis && !squeeze;
    opts = true;
    for (int i = 1; i <= argc; i++) {
        const uint8_t *d; uint32_t n;
        if (i == argc) { if (nf) break; d = io->in; n = io->nin; io->took = 1; }
        else {
            const SbxArg &a = av[i];
            if (opts && sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
            if (opts && a.n > 1 && a.p[0] == '-') continue;
            nf++;
            if (sbx_eqs(a.p, a.n, "-")) { d = io->in; n = io->nin; io->took = 1; }
            else if (!sh_readfile(S, io, "cat", a, &d, &n)) { st = 1; continue; }
        }
        if (plain) { sb_put(io->out, d, n); continue; }
        for (uint32_t k = 0; k < n; k++) {
            uint8_t c = d[k];
            if (bol) {
                if (c == '\n') {
                    blanks++;
                    if (squeeze && blanks > 1) continue;
                } else blanks = 0;
                if (num || (nonblank && c != '\n')) { sb_upad(io->out, (uint64_t)line++, 6, ' '); sb_c(io->out, '\t'); }
                bol = false;
            }
            if (c == '\n') { if (ends) sb_c(io->out, '$'); sb_c(io->out, '\n'); bol = true; continue; }
            if (c == '\t') { if (tabs) sb_s(io->out, "^I"); else sb_c(io->out, '\t'); continue; }
            if (vis) {
                if (c >= 128) { sb_s(io->out, "M-"); c -= 128; }
                if (c < 32) { sb_c(io->out, '^'); sb_c(io->out, (char)(c + 64)); }
                else if (c == 127) sb_s(io->out, "^?");
                else sb_c(io->out, (char)c);
                continue;
            }
            sb_c(io->out, (char)c);
        }
    }
    return st;
}

// head / tail
SBX_HD static SBX_NOINLINE int bi_headtail(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool tail) {
    long n = 10; bool bytes = false, from = false; int files[64], nf = 0; bool quiet = false, verbose = false;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n >= 2 && a.p[0] == '-' && a.p[1] >= '0' && a.p[1] <= '9') { SbxArg b{a.p + 1, a.n - 1}; if (!sh_num(b, &n)) return SBX_UNSUPPORTED; continue; }
        if (sbx_eqs(a.p, a.n, "-n") || sbx_eqs(a.p, a.n, "-c")) {
            bytes = a.p[1] == 'c';
            if (i + 1 >= argc) return SBX_UNSUPPORTED;
            const SbxArg &v = av[++i];
            if (tail && v.n && v.p[0] == '+') from = true;
            if (!sh_num(v, &n)) return SBX_UNSUPPORTED;
            continue;
        }
        if (a.n > 2 && a.p[0] == '-' && (a.p[1] == 'n' || a.p[1] == 'c')) {
            bytes = a.p[1] == 'c'; SbxArg v{a.p + 2, a.n - 2};
            if (tail && v.n && v.p[0] == '+') from = true;
            if (!sh_num(v, &n)) return SBX_UNSUPPORTED; continue;
        }
        if (sbx_eqs(a.p, a.n, "-q")) { quiet = true; continue; }
        if (sbx_eqs(a.p, a.n, "-v")) { verbose = true; continue; }
        if (a.n > 1 && a.p[0] == '-') { S->why = "head/tail flag"; return SBX_UNSUPPORTED; }
        if (nf < 64) files[nf++] = i;
    }
    if (tail && from && n > 0) n = n;   // +N: from line N
    int st = 0;
    for (int f = 0; f < (nf ? nf : 1); f++) {
        const uint8_t *d; uint32_t len;
        if (!nf) { d = io->in; len = io->nin; }
        else if (!sh_readfile(S, io, tail ? "tail" : "head", av[files[f]], &d, &len)) {
            // GNU head/tail: "cannot open 'x' for reading"
            st = 1; continue;
        }
        if ((nf > 1 && !quiet) || verbose) {
            if (f) sb_c(io->out, '\n');
            sb_s(io->out, "==> ");
            if (nf) sb_put(io->out, av[files[f]].p, av[files[f]].n); else sb_s(io->out, "standard input");   // head -v: no file
            sb_s(io->out, " <==\n");
        }
        if (bytes) {
            if (!tail) { uint32_t m = n >= 0 ? (n < (long)len ? (uint32_t)n : len) : (len > (uint32_t)(-n) ? len - (uint32_t)(-n) : 0); sb_put(io->out, d, m); }
            else { uint32_t s0 = from ? (n > 0 ? (uint32_t)(n - 1) : 0) : (len > (uint32_t)(n < 0 ? -n : n) ? len - (uint32_t)(n < 0 ? -n : n) : 0); if (s0 < len) sb_put(io->out, d + s0, len - s0); }
            continue;
        }
        long lines = 0; for (uint32_t k = 0; k < len; k++) if (d[k] == '\n') lines++;
        if (len && d[len - 1] != '\n') lines++;
        long a0, a1;   // [a0, a1) line range
        if (!tail) { if (n >= 0) { a0 = 0; a1 = n; } else { a0 = 0; a1 = lines + n; } }
        else if (from) { a0 = n > 0 ? n - 1 : 0; a1 = lines; }
        else { long k = n < 0 ? -n : n; a0 = lines - k; if (a0 < 0) a0 = 0; a1 = lines; }
        long ln = 0;
        for (uint32_t k = 0; k < len && ln < a1;) {
            uint32_t e = k; while (e < len && d[e] != '\n') e++;
            if (ln >= a0) { sb_put(io->out, d + k, e - k); if (e < len) sb_c(io->out, '\n'); }
            ln++; k = e + 1;
        }
    }
    return st;
}

SBX_HD static SBX_NOINLINE int bi_wc(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool l = false, w = false, c = false, m = false; int files[64], nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) {
                if (a.p[k] == 'l') l = true; else if (a.p[k] == 'w') w = true; else if (a.p[k] == 'c') c = true;
                else if (a.p[k] == 'm') m = true; else { S->why = "wc flag"; return SBX_UNSUPPORTED; }
            }
        } else if (nf < 64) files[nf++] = i;
    }
    if (!l && !w && !c && !m) l = w = c = true;
    long tl = 0, tw = 0, tc = 0, tm = 0; int st = 0;
    long (*cnt)[4] = (long (*)[4])sbx_tmp(S->C->A, 66 * 4 * sizeof(long) + 66); bool *ok = (bool *)(cnt + 66);
    int nin = nf ? nf : 1;
    uint64_t total_size = 0;
    for (int f = 0; f < nin; f++) {
        const uint8_t *d; uint32_t len;
        ok[f] = true;
        if (!nf) { d = io->in; len = io->nin; }
        else if (!sh_readfile(S, io, "wc", av[files[f]], &d, &len)) { ok[f] = false; st = 1; continue; }
        long L = 0, W = 0, M = 0; bool inw = false;
        for (uint32_t k = 0; k < len; k++) {
            uint8_t x = d[k];
            if (x == '\n') L++;
            if ((x & 0xC0) != 0x80) M++;
            bool sp = x == ' ' || x == '\n' || x == '\t' || x == '\r' || x == '\v' || x == '\f';
            if (!sp && !inw) { W++; inw = true; } else if (sp) inw = false;
        }
        cnt[f][0] = L; cnt[f][1] = W; cnt[f][2] = M; cnt[f][3] = len;
        tl += L; tw += W; tm += M; tc += len; total_size += len;
    }
    int ncols = l + w + m + c;
    int width = 1;
    if (!(ncols == 1 && nin == 1)) {
        if (!nf) width = 7;
        else { uint64_t t = total_size; width = 1; while (t >= 10) { t /= 10; width++; } }
    }
    auto row = [&](long L, long W, long M, long Cc, const SbxArg *name) {
        bool first = true;
        long vals[4] = {L, W, M, Cc}; bool on[4] = {l, w, m, c};
        for (int k = 0; k < 4; k++) if (on[k]) {
            if (!first) sb_c(io->out, ' ');
            sb_upad(io->out, (uint64_t)vals[k], first && ncols == 1 && nin == 1 ? 0 : width, ' ');
            first = false;
        }
        if (name) { sb_c(io->out, ' '); sb_put(io->out, name->p, name->n); }
        sb_c(io->out, '\n');
    };
    for (int f = 0; f < nin; f++) if (ok[f]) row(cnt[f][0], cnt[f][1], cnt[f][2], cnt[f][3], nf ? &av[files[f]] : 0);
    if (nf > 1) { SbxArg t{(const uint8_t *)"total", 5}; row(tl, tw, tm, tc, &t); }
    return st;
}

// ls: GNU semantics for non-tty output (one entry per line), -l with a fixed owner and logical dates.
SBX_HD static inline uint32_t sh_ls_size_str(uint64_t sz, bool human, char *t) {
    uint32_t k = 0;
    if (!human || sz < 1024) { char r[24]; int q = 0; do { r[q++] = (char)('0' + sz % 10); sz /= 10; } while (sz); while (q) t[k++] = r[--q]; return k; }
    const char *u = "KMGT"; int e = -1; uint64_t v10 = sz * 10;
    while (v10 >= 10240 && e < 3) { v10 = (v10 + 1023) / 1024; e++; }
    if (v10 < 100) { t[k++] = (char)('0' + v10 / 10); t[k++] = '.'; t[k++] = (char)('0' + v10 % 10); }
    else { uint64_t v = (v10 + 9) / 10; char r[24]; int q = 0; do { r[q++] = (char)('0' + v % 10); v /= 10; } while (v); while (q) t[k++] = r[--q]; }
    t[k++] = u[e];
    return k;
}
SBX_HD static SBX_NOINLINE void sh_ls_long(SbxSh *S, SbxBuf *o, int idx, const uint8_t *name, uint32_t nn, bool human, int wsize = 0) {
    SbxVfs *V = S->C->V;
    bool dir = idx < 0 || (V->ino[idx].flags & SBX_I_DIR);
    uint32_t mode = idx < 0 ? 0755 : V->ino[idx].mode;
    sb_c(o, dir ? 'd' : '-');
    const char *rwx = "rwxrwxrwx";
    for (int b = 8; b >= 0; b--) sb_c(o, (mode >> b) & 1 ? rwx[8 - b] : '-');
    sb_s(o, dir ? " 2 agent agent " : " 1 agent agent ");
    uint64_t sz = dir ? 4096 : V->ino[idx].size;
    char t[32]; uint32_t tn = sh_ls_size_str(sz, human, t);
    for (int k = (int)tn; k < wsize; k++) sb_c(o, ' ');
    sb_put(o, (const uint8_t *)t, tn);
    sb_s(o, " Jan  1 00:00 ");
    sb_put(o, name, nn);
    sb_c(o, '\n');
}

SBX_HD static inline void sh_ls_putname(SbxBuf *o, const uint8_t *name, uint32_t nn, bool esc) {
    if (!esc) { sb_put(o, name, nn); return; }
    for (uint32_t i = 0; i < nn; i++) {
        uint8_t c = name[i];
        if (c == ' ' || c == '\\') { sb_c(o, '\\'); sb_c(o, (char)c); }
        else if (c == '\n') sb_s(o, "\\n");
        else if (c == '\t') sb_s(o, "\\t");
        else if (c == '\r') sb_s(o, "\\r");
        else if (c < 0x20 || c >= 0x7f) {
            sb_c(o, '\\'); sb_c(o, (char)('0' + ((c >> 6) & 7))); sb_c(o, (char)('0' + ((c >> 3) & 7))); sb_c(o, (char)('0' + (c & 7)));
        } else sb_c(o, (char)c);
    }
}

SBX_HD static SBX_NOINLINE int bi_ls(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool lng = false, all = false, almost = false, rec = false, cls = false, dironly = false, human = false, rev = false, tsort = false, esc = false;
    int ops[64], nops = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) {
                switch (a.p[k]) {
                case 'l': lng = true; break; case 'a': all = true; break; case 'A': almost = true; break;
                case 'R': rec = true; break; case 'F': cls = true; break; case 'd': dironly = true; break;
                case 'h': human = true; break; case '1': break; case 'r': rev = true; break; case 't': tsort = true; break;
                case 'b': esc = true; break;
                default: S->why = "ls flag"; return SBX_UNSUPPORTED;
                }
            }
        } else if (nops < 64) ops[nops++] = i;
    }
    SbxVfs *V = S->C->V;
    SbxBuf *o = io->out;
    int st = 0;
    // operands: files first, then directories (GNU)
    SbxArg dot{(const uint8_t *)".", 1};
    int nlist = nops ? nops : 1;
    int *dirs = (int *)sbx_alloc(S->C->A, 4ull * (nlist + 1));
    uint8_t **drel = (uint8_t **)sbx_alloc(S->C->A, sizeof(uint8_t *) * (nlist + 1));
    uint32_t *dn = (uint32_t *)sbx_alloc(S->C->A, 4ull * (nlist + 1));
    if (!dirs || !drel || !dn) return SBX_UNSUPPORTED;
    int nd = 0, nfiles = 0;
    int *fops = (int *)sbx_alloc(S->C->A, 4ull * (nlist + 1)), *fidx = (int *)sbx_alloc(S->C->A, 4ull * (nlist + 1));
    if (!fops || !fidx) return SBX_UNSUPPORTED;
    for (int k = 0; k < nlist; k++) {
        const SbxArg &a = nops ? av[ops[k]] : dot;
        uint8_t *rel = (uint8_t *)sbx_alloc(S->C->A, SBX_PATH_MAX);
        if (!rel) return SBX_UNSUPPORTED;
        int r = sh_path(S, a, rel);
        if (r < 0) { S->why = "ls outside workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -1 : sbx_vfs_lookup(V, rel, (uint32_t)r);
        if (r > 0 && idx < 0) {
            sb_s(io->err, "ls: cannot access "); sb_quote_any(io->err, a.p, a.n, true); sb_s(io->err, ": No such file or directory\n");
            st = 2; continue;
        }
        bool isdir = r == 0 || (V->ino[idx].flags & SBX_I_DIR);
        if (!isdir || dironly) { fops[nfiles] = k; fidx[nfiles] = idx; nfiles++; }
        else { dirs[nd] = k; drel[nd] = rel; dn[nd] = (uint32_t)r; nd++; }
    }
    {   // file operands first, sorted like directory entries
        int *ord = (int *)sbx_alloc(S->C->A, 4ull * (nfiles + 1));
        if (!ord) return SBX_UNSUPPORTED;
        for (int f = 0; f < nfiles; f++) ord[f] = f;
        sbx_sort(ord, nfiles, [&](int x, int y) {
            const SbxArg &ax = av[ops[fops[x]]], &ay = av[ops[fops[y]]];
            if (tsort && fidx[x] >= 0 && fidx[y] >= 0 && V->ino[fidx[x]].mtime != V->ino[fidx[y]].mtime)
                return (V->ino[fidx[x]].mtime > V->ino[fidx[y]].mtime) != rev;
            int c = sbx_cmp(ax.p, ax.n, ay.p, ay.n); return rev ? c > 0 : c < 0;
        });
        int wsz = 1;
        if (lng) for (int f = 0; f < nfiles; f++) { char t[32]; int ix2 = fidx[f]; bool d2 = ix2 < 0 || (V->ino[ix2].flags & SBX_I_DIR);
            int w2 = (int)sh_ls_size_str(d2 ? 4096 : V->ino[ix2].size, human, t); if (w2 > wsz) wsz = w2; }
        for (int q = 0; q < nfiles; q++) {
            int f = ord[q];
            const SbxArg &a = nops ? av[ops[fops[f]]] : dot;
            int idx = fidx[f];
            bool isdir = idx < 0 || (V->ino[idx].flags & SBX_I_DIR);
            if (lng) sh_ls_long(S, o, idx, a.p, a.n, human, wsz);
            else { sh_ls_putname(o, a.p, a.n, esc); if (cls && isdir) sb_c(o, '/'); sb_c(o, '\n'); }
        }
    }
    int *kids = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1));
    if (!kids) return SBX_UNSUPPORTED;
    {   // directory operands in name order
        int *ord = (int *)sbx_alloc(S->C->A, 4ull * (nd + 1));
        if (!ord) return SBX_UNSUPPORTED;
        for (int d = 0; d < nd; d++) ord[d] = d;
        sbx_sort(ord, nd, [&](int x, int y) {
            const SbxArg &ax = nops ? av[ops[dirs[x]]] : dot, &ay = nops ? av[ops[dirs[y]]] : dot;
            int c = sbx_cmp(ax.p, ax.n, ay.p, ay.n); return rev ? c > 0 : c < 0;
        });
        int *d2 = (int *)sbx_alloc(S->C->A, 4ull * (nd + 1)); uint8_t **r2 = (uint8_t **)sbx_alloc(S->C->A, sizeof(uint8_t *) * (nd + 1)); uint32_t *n2 = (uint32_t *)sbx_alloc(S->C->A, 4ull * (nd + 1));
        if (!d2 || !r2 || !n2) return SBX_UNSUPPORTED;
        for (int d = 0; d < nd; d++) { d2[d] = dirs[ord[d]]; r2[d] = drel[ord[d]]; n2[d] = dn[ord[d]]; }
        for (int d = 0; d < nd; d++) { dirs[d] = d2[d]; drel[d] = r2[d]; dn[d] = n2[d]; }
    }
    // a work list for -R: (rel path, display name)
    for (int d = 0; d < nd; d++) {
        const SbxArg &a = nops ? av[ops[dirs[d]]] : dot;
        // recursive traversal: stack of directories (display path built from a + relative suffix)
        int stack_n = 1;
        uint8_t **stk = (uint8_t **)sbx_alloc(S->C->A, sizeof(uint8_t *) * 4096);
        uint32_t *stkn = (uint32_t *)sbx_alloc(S->C->A, 4 * 4096);
        if (!stk || !stkn) return SBX_UNSUPPORTED;
        stk[0] = drel[d]; stkn[0] = dn[d];
        bool first_dir = true;
        int wsz = 1;
        while (stack_n) {
            stack_n--;
            uint8_t *rel = stk[stack_n]; uint32_t r = stkn[stack_n];
            int m = 0;
            for (uint32_t ce = sbx_vfs_child_head(V, rel, r); ce && ce <= V->n_ino; ce = V->ino[ce - 1].next_sib) {
                uint32_t k = ce - 1;
                const SbxInode &I = V->ino[k];
                if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
                uint32_t s0 = r ? r + 1 : 0;
                bool hidden = V->paths[I.path_off + s0] == '.';
                if (hidden && !all && !almost) continue;
                kids[m++] = (int)k;
            }
            sbx_sort(kids, m, [&](int x, int y) {
                if (tsort && V->ino[x].mtime != V->ino[y].mtime) return (V->ino[x].mtime > V->ino[y].mtime) != rev;
                uint32_t s0 = r ? r + 1 : 0;
                int c = sbx_cmp(V->paths + V->ino[x].path_off + s0, V->ino[x].path_len - s0, V->paths + V->ino[y].path_off + s0, V->ino[y].path_len - s0);
                return rev ? c > 0 : c < 0;
            });
            if (nd + nfiles > 1 || rec) {
                if (!(first_dir && nfiles == 0 && d == 0)) sb_c(o, '\n');
                // display path: operand + suffix
                sb_put(o, a.p, a.n);
                if (r > dn[d]) { if (a.n && a.p[a.n - 1] != '/') sb_c(o, '/'); sb_put(o, rel + (dn[d] ? dn[d] + 1 : 0), r - (dn[d] ? dn[d] + 1 : 0)); }
                sb_s(o, ":\n");
            }
            first_dir = false;
            if (lng) {
                uint64_t blocks = 0;
                for (int k = 0; k < m; k++) { const SbxInode &I = V->ino[kids[k]]; blocks += (I.flags & SBX_I_DIR) ? 4 : ((I.size + 4095) / 4096) * 4; }
                if (all) blocks += 8;
                sb_s(o, "total ");
                if (human && blocks) { char t[32]; uint32_t tn = sh_ls_size_str(blocks * 1024, true, t); sb_put(o, (const uint8_t *)t, tn); }
                else sb_u(o, blocks);
                sb_c(o, '\n');
                wsz = 1;
                { char t[32]; if (all) wsz = (int)sh_ls_size_str(4096, human, t);
                  for (int k = 0; k < m; k++) { const SbxInode &I = V->ino[kids[k]]; int w2 = (int)sh_ls_size_str((I.flags & SBX_I_DIR) ? 4096 : I.size, human, t); if (w2 > wsz) wsz = w2; } }
                if (all) { sh_ls_long(S, o, -1, (const uint8_t *)".", 1, human, wsz); sh_ls_long(S, o, -1, (const uint8_t *)"..", 2, human, wsz); }
            } else if (all) sb_s(o, ".\n..\n");
            for (int k = 0; k < m; k++) {
                const SbxInode &I = V->ino[kids[k]];
                uint32_t s0 = r ? r + 1 : 0;
                const uint8_t *nm = V->paths + I.path_off + s0; uint32_t nl = I.path_len - s0;
                if (lng) sh_ls_long(S, o, kids[k], nm, nl, human, wsz);
                else { sh_ls_putname(o, nm, nl, esc); if (cls && (I.flags & SBX_I_DIR)) sb_c(o, '/'); sb_c(o, '\n'); }
            }
            if (rec) {   // push subdirectories in reverse order so they come out sorted
                for (int k = m - 1; k >= 0; k--) {
                    const SbxInode &I = V->ino[kids[k]];
                    if (!(I.flags & SBX_I_DIR) || stack_n >= 4096) continue;
                    stk[stack_n] = V->paths + I.path_off; stkn[stack_n] = I.path_len; stack_n++;
                }
            }
        }
    }
    return st;
}

SBX_HD static SBX_NOINLINE int bi_mkdir(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool p = false; int st = 0;
    for (int i = 1; i < argc; i++) if (av[i].n > 1 && av[i].p[0] == '-') {
        for (uint32_t k = 1; k < av[i].n; k++) { if (av[i].p[k] == 'p') p = true; else if (av[i].p[k] != 'v') return SBX_UNSUPPORTED; }
    }
    for (int i = 1; i < argc; i++) {
        if (av[i].n > 1 && av[i].p[0] == '-') continue;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sh_path(S, av[i], rel);
        if (r < 0) { S->why = "mkdir outside workspace"; return SBX_UNSUPPORTED; }
        if (r == 0) { if (!p) { sb_s(io->err, "mkdir: cannot create directory \u2018"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "\u2019: File exists\n"); st = 1; } continue; }
        int e = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (e >= 0) {
            if (!p || !(S->C->V->ino[e].flags & SBX_I_DIR)) { sb_s(io->err, "mkdir: cannot create directory \u2018"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "\u2019: File exists\n"); st = 1; }
            continue;
        }
        // parent must exist unless -p
        uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
        if (!p && pl > 0) {
            int pi = sbx_vfs_lookup(S->C->V, rel, pl - 1);
            if (pi < 0) { sb_s(io->err, "mkdir: cannot create directory \u2018"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "\u2019: No such file or directory\n"); st = 1; continue; }
        }
        if (!sbx_vfs_parents(S->C->V, rel, (uint32_t)r) || sbx_vfs_get(S->C->V, rel, (uint32_t)r, true) < 0) return SBX_UNSUPPORTED;
    }
    return st;
}

SBX_HD static SBX_NOINLINE int bi_touch(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    for (int i = 1; i < argc; i++) {
        if (av[i].n > 1 && av[i].p[0] == '-') return SBX_UNSUPPORTED;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sh_path(S, av[i], rel);
        if (r <= 0) return SBX_UNSUPPORTED;
        int e = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (e >= 0 && S->C->V->sealed && SBX_SEALED(rel[0])) { S->why = "read-only /skills or /usr"; return SBX_UNSUPPORTED; }
        if (e >= 0) { S->C->V->ino[e].mtime = ++S->C->V->clock; continue; }
        uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
        if (pl > 0 && sbx_vfs_lookup(S->C->V, rel, pl - 1) < 0) {
            sb_s(io->err, "touch: cannot touch "); sb_quote_any(io->err, av[i].p, av[i].n, true); sb_s(io->err, ": No such file or directory\n");
            return 1;
        }
        if (sbx_vfs_write(S->C->V, rel, (uint32_t)r, (const uint8_t *)"", 0) < 0) return SBX_UNSUPPORTED;
    }
    return 0;
}

SBX_HD static inline void sh_rm_tree(SbxVfs *V, const uint8_t *rel, uint32_t r) {
    for (uint32_t k = 0; k < V->n_ino; k++) if (sbx_vfs_under(V, (int)k, rel, r, false)) sbx_vfs_unlink(V, (int)k);
}

SBX_HD static SBX_NOINLINE int bi_rm(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool rmdir) {
    bool rec = false, force = false; int st = 0;
    for (int i = 1; i < argc; i++) if (av[i].n > 1 && av[i].p[0] == '-') {
        for (uint32_t k = 1; k < av[i].n; k++) {
            uint8_t c = av[i].p[k];
            if (c == 'r' || c == 'R') rec = true; else if (c == 'f') force = true; else if (c != 'v' && c != 'd') return SBX_UNSUPPORTED;
        }
    }
    SbxVfs *V = S->C->V;
    for (int i = 1; i < argc; i++) {
        if (av[i].n > 1 && av[i].p[0] == '-') continue;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sh_path(S, av[i], rel);
        if (r < 0) { S->why = "rm outside workspace"; return SBX_UNSUPPORTED; }
        if (r == 0) { sb_s(io->err, rmdir ? "rmdir: failed to remove '" : "rm: refusing to remove '.' or '..' directory: skipping '"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "'\n"); st = 1; continue; }
        int e = sbx_vfs_lookup(V, rel, (uint32_t)r);
        if (e < 0) {
            if (!force) {
                sb_s(io->err, rmdir ? "rmdir: failed to remove " : "rm: cannot remove "); sb_quote_any(io->err, av[i].p, av[i].n, true);
                sb_s(io->err, ": No such file or directory\n"); st = 1;
            }
            continue;
        }
        bool dir = V->ino[e].flags & SBX_I_DIR;
        if (rmdir) {
            bool empty = true;
            for (uint32_t ce = sbx_vfs_child_head(V, rel, (uint32_t)r); ce && ce <= V->n_ino; ce = V->ino[ce - 1].next_sib)
                if ((V->ino[ce - 1].flags & (SBX_I_USED | SBX_I_DEAD)) == SBX_I_USED) { empty = false; break; }
            if (!dir) { sb_s(io->err, "rmdir: failed to remove '"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "': Not a directory\n"); st = 1; continue; }
            if (!empty) { sb_s(io->err, "rmdir: failed to remove '"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "': Directory not empty\n"); st = 1; continue; }
            sbx_vfs_unlink(V, e); continue;
        }
        if (dir && !rec) { sb_s(io->err, "rm: cannot remove '"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "': Is a directory\n"); st = 1; continue; }
        if (dir) sh_rm_tree(V, rel, (uint32_t)r);
        sbx_vfs_unlink(V, e);
    }
    return st;
}

// cp / mv (files and, with -r or for mv, directory trees)
SBX_HD static SBX_NOINLINE int bi_cpmv(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool mv) {
    bool rec = mv, force = true; (void)force;
    int ops[64], n = 0;
    bool opts = true;
    for (int i = 1; i < argc; i++) {
        if (opts && sbx_eqs(av[i].p, av[i].n, "--")) { opts = false; continue; }
        if (opts && av[i].n > 1 && av[i].p[0] == '-') {
            for (uint32_t k = 1; k < av[i].n; k++) { uint8_t c = av[i].p[k]; if (c == 'r' || c == 'R' || c == 'a') rec = true; else if (c != 'f' && c != 'p') { S->why = "cp / mv option"; return SBX_UNSUPPORTED; } }
        } else if (n < 64) ops[n++] = i;
        else return SBX_UNSUPPORTED;
    }
    if (n < 2) { sb_s(io->err, mv ? "mv: missing destination file operand\n" : "cp: missing destination file operand\n"); return 1; }
    SbxVfs *V = S->C->V;
    uint8_t *drel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    int dr = sh_path(S, av[ops[n - 1]], drel);
    if (dr < 0) { S->why = "cp/mv outside workspace"; return SBX_UNSUPPORTED; }
    int di = dr == 0 ? -2 : sbx_vfs_lookup(V, drel, (uint32_t)dr);
    bool dst_dir = di == -2 || (di >= 0 && (V->ino[di].flags & SBX_I_DIR));
    if (n > 2 && !dst_dir) { sb_s(io->err, mv ? "mv: target '" : "cp: target '"); sb_put(io->err, av[ops[n - 1]].p, av[ops[n - 1]].n); sb_s(io->err, "' is not a directory\n"); return 1; }
    int st = 0;
    for (int k = 0; k < n - 1; k++) {
        uint8_t *srel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int sr = sh_path(S, av[ops[k]], srel);
        if (sr < 0 || (sr == 0 && (mv || !rec || dr == 0 || !SBX_RESERVED(drel[0])))) { S->why = "cp/mv source"; return SBX_UNSUPPORTED; }
        if (sr == 0) {                    // cp -r /workspace DIR (outside the workspace, e.g. /tmp): the whole tree
            uint8_t *t = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t tn = 0;
            for (int q = 0; q < dr; q++) t[tn++] = drel[q];
            if (dst_dir) { const char *w = "/workspace"; for (int q = 0; w[q]; q++) t[tn++] = (uint8_t)w[q]; }
            if (!sbx_vfs_parents(V, t, tn) || sbx_vfs_get(V, t, tn, true) < 0) return SBX_UNSUPPORTED;
            uint32_t nino = V->n_ino;
            for (uint32_t q = 0; q < nino; q++) {
                const SbxInode I = V->ino[q];
                if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED || !I.path_len || SBX_RESERVED(V->paths[I.path_off])) continue;
                uint8_t *np2 = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t nn2 = 0;
                for (uint32_t z = 0; z < tn; z++) np2[nn2++] = t[z];
                np2[nn2++] = '/';
                for (uint32_t z = 0; z < I.path_len && nn2 < SBX_PATH_MAX - 1; z++) np2[nn2++] = V->paths[I.path_off + z];
                int ni;
                if (I.flags & SBX_I_DIR) { if (!sbx_vfs_parents(V, np2, nn2) || (ni = sbx_vfs_get(V, np2, nn2, true)) < 0) return SBX_UNSUPPORTED; }
                else if ((ni = sbx_vfs_write(V, np2, nn2, sbx_vfs_data(V, (int)q), I.size)) < 0) return SBX_UNSUPPORTED;
                V->ino[ni].mode = I.mode;
            }
            continue;
        }
        int si = sbx_vfs_lookup(V, srel, (uint32_t)sr);
        if (si < 0) {
            sb_s(io->err, mv ? "mv: cannot stat " : "cp: cannot stat "); sb_quote_any(io->err, av[ops[k]].p, av[ops[k]].n, true);
            sb_s(io->err, ": No such file or directory\n"); st = 1; continue;
        }
        // destination path
        uint8_t *t = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t tn = 0;
        for (int q = 0; q < dr; q++) t[tn++] = drel[q];
        if (dst_dir) {
            uint32_t b = (uint32_t)sr; while (b > 0 && srel[b - 1] != '/') b--;
            if (b < (uint32_t)sr && SBX_RESERVED(srel[b])) b++;
            if (tn) t[tn++] = '/';
            for (uint32_t q = b; q < (uint32_t)sr && tn < SBX_PATH_MAX - 1; q++) t[tn++] = srel[q];
        }
        if (sbx_eq(t, tn, srel, (uint32_t)sr)) { sb_s(io->err, mv ? "mv: '" : "cp: '"); sb_put(io->err, av[ops[k]].p, av[ops[k]].n); sb_s(io->err, "' and '"); sb_put(io->err, av[ops[n-1]].p, av[ops[n-1]].n); sb_s(io->err, "' are the same file\n"); st = 1; continue; }
        bool sdir = V->ino[si].flags & SBX_I_DIR;
        if (sdir && !rec) { sb_s(io->err, "cp: -r not specified; omitting directory '"); sb_put(io->err, av[ops[k]].p, av[ops[k]].n); sb_s(io->err, "'\n"); st = 1; continue; }
        if (!sdir) {
            // copy the bytes (the source stays valid: data is append-only)
            const uint8_t *d = sbx_vfs_data(V, si); uint32_t len = V->ino[si].size;
            int ti = sbx_vfs_lookup(V, t, tn);
            if (ti >= 0 && (V->ino[ti].flags & SBX_I_DIR)) return SBX_UNSUPPORTED;
            if (sbx_vfs_write(V, t, tn, d, len) < 0) return SBX_UNSUPPORTED;
            if (mv) { int s2 = sbx_vfs_lookup(V, srel, (uint32_t)sr); if (s2 >= 0) sbx_vfs_unlink(V, s2); }
            continue;
        }
        // directory tree
        if (sbx_vfs_parents(V, t, tn), sbx_vfs_get(V, t, tn, true) < 0) return SBX_UNSUPPORTED;
        uint32_t nino = V->n_ino;
        for (uint32_t q = 0; q < nino; q++) {
            if (!sbx_vfs_under(V, (int)q, srel, (uint32_t)sr, false)) continue;
            const SbxInode I = V->ino[q];
            uint8_t *np2 = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t nn2 = 0;
            for (uint32_t z = 0; z < tn; z++) np2[nn2++] = t[z];
            for (uint32_t z = (uint32_t)sr; z < I.path_len && nn2 < SBX_PATH_MAX - 1; z++) np2[nn2++] = V->paths[I.path_off + z];
            if (I.flags & SBX_I_DIR) { if (!sbx_vfs_parents(V, np2, nn2) || sbx_vfs_get(V, np2, nn2, true) < 0) return SBX_UNSUPPORTED; }
            else if (sbx_vfs_write(V, np2, nn2, sbx_vfs_data(V, (int)q), I.size) < 0) return SBX_UNSUPPORTED;
        }
        if (mv) { sh_rm_tree(V, srel, (uint32_t)sr); int s2 = sbx_vfs_lookup(V, srel, (uint32_t)sr); if (s2 >= 0) sbx_vfs_unlink(V, s2); }
    }
    return st;
}

#include "sbx_sh_lang.h"
