// sbx_make.h - `make` on the GPU workspace: a GNU Make 4.2.1 subset (the jail's make), host- and device-compilable.
//
// Reads GNUmakefile / makefile / Makefile (or -f FILE) from the agent's VFS, with variables (= := ::= ?= += !=,
// override, export, define/endef, target-specific), conditionals (ifeq ifneq ifdef ifndef else endif), include /
// -include (e.g. the .d files of -MMD), explicit, pattern, static-pattern and built-in rules (%.o: %.c, %: %.c,
// %: %.o), .PHONY, order-only prerequisites, automatic variables ($@ $< $^ $+ $? $* $| and their D/F forms) and the
// text functions (subst patsubst strip findstring filter filter-out sort word words wordlist firstword lastword
// dir notdir suffix basename addsuffix addprefix join wildcard realpath abspath if or and foreach call value
// origin flavor shell error warning info eval). Targets are remade by mtime (the VFS's logical clock); every
// recipe line runs in a fresh GPU shell (sbx_sh_*), so compiles in recipes reach the GPU C toolchain (cvm) and
// `$(MAKE)` recursion works. Options: -C -f -n -s -k -i -B -q -r -R -e -j (serial) -w --no-print-directory -p
// (a reduced database) --version. Messages follow GNU make 4.2.1. Anything else (vpath, -d, archive members,
// .SECONDEXPANSION, ...) declines with a reason, so a result is never a guess.
//
// Included at the end of sbx_sh_exec.h (after sbx_sh_run.h): recipes run through the shell's own interpreter.
#pragma once

#define MK_MAXVAR 768
#define MK_MAXFILE 1536
#define MK_MAXPAT 96
#define MK_MAXDEPTH 24
#define MK_MAXINC 6

// GPU stack: recipes run in nested GPU shells (make -> shell -> cc / make), so make needs more stack than the
// shell's default guard room (SBX_SH_STACK). The host sets g_mk_stack_room (bytes usable past the shell's start)
// after raising the stack limit (agentd: AGENTD_STACK); 0 keeps the shell's room, and a make whose recipes would
// not fit declines ("not available") instead of overflowing. MK_SHELL_CHAIN: what one nested shell level takes
// before its own guarded recursion (measured with cc_gpu_test).
#ifdef __CUDACC__
static __device__ uint32_t g_mk_stack_room;
static __device__ unsigned long long g_mk_stack_max;    // deepest use seen (tests)
#endif
#define MK_SHELL_CHAIN 4096
SBX_HD static inline uint32_t mk_room(const SbxSh *S) {
#ifdef __CUDA_ARCH__
    return g_mk_stack_room > (S->stack_room ? S->stack_room : (uint32_t)SBX_SH_STACK) ? g_mk_stack_room : (S->stack_room ? S->stack_room : (uint32_t)SBX_SH_STACK);
#else
    (void)S; return 0;
#endif
}
SBX_HD static inline uint32_t mk_used(const SbxSh *S) {
#ifdef __CUDA_ARCH__
    const uintptr_t sp = sbx_sp();
    const uint32_t u = S->sp0 > sp ? (uint32_t)(S->sp0 - sp) : 0;
    atomicMax(&g_mk_stack_max, (unsigned long long)u);
    return u;
#else
    (void)S; return 0;
#endif
}

enum { MKO_DEFAULT = 0, MKO_ENV, MKO_FILE, MKO_CMDLINE, MKO_OVERRIDE, MKO_AUTO };

struct MkVar { SbxArg name, val; uint8_t flavor /*0 recursive, 1 simple*/, origin, exported, append_ts; int tgt; };
struct MkLines { SbxArg *l; int *ln; int n, cap; };
struct MkFile {
    SbxArg name;
    int *dep; uint8_t *oo; int nd, cd;
    MkLines rec; const uint8_t *recfile; uint32_t nrecfile;
    int rule_line, rule_seq;
    uint8_t has_rec, phony, target, state, remade, failed, exists, isdir, dcolon, pat_done, precious;
    uint32_t mtime;
    SbxArg stem;
};
struct MkPat {
    SbxArg *tg; int ntg;
    SbxArg *pre; int npre;
    SbxArg *oo; int noo;
    MkLines rec; int line; uint8_t builtin;
    const uint8_t *file; uint32_t nfile;
};
struct MkBuf { uint8_t *p; uint32_t n, cap; };
struct MkCond { uint8_t taking, seen_true, in_else; };

struct Mk {
    SbxSh *S; SbxIO *io; SbxArena *A;
    int rule_seq;                                    // rules read so far (recipe ownership)
    MkVar *v; int nv;
    MkFile *f; int nf;
    MkPat *pat; int npat;
    uint8_t opt_n, opt_s, opt_k, opt_i, opt_B, opt_q, opt_r, opt_R, opt_e, opt_p, opt_w, opt_nopd, opt_t;
    int level;
    uint8_t pfx[16]; uint32_t npfx;
    uint8_t cwd[SBX_PATH_MAX]; uint32_t ncwd;        // the make's directory (after -C)
    const char *why;                                 // decline reason (SBX_UNSUPPORTED)
    bool fatal;                                      // a "*** ...  Stop." was printed
    int status;
    int cur;                                         // file whose recipe expands now (automatic variables), -1
    int curvar;                                      // target-specific variables of this file apply (-1: none)
    int exp_depth;
    const uint8_t *fname; uint32_t nfname; int lineno; // reading position (messages)
    SbxArg default_goal; bool have_default;
    int inc_depth;
    MkCond cond[32]; int ncond;
    bool ran_any;                                    // a recipe line ran (or would have, under -n)
    SbxArg cmdvars[32]; int ncmdvars;                // command-line assignments (MAKEFLAGS for sub-makes)
    bool oneshell;
};

// ------------------------------------------------------------------ small helpers
SBX_HD static inline bool mk_sp(uint8_t c) { return c == ' ' || c == '\t'; }
SBX_HD static inline bool mk_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
SBX_HD static inline SbxArg mk_trim(SbxArg a) {
    while (a.n && mk_ws(a.p[0])) { a.p++; a.n--; }
    while (a.n && mk_ws(a.p[a.n - 1])) a.n--;
    return a;
}
SBX_HD static inline bool mk_eq(SbxArg a, const char *s) { return sbx_eqs(a.p, a.n, s); }
SBX_HD static inline bool mk_eqa(SbxArg a, SbxArg b) { return sbx_eq(a.p, a.n, b.p, b.n); }
SBX_HD static inline bool mk_starts(SbxArg a, const char *s) { uint32_t n = sbx_strlen(s); return a.n >= n && sbx_eq(a.p, n, (const uint8_t *)s, n); }

SBX_HD static inline bool mb_grow(Mk *M, MkBuf *b, uint32_t need) {
    if (b->n + need <= b->cap) return true;
    uint32_t nc = b->cap ? b->cap * 2 : 256;
    while (nc < b->n + need) nc *= 2;
    uint8_t *np = (uint8_t *)sbx_alloc(M->A, nc);
    if (!np) { if (!M->why) M->why = "make: out of memory"; return false; }
    for (uint32_t k = 0; k < b->n; k++) np[k] = b->p[k];
    b->p = np; b->cap = nc;
    return true;
}
SBX_HD static inline bool mb_put(Mk *M, MkBuf *b, const uint8_t *p, uint32_t n) {
    if (!mb_grow(M, b, n)) return false;
    for (uint32_t k = 0; k < n; k++) b->p[b->n + k] = p[k];
    b->n += n;
    return true;
}
SBX_HD static inline bool mb_c(Mk *M, MkBuf *b, uint8_t c) { return mb_put(M, b, &c, 1); }
SBX_HD static inline bool mb_s(Mk *M, MkBuf *b, const char *s) { return mb_put(M, b, (const uint8_t *)s, sbx_strlen(s)); }
SBX_HD static inline SbxArg mb_arg(const MkBuf &b) { return SbxArg{b.p, b.n}; }
SBX_HD static inline SbxArg mk_dup(Mk *M, const uint8_t *p, uint32_t n) {
    uint8_t *d = (uint8_t *)sbx_alloc(M->A, n + 1);
    if (!d) { if (!M->why) M->why = "make: out of memory"; return SbxArg{(const uint8_t *)"", 0}; }
    for (uint32_t k = 0; k < n; k++) d[k] = p[k];
    d[n] = 0;
    return SbxArg{d, n};
}
// next whitespace-separated word of s from *i; false at the end
SBX_HD static inline bool mk_word(SbxArg s, uint32_t *i, SbxArg *w) {
    uint32_t k = *i;
    while (k < s.n && mk_ws(s.p[k])) k++;
    if (k >= s.n) { *i = k; return false; }
    uint32_t b = k;
    while (k < s.n && !mk_ws(s.p[k])) k++;
    *w = SbxArg{s.p + b, k - b}; *i = k;
    return true;
}
SBX_HD static inline int mk_nwords(SbxArg s) { uint32_t i = 0; SbxArg w; int n = 0; while (mk_word(s, &i, &w)) n++; return n; }

// "make: " / "make[1]: " message prefix
SBX_HD static inline void mk_pfx(Mk *M, SbxBuf *b) { sb_put(b, M->pfx, M->npfx); sb_s(b, ": "); }
// a fatal error: "make: *** MSG.  Stop." (or "Makefile:N: *** MSG.  Stop.")
SBX_HD static void mk_fatal_at(Mk *M, bool at, const char *m1, SbxArg a1, const char *m2) {
    SbxBuf *e = M->io->err;
    if (at && M->fname) { sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, M->lineno); sb_s(e, ": *** "); }
    else { mk_pfx(M, e); sb_s(e, "*** "); }
    sb_s(e, m1); if (a1.p) sb_put(e, a1.p, a1.n); if (m2) sb_s(e, m2);
    sb_s(e, ".  Stop.\n");
    M->fatal = true; M->status = 2;
}

// ------------------------------------------------------------------ variables
SBX_HD static int mk_vfind(Mk *M, const uint8_t *p, uint32_t n, int tgt) {
    for (int k = M->nv - 1; k >= 0; k--) if (M->v[k].tgt == tgt && sbx_eq(M->v[k].name.p, M->v[k].name.n, p, n)) return k;
    return -1;
}
SBX_HD static MkVar *mk_vset(Mk *M, SbxArg name, SbxArg val, uint8_t flavor, uint8_t origin, int tgt) {
    int k = mk_vfind(M, name.p, name.n, tgt);
    if (k >= 0) {
        MkVar &V = M->v[k];
        // command-line and override definitions win over the makefile (unless this one is an override)
        if ((V.origin == MKO_CMDLINE || V.origin == MKO_OVERRIDE) && origin != MKO_OVERRIDE && origin != MKO_CMDLINE) return &V;
        if (V.origin == MKO_ENV && origin == MKO_FILE && M->opt_e) return &V;
        V.val = val; V.flavor = flavor; V.origin = origin;
        return &V;
    }
    if (M->nv >= MK_MAXVAR) { if (!M->why) M->why = "make: too many variables"; return 0; }
    MkVar &V = M->v[M->nv++];
    V.name = mk_dup(M, name.p, name.n); V.val = val; V.flavor = flavor; V.origin = origin; V.exported = 0; V.tgt = tgt; V.append_ts = 0;
    return &V;
}
SBX_HD static inline MkVar *mk_vsets(Mk *M, const char *name, const char *val, uint8_t origin) {
    return mk_vset(M, SbxArg{(const uint8_t *)name, sbx_strlen(name)}, SbxArg{(const uint8_t *)val, sbx_strlen(val)}, 0, origin, -1);
}

SBX_HD static SBX_NOINLINE bool mk_exp(Mk *M, const uint8_t *s, uint32_t n, MkBuf *o);

// ------------------------------------------------------------------ files
SBX_HD static int mk_ffind(Mk *M, const uint8_t *p, uint32_t n) {
    // names are compared after dropping a leading "./"
    while (n > 2 && p[0] == '.' && p[1] == '/') { p += 2; n -= 2; }
    for (int k = 0; k < M->nf; k++) if (sbx_eq(M->f[k].name.p, M->f[k].name.n, p, n)) return k;
    return -1;
}
SBX_HD static int mk_fget(Mk *M, SbxArg name) {
    const uint8_t *p = name.p; uint32_t n = name.n;
    while (n > 2 && p[0] == '.' && p[1] == '/') { p += 2; n -= 2; }
    int k = mk_ffind(M, p, n);
    if (k >= 0) return k;
    if (M->nf >= MK_MAXFILE) { if (!M->why) M->why = "make: too many targets"; return -1; }
    MkFile &F = M->f[M->nf];
    for (uint32_t b = 0; b < sizeof(MkFile); b++) ((uint8_t *)&F)[b] = 0;
    F.name = mk_dup(M, p, n);
    return M->nf++;
}
SBX_HD static bool mk_adddep(Mk *M, int f, int d, bool oo) {
    MkFile &F = M->f[f];
    for (int k = 0; k < F.nd; k++) if (F.dep[k] == d && F.oo[k] == (uint8_t)oo) return true;
    if (F.nd == F.cd) {
        int nc = F.cd ? F.cd * 2 : 8;
        int *nd = (int *)sbx_alloc(M->A, sizeof(int) * nc); uint8_t *no = (uint8_t *)sbx_alloc(M->A, nc);
        if (!nd || !no) { if (!M->why) M->why = "make: out of memory"; return false; }
        for (int k = 0; k < F.nd; k++) { nd[k] = F.dep[k]; no[k] = F.oo[k]; }
        F.dep = nd; F.oo = no; F.cd = nc;
    }
    F.dep[F.nd] = d; F.oo[F.nd] = oo; F.nd++;
    return true;
}
SBX_HD static bool mk_lines_add(Mk *M, MkLines *L, SbxArg s, int ln) {
    if (L->n == L->cap) {
        int nc = L->cap ? L->cap * 2 : 8;
        SbxArg *nl = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * nc); int *nn = (int *)sbx_alloc(M->A, sizeof(int) * nc);
        if (!nl || !nn) { if (!M->why) M->why = "make: out of memory"; return false; }
        for (int k = 0; k < L->n; k++) { nl[k] = L->l[k]; nn[k] = L->ln[k]; }
        L->l = nl; L->ln = nn; L->cap = nc;
    }
    L->l[L->n] = s; L->ln[L->n] = ln; L->n++;
    return true;
}

// workspace path of a make file name (relative to the make's directory); -1 outside
SBX_HD static inline int mk_rel(Mk *M, SbxArg name, uint8_t *rel) { return sbx_path_norm(M->cwd, M->ncwd, name.p, name.n, rel); }
SBX_HD static void mk_stat(Mk *M, int f) {
    MkFile &F = M->f[f];
    uint8_t *rel = sbx_tmp(M->A, SBX_PATH_MAX);
    int r = mk_rel(M, F.name, rel);
    F.exists = 0; F.mtime = 0; F.isdir = 0;
    if (r < 0) return;
    int idx = r == 0 ? -2 : sbx_vfs_lookup(M->S->C->V, rel, (uint32_t)r);
    if (idx == -2) { F.exists = 1; F.isdir = 1; F.mtime = 1; return; }
    if (idx < 0) return;
    const SbxInode &I = M->S->C->V->ino[idx];
    F.exists = 1; F.isdir = (I.flags & SBX_I_DIR) != 0; F.mtime = I.mtime;
}
SBX_HD static bool mk_exists(Mk *M, SbxArg name) {
    uint8_t *rel = sbx_tmp(M->A, SBX_PATH_MAX);
    int r = mk_rel(M, name, rel);
    if (r < 0) return false;
    if (r == 0) return true;
    return sbx_vfs_lookup(M->S->C->V, rel, (uint32_t)r) >= 0;
}

// ------------------------------------------------------------------ patterns
// '%' position in a pattern (-1: none). Backslash-escaped '%' is not supported (declines).
SBX_HD static inline int mk_pct(SbxArg p) { for (uint32_t k = 0; k < p.n; k++) if (p.p[k] == '%') return (int)k; return -1; }
SBX_HD static inline bool mk_pmatch(SbxArg pat, SbxArg w, SbxArg *stem) {
    int k = mk_pct(pat);
    if (k < 0) { if (mk_eqa(pat, w)) { *stem = SbxArg{w.p, 0}; return true; } return false; }
    uint32_t pre = (uint32_t)k, suf = pat.n - pre - 1;
    if (w.n < pre + suf) return false;
    if (!sbx_eq(pat.p, pre, w.p, pre) || !sbx_eq(pat.p + pre + 1, suf, w.p + w.n - suf, suf)) return false;
    *stem = SbxArg{w.p + pre, w.n - pre - suf};
    return true;
}
SBX_HD static inline bool mk_psubst(Mk *M, SbxArg pat, SbxArg stem, MkBuf *o) {
    int k = mk_pct(pat);
    if (k < 0) return mb_put(M, o, pat.p, pat.n);
    return mb_put(M, o, pat.p, (uint32_t)k) && mb_put(M, o, stem.p, stem.n) && mb_put(M, o, pat.p + k + 1, pat.n - k - 1);
}
// pattern rule target matching for a file name: patterns without '/' match the last component only
// (GNU: "the directory part is removed before matching and added to the stem")
SBX_HD static inline bool mk_tmatch(Mk *M, SbxArg pat, SbxArg name, SbxArg *stem, SbxArg *dirp) {
    bool slash = false; for (uint32_t k = 0; k < pat.n; k++) if (pat.p[k] == '/') slash = true;
    *dirp = SbxArg{name.p, 0};
    if (slash) return mk_pmatch(pat, name, stem);
    uint32_t d = name.n; while (d > 0 && name.p[d - 1] != '/') d--;
    *dirp = SbxArg{name.p, d};
    (void)M;
    return mk_pmatch(pat, SbxArg{name.p + d, name.n - d}, stem);
}

// ------------------------------------------------------------------ expansion
// (function-local: a namespace-scope array would be host memory in device code)
SBX_HD static inline const char *mk_func_name(int k) {
    static const char *const mk_funcs[] = {"subst", "patsubst", "strip", "findstring", "filter", "filter-out", "sort", "word",
    "words", "wordlist", "firstword", "lastword", "dir", "notdir", "suffix", "basename", "addsuffix", "addprefix", "join",
    "wildcard", "realpath", "abspath", "if", "or", "and", "foreach", "call", "value", "origin", "flavor", "shell", "error",
    "warning", "info", "eval", "file", "guile"};
    return k >= 0 && k < (int)(sizeof(mk_funcs) / sizeof(mk_funcs[0])) ? mk_funcs[k] : 0;
}
SBX_HD static int mk_func_id(const uint8_t *p, uint32_t n) {
    for (int k = 0; mk_func_name(k); k++) if (sbx_eqs(p, n, mk_func_name(k))) return k;
    return -1;
}
// end of a $( ... ) / ${ ... } reference starting at s[i] (the opening bracket); n if unterminated
SBX_HD static uint32_t mk_close(const uint8_t *s, uint32_t n, uint32_t i) {
    const uint8_t open = s[i], close = open == '(' ? ')' : '}';
    int depth = 0;
    for (uint32_t k = i; k < n; k++) {
        if (s[k] == open) depth++;
        else if (s[k] == close) { if (--depth == 0) return k; }
    }
    return n;
}
// split function arguments at top-level commas (at most maxa; the last takes the rest)
SBX_HD static int mk_args(const uint8_t *s, uint32_t n, SbxArg *a, int maxa) {
    int na = 0; uint32_t b = 0; int depth = 0;
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = s[k];
        if (c == '(' || c == '{') depth++;
        else if (c == ')' || c == '}') depth--;
        else if (c == ',' && depth == 0 && na < maxa - 1) { a[na++] = SbxArg{s + b, k - b}; b = k + 1; }
    }
    a[na++] = SbxArg{s + b, n - b};
    return na;
}

SBX_HD static SBX_NOINLINE int mk_shell(Mk *M, const uint8_t *cmd, uint32_t n, SbxBuf *out, SbxBuf *err);
SBX_HD static SBX_NOINLINE bool mk_read(Mk *M, const uint8_t *d, uint32_t n, const uint8_t *fname, uint32_t nfname, int line0);

// value of a variable reference (name already expanded) into o
SBX_HD static SBX_NOINLINE bool mk_varval(Mk *M, SbxArg name, MkBuf *o) {
    // automatic variables
    if (M->cur >= 0 && name.n >= 1 && name.n <= 2) {
        const uint8_t c = name.p[0];
        const bool D = name.n == 2 && name.p[1] == 'D', Fp = name.n == 2 && name.p[1] == 'F';
        if ((c == '@' || c == '<' || c == '^' || c == '+' || c == '?' || c == '*' || c == '|') && (name.n == 1 || D || Fp)) {
            MkFile &F = M->f[M->cur];
            MkBuf t{0, 0, 0};
            if (c == '@') { if (!mb_put(M, &t, F.name.p, F.name.n)) return false; }
            else if (c == '*') { if (!mb_put(M, &t, F.stem.p, F.stem.n)) return false; }
            else {
                bool first = true;
                for (int k = 0; k < F.nd; k++) {
                    if ((c == '|') != (F.oo[k] != 0)) continue;
                    const MkFile &P = M->f[F.dep[k]];
                    if (c == '?' && !(P.remade || P.mtime > F.mtime || !F.exists || P.phony)) continue;
                    if (c == '^' || c == '?' || c == '|') {   // no duplicates
                        bool dup = false;
                        for (int j = 0; j < k; j++) if (F.dep[j] == F.dep[k] && ((c == '|') == (F.oo[j] != 0))) dup = true;
                        if (dup) continue;
                    }
                    if (!first && !mb_c(M, &t, ' ')) return false;
                    if (!mb_put(M, &t, P.name.p, P.name.n)) return false;
                    first = false;
                    if (c == '<') break;
                }
            }
            if (name.n == 1) return mb_put(M, o, t.p, t.n);
            // D / F of each word
            uint32_t i = 0; SbxArg w; bool first = true;
            while (mk_word(SbxArg{t.p, t.n}, &i, &w)) {
                uint32_t d = w.n; while (d > 0 && w.p[d - 1] != '/') d--;
                if (!first && !mb_c(M, o, ' ')) return false;
                first = false;
                if (D) { if (d == 0) { if (!mb_c(M, o, '.')) return false; } else if (!mb_put(M, o, w.p, d > 1 ? d - 1 : d)) return false; }
                else if (!mb_put(M, o, w.p + d, w.n - d)) return false;
            }
            return true;
        }
    }
    int k = -1;
    if (M->curvar >= 0) k = mk_vfind(M, name.p, name.n, M->curvar);
    int kg = mk_vfind(M, name.p, name.n, -1);
    if (k >= 0 && M->v[k].append_ts && kg >= 0) {   // target-specific +=: the global value, then this one
        const MkVar &G = M->v[kg];
        if (G.flavor == 1) { if (!mb_put(M, o, G.val.p, G.val.n)) return false; }
        else if (!mk_exp(M, G.val.p, G.val.n, o)) return false;
        if (G.val.n && !mb_c(M, o, ' ')) return false;
    }
    if (k < 0) k = kg;
    if (k < 0) {
        if (sbx_eqs(name.p, name.n, "CURDIR")) {
            if (!mb_s(M, o, SBX_ROOT)) return false;
            if (M->ncwd) { if (!mb_c(M, o, '/') || !mb_put(M, o, M->cwd, M->ncwd)) return false; }
            return true;
        }
        return true;    // undefined: empty
    }
    const MkVar &V = M->v[k];
    if (V.flavor == 1) return mb_put(M, o, V.val.p, V.val.n);
    if (++M->exp_depth > MK_MAXDEPTH || sbx_stack_low(M->S->sp0, mk_room(M->S))) {
        M->exp_depth--;
        SbxBuf *e = M->io->err;
        if (M->fname) { sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, M->lineno); sb_s(e, ": "); } else mk_pfx(M, e);
        sb_s(e, "*** Recursive variable '"); sb_put(e, name.p, name.n); sb_s(e, "' references itself (eventually).  Stop.\n");
        M->fatal = true; M->status = 2;
        return false;
    }
    bool ok = mk_exp(M, V.val.p, V.val.n, o);
    M->exp_depth--;
    return ok;
}

// $(fn args): fid from mk_funcs
SBX_HD static SBX_NOINLINE bool mk_func(Mk *M, int fid, const uint8_t *s, uint32_t n, MkBuf *o) {
    SbxArg a[8];
    const char *fn = mk_func_name(fid);
    // functions whose arguments are expanded lazily
    if (fid == 22 || fid == 23 || fid == 24 || fid == 25) {   // if or and foreach
        int na = mk_args(s, n, a, fid == 25 ? 3 : (fid == 22 ? 3 : 8));
        if (fid == 22) {
            MkBuf c{0, 0, 0};
            if (!mk_exp(M, a[0].p, a[0].n, &c)) return false;
            if (mk_trim(mb_arg(c)).n) return mk_exp(M, a[1].p, a[1].n, o);
            return na > 2 ? mk_exp(M, a[2].p, a[2].n, o) : true;
        }
        if (fid == 23 || fid == 24) {
            MkBuf c{0, 0, 0};
            for (int k = 0; k < na; k++) {
                c.n = 0;
                if (!mk_exp(M, a[k].p, a[k].n, &c)) return false;
                bool t = mk_trim(mb_arg(c)).n != 0;
                if (fid == 23 && t) return mb_put(M, o, c.p, c.n);
                if (fid == 24 && !t) return true;
            }
            return fid == 24 ? mb_put(M, o, c.p, c.n) : true;
        }
        // foreach var,list,text
        if (na < 3) { M->why = "make: foreach arguments"; return false; }
        MkBuf vn{0, 0, 0}, lst{0, 0, 0};
        if (!mk_exp(M, a[0].p, a[0].n, &vn) || !mk_exp(M, a[1].p, a[1].n, &lst)) return false;
        SbxArg name = mk_trim(mb_arg(vn));
        int k0 = mk_vfind(M, name.p, name.n, -1);
        MkVar saved; if (k0 >= 0) saved = M->v[k0];
        uint32_t i = 0; SbxArg w; bool first = true;
        while (mk_word(mb_arg(lst), &i, &w)) {
            MkVar *V = mk_vset(M, name, w, 1, MKO_AUTO, -1);
            if (!V) return false;
            V->origin = MKO_AUTO; V->val = w; V->flavor = 1;
            if (!first && !mb_c(M, o, ' ')) return false;
            uint32_t before = o->n;
            if (!mk_exp(M, a[2].p, a[2].n, o)) return false;
            if (o->n == before && !first) o->n--;      // empty result: no separator
            else first = false;
            if (o->n == before && first) {}
        }
        int k1 = mk_vfind(M, name.p, name.n, -1);
        if (k0 >= 0 && k1 >= 0) M->v[k1] = saved;
        else if (k1 >= 0) { M->v[k1] = M->v[M->nv - 1]; M->nv--; }
        return true;
    }
    if (fid == 26) {   // call var,args...
        int na = mk_args(s, n, a, 8);
        MkBuf vn{0, 0, 0};
        if (!mk_exp(M, a[0].p, a[0].n, &vn)) return false;
        SbxArg name = mk_trim(mb_arg(vn));
        // $(1).. $(9) as simple variables for the duration
        MkVar *sv = (MkVar *)sbx_alloc(M->A, sizeof(MkVar) * 9); int *had = (int *)sbx_alloc(M->A, sizeof(int) * 9);
        SbxArg *vals = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * 9);
        if (!sv || !had || !vals) return false;
        for (int k = 1; k < 9; k++) {
            MkBuf b{0, 0, 0};
            if (k < na && !mk_exp(M, a[k].p, a[k].n, &b)) return false;
            vals[k] = k < na ? mb_arg(b) : SbxArg{(const uint8_t *)"", 0};
        }
        uint8_t nm[2] = {'0', 0};
        for (int k = 1; k < 9; k++) {
            nm[0] = (uint8_t)('0' + k);
            had[k] = mk_vfind(M, nm, 1, -1);
            if (had[k] >= 0) sv[k] = M->v[had[k]];
            MkVar *V = mk_vset(M, SbxArg{nm, 1}, vals[k], 1, MKO_AUTO, -1);
            if (!V) return false;
            V->val = vals[k]; V->flavor = 1; V->origin = MKO_AUTO;
        }
        nm[0] = '0';
        int had0 = mk_vfind(M, nm, 1, -1); MkVar sv0; if (had0 >= 0) sv0 = M->v[had0];
        MkVar *V0 = mk_vset(M, SbxArg{nm, 1}, name, 1, MKO_AUTO, -1);
        if (V0) { V0->val = name; V0->flavor = 1; V0->origin = MKO_AUTO; }
        bool ok;
        int f2 = mk_func_id(name.p, name.n);
        if (f2 >= 0) { ok = false; M->why = "make: call of a built-in function"; }
        else ok = mk_varval(M, name, o);
        for (int k = 0; k < 9; k++) {
            nm[0] = (uint8_t)('0' + k);
            int kk = mk_vfind(M, nm, 1, -1);
            if (kk < 0) continue;
            int h = k == 0 ? had0 : had[k];
            if (h >= 0) M->v[kk] = k == 0 ? sv0 : sv[k];
            else { M->v[kk] = M->v[M->nv - 1]; M->nv--; }
        }
        return ok;
    }
    if (fid == 27 || fid == 28 || fid == 29) {   // value origin flavor
        MkBuf vn{0, 0, 0};
        if (!mk_exp(M, s, n, &vn)) return false;
        SbxArg name = mk_trim(mb_arg(vn));
        int k = mk_vfind(M, name.p, name.n, -1);
        if (fid == 27) return k < 0 ? true : mb_put(M, o, M->v[k].val.p, M->v[k].val.n);
        if (fid == 28) {
            static const char *on[] = {"default", "environment", "file", "command line", "override", "automatic"};
            if (k < 0) return mb_s(M, o, "undefined");
            if (M->v[k].origin == MKO_ENV && M->opt_e) return mb_s(M, o, "environment override");
            return mb_s(M, o, on[M->v[k].origin]);
        }
        return mb_s(M, o, k < 0 ? "undefined" : M->v[k].flavor ? "simple" : "recursive");
    }
    if (fid == 35 || fid == 36) { M->why = fid == 35 ? "make: $(file ...)" : "make: $(guile ...)"; return false; }
    // the rest: expand all arguments first
    const int maxa = (fid == 0 || fid == 1 || fid == 9) ? 3 : (fid == 3 || fid == 4 || fid == 5 || fid == 7 || fid == 16 || fid == 17 || fid == 18) ? 2 : 1;
    int na = mk_args(s, n, a, maxa);
    MkBuf x[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int k = 0; k < na && k < 3; k++) if (!mk_exp(M, a[k].p, a[k].n, &x[k])) return false;
    SbxArg A0 = mb_arg(x[0]), A1 = na > 1 ? mb_arg(x[1]) : SbxArg{(const uint8_t *)"", 0}, A2 = na > 2 ? mb_arg(x[2]) : SbxArg{(const uint8_t *)"", 0};
    if (A0.p == 0) A0.p = (const uint8_t *)"";
    if (A1.p == 0) A1.p = (const uint8_t *)"";
    if (A2.p == 0) A2.p = (const uint8_t *)"";
    uint32_t i = 0; SbxArg w; bool first = true;
    auto sep = [&]() { if (!first) { if (!mb_c(M, o, ' ')) return false; } first = false; return true; };
    switch (fid) {
    case 0: {   // subst from,to,text
        if (na < 3) { M->why = "make: subst arguments"; return false; }
        if (A0.n == 0) return mb_put(M, o, A2.p, A2.n) && mb_put(M, o, A1.p, 0);
        for (uint32_t k = 0; k < A2.n;) {
            if (k + A0.n <= A2.n && sbx_eq(A2.p + k, A0.n, A0.p, A0.n)) { if (!mb_put(M, o, A1.p, A1.n)) return false; k += A0.n; }
            else { if (!mb_c(M, o, A2.p[k])) return false; k++; }
        }
        return true;
    }
    case 1: {   // patsubst pattern,replacement,text
        if (na < 3) { M->why = "make: patsubst arguments"; return false; }
        SbxArg P = mk_trim(A0), R = mk_trim(A1);
        while (mk_word(A2, &i, &w)) {
            if (!sep()) return false;
            SbxArg st;
            if (mk_pmatch(P, w, &st)) { if (mk_pct(P) >= 0 ? !mk_psubst(M, R, st, o) : !mb_put(M, o, R.p, R.n)) return false; }
            else if (!mb_put(M, o, w.p, w.n)) return false;
        }
        return true;
    }
    case 2:     // strip
        while (mk_word(A0, &i, &w)) { if (!sep() || !mb_put(M, o, w.p, w.n)) return false; }
        return true;
    case 3: {   // findstring find,in
        for (uint32_t k = 0; k + A0.n <= A1.n; k++) if (sbx_eq(A1.p + k, A0.n, A0.p, A0.n)) return mb_put(M, o, A0.p, A0.n);
        return true;
    }
    case 4: case 5: {   // filter / filter-out patterns,text
        while (mk_word(A1, &i, &w)) {
            uint32_t j = 0; SbxArg p; bool m = false; SbxArg st;
            while (!m && mk_word(A0, &j, &p)) m = mk_pmatch(p, w, &st);
            if (m == (fid == 4)) { if (!sep() || !mb_put(M, o, w.p, w.n)) return false; }
        }
        return true;
    }
    case 6: {   // sort: lexical, unique
        int nw = mk_nwords(A0);
        if (!nw) return true;
        SbxArg *ws = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * nw);
        if (!ws) return false;
        int m = 0; while (mk_word(A0, &i, &w)) ws[m++] = w;
        for (int p = 1; p < m; p++) {           // insertion sort (lists are short)
            SbxArg t = ws[p]; int q = p - 1;
            while (q >= 0) {
                uint32_t L = ws[q].n < t.n ? ws[q].n : t.n, c = 0;
                while (c < L && ws[q].p[c] == t.p[c]) c++;
                bool gt = c < L ? ws[q].p[c] > t.p[c] : ws[q].n > t.n;
                if (!gt) break;
                ws[q + 1] = ws[q]; q--;
            }
            ws[q + 1] = t;
        }
        for (int p = 0; p < m; p++) {
            if (p && mk_eqa(ws[p], ws[p - 1])) continue;
            if (!sep() || !mb_put(M, o, ws[p].p, ws[p].n)) return false;
        }
        return true;
    }
    case 7: case 9: {   // word n,text / wordlist s,e,text
        long a0 = 0, a1 = 0;
        SbxArg t0 = mk_trim(A0), t1 = mk_trim(A1);
        if (!sh_num(t0, &a0) || (fid == 9 && !sh_num(t1, &a1))) {
            SbxBuf *e = M->io->err;
            sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, M->lineno);
            sb_s(e, ": *** non-numeric first argument to '"); sb_s(e, fn); sb_s(e, "' function: '"); sb_put(e, t0.p, t0.n); sb_s(e, "'.  Stop.\n");
            M->fatal = true; M->status = 2; return false;
        }
        if (a0 <= 0) {
            SbxBuf *e = M->io->err;
            sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, M->lineno);
            sb_s(e, fid == 7 ? ": *** first argument to 'word' function must be greater than 0.  Stop.\n" : ": *** invalid first argument to 'wordlist' function: '");
            if (fid == 9) { sb_put(e, t0.p, t0.n); sb_s(e, "'.  Stop.\n"); }
            M->fatal = true; M->status = 2; return false;
        }
        SbxArg txt = fid == 7 ? A1 : A2;
        long k = 0;
        while (mk_word(txt, &i, &w)) {
            k++;
            if (fid == 7 ? k == a0 : (k >= a0 && k <= a1)) { if (!sep() || !mb_put(M, o, w.p, w.n)) return false; }
        }
        return true;
    }
    case 8: { char t[16]; uint8_t u[24]; uint32_t un; sh_utoa(mk_nwords(A0), u, &un); (void)t; return mb_put(M, o, u, un); }
    case 10: if (mk_word(A0, &i, &w)) return mb_put(M, o, w.p, w.n); return true;
    case 11: { SbxArg last{0, 0}; bool any = false; while (mk_word(A0, &i, &w)) { last = w; any = true; } return any ? mb_put(M, o, last.p, last.n) : true; }
    case 12: case 13:   // dir / notdir
        while (mk_word(A0, &i, &w)) {
            uint32_t d = w.n; while (d > 0 && w.p[d - 1] != '/') d--;
            if (fid == 12) { if (!sep() || (d ? !mb_put(M, o, w.p, d) : !mb_s(M, o, "./"))) return false; }
            else { if (d == w.n) continue; if (!sep() || !mb_put(M, o, w.p + d, w.n - d)) return false; }
        }
        return true;
    case 14: case 15:   // suffix / basename
        while (mk_word(A0, &i, &w)) {
            int dot = -1;
            for (int k = (int)w.n - 1; k >= 0 && w.p[k] != '/'; k--) if (w.p[k] == '.') { dot = k; break; }
            if (fid == 14) { if (dot >= 0 && (!sep() || !mb_put(M, o, w.p + dot, w.n - dot))) return false; }
            else if (!sep() || !mb_put(M, o, w.p, dot >= 0 ? (uint32_t)dot : w.n)) return false;
        }
        return true;
    case 16: case 17:   // addsuffix / addprefix x,names
        while (mk_word(A1, &i, &w)) {
            if (!sep()) return false;
            if (fid == 17 && !mb_put(M, o, A0.p, A0.n)) return false;
            if (!mb_put(M, o, w.p, w.n)) return false;
            if (fid == 16 && !mb_put(M, o, A0.p, A0.n)) return false;
        }
        return true;
    case 18: {   // join
        uint32_t j = 0; SbxArg w2; bool m1, m2;
        for (;;) {
            m1 = mk_word(A0, &i, &w); m2 = mk_word(A1, &j, &w2);
            if (!m1 && !m2) break;
            if (!sep()) return false;
            if (m1 && !mb_put(M, o, w.p, w.n)) return false;
            if (m2 && !mb_put(M, o, w2.p, w2.n)) return false;
        }
        return true;
    }
    case 19: {   // wildcard: through the shell's glob (sorted), existing names without glob characters
        while (mk_word(A0, &i, &w)) {
            bool g = false; for (uint32_t k = 0; k < w.n; k++) if (w.p[k] == '*' || w.p[k] == '?' || w.p[k] == '[') g = true;
            if (!g) { if (mk_exists(M, w) && (!sep() || !mb_put(M, o, w.p, w.n))) return false; continue; }
            SbxSh *S = M->S;
            uint8_t *ocwd = sbx_tmp(M->A, SBX_PATH_MAX); uint32_t oncwd = S->ncwd;
            for (uint32_t k = 0; k < oncwd; k++) ocwd[k] = S->cwd[k];
            for (uint32_t k = 0; k < M->ncwd; k++) S->cwd[k] = M->cwd[k];
            S->ncwd = M->ncwd;
            uint8_t *q = (uint8_t *)sbx_alloc(M->A, w.n + 1);
            SbxArg *res = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * 4096);
            if (!q || !res) return false;
            for (uint32_t k = 0; k < w.n; k++) q[k] = 0;
            int nres = 0; bool globbed = false;
            int r = sh_glob(S, w.p, q, w.n, res, 4096, &nres, &globbed);
            for (uint32_t k = 0; k < oncwd; k++) S->cwd[k] = ocwd[k];
            S->ncwd = oncwd;
            if (r < 0) { S->unsup = false; M->why = S->why ? S->why : "make: wildcard"; return false; }
            // GNU make 4.2.1 does not sort: directory order, i.e. creation order (the VFS inode order)
            int *ord = (int *)sbx_alloc(M->A, sizeof(int) * (nres + 1));
            if (!ord) return false;
            for (int k = 0; k < nres; k++) {
                uint8_t *rel = sbx_tmp(M->A, SBX_PATH_MAX);
                int r2 = mk_rel(M, res[k], rel);
                ord[k] = r2 > 0 ? sbx_vfs_lookup(M->S->C->V, rel, (uint32_t)r2) : -1;
            }
            for (int p = 1; p < nres; p++) {
                int ko = ord[p]; SbxArg kr = res[p]; int q = p - 1;
                while (q >= 0 && ord[q] > ko) { ord[q + 1] = ord[q]; res[q + 1] = res[q]; q--; }
                ord[q + 1] = ko; res[q + 1] = kr;
            }
            for (int k = 0; k < nres; k++) if (!sep() || !mb_put(M, o, res[k].p, res[k].n)) return false;
        }
        return true;
    }
    case 20: case 21: {   // realpath / abspath
        while (mk_word(A0, &i, &w)) {
            uint8_t *rel = sbx_tmp(M->A, SBX_PATH_MAX);
            int r = mk_rel(M, w, rel);
            if (r < 0) { M->why = "make: abspath outside the workspace"; return false; }
            if (fid == 20 && r > 0 && sbx_vfs_lookup(M->S->C->V, rel, (uint32_t)r) < 0) continue;
            if (!sep()) return false;
            SbxBuf b; b.p = sbx_tmp(M->A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
            sb_relpath(&b, rel, (uint32_t)r);
            if (!mb_put(M, o, b.p, b.n)) return false;
        }
        return true;
    }
    case 30: {   // shell
        SbxBuf out; out.cap = 1u << 20; out.p = (uint8_t *)sbx_alloc(M->A, out.cap); out.n = 0; out.trunc = 0;
        if (!out.p) return false;
        int st = mk_shell(M, A0.p, A0.n, &out, M->io->err);
        if (st == SBX_UNSUPPORTED) return false;
        uint32_t e = out.n; while (e > 0 && out.p[e - 1] == '\n') e--;
        for (uint32_t k = 0; k < e; k++) if (!mb_c(M, o, out.p[k] == '\n' ? ' ' : out.p[k])) return false;
        return true;
    }
    case 31: case 32: case 33: {   // error warning info
        SbxBuf *e = fid == 33 ? M->io->out : M->io->err;
        if (fid != 33 && M->fname) { sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, M->lineno); sb_s(e, ": "); }
        if (fid == 31) sb_s(e, "*** ");
        sb_put(e, A0.p, A0.n);
        if (fid == 31) { sb_s(e, ".  Stop.\n"); M->fatal = true; M->status = 2; return false; }
        sb_c(e, '\n');
        return true;
    }
    case 34: {   // eval
        const uint8_t *of = M->fname; uint32_t onf = M->nfname; int ol = M->lineno;
        bool ok = mk_read(M, A0.p, A0.n, M->fname, M->nfname, M->lineno - 1);
        M->fname = of; M->nfname = onf; M->lineno = ol;
        return ok;
    }
    }
    M->why = "make: function";
    return false;
}

SBX_HD static SBX_NOINLINE bool mk_exp(Mk *M, const uint8_t *s, uint32_t n, MkBuf *o) {
    if (!mb_grow(M, o, 0)) return false;
    if (!o->p) { if (!mb_grow(M, o, 1)) return false; }
    if (M->exp_depth > MK_MAXDEPTH + 8 || sbx_stack_low(M->S->sp0, mk_room(M->S))) { if (!M->why) M->why = "make: expansion nesting"; return false; }
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t c = s[i];
        if (c != '$') { if (!mb_c(M, o, c)) return false; continue; }
        if (i + 1 >= n) break;     // a lone trailing '$' expands to nothing
        const uint8_t d = s[i + 1];
        if (d == '$') { if (!mb_c(M, o, '$')) return false; i++; continue; }
        if (d != '(' && d != '{') {
            if (!mk_varval(M, SbxArg{s + i + 1, 1}, o)) return false;
            i++;
            continue;
        }
        uint32_t e = mk_close(s, n, i + 1);
        if (e >= n) {
            SbxBuf *er = M->io->err;
            if (M->fname) { sb_put(er, M->fname, M->nfname); sb_c(er, ':'); sb_i(er, M->lineno); sb_s(er, ": "); } else mk_pfx(M, er);
            sb_s(er, "*** unterminated variable reference.  Stop.\n");
            M->fatal = true; M->status = 2;
            return false;
        }
        const uint8_t *in = s + i + 2; const uint32_t nin = e - i - 2;
        // function call: a known name followed by a blank
        uint32_t k = 0; while (k < nin && !mk_sp(in[k]) && in[k] != ':' && in[k] != '$') k++;
        if (k < nin && mk_sp(in[k])) {
            int fid = mk_func_id(in, k);
            if (fid >= 0) {
                uint32_t a = k; while (a < nin && mk_sp(in[a])) a++;
                M->exp_depth++;
                bool ok = mk_func(M, fid, in + a, nin - a, o);
                M->exp_depth--;
                if (!ok) return false;
                i = e;
                continue;
            }
        }
        // variable name (itself expanded), maybe a substitution reference NAME:a=b
        uint32_t colon = nin; int depth = 0;
        for (uint32_t q = 0; q < nin; q++) {
            if (in[q] == '(' || in[q] == '{') depth++;
            else if (in[q] == ')' || in[q] == '}') depth--;
            else if (in[q] == ':' && depth == 0) { colon = q; break; }
        }
        MkBuf nm{0, 0, 0};
        if (!mk_exp(M, in, colon, &nm)) return false;
        if (colon < nin) {
            uint32_t eq = nin; for (uint32_t q = colon + 1; q < nin; q++) if (in[q] == '=') { eq = q; break; }
            if (eq < nin) {
                MkBuf val{0, 0, 0}, A{0, 0, 0}, B{0, 0, 0};
                if (!mk_varval(M, mb_arg(nm), &val)) return false;
                if (!mk_exp(M, in + colon + 1, eq - colon - 1, &A) || !mk_exp(M, in + eq + 1, nin - eq - 1, &B)) return false;
                SbxArg pa = mb_arg(A), pb = mb_arg(B);
                if (!pa.p) pa.p = (const uint8_t *)""; if (!pb.p) pb.p = (const uint8_t *)"";
                // without '%' it is a suffix substitution: a -> %a, b -> %b
                MkBuf P{0, 0, 0}, R{0, 0, 0};
                if (mk_pct(pa) < 0) { if (!mb_c(M, &P, '%') || !mb_put(M, &P, pa.p, pa.n) || !mb_c(M, &R, '%') || !mb_put(M, &R, pb.p, pb.n)) return false; pa = mb_arg(P); pb = mb_arg(R); }
                uint32_t wi = 0; SbxArg w; bool first = true;
                SbxArg vv = mb_arg(val); if (!vv.p) vv.p = (const uint8_t *)"";
                while (mk_word(vv, &wi, &w)) {
                    if (!first && !mb_c(M, o, ' ')) return false;
                    first = false;
                    SbxArg st;
                    if (mk_pmatch(pa, w, &st)) { if (!mk_psubst(M, pb, st, o)) return false; }
                    else if (!mb_put(M, o, w.p, w.n)) return false;
                }
                i = e;
                continue;
            }
        }
        SbxArg name = mb_arg(nm); if (!name.p) name.p = (const uint8_t *)"";
        if (!mk_varval(M, name, o)) return false;
        i = e;
    }
    return true;
}
SBX_HD static inline bool mk_expa(Mk *M, SbxArg a, MkBuf *o) { o->n = 0; return mk_exp(M, a.p ? a.p : (const uint8_t *)"", a.n, o) && mb_grow(M, o, 1); }

// ------------------------------------------------------------------ reading makefiles
// strip a comment (unescaped '#') outside of recipes
SBX_HD static uint32_t mk_uncomment(const uint8_t *p, uint32_t n) {
    for (uint32_t k = 0; k < n; k++) {
        if (p[k] == '\\' && k + 1 < n && p[k + 1] == '#') { k++; continue; }
        if (p[k] == '#') return k;
    }
    return n;
}
// first top-level (outside $()) position of one of the characters in set, or n
SBX_HD static uint32_t mk_find_top(const uint8_t *p, uint32_t n, const char *set) {
    int depth = 0;
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = p[k];
        if (c == '$' && k + 1 < n && (p[k + 1] == '(' || p[k + 1] == '{')) { depth++; k++; continue; }
        if (depth && (c == ')' || c == '}')) { depth--; continue; }
        if (depth) continue;
        for (const char *s = set; *s; s++) if (c == (uint8_t)*s) return k;
    }
    return n;
}
// collapse backslash-newline (+ surrounding blanks of the next line) into one space (non-recipe lines)
SBX_HD static SbxArg mk_join(Mk *M, SbxArg s) {
    bool any = false; for (uint32_t k = 0; k + 1 < s.n; k++) if (s.p[k] == '\\' && s.p[k + 1] == '\n') any = true;
    if (!any) return s;
    MkBuf b{0, 0, 0};
    for (uint32_t k = 0; k < s.n; k++) {
        if (s.p[k] == '\\' && k + 1 < s.n && s.p[k + 1] == '\n') {
            while (b.n && mk_sp(b.p[b.n - 1])) b.n--;
            k += 2; while (k < s.n && mk_sp(s.p[k])) k++;
            k--;
            if (!mb_c(M, &b, ' ')) return s;
            continue;
        }
        if (!mb_c(M, &b, s.p[k])) return s;
    }
    return mb_arg(b);
}

SBX_HD static bool mk_cond_taking(Mk *M) { for (int k = 0; k < M->ncond; k++) if (!M->cond[k].taking) return false; return true; }

// evaluate ifeq/ifneq arguments: "(a,b)" or "'a' 'b'" / "\"a\" \"b\""
SBX_HD static SBX_NOINLINE int mk_cond_eq(Mk *M, SbxArg rest) {
    rest = mk_trim(rest);
    SbxArg a, b;
    if (rest.n && rest.p[0] == '(') {
        uint32_t e = rest.n; while (e > 0 && rest.p[e - 1] != ')') e--;
        if (e == 0) return -1;
        SbxArg in{rest.p + 1, e - 2};
        uint32_t c = mk_find_top(in.p, in.n, ",");
        if (c >= in.n) return -1;
        a = SbxArg{in.p, c}; b = SbxArg{in.p + c + 1, in.n - c - 1};
        a = mk_trim(a); b = mk_trim(b);   // GNU strips leading blanks of the second and trailing of the first
    } else if (rest.n && (rest.p[0] == '"' || rest.p[0] == '\'')) {
        uint8_t q = rest.p[0]; uint32_t k = 1; while (k < rest.n && rest.p[k] != q) k++;
        if (k >= rest.n) return -1;
        a = SbxArg{rest.p + 1, k - 1};
        uint32_t j = k + 1; while (j < rest.n && mk_sp(rest.p[j])) j++;
        if (j >= rest.n || (rest.p[j] != '"' && rest.p[j] != '\'')) return -1;
        uint8_t q2 = rest.p[j]; uint32_t m = j + 1; while (m < rest.n && rest.p[m] != q2) m++;
        if (m >= rest.n) return -1;
        b = SbxArg{rest.p + j + 1, m - j - 1};
    } else return -1;
    MkBuf x{0, 0, 0}, y{0, 0, 0};
    if (!mk_expa(M, a, &x) || !mk_expa(M, b, &y)) return -2;
    return sbx_eq(x.p, x.n, y.p, y.n) ? 1 : 0;
}

// a conditional directive? returns 1 handled, 0 not a conditional, -1 error
SBX_HD static SBX_NOINLINE int mk_conditional(Mk *M, SbxArg line) {
    SbxArg t = mk_trim(line);
    uint32_t k = 0; while (k < t.n && !mk_sp(t.p[k]) && t.p[k] != '(') k++;
    SbxArg kw{t.p, k};
    SbxArg rest{t.p + k, t.n - k};
    if (mk_eq(kw, "ifeq") || mk_eq(kw, "ifneq") || mk_eq(kw, "ifdef") || mk_eq(kw, "ifndef")) {
        if (M->ncond >= 32) { M->why = "make: conditionals nested too deep"; return -1; }
        bool outer = mk_cond_taking(M);
        bool v = false;
        if (outer) {
            if (mk_eq(kw, "ifdef") || mk_eq(kw, "ifndef")) {
                MkBuf nm{0, 0, 0};
                if (!mk_expa(M, mk_trim(rest), &nm)) return -1;
                SbxArg name = mk_trim(mb_arg(nm));
                int vi = mk_vfind(M, name.p, name.n, -1);
                v = vi >= 0 && M->v[vi].val.n > 0;
                if (mk_eq(kw, "ifndef")) v = !v;
            } else {
                int r = mk_cond_eq(M, rest);
                if (r == -2) return -1;
                if (r < 0) { mk_fatal_at(M, true, "invalid syntax in conditional", SbxArg{0, 0}, 0); return -1; }
                v = r == 1;
                if (mk_eq(kw, "ifneq")) v = !v;
            }
        }
        M->cond[M->ncond].taking = outer && v; M->cond[M->ncond].seen_true = !outer || v; M->cond[M->ncond].in_else = 0;
        M->ncond++;
        return 1;
    }
    if (mk_eq(kw, "else")) {
        if (!M->ncond) { mk_fatal_at(M, true, "extraneous 'else'", SbxArg{0, 0}, 0); return -1; }
        MkCond &C = M->cond[M->ncond - 1];
        SbxArg r2 = mk_trim(rest);
        if (r2.n) {   // else ifeq ...
            M->ncond--;
            bool outer = mk_cond_taking(M);
            M->ncond++;
            if (C.seen_true || !outer) { C.taking = 0; return 1; }
            uint32_t j = 0; while (j < r2.n && !mk_sp(r2.p[j]) && r2.p[j] != '(') j++;
            SbxArg kw2{r2.p, j}, rest2{r2.p + j, r2.n - j};
            bool v;
            if (mk_eq(kw2, "ifdef") || mk_eq(kw2, "ifndef")) {
                MkBuf nm{0, 0, 0};
                if (!mk_expa(M, mk_trim(rest2), &nm)) return -1;
                SbxArg name = mk_trim(mb_arg(nm));
                int vi = mk_vfind(M, name.p, name.n, -1);
                v = vi >= 0 && M->v[vi].val.n > 0;
                if (mk_eq(kw2, "ifndef")) v = !v;
            } else if (mk_eq(kw2, "ifeq") || mk_eq(kw2, "ifneq")) {
                int r = mk_cond_eq(M, rest2);
                if (r == -2) return -1;
                if (r < 0) { mk_fatal_at(M, true, "invalid syntax in conditional", SbxArg{0, 0}, 0); return -1; }
                v = (r == 1) != mk_eq(kw2, "ifneq");
            } else { mk_fatal_at(M, true, "invalid syntax in conditional", SbxArg{0, 0}, 0); return -1; }
            C.taking = v; if (v) C.seen_true = 1;
            return 1;
        }
        if (C.in_else) { mk_fatal_at(M, true, "only one 'else' per conditional", SbxArg{0, 0}, 0); return -1; }
        C.in_else = 1;
        M->ncond--;
        bool outer = mk_cond_taking(M);
        M->ncond++;
        C.taking = outer && !C.seen_true;
        return 1;
    }
    if (mk_eq(kw, "endif")) {
        if (!M->ncond) { mk_fatal_at(M, true, "extraneous 'endif'", SbxArg{0, 0}, 0); return -1; }
        M->ncond--;
        return 1;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE bool mk_assign(Mk *M, SbxArg lhs, const char *op, SbxArg rhs, uint8_t origin, bool exp, int tgt) {
    MkBuf nm{0, 0, 0};
    if (!mk_expa(M, mk_trim(lhs), &nm)) return false;
    SbxArg name = mk_trim(mb_arg(nm));
    if (!name.n) { mk_fatal_at(M, true, "empty variable name", SbxArg{0, 0}, 0); return false; }
    // leading blanks of the value are dropped; trailing ones kept (GNU)
    while (rhs.n && mk_sp(rhs.p[0])) { rhs.p++; rhs.n--; }
    int k = mk_vfind(M, name.p, name.n, tgt);
    MkVar *V = 0;
    if (op[0] == '?' ) {
        if (k >= 0 || (tgt >= 0 && mk_vfind(M, name.p, name.n, -1) >= 0)) return true;
        V = mk_vset(M, name, mk_dup(M, rhs.p, rhs.n), 0, origin, tgt);
    } else if (op[0] == ':' ) {
        MkBuf v{0, 0, 0};
        if (!mk_expa(M, rhs, &v)) return false;
        V = mk_vset(M, name, mb_arg(v).p ? mb_arg(v) : SbxArg{(const uint8_t *)"", 0}, 1, origin, tgt);
    } else if (op[0] == '+') {
        if (k < 0) {
            V = mk_vset(M, name, mk_dup(M, rhs.p, rhs.n), 0, origin, tgt);
            if (V && tgt >= 0 && mk_vfind(M, name.p, name.n, -1) >= 0) V->append_ts = 1;
        } else {
            MkVar &O = M->v[k];
            if ((O.origin == MKO_CMDLINE) && origin != MKO_OVERRIDE) return true;
            MkBuf v{0, 0, 0};
            if (!mb_put(M, &v, O.val.p, O.val.n)) return false;
            if (O.val.n && !mb_c(M, &v, ' ')) return false;
            if (O.flavor == 1) { MkBuf x{0, 0, 0}; if (!mk_expa(M, rhs, &x) || !mb_put(M, &v, x.p, x.n)) return false; }
            else if (!mb_put(M, &v, rhs.p, rhs.n)) return false;
            O.val = mb_arg(v); if (!O.val.p) O.val.p = (const uint8_t *)"";
            if (origin == MKO_OVERRIDE) O.origin = MKO_OVERRIDE;
            V = &O;
        }
    } else if (op[0] == '!') {
        MkBuf x{0, 0, 0};
        if (!mk_expa(M, rhs, &x)) return false;
        SbxBuf out; out.cap = 1u << 20; out.p = (uint8_t *)sbx_alloc(M->A, out.cap); out.n = 0; out.trunc = 0;
        if (!out.p) return false;
        int st = mk_shell(M, x.p, x.n, &out, M->io->err);
        if (st == SBX_UNSUPPORTED) return false;
        uint32_t e = out.n; while (e > 0 && out.p[e - 1] == '\n') e--;
        for (uint32_t q = 0; q < e; q++) if (out.p[q] == '\n') out.p[q] = ' ';
        V = mk_vset(M, name, mk_dup(M, out.p, e), 1, origin, tgt);
    } else {
        V = mk_vset(M, name, mk_dup(M, rhs.p, rhs.n), 0, origin, tgt);
    }
    if (!V) return !M->why;
    if (exp) V->exported = 1;
    return true;
}

SBX_HD static SBX_NOINLINE bool mk_read_file(Mk *M, SbxArg name, bool must, bool *found);

// The current rule (M->rule_seq) gives file f recipe lines: a recipe of an earlier rule is replaced (GNU warns).
SBX_HD static bool mk_recipe_owner(Mk *M, int f, int line) {
    MkFile &G = M->f[f];
    if (G.has_rec && G.rule_seq == M->rule_seq) return true;
    if (G.has_rec && G.rec.n) {
        SbxBuf *e = M->io->err;
        sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, line); sb_s(e, ": warning: overriding recipe for target '");
        sb_put(e, G.name.p, G.name.n); sb_s(e, "'\n");
        sb_put(e, G.recfile, G.nrecfile); sb_c(e, ':'); sb_i(e, G.rule_line); sb_s(e, ": warning: ignoring old recipe for target '");
        sb_put(e, G.name.p, G.name.n); sb_s(e, "'\n");
    }
    G.rec.n = 0; G.has_rec = 1; G.rule_line = line; G.recfile = M->fname; G.nrecfile = M->nfname; G.rule_seq = M->rule_seq;
    return true;
}

// One logical makefile line (not a recipe line). Returns false on error (M->why / M->fatal).
SBX_HD static SBX_NOINLINE bool mk_line(Mk *M, SbxArg raw, int *cur_rule_files, int *ncur, MkPat **cur_pat, int line) {
    SbxArg ln = mk_join(M, raw);
    uint32_t cut = mk_uncomment(ln.p, ln.n);
    SbxArg L{ln.p, cut};
    SbxArg T = mk_trim(L);
    if (!T.n) return true;
    // directives
    uint32_t k = 0; while (k < T.n && !mk_sp(T.p[k])) k++;
    SbxArg kw{T.p, k}, rest = mk_trim(SbxArg{T.p + k, T.n - k});
    if (mk_eq(kw, "include") || mk_eq(kw, "-include") || mk_eq(kw, "sinclude")) {
        *ncur = 0; *cur_pat = 0;
        MkBuf x{0, 0, 0};
        if (!mk_expa(M, rest, &x)) return false;
        uint32_t i = 0; SbxArg w;
        SbxArg xs = mb_arg(x); if (!xs.p) xs.p = (const uint8_t *)"";
        while (mk_word(xs, &i, &w)) {
            // a glob in an include list expands (e.g. -include build/*.d)
            bool g = false; for (uint32_t q = 0; q < w.n; q++) if (w.p[q] == '*' || w.p[q] == '?' || w.p[q] == '[') g = true;
            if (g) {
                MkBuf gl{0, 0, 0}; MkBuf pat{0, 0, 0};
                if (!mb_s(M, &pat, "$(wildcard ") || !mb_put(M, &pat, w.p, w.n) || !mb_c(M, &pat, ')')) return false;
                if (!mk_exp(M, pat.p, pat.n, &gl)) return false;
                uint32_t j = 0; SbxArg w2; SbxArg gs = mb_arg(gl); if (!gs.p) gs.p = (const uint8_t *)"";
                while (mk_word(gs, &j, &w2)) { bool f; SbxArg dn = mk_dup(M, w2.p, w2.n); if (!mk_read_file(M, dn, false, &f)) return false; }
                continue;
            }
            bool found;
            SbxArg dn = mk_dup(M, w.p, w.n);
            if (!mk_read_file(M, dn, false, &found)) return false;
            if (!found && kw.p[0] == 'i') {
                // GNU make would try to remake it first; a missing include that no rule makes is fatal
                SbxBuf *e = M->io->err;
                sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, line); sb_s(e, ": "); sb_put(e, w.p, w.n);
                sb_s(e, ": No such file or directory\n");
                mk_pfx(M, e); sb_s(e, "*** No rule to make target '"); sb_put(e, w.p, w.n); sb_s(e, "'.  Stop.\n");
                M->fatal = true; M->status = 2;
                return false;
            }
        }
        return true;
    }
    if (mk_eq(kw, "vpath") || mk_eq(kw, "VPATH")) { M->why = "make: vpath"; return false; }
    if (mk_eq(kw, "unexport")) {
        uint32_t i = 0; SbxArg w; MkBuf x{0, 0, 0};
        if (!mk_expa(M, rest, &x)) return false;
        while (mk_word(mb_arg(x), &i, &w)) { int vi = mk_vfind(M, w.p, w.n, -1); if (vi >= 0) M->v[vi].exported = 0; }
        return true;
    }
    if (mk_eq(kw, "undefine")) {
        MkBuf x{0, 0, 0};
        if (!mk_expa(M, rest, &x)) return false;
        SbxArg nm = mk_trim(mb_arg(x));
        int vi = mk_vfind(M, nm.p, nm.n, -1);
        if (vi >= 0) { M->v[vi] = M->v[M->nv - 1]; M->nv--; }
        return true;
    }
    bool exp = false, ovr = false;
    SbxArg body = T;
    for (int pass = 0; pass < 2; pass++) {
        uint32_t j = 0; while (j < body.n && !mk_sp(body.p[j])) j++;
        SbxArg w{body.p, j};
        if (mk_eq(w, "export") && !exp) { exp = true; body = mk_trim(SbxArg{body.p + j, body.n - j}); continue; }
        if (mk_eq(w, "override") && !ovr) { ovr = true; body = mk_trim(SbxArg{body.p + j, body.n - j}); continue; }
        break;
    }
    // assignment or rule: the first top-level ':' or '='
    uint32_t p = mk_find_top(body.p, body.n, ":=!?+");
    // a '+', '?', '!' only matter right before '='
    while (p < body.n && (body.p[p] == '+' || body.p[p] == '?' || body.p[p] == '!') && !(p + 1 < body.n && body.p[p + 1] == '=')) {
        uint32_t q = mk_find_top(body.p + p + 1, body.n - p - 1, ":=!?+");
        p = p + 1 + q;
    }
    const uint8_t origin = ovr ? MKO_OVERRIDE : MKO_FILE;
    if (p < body.n && body.p[p] != ':') {   // VAR op= value
        const char *op = body.p[p] == '=' ? "=" : body.p[p] == '+' ? "+=" : body.p[p] == '?' ? "?=" : "!=";
        uint32_t vs = p + (body.p[p] == '=' ? 1 : 2);
        *ncur = 0; *cur_pat = 0;
        SbxArg rhs{body.p + vs, (uint32_t)(ln.n - (body.p + vs - ln.p))};
        // the value keeps the uncommented text up to the comment (GNU)
        rhs.n = (uint32_t)(L.p + L.n - rhs.p);
        if (rhs.n > L.n) rhs.n = 0;
        return mk_assign(M, SbxArg{body.p, p}, op, rhs, origin, exp, -1);
    }
    if (p < body.n && p + 1 < body.n && body.p[p + 1] == '=') {   // VAR := value, VAR ::= value
        *ncur = 0; *cur_pat = 0;
        SbxArg rhs{body.p + p + 2, (uint32_t)(L.p + L.n - (body.p + p + 2))};
        return mk_assign(M, SbxArg{body.p, p}, ":=", rhs, origin, exp, -1);
    }
    if (p < body.n && p + 2 < body.n && body.p[p + 1] == ':' && body.p[p + 2] == '=') {
        *ncur = 0; *cur_pat = 0;
        SbxArg rhs{body.p + p + 3, (uint32_t)(L.p + L.n - (body.p + p + 3))};
        return mk_assign(M, SbxArg{body.p, p}, ":=", rhs, origin, exp, -1);
    }
    if (exp && p >= body.n) {   // export NAMES
        MkBuf x{0, 0, 0};
        if (!mk_expa(M, body, &x)) return false;
        uint32_t i = 0; SbxArg w;
        while (mk_word(mb_arg(x), &i, &w)) {
            int vi = mk_vfind(M, w.p, w.n, -1);
            if (vi < 0) { MkVar *V = mk_vset(M, w, SbxArg{(const uint8_t *)"", 0}, 0, MKO_FILE, -1); if (!V) return false; vi = M->nv - 1; }
            M->v[vi].exported = 1;
        }
        return true;
    }
    if (p >= body.n) {
        // not a rule or assignment: a line that expands to nothing ($(info ...), $(eval ...)) is fine
        MkBuf x{0, 0, 0};
        SbxArg whole = mk_trim(L);
        if (!mk_expa(M, whole, &x)) return false;
        if (mk_trim(mb_arg(x)).n == 0) return true;
        SbxArg xe = mb_arg(x);
        if (mk_find_top(xe.p, xe.n, ":") < xe.n) { body = xe; p = mk_find_top(xe.p, xe.n, ":"); }
        else { mk_fatal_at(M, true, "missing separator", SbxArg{0, 0}, 0); return false; }
    }
    // a rule: targets : [targets-pattern :] prereqs [| order-only] [; recipe]
    *ncur = 0; *cur_pat = 0;
    M->rule_seq++;
    SbxArg rec{0, 0}; bool has_rec = false;
    // the recipe after ';' (before any comment) runs as given; the rule part ends there
    if (body.p >= ln.p && body.p + body.n <= ln.p + ln.n) {
        uint32_t off = (uint32_t)(body.p - ln.p);
        uint32_t sc = mk_find_top(ln.p + off, cut > off ? cut - off : 0, ";");
        if (off + sc < cut) { has_rec = true; rec = SbxArg{ln.p + off + sc + 1, ln.n - off - sc - 1}; if (body.n > sc) body.n = sc; }
    }
    MkBuf tx{0, 0, 0};
    if (!mk_expa(M, SbxArg{body.p, p}, &tx)) return false;
    bool dcolon = p + 1 < body.n && body.p[p + 1] == ':';
    SbxArg rhs0{body.p + p + (dcolon ? 2 : 1), body.n - p - (dcolon ? 2 : 1)};
    // target-specific variable: the rhs holds an assignment operator before any ':' of a static pattern
    uint32_t aeq = mk_find_top(rhs0.p, rhs0.n, "=");
    uint32_t acol = mk_find_top(rhs0.p, rhs0.n, ":");
    SbxArg targets = mb_arg(tx); if (!targets.p) targets.p = (const uint8_t *)"";
    if (aeq < rhs0.n && (acol >= rhs0.n || acol + 1 == aeq || aeq < acol)) {
        uint32_t opn = aeq;
        const char *op = "=";
        if (opn > 0 && (rhs0.p[opn - 1] == '+' || rhs0.p[opn - 1] == '?' || rhs0.p[opn - 1] == ':' || rhs0.p[opn - 1] == '!')) {
            op = rhs0.p[opn - 1] == '+' ? "+=" : rhs0.p[opn - 1] == '?' ? "?=" : rhs0.p[opn - 1] == ':' ? ":=" : "!=";
            opn--;
        }
        SbxArg lhs{rhs0.p, opn};
        bool texp = false, tovr = false;
        for (int pass = 0; pass < 2; pass++) {
            SbxArg t2 = mk_trim(lhs); uint32_t j = 0; while (j < t2.n && !mk_sp(t2.p[j])) j++;
            SbxArg w{t2.p, j};
            if (mk_eq(w, "export")) { texp = true; lhs = SbxArg{t2.p + j, t2.n - j}; continue; }
            if (mk_eq(w, "override")) { tovr = true; lhs = SbxArg{t2.p + j, t2.n - j}; continue; }
            break;
        }
        SbxArg rhs{rhs0.p + aeq + 1, (uint32_t)(L.p + L.n - (rhs0.p + aeq + 1))};
        uint32_t i = 0; SbxArg w;
        while (mk_word(targets, &i, &w)) {
            if (mk_pct(w) >= 0) { M->why = "make: pattern-specific variables"; return false; }
            int f = mk_fget(M, w);
            if (f < 0) return false;
            if (!mk_assign(M, lhs, op, rhs, tovr ? MKO_OVERRIDE : MKO_FILE, texp, f)) return false;
        }
        return true;
    }
    MkBuf px{0, 0, 0};
    SbxArg tpat{0, 0};
    bool stat_pat = false;
    if (acol < rhs0.n) {   // static pattern rule: targets: target-pattern: prereq-patterns
        MkBuf tp{0, 0, 0};
        if (!mk_expa(M, SbxArg{rhs0.p, acol}, &tp)) return false;
        tpat = mk_trim(mb_arg(tp));
        stat_pat = true;
        if (!mk_expa(M, SbxArg{rhs0.p + acol + 1, rhs0.n - acol - 1}, &px)) return false;
    } else if (!mk_expa(M, rhs0, &px)) return false;
    SbxArg pres = mb_arg(px); if (!pres.p) pres.p = (const uint8_t *)"";
    // split normal | order-only
    SbxArg pre_n = pres, pre_o{pres.p, 0};
    for (uint32_t q = 0; q < pres.n; q++) if (pres.p[q] == '|') { pre_n = SbxArg{pres.p, q}; pre_o = SbxArg{pres.p + q + 1, pres.n - q - 1}; break; }
    // pattern rule?
    bool is_pat = false;
    { uint32_t i = 0; SbxArg w; while (mk_word(targets, &i, &w)) if (mk_pct(w) >= 0) is_pat = true; }
    if (is_pat && !stat_pat) {
        if (M->npat >= MK_MAXPAT) { M->why = "make: too many pattern rules"; return false; }
        MkPat &P = M->pat[M->npat];
        for (uint32_t b = 0; b < sizeof(MkPat); b++) ((uint8_t *)&P)[b] = 0;
        int nt = mk_nwords(targets), np = mk_nwords(pre_n), no = mk_nwords(pre_o);
        P.tg = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * (nt + 1)); P.pre = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * (np + 1));
        P.oo = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * (no + 1));
        if (!P.tg || !P.pre || !P.oo) return false;
        uint32_t i = 0; SbxArg w;
        while (mk_word(targets, &i, &w)) P.tg[P.ntg++] = mk_dup(M, w.p, w.n);
        i = 0; while (mk_word(pre_n, &i, &w)) P.pre[P.npre++] = mk_dup(M, w.p, w.n);
        i = 0; while (mk_word(pre_o, &i, &w)) P.oo[P.noo++] = mk_dup(M, w.p, w.n);
        P.line = line; P.file = M->fname; P.nfile = M->nfname;
        if (has_rec && !mk_lines_add(M, &P.rec, rec, line)) return false;
        // a later pattern rule with the same target and prerequisites replaces an earlier one (no recipe: deletes)
        for (int q = 0; q < M->npat; q++) {
            MkPat &Q = M->pat[q];
            if (Q.ntg == 1 && P.ntg == 1 && Q.npre == P.npre && mk_eqa(Q.tg[0], P.tg[0]) && (P.npre == 0 || mk_eqa(Q.pre[0], P.pre[0]))) {
                if (!has_rec && P.npre) { Q.ntg = 0; *cur_pat = 0; return true; }
                Q.ntg = 0;
            }
        }
        M->npat++;
        *cur_pat = &P;
        return true;
    }
    // explicit (or static pattern) rule
    uint32_t i = 0; SbxArg w;
    while (mk_word(targets, &i, &w)) {
        int f = mk_fget(M, w);
        if (f < 0) return false;
        MkFile &F = M->f[f];
        SbxArg tname = F.name;
        // special targets
        if (mk_eq(tname, ".PHONY") || mk_eq(tname, ".PRECIOUS") || mk_eq(tname, ".SECONDARY") || mk_eq(tname, ".INTERMEDIATE") ||
            mk_eq(tname, ".NOTPARALLEL") || mk_eq(tname, ".SUFFIXES") || mk_eq(tname, ".DELETE_ON_ERROR") || mk_eq(tname, ".EXPORT_ALL_VARIABLES") ||
            mk_eq(tname, ".ONESHELL") || mk_eq(tname, ".SILENT") || mk_eq(tname, ".IGNORE") || mk_eq(tname, ".DEFAULT") || mk_eq(tname, ".LOW_RESOLUTION_TIME") ||
            mk_eq(tname, ".SECONDEXPANSION") || mk_eq(tname, ".POSIX")) {
            if (mk_eq(tname, ".SECONDEXPANSION")) { M->why = "make: .SECONDEXPANSION"; return false; }
            if (mk_eq(tname, ".DEFAULT")) { M->why = "make: .DEFAULT"; return false; }
            if (mk_eq(tname, ".ONESHELL")) M->oneshell = true;
            if (mk_eq(tname, ".SILENT") && !pre_n.n) M->opt_s = 1;
            if (mk_eq(tname, ".EXPORT_ALL_VARIABLES")) { M->why = "make: .EXPORT_ALL_VARIABLES"; return false; }
            uint32_t j = 0; SbxArg w2;
            while (mk_word(pre_n, &j, &w2)) {
                int d = mk_fget(M, w2);
                if (d < 0) return false;
                if (mk_eq(tname, ".PHONY")) M->f[d].phony = 1;
                if (mk_eq(tname, ".PRECIOUS") || mk_eq(tname, ".SECONDARY")) M->f[d].precious = 1;
                if (!mk_adddep(M, f, d, false)) return false;
            }
            M->f[f].target = 1;
            continue;
        }
        if (!M->have_default && tname.n && (tname.p[0] != '.' || mk_find_top(tname.p, tname.n, "/") < tname.n)) {
            M->default_goal = tname; M->have_default = true;
        }
        F.target = 1;
        if (dcolon) F.dcolon = 1;
        SbxArg stem{0, 0};
        if (stat_pat) {
            if (!mk_pmatch(tpat, tname, &stem)) {
                SbxBuf *e = M->io->err;
                sb_put(e, M->fname, M->nfname); sb_c(e, ':'); sb_i(e, line); sb_s(e, ": target '"); sb_put(e, tname.p, tname.n);
                sb_s(e, "' doesn't match the target pattern\n");
                continue;
            }
            M->f[f].stem = stem;
        }
        for (int pass = 0; pass < 2; pass++) {
            SbxArg lst = pass == 0 ? pre_n : pre_o;
            uint32_t j = 0; SbxArg w2;
            while (mk_word(lst, &j, &w2)) {
                SbxArg dn = w2;
                if (stat_pat) {
                    MkBuf b{0, 0, 0};
                    if (!mk_psubst(M, w2, stem, &b)) return false;
                    dn = mb_arg(b);
                }
                int d = mk_fget(M, dn);
                if (d < 0) return false;
                if (!mk_adddep(M, f, d, pass == 1)) return false;
            }
        }
        MkFile &G = M->f[f];
        if (has_rec && !mk_recipe_owner(M, f, line)) return false;
        if (has_rec && !mk_lines_add(M, &G.rec, rec, line)) return false;
        if (stat_pat && !G.has_rec) { G.has_rec = 1; G.rule_line = line; G.recfile = M->fname; G.nrecfile = M->nfname; G.rule_seq = M->rule_seq; }
        if (*ncur < 64) cur_rule_files[(*ncur)++] = f;
    }
    return true;
}

// Read makefile text. Recipe lines (TAB-led after a rule) attach to the rule's targets.
SBX_HD static SBX_NOINLINE bool mk_read(Mk *M, const uint8_t *d, uint32_t n, const uint8_t *fname, uint32_t nfname, int line0) {
    int *cur = (int *)sbx_alloc(M->A, sizeof(int) * 64); int ncur = 0; MkPat *curp = 0;
    if (!cur) { if (!M->why) M->why = "make: out of memory"; return false; }
    const uint8_t *ofn = M->fname; uint32_t onf = M->nfname; int oline = M->lineno;
    M->fname = fname; M->nfname = nfname;
    int line = line0;
    uint32_t i = 0;
    const int ncond0 = M->ncond;
    bool in_define = false; SbxArg def_name{0, 0}; const char *def_op = "="; MkBuf defv{0, 0, 0}; int def_depth = 0; bool def_exp = false, def_ovr = false;
    while (i < n) {
        // one logical line: up to an unescaped newline
        uint32_t b = i, e = i;
        int nl_in = 0;
        while (e < n && d[e] != '\n') {
            if (d[e] == '\\' && e + 1 < n && d[e + 1] == '\n') { e += 2; nl_in++; continue; }
            e++;
        }
        line++;
        M->lineno = line;
        SbxArg raw{d + b, e - b};
        i = e < n ? e + 1 : e;
        int this_line = line;
        line += nl_in;
        if (raw.n && raw.p[raw.n - 1] == '\r') raw.n--;
        if (in_define) {
            SbxArg t = mk_trim(raw);
            uint32_t k = 0; while (k < t.n && !mk_sp(t.p[k])) k++;
            SbxArg kw{t.p, k};
            if (mk_eq(kw, "define")) def_depth++;
            if (mk_eq(kw, "endef")) {
                if (def_depth == 0) {
                    in_define = false;
                    if (mk_cond_taking(M)) {
                        SbxArg val = mb_arg(defv); if (!val.p) val.p = (const uint8_t *)"";
                        if (!mk_assign(M, def_name, def_op, val, def_ovr ? MKO_OVERRIDE : MKO_FILE, def_exp, -1)) goto fail;
                    }
                    continue;
                }
                def_depth--;
            }
            if (defv.n && !mb_c(M, &defv, '\n')) goto fail;
            if (!mb_put(M, &defv, raw.p, raw.n)) goto fail;
            continue;
        }
        // recipe line?
        if (raw.n && raw.p[0] == '\t' && (ncur > 0 || curp)) {
            if (!mk_cond_taking(M)) continue;
            SbxArg r{raw.p + 1, raw.n - 1};
            // inside a recipe, backslash-newline stays; the TAB after it is removed (GNU)
            bool any = false; for (uint32_t k = 0; k + 1 < r.n; k++) if (r.p[k] == '\\' && r.p[k + 1] == '\n') any = true;
            if (any) {
                MkBuf b2{0, 0, 0};
                for (uint32_t k = 0; k < r.n; k++) {
                    if (!mb_c(M, &b2, r.p[k])) goto fail;
                    if (r.p[k] == '\n' && k + 1 < r.n && r.p[k + 1] == '\t') k++;
                }
                r = mb_arg(b2);
            }
            // conditionals are still make's, even indented with a TAB inside a recipe? (only at column 0) - recipe text
            if (curp) { if (!mk_lines_add(M, &curp->rec, r, this_line)) goto fail; }
            for (int c = 0; c < ncur; c++) {
                MkFile &F = M->f[cur[c]];
                if (!mk_recipe_owner(M, cur[c], this_line)) goto fail;
                if (!mk_lines_add(M, &F.rec, r, this_line)) goto fail;
            }
            continue;
        }
        // conditionals (also inside recipe context)
        {
            SbxArg t0 = mk_trim(SbxArg{raw.p, mk_uncomment(raw.p, raw.n)});
            if (t0.n) {
                int c = mk_conditional(M, SbxArg{raw.p, mk_uncomment(raw.p, raw.n)});
                if (c < 0) goto fail;
                if (c == 1) continue;
            }
        }
        if (!mk_cond_taking(M)) continue;
        {
            SbxArg t = mk_trim(SbxArg{raw.p, mk_uncomment(raw.p, raw.n)});
            if (!t.n) { continue; }   // blank / comment lines keep the rule context
            // define NAME [op]
            SbxArg u = t; bool dx = false, dov = false;
            for (int pass = 0; pass < 2; pass++) {
                uint32_t k = 0; while (k < u.n && !mk_sp(u.p[k])) k++;
                SbxArg w{u.p, k};
                if (mk_eq(w, "export")) { dx = true; u = mk_trim(SbxArg{u.p + k, u.n - k}); continue; }
                if (mk_eq(w, "override")) { dov = true; u = mk_trim(SbxArg{u.p + k, u.n - k}); continue; }
                break;
            }
            uint32_t k = 0; while (k < u.n && !mk_sp(u.p[k])) k++;
            if (mk_eq(SbxArg{u.p, k}, "define")) {
                SbxArg rest = mk_trim(SbxArg{u.p + k, u.n - k});
                def_op = "=";
                if (rest.n >= 2 && rest.p[rest.n - 1] == '=') {
                    char c = (char)rest.p[rest.n - 2];
                    if (c == ':' ) { def_op = ":="; rest.n -= 2; } else if (c == '+') { def_op = "+="; rest.n -= 2; } else if (c == '?') { def_op = "?="; rest.n -= 2; }
                    else if (c == '!') { def_op = "!="; rest.n -= 2; } else rest.n -= 1;
                    if (rest.n >= 2 && rest.p[rest.n - 1] == ':' && rest.p[rest.n - 2] == ':') rest.n -= 2;
                }
                def_name = mk_trim(rest); in_define = true; def_depth = 0; defv.n = 0; defv.p = 0; defv.cap = 0; def_exp = dx; def_ovr = dov;
                ncur = 0; curp = 0;
                continue;
            }
        }
        if (!mk_line(M, raw, cur, &ncur, &curp, this_line)) goto fail;
        if (M->fatal || M->why) goto fail;
    }
    if (in_define) { mk_fatal_at(M, true, "missing 'endef', unterminated 'define'", SbxArg{0, 0}, 0); goto fail; }
    if (M->ncond > ncond0 && line0 == 0) { M->lineno = line; mk_fatal_at(M, true, "missing 'endif'", SbxArg{0, 0}, 0); goto fail; }
    M->fname = ofn; M->nfname = onf; M->lineno = oline;
    return true;
fail:
    if (!M->fatal && !M->why) M->why = "make: makefile";
    return false;
}

SBX_HD static SBX_NOINLINE bool mk_read_file(Mk *M, SbxArg name, bool must, bool *found) {
    *found = false;
    if (M->inc_depth >= MK_MAXINC) { M->why = "make: includes nested too deep"; return false; }
    uint8_t *rel = sbx_tmp(M->A, SBX_PATH_MAX);
    int r = mk_rel(M, name, rel);
    if (r <= 0) { if (must) M->why = "make: makefile outside the workspace"; return !must; }
    int idx = sbx_vfs_lookup(M->S->C->V, rel, (uint32_t)r);
    if (idx < 0 || (M->S->C->V->ino[idx].flags & SBX_I_DIR)) return true;
    *found = true;
    // MAKEFILE_LIST
    int ml = mk_vfind(M, (const uint8_t *)"MAKEFILE_LIST", 13, -1);
    {
        MkBuf b{0, 0, 0};
        if (ml >= 0 && !mb_put(M, &b, M->v[ml].val.p, M->v[ml].val.n)) return false;
        if (!mb_c(M, &b, ' ') || !mb_put(M, &b, name.p, name.n)) return false;
        MkVar *V = mk_vset(M, SbxArg{(const uint8_t *)"MAKEFILE_LIST", 13}, mb_arg(b), 1, MKO_FILE, -1);
        if (!V) return false;
    }
    const SbxInode &I = M->S->C->V->ino[idx];
    // a private copy: recipes may rewrite the file while its text is still referenced
    SbxArg txt = mk_dup(M, sbx_vfs_data(M->S->C->V, idx), I.size);
    M->inc_depth++;
    bool ok = mk_read(M, txt.p, txt.n, name.p, name.n, 0);
    M->inc_depth--;
    return ok;
}

// ------------------------------------------------------------------ running recipes
// Run shell code in a fresh GPU shell (like /bin/sh -c): the make's directory, the parent's exported variables
// plus make's exported ones. Output to out / err. Returns the status or SBX_UNSUPPORTED (M->why set).
SBX_HD static SBX_NOINLINE int mk_shell(Mk *M, const uint8_t *cmd, uint32_t n, SbxBuf *out, SbxBuf *err) {
    SbxSh *P = M->S;
    SbxCtx *C = P->C;
    SbxArena *A = C->A;
    if (!sh_flush_all(P)) { M->why = P->why ? P->why : "make: flush"; return SBX_UNSUPPORTED; }
#ifdef __CUDA_ARCH__
    if (mk_used(P) + MK_SHELL_CHAIN > mk_room(P)) { M->why = "make: recipes nested too deep for the GPU stack"; return SBX_UNSUPPORTED; }
#endif
    const uint64_t mark = A->n;
    SbxSh *S = (SbxSh *)sbx_alloc(A, sizeof(SbxSh));
    if (!S) { M->why = "make: out of memory"; return SBX_UNSUPPORTED; }
    for (uint32_t b = 0; b < sizeof(SbxSh); b++) ((uint8_t *)S)[b] = 0;
    S->C = C; S->gpu_only = P->gpu_only; S->host_ok = P->host_ok; S->stack_room = mk_room(P); S->sp0 = P->sp0; S->dl = P->dl; S->stop = P->stop;
    for (uint32_t k = 0; k < M->ncwd; k++) S->cwd[k] = M->cwd[k];
    S->ncwd = M->ncwd;
    S->heap = (uint8_t *)sbx_alloc(A, SH_HEAP); S->heap_n = 0; S->heap_cap = SH_HEAP;
    S->var = (ShVar *)sbx_alloc(A, sizeof(ShVar) * SH_MAXVAR);
    S->fn = (ShFunc *)sbx_alloc(A, sizeof(ShFunc) * SH_MAXFUNC);
    S->fr = (ShFrame *)sbx_alloc(A, sizeof(ShFrame) * SH_MAXFR);
    int st = SBX_UNSUPPORTED;
    if (!S->heap || !S->var || !S->fn || !S->fr) { M->why = "make: out of memory"; A->n = mark; return SBX_UNSUPPORTED; }
    {
        static uint8_t nullbyte[1];
        S->nullb.p = nullbyte; S->nullb.n = 0; S->nullb.cap = 0; S->nullb.trunc = 0;
        S->arg0 = SbxArg{(const uint8_t *)"/bin/sh", 7}; S->pfx = (const uint8_t *)"/bin/sh"; S->npfx = 7; S->cmode = true;
        S->rng = P->rng ^ 0x5bd1e995u ^ (uint64_t)n; if (!S->rng) S->rng = 1;
        bool ok = true;
        for (int k = 0; k < P->nvar && ok; k++) if (P->var[k].flags & SHV_EXPORT) ok = sh_setvar_f(S, P->var[k].name, P->var[k].nlen, P->var[k].val, P->var[k].vlen, SHV_EXPORT);
        // make's exported variables (expanded now), MAKELEVEL, MAKEFLAGS
        for (int k = 0; k < M->nv && ok; k++) {
            const MkVar &V = M->v[k];
            if (V.tgt != -1 || !(V.exported || V.origin == MKO_CMDLINE || (V.origin == MKO_ENV))) continue;
            MkBuf x{0, 0, 0};
            if (V.flavor == 1) x = MkBuf{(uint8_t *)V.val.p, V.val.n, V.val.n};
            else if (!mk_expa(M, V.val, &x)) { ok = false; break; }
            ok = sh_setvar_f(S, V.name.p, V.name.n, x.p ? x.p : (const uint8_t *)"", x.n, SHV_EXPORT);
        }
        uint8_t lv[12]; uint32_t nlv; sh_utoa(M->level + 1, lv, &nlv);
        if (ok) ok = sh_setvar_f(S, (const uint8_t *)"MAKELEVEL", 9, lv, nlv, SHV_EXPORT);
        {
            MkBuf mf{0, 0, 0};
            if (M->opt_n || M->opt_s || M->opt_k || M->opt_i || M->opt_B || M->opt_e || M->opt_r) {
                if (M->opt_B) mb_c(M, &mf, 'B'); if (M->opt_e) mb_c(M, &mf, 'e'); if (M->opt_i) mb_c(M, &mf, 'i');
                if (M->opt_k) mb_c(M, &mf, 'k'); if (M->opt_n) mb_c(M, &mf, 'n'); if (M->opt_r) mb_c(M, &mf, 'r'); if (M->opt_s) mb_c(M, &mf, 's');
            }
            for (int k = 0; k < M->ncmdvars; k++) { mb_s(M, &mf, mf.n ? " " : " -- "); mb_put(M, &mf, M->cmdvars[k].p, M->cmdvars[k].n); }
            if (ok) ok = sh_setvar_f(S, (const uint8_t *)"MAKEFLAGS", 9, mf.p ? mf.p : (const uint8_t *)"", mf.n, SHV_EXPORT);
        }
        if (ok) {
            SbxBuf b; b.p = sbx_tmp(A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
            sb_relpath(&b, S->cwd, S->ncwd);
            ok = sh_setvar_f(S, (const uint8_t *)"PWD", 3, b.p, b.n, SHV_EXPORT);
        }
        ShAst *T = ok ? (ShAst *)sbx_alloc(A, sizeof(ShAst)) : 0;
        ShIn *in = T ? (ShIn *)sbx_alloc(A, sizeof(ShIn)) : 0;
        if (!in || !sh_parse(S, cmd, n, 0, T)) {
            if (S->why) M->why = S->why; else if (!M->why) M->why = "make: recipe syntax";
            P->why_arg = S->why_arg;
        } else {
            in->p = (const uint8_t *)""; in->n = 0; in->pos = 0; in->partial = false;
            ShIO io{in, out, err};
            ShFrame *F = sh_push(S, F_LIST, T, T->root, io, 0);
            if (F) {
                st = sh_loop(S, 0);
                if (st != SBX_UNSUPPORTED && !sh_flush_all(S)) st = SBX_UNSUPPORTED;
            }
            if (st == SBX_UNSUPPORTED) {
                M->why = S->why ? S->why : "make: recipe";
                P->why_arg = S->why_arg;
            }
        }
    }
    A->n = mark;
    A->oom = 0;
    return st;
}

// echo / run the recipe of file f. Returns 0, or the failing status (already reported), or SBX_UNSUPPORTED.
SBX_HD static SBX_NOINLINE int mk_recipe(Mk *M, int f) {
    MkFile &F = M->f[f];
    const int ocur = M->cur, ocv = M->curvar;
    M->cur = f; M->curvar = f;
    int rc = 0;
    for (int r = 0; r < F.rec.n; r++) {
        MkBuf x{0, 0, 0};
        M->fname = F.recfile; M->nfname = F.nrecfile; M->lineno = F.rec.ln[r];
        if (!mk_expa(M, F.rec.l[r], &x)) { rc = M->fatal ? 2 : SBX_UNSUPPORTED; break; }
        // one recipe line may expand to several lines (define'd variables): each is a separate command
        SbxArg all = mb_arg(x); if (!all.p) all.p = (const uint8_t *)"";
        uint32_t s0 = 0;
        while (s0 <= all.n) {
            uint32_t e0 = s0;
            while (e0 < all.n && !(all.p[e0] == '\n' && !(e0 > 0 && all.p[e0 - 1] == '\\'))) e0++;
            SbxArg line{all.p + s0, e0 - s0};
            s0 = e0 + 1;
            bool silent = M->opt_s, ign = M->opt_i, force = false;
            while (line.n && (line.p[0] == '@' || line.p[0] == '-' || line.p[0] == '+' || mk_sp(line.p[0]))) {
                if (line.p[0] == '@') silent = true; else if (line.p[0] == '-') ign = true; else if (line.p[0] == '+') force = true;
                line.p++; line.n--;
            }
            if (!line.n) { if (e0 >= all.n) break; continue; }
            // lines that run under -n: '+' or a $(MAKE) reference
            bool mkref = false;
            {
                SbxArg raw = F.rec.l[r];
                for (uint32_t k = 0; k + 6 < raw.n + 1; k++)
                    if (k + 7 <= raw.n && (sbx_eq(raw.p + k, 7, (const uint8_t *)"$(MAKE)", 7) || sbx_eq(raw.p + k, 7, (const uint8_t *)"${MAKE}", 7))) mkref = true;
            }
            if (M->opt_q) { M->ran_any = true; rc = 1; break; }
            if (!silent || M->opt_n) { sb_put(M->io->out, line.p, line.n); sb_c(M->io->out, '\n'); }
            M->ran_any = true;
            if (M->opt_n && !force && !mkref) { if (e0 >= all.n) break; continue; }
            int st = mk_shell(M, line.p, line.n, M->io->out, M->io->err);
            if (st == SBX_UNSUPPORTED) { rc = SBX_UNSUPPORTED; break; }
            if (st != 0) {
                SbxBuf *e = M->io->err;
                mk_pfx(M, e);
                sb_s(e, ign ? "[" : "*** ["); sb_put(e, F.recfile, F.nrecfile); sb_c(e, ':'); sb_i(e, F.rec.ln[r]); sb_s(e, ": ");
                sb_put(e, F.name.p, F.name.n); sb_s(e, "] Error "); sb_i(e, st);
                sb_s(e, ign ? " (ignored)\n" : "\n");
                if (!ign) { rc = st; break; }
            }
            if (e0 >= all.n) break;
        }
        if (rc) break;
    }
    M->cur = ocur; M->curvar = ocv;
    return rc;
}

// implicit rule search for a file without a recipe; returns the pattern index or -1, sets stem and adds the
// pattern's prerequisites in front of the explicit ones
SBX_HD static SBX_NOINLINE int mk_implicit(Mk *M, int f) {
    MkFile &F0 = M->f[f];
    for (int pass = 0; pass < 2; pass++) {
        for (int q = 0; q < M->npat; q++) {
            MkPat &P = M->pat[q];
            if (!P.ntg || !P.rec.n) continue;
            if (P.builtin && (M->opt_r || pass == 0)) continue;
            if (!P.builtin && pass == 1) continue;
            for (int t = 0; t < P.ntg; t++) {
                SbxArg stem, dirp;
                if (!mk_tmatch(M, P.tg[t], F0.name, &stem, &dirp)) continue;
                // the "match-anything" built-in rules (%: %.c) only for files without a suffix-less... any file
                bool ok = true;
                SbxArg *pn = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg) * (P.npre + 1));
                if (!pn) return -1;
                for (int k = 0; k < P.npre && ok; k++) {
                    MkBuf b{0, 0, 0};
                    // a prerequisite pattern without '/' gets the target's directory in front
                    bool slash = false; for (uint32_t c = 0; c < P.pre[k].n; c++) if (P.pre[k].p[c] == '/') slash = true;
                    if (dirp.n && !slash && mk_pct(P.pre[k]) >= 0 && !mb_put(M, &b, dirp.p, dirp.n)) return -1;
                    if (!mk_psubst(M, P.pre[k], stem, &b)) return -1;
                    pn[k] = mb_arg(b);
                    int d = mk_ffind(M, pn[k].p, pn[k].n);
                    if (!(d >= 0 && (M->f[d].target || M->f[d].has_rec)) && !mk_exists(M, pn[k])) ok = false;
                }
                if (!ok) continue;
                // apply
                MkFile &F = M->f[f];
                MkBuf sb{0, 0, 0};
                if (dirp.n && !mb_put(M, &sb, dirp.p, dirp.n)) return -1;
                if (!mb_put(M, &sb, stem.p, stem.n)) return -1;
                F.stem = mb_arg(sb); if (!F.stem.p) F.stem.p = (const uint8_t *)"";
                int ond = F.nd; int *odep = F.dep; uint8_t *ooo = F.oo;
                F.dep = 0; F.oo = 0; F.nd = 0; F.cd = 0;
                for (int k = 0; k < P.npre; k++) { int d = mk_fget(M, pn[k]); if (d < 0 || !mk_adddep(M, f, d, false)) return -1; }
                for (int k = 0; k < P.noo; k++) {
                    MkBuf b{0, 0, 0}; if (!mk_psubst(M, P.oo[k], stem, &b)) return -1;
                    int d = mk_fget(M, mb_arg(b)); if (d < 0 || !mk_adddep(M, f, d, true)) return -1;
                }
                for (int k = 0; k < ond; k++) if (!mk_adddep(M, f, odep[k], ooo[k] != 0)) return -1;
                MkFile &G = M->f[f];
                G.rec = P.rec; G.has_rec = 1; G.rule_line = P.line; G.recfile = P.file; G.nrecfile = P.nfile;
                return q;
            }
        }
    }
    return -1;
}

// Bring file f up to date (iterative depth-first walk). Returns 0 ok, 2 error, 1 (-q) out of date, SBX_UNSUPPORTED.
SBX_HD static SBX_NOINLINE int mk_update(Mk *M, int goal, int parent_of_goal) {
    struct Fr { int f, i, parent; };
    Fr *st = (Fr *)sbx_alloc(M->A, sizeof(Fr) * (MK_MAXFILE + 1));
    if (!st) { M->why = "make: out of memory"; return SBX_UNSUPPORTED; }
    int sp = 0;
    (void)parent_of_goal;
    st[sp++] = Fr{goal, -1, -1};
    int result = 0;
    while (sp > 0) {
        Fr &T = st[sp - 1];
        MkFile &F = M->f[T.f];
        if (T.i == -1) {
            if (F.state == 2) { sp--; continue; }
            if (F.state == 1) {   // cycle
                SbxBuf *e = M->io->err;
                mk_pfx(M, e); sb_s(e, "Circular "); sb_put(e, M->f[T.parent].name.p, M->f[T.parent].name.n); sb_s(e, " <- ");
                sb_put(e, F.name.p, F.name.n); sb_s(e, " dependency dropped.\n");
                sp--;
                // drop the edge
                MkFile &Pf = M->f[st[sp - 1].f];
                for (int k = 0; k < Pf.nd; k++) if (Pf.dep[k] == T.f) { for (int j = k; j + 1 < Pf.nd; j++) { Pf.dep[j] = Pf.dep[j + 1]; Pf.oo[j] = Pf.oo[j + 1]; } Pf.nd--; st[sp - 1].i--; break; }
                continue;
            }
            F.state = 1;
            mk_stat(M, T.f);
            if (!F.has_rec && !F.phony) {
                int q = mk_implicit(M, T.f);
                if (q < 0 && M->why) return SBX_UNSUPPORTED;
            }
            T.i = 0;
        }
        if (T.i < F.nd) {
            int d = F.dep[T.i++];
            if (M->f[d].state == 0 || M->f[d].state == 1) {
                if (sp >= MK_MAXFILE) { M->why = "make: dependencies nested too deep"; return SBX_UNSUPPORTED; }
                st[sp++] = Fr{d, -1, T.f};
                continue;
            }
            continue;
        }
        // all prerequisites considered
        bool dep_failed = false;
        for (int k = 0; k < F.nd; k++) if (M->f[F.dep[k]].failed) dep_failed = true;
        if (dep_failed) {
            F.failed = 1; F.state = 2;
            if (!M->opt_k) { result = 2; break; }
            sp--; continue;
        }
        if (!F.has_rec && !F.exists && !F.phony && F.nd == 0 && !F.target) {
            // no rule and no file
            SbxBuf *e = M->io->err;
            mk_pfx(M, e);
            if (T.parent >= 0) {
                sb_s(e, M->opt_k ? "*** No rule to make target '" : "*** No rule to make target '"); sb_put(e, F.name.p, F.name.n);
                sb_s(e, "', needed by '"); sb_put(e, M->f[T.parent].name.p, M->f[T.parent].name.n); sb_s(e, M->opt_k ? "'.\n" : "'.  Stop.\n");
            } else {
                sb_s(e, "*** No rule to make target '"); sb_put(e, F.name.p, F.name.n); sb_s(e, M->opt_k ? "'.\n" : "'.  Stop.\n");
            }
            F.failed = 1; F.state = 2; M->fatal = !M->opt_k;
            result = 2;
            if (!M->opt_k) break;
            sp--; continue;
        }
        // out of date?
        bool need = M->opt_B || F.phony || !F.exists;
        for (int k = 0; k < F.nd && !need; k++) {
            if (F.oo[k]) continue;
            const MkFile &P = M->f[F.dep[k]];
            if (P.phony || P.remade || P.mtime > F.mtime || !P.exists) need = true;
        }
        if (!F.has_rec && !F.exists && F.nd == 0 && F.target && !F.phony) need = true;   // "target: " with nothing: always remade
        if (need && F.has_rec && F.rec.n) {
            if (M->opt_q) { F.state = 2; F.remade = 1; result = 1; break; }
            int rc = M->opt_t && !F.phony ? 0 : mk_recipe(M, T.f);
            if (M->opt_t && !F.phony) {
                sb_s(M->io->out, "touch "); sb_put(M->io->out, F.name.p, F.name.n); sb_c(M->io->out, '\n');
                M->ran_any = true;
                if (!M->opt_n) {
                    uint8_t *rel = sbx_tmp(M->A, SBX_PATH_MAX);
                    int r = mk_rel(M, F.name, rel);
                    if (r > 0) { int idx = sbx_vfs_lookup(M->S->C->V, rel, (uint32_t)r); if (idx >= 0) M->S->C->V->ino[idx].mtime = ++M->S->C->V->clock; else sbx_vfs_write(M->S->C->V, rel, (uint32_t)r, (const uint8_t *)"", 0); }
                }
            }
            if (rc == SBX_UNSUPPORTED) return SBX_UNSUPPORTED;
            if (M->fatal) { F.failed = 1; F.state = 2; result = 2; break; }
            if (rc) {
                F.failed = 1; F.state = 2; result = 2;
                if (!M->opt_k) break;
                sp--; continue;
            }
            F.remade = 1;                       // dependents remake (also if the recipe left the file alone)
            mk_stat(M, T.f);
        } else if (need) {
            F.remade = F.phony || !F.exists || F.nd > 0;
            if (!F.exists) F.mtime = 0xffffffffu;
        }
        F.state = 2;
        sp--;
    }
    return result;
}

// ------------------------------------------------------------------ database print (-p, reduced)
SBX_HD static SBX_NOINLINE void mk_print_db(Mk *M) {
    SbxBuf *o = M->io->out;
    sb_s(o, "\n# Make data base, printed by the GCPU GPU make (a reduced GNU make database)\n\n# Variables\n\n");
    for (int k = 0; k < M->nv; k++) {
        const MkVar &V = M->v[k];
        if (V.tgt != -1 || V.origin == MKO_AUTO) continue;
        static const char *on[] = {"default", "environment", "makefile", "command line", "override", "automatic"};
        sb_s(o, "# "); sb_s(o, on[V.origin]); sb_c(o, '\n');
        sb_put(o, V.name.p, V.name.n); sb_s(o, V.flavor ? " := " : " = "); sb_put(o, V.val.p, V.val.n); sb_c(o, '\n');
    }
    sb_s(o, "\n# Implicit Rules\n\n");
    for (int q = 0; q < M->npat; q++) {
        const MkPat &P = M->pat[q];
        if (!P.ntg) continue;
        for (int t = 0; t < P.ntg; t++) { if (t) sb_c(o, ' '); sb_put(o, P.tg[t].p, P.tg[t].n); }
        sb_c(o, ':');
        for (int k = 0; k < P.npre; k++) { sb_c(o, ' '); sb_put(o, P.pre[k].p, P.pre[k].n); }
        sb_c(o, '\n');
        for (int r = 0; r < P.rec.n; r++) { sb_c(o, '\t'); sb_put(o, P.rec.l[r].p, P.rec.l[r].n); sb_c(o, '\n'); }
        sb_c(o, '\n');
    }
    sb_s(o, "# Files\n\n");
    for (int k = 0; k < M->nf; k++) {
        const MkFile &F = M->f[k];
        if (!F.target && !F.nd && !F.has_rec) continue;
        sb_put(o, F.name.p, F.name.n); sb_c(o, ':');
        for (int d = 0; d < F.nd; d++) if (!F.oo[d]) { sb_c(o, ' '); sb_put(o, M->f[F.dep[d]].name.p, M->f[F.dep[d]].name.n); }
        bool oo = false; for (int d = 0; d < F.nd; d++) if (F.oo[d]) oo = true;
        if (oo) { sb_s(o, " |"); for (int d = 0; d < F.nd; d++) if (F.oo[d]) { sb_c(o, ' '); sb_put(o, M->f[F.dep[d]].name.p, M->f[F.dep[d]].name.n); } }
        sb_c(o, '\n');
        if (F.phony) sb_s(o, "#  Phony target (prerequisite of .PHONY).\n");
        if (F.has_rec && F.rec.n) {
            sb_s(o, "#  recipe to execute (from '"); sb_put(o, F.recfile, F.nrecfile); sb_s(o, "', line "); sb_i(o, F.rule_line); sb_s(o, "):\n");
            for (int r = 0; r < F.rec.n; r++) { sb_c(o, '\t'); sb_put(o, F.rec.l[r].p, F.rec.l[r].n); sb_c(o, '\n'); }
        }
        sb_c(o, '\n');
    }
    sb_s(o, "# finished Make data base\n");
}

// ------------------------------------------------------------------ main
SBX_HD static SBX_NOINLINE void mk_builtins(Mk *M) {
    static const char *bv[][2] = {
        {"CC", "cc"}, {"CXX", "g++"}, {"CPP", "$(CC) -E"}, {"AR", "ar"}, {"ARFLAGS", "rv"}, {"AS", "as"}, {"RM", "rm -f"},
        {"LD", "ld"}, {"LEX", "lex"}, {"YACC", "yacc"}, {"MAKE", "make"}, {"MAKE_COMMAND", "make"}, {"SHELL", "/bin/sh"},
        {"MAKE_VERSION", "4.2.1"}, {"OUTPUT_OPTION", "-o $@"}, {".SHELLFLAGS", "-c"}, {".RECIPEPREFIX", ""},
        {"COMPILE.c", "$(CC) $(CFLAGS) $(CPPFLAGS) $(TARGET_ARCH) -c"},
        {"LINK.c", "$(CC) $(CFLAGS) $(CPPFLAGS) $(LDFLAGS) $(TARGET_ARCH)"},
        {"LINK.o", "$(CC) $(LDFLAGS) $(TARGET_ARCH)"},
        {"COMPILE.cc", "$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(TARGET_ARCH) -c"},
        {"LINK.cc", "$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) $(TARGET_ARCH)"},
        {"PREPROCESS.S", "$(CC) -E $(CPPFLAGS)"}, {"COMPILE.s", "$(AS) $(ASFLAGS) $(TARGET_MACH)"},
    };
    for (unsigned k = 0; k < sizeof(bv) / sizeof(bv[0]); k++) { MkVar *V = mk_vsets(M, bv[k][0], bv[k][1], MKO_DEFAULT); if (!V) return; }
    if (M->opt_R) return;
    static const char *br[][3] = {
        {"%.o", "%.c", "$(COMPILE.c) $(OUTPUT_OPTION) $<"},
        {"%", "%.c", "$(LINK.c) $^ $(LOADLIBES) $(LDLIBS) -o $@"},
        {"%", "%.o", "$(LINK.o) $^ $(LOADLIBES) $(LDLIBS) -o $@"},
    };
    for (unsigned k = 0; k < sizeof(br) / sizeof(br[0]); k++) {
        if (M->npat >= MK_MAXPAT) return;
        MkPat &P = M->pat[M->npat++];
        for (uint32_t b = 0; b < sizeof(MkPat); b++) ((uint8_t *)&P)[b] = 0;
        P.tg = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg)); P.pre = (SbxArg *)sbx_alloc(M->A, sizeof(SbxArg));
        if (!P.tg || !P.pre) return;
        P.tg[0] = SbxArg{(const uint8_t *)br[k][0], sbx_strlen(br[k][0])}; P.ntg = 1;
        P.pre[0] = SbxArg{(const uint8_t *)br[k][1], sbx_strlen(br[k][1])}; P.npre = 1;
        mk_lines_add(M, &P.rec, SbxArg{(const uint8_t *)br[k][2], sbx_strlen(br[k][2])}, 0);
        P.builtin = 1; P.file = (const uint8_t *)"<builtin>"; P.nfile = 9;
    }
}

SBX_HD static SBX_NOINLINE void mk_dirmsg(Mk *M, bool enter) {
    SbxBuf *o = M->io->out;
    mk_pfx(M, o); sb_s(o, enter ? "Entering directory '" : "Leaving directory '");
    sb_s(o, SBX_ROOT); if (M->ncwd) { sb_c(o, '/'); sb_put(o, M->cwd, M->ncwd); }
    sb_s(o, "'\n");
}

SBX_HD static SBX_NOINLINE int sbx_make_main(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SbxArena *A = S->C->A;
    Mk *M = (Mk *)sbx_alloc(A, sizeof(Mk));
    if (!M) { S->why = "make: out of memory"; return SBX_UNSUPPORTED; }
    for (uint32_t b = 0; b < sizeof(Mk); b++) ((uint8_t *)M)[b] = 0;
    M->S = S; M->io = io; M->A = A; M->cur = -1; M->curvar = -1;
    M->v = (MkVar *)sbx_alloc(A, sizeof(MkVar) * MK_MAXVAR);
    M->f = (MkFile *)sbx_alloc(A, sizeof(MkFile) * MK_MAXFILE);
    M->pat = (MkPat *)sbx_alloc(A, sizeof(MkPat) * MK_MAXPAT);
    if (!M->v || !M->f || !M->pat) { S->why = "make: out of memory"; return SBX_UNSUPPORTED; }
    for (uint32_t k = 0; k < S->ncwd; k++) M->cwd[k] = S->cwd[k];
    M->ncwd = S->ncwd;
    if (S->ncwd && SBX_RESERVED(S->cwd[0]) && S->cwd[0] != SBX_TMP_MARK) { S->why = "make outside the workspace"; return SBX_UNSUPPORTED; }
    // MAKELEVEL / MAKEFLAGS from the environment
    {
        int k = sh_var_find(S, (const uint8_t *)"MAKELEVEL", 9);
        long lv = 0;
        if (k >= 0 && sh_num(SbxArg{S->var[k].val, S->var[k].vlen}, &lv)) M->level = (int)lv;
    }
    if (M->level == 0) { M->pfx[0] = 'm'; M->pfx[1] = 'a'; M->pfx[2] = 'k'; M->pfx[3] = 'e'; M->npfx = 4; }
    else {
        const char *mk = "make["; uint32_t n = 0; while (mk[n]) { M->pfx[n] = (uint8_t)mk[n]; n++; }
        uint8_t t[12]; uint32_t tn; sh_utoa(M->level, t, &tn); for (uint32_t k = 0; k < tn; k++) M->pfx[n++] = t[k];
        M->pfx[n++] = ']'; M->npfx = n;
    }
    SbxArg *files = (SbxArg *)sbx_alloc(A, sizeof(SbxArg) * 8); int nfiles = 0;
    SbxArg *goals = (SbxArg *)sbx_alloc(A, sizeof(SbxArg) * 64); int ngoals = 0;
    SbxArg *dirs = (SbxArg *)sbx_alloc(A, sizeof(SbxArg) * 8); int ndirs = 0;
    if (!files || !goals || !dirs) { S->why = "make: out of memory"; return SBX_UNSUPPORTED; }
    auto opt_letters = [&](const uint8_t *p, uint32_t n) -> bool {
        for (uint32_t k = 0; k < n; k++) {
            switch (p[k]) {
            case 'n': M->opt_n = 1; break; case 's': M->opt_s = 1; break; case 'k': M->opt_k = 1; break;
            case 'i': M->opt_i = 1; break; case 'B': M->opt_B = 1; break; case 'q': M->opt_q = 1; break;
            case 'r': M->opt_r = 1; break; case 'R': M->opt_R = 1; M->opt_r = 1; break; case 'e': M->opt_e = 1; break;
            case 'p': M->opt_p = 1; break; case 'w': M->opt_w = 1; break; case 't': M->opt_t = 1; break;
            case 'S': M->opt_k = 0; break;
            default: return false;
            }
        }
        return true;
    };
    {   // MAKEFLAGS of a parent make: single letters, then " -- VAR=value ..."
        int k = sh_var_find(S, (const uint8_t *)"MAKEFLAGS", 9);
        if (k >= 0) {
            SbxArg mf{S->var[k].val, S->var[k].vlen};
            uint32_t i = 0; SbxArg w; bool vars = false;
            while (mk_word(mf, &i, &w)) {
                if (mk_eq(w, "--")) { vars = true; continue; }
                if (vars || mk_find_top(w.p, w.n, "=") < w.n) { if (M->ncmdvars < 32) M->cmdvars[M->ncmdvars++] = w; continue; }
                const uint8_t *p = w.p; uint32_t n = w.n;
                if (n && p[0] == '-') { p++; n--; }
                if (n && p[0] == '-') continue;   // --long options
                opt_letters(p, n);
            }
        }
    }
    for (int i = 1; i < argc; i++) {
        SbxArg a = av[i];
        if ((a.n >= 2 && a.p[0] == '-' && a.p[1] == '-') || mk_eq(a, "-v")) {
            if (mk_eq(a, "--version") || mk_eq(a, "-v")) {
                SbxBuf *o = io->out;
                sb_s(o, "GNU Make 4.2.1\nBuilt for x86_64-pc-linux-gnu\nCopyright (C) 1988-2016 Free Software Foundation, Inc.\n"
                        "License GPLv3+: GNU GPL version 3 or later <http://gnu.org/licenses/gpl.html>\n"
                        "This is free software: you are free to change and redistribute it.\n"
                        "There is NO WARRANTY, to the extent permitted by law.\n");
                return 0;
            }
            if (mk_eq(a, "--no-print-directory")) { M->opt_nopd = 1; continue; }
            if (mk_eq(a, "--print-directory")) { M->opt_w = 1; continue; }
            if (mk_eq(a, "--silent") || mk_eq(a, "--quiet")) { M->opt_s = 1; continue; }
            if (mk_eq(a, "--just-print") || mk_eq(a, "--dry-run") || mk_eq(a, "--recon")) { M->opt_n = 1; continue; }
            if (mk_eq(a, "--keep-going")) { M->opt_k = 1; continue; }
            if (mk_eq(a, "--always-make")) { M->opt_B = 1; continue; }
            if (mk_eq(a, "--ignore-errors")) { M->opt_i = 1; continue; }
            if (mk_eq(a, "--question")) { M->opt_q = 1; continue; }
            if (mk_eq(a, "--no-builtin-rules")) { M->opt_r = 1; continue; }
            if (mk_eq(a, "--no-builtin-variables")) { M->opt_R = 1; M->opt_r = 1; continue; }
            if (mk_eq(a, "--environment-overrides")) { M->opt_e = 1; continue; }
            if (mk_eq(a, "--print-data-base")) { M->opt_p = 1; continue; }
            if (mk_eq(a, "--touch")) { M->opt_t = 1; continue; }
            if (mk_starts(a, "--jobs") || mk_starts(a, "--load-average") || mk_eq(a, "--output-sync") || mk_starts(a, "--output-sync=")) {
                if ((mk_eq(a, "--jobs") || mk_eq(a, "--load-average")) && i + 1 < argc) { long v; if (sh_num(av[i + 1], &v)) i++; }
                continue;
            }
            if (mk_starts(a, "--file=") || mk_starts(a, "--makefile=")) { uint32_t e = mk_find_top(a.p, a.n, "="); if (nfiles < 8) files[nfiles++] = SbxArg{a.p + e + 1, a.n - e - 1}; continue; }
            if ((mk_eq(a, "--file") || mk_eq(a, "--makefile")) && i + 1 < argc) { if (nfiles < 8) files[nfiles++] = av[++i]; continue; }
            if (mk_starts(a, "--directory=")) { if (ndirs < 8) dirs[ndirs++] = SbxArg{a.p + 12, a.n - 12}; continue; }
            if (mk_eq(a, "--directory") && i + 1 < argc) { if (ndirs < 8) dirs[ndirs++] = av[++i]; continue; }
            S->why = "make option"; S->why_arg = SbxArg{(const uint8_t *)"make --debug/--trace/other options", 34};
            return SBX_UNSUPPORTED;
        }
        if (a.n >= 2 && a.p[0] == '-') {
            // -f FILE, -C DIR, -j [N], -l [N], -o/-W FILE (decline), letters
            uint32_t k = 1;
            while (k < a.n) {
                uint8_t c = a.p[k];
                if (c == 'f' || c == 'C') {
                    SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
                    if (!v.p) { S->why = "make option"; return SBX_UNSUPPORTED; }
                    if (c == 'f') { if (nfiles < 8) files[nfiles++] = v; } else { if (ndirs < 8) dirs[ndirs++] = v; }
                    k = a.n; break;
                }
                if (c == 'j' || c == 'l') {
                    if (k + 1 < a.n) { k = a.n; break; }
                    long v; if (i + 1 < argc && sh_num(av[i + 1], &v)) i++;
                    k++; continue;
                }
                if (c == 'd' || c == 'o' || c == 'W' || c == 'I' || c == 'L' || c == 'O' || c == 'E' || c == 'v' || c == 'h') {
                    S->why = "make option";
                    S->why_arg = SbxArg{(const uint8_t *)(c == 'd' ? "make -d" : "make (this option)"), c == 'd' ? 7u : 18u};
                    return SBX_UNSUPPORTED;
                }
                if (!opt_letters(&c, 1)) { S->why = "make option"; S->why_arg = SbxArg{(const uint8_t *)"make (this option)", 18}; return SBX_UNSUPPORTED; }
                k++;
            }
            continue;
        }
        if (mk_find_top(a.p, a.n, "=") < a.n) { if (M->ncmdvars < 32) M->cmdvars[M->ncmdvars++] = a; continue; }
        if (ngoals < 64) goals[ngoals++] = a;
    }
    for (int d = 0; d < ndirs; d++) {
        uint8_t *rel = sbx_tmp(A, SBX_PATH_MAX);
        int r = mk_rel(M, dirs[d], rel);
        if (r < 0) { S->why = "make -C outside the workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx == -1 || (idx >= 0 && !(S->C->V->ino[idx].flags & SBX_I_DIR))) {
            mk_pfx(M, io->err); sb_s(io->err, "*** "); sb_put(io->err, dirs[d].p, dirs[d].n); sb_s(io->err, ": No such file or directory.  Stop.\n");
            return 2;
        }
        for (int k = 0; k < r; k++) M->cwd[k] = rel[k];
        M->ncwd = (uint32_t)r;
    }
    const bool dirmsg = !M->opt_nopd && (M->opt_w || (!M->opt_s && (ndirs > 0 || M->level > 0)));
    if (dirmsg) mk_dirmsg(M, true);
    // variables: built-ins, environment, command line
    mk_builtins(M);
    for (int k = 0; k < S->nvar; k++) {
        if (!(S->var[k].flags & SHV_EXPORT)) continue;
        SbxArg nm{S->var[k].name, S->var[k].nlen};
        if (mk_eq(nm, "MAKEFLAGS") || mk_eq(nm, "MAKELEVEL") || mk_eq(nm, "SHELL")) continue;
        MkVar *V = mk_vset(M, nm, SbxArg{S->var[k].val, S->var[k].vlen}, 0, MKO_ENV, -1);
        if (!V) break;
        V->exported = 1;
    }
    for (int k = 0; k < M->ncmdvars; k++) {
        SbxArg a = M->cmdvars[k];
        uint32_t e = mk_find_top(a.p, a.n, "=");
        const char *op = "=";
        uint32_t ln = e;
        if (e > 0 && a.p[e - 1] == ':') { op = ":="; ln = e - 1; if (ln > 0 && a.p[ln - 1] == ':') ln--; }
        else if (e > 0 && a.p[e - 1] == '+') { op = "+="; ln = e - 1; }
        else if (e > 0 && a.p[e - 1] == '?') { op = "?="; ln = e - 1; }
        if (!mk_assign(M, SbxArg{a.p, ln}, op, SbxArg{a.p + e + 1, a.n - e - 1}, MKO_CMDLINE, true, -1)) break;
    }
    {
        uint8_t lv[12]; uint32_t nlv; sh_utoa(M->level, lv, &nlv);
        mk_vset(M, SbxArg{(const uint8_t *)"MAKELEVEL", 9}, mk_dup(M, lv, nlv), 1, MKO_ENV, -1);
        mk_vset(M, SbxArg{(const uint8_t *)"MAKEFILE_LIST", 13}, SbxArg{(const uint8_t *)"", 0}, 1, MKO_FILE, -1);
    }
    int status = 0;
    if (M->why) goto unsup;
    // read the makefile(s)
    if (nfiles) {
        for (int k = 0; k < nfiles; k++) {
            bool found;
            if (!mk_read_file(M, files[k], true, &found)) goto done;
            if (!found) {
                mk_pfx(M, io->err); sb_put(io->err, files[k].p, files[k].n); sb_s(io->err, ": No such file or directory\n");
                mk_pfx(M, io->err); sb_s(io->err, "*** No rule to make target '"); sb_put(io->err, files[k].p, files[k].n); sb_s(io->err, "'.  Stop.\n");
                status = 2; goto out;
            }
        }
    } else {
        static const char *names[] = {"GNUmakefile", "makefile", "Makefile"};
        bool any = false;
        for (int k = 0; k < 3 && !any; k++) {
            bool found;
            if (!mk_read_file(M, SbxArg{(const uint8_t *)names[k], sbx_strlen(names[k])}, false, &found)) goto done;
            any = found;
        }
        if (!any && ngoals == 0) {
            mk_pfx(M, io->err); sb_s(io->err, "*** No targets specified and no makefile found.  Stop.\n");
            status = 2; goto out;
        }
    }
    {   // .DEFAULT_GOAL
        int k = mk_vfind(M, (const uint8_t *)".DEFAULT_GOAL", 13, -1);
        if (k >= 0 && M->v[k].val.n) {
            MkBuf x{0, 0, 0};
            if (!mk_expa(M, M->v[k].val, &x)) goto done;
            SbxArg g = mk_trim(mb_arg(x));
            if (g.n) { M->default_goal = g; M->have_default = true; }
        }
    }
    if (ngoals == 0) {
        if (!M->have_default) {
            mk_pfx(M, io->err); sb_s(io->err, "*** No targets.  Stop.\n");
            status = 2; goto out;
        }
        goals[ngoals++] = M->default_goal;
    }
    M->fname = 0;
    for (int g = 0; g < ngoals; g++) {
        int f = mk_fget(M, goals[g]);
        if (f < 0) goto done;
        const bool ran0 = M->ran_any;
        M->ran_any = false;
        int r = mk_update(M, f, -1);
        if (r == SBX_UNSUPPORTED) goto unsup;
        if (r == 1 && M->opt_q) { status = 1; break; }
        if (r) {
            status = 2;
            if (M->opt_k && !M->fatal) {
                mk_pfx(M, io->err); sb_s(io->err, "Target '"); sb_put(io->err, goals[g].p, goals[g].n); sb_s(io->err, "' not remade because of errors.\n");
            }
            if (!M->opt_k) break;
            continue;
        }
        const MkFile &F = M->f[f];
        if (!M->ran_any && !M->opt_q) {
            mk_pfx(M, io->out);
            if (F.phony || !F.has_rec || !F.rec.n) { sb_s(io->out, "Nothing to be done for '"); sb_put(io->out, F.name.p, F.name.n); sb_s(io->out, "'.\n"); }
            else { sb_c(io->out, '\''); sb_put(io->out, F.name.p, F.name.n); sb_s(io->out, "' is up to date.\n"); }
        }
        M->ran_any = M->ran_any || ran0;
    }
    goto out;
done:
    if (M->why || S->unsup) goto unsup;
    status = M->status ? M->status : 2;
out:
    if (M->opt_p) mk_print_db(M);
    if (dirmsg) mk_dirmsg(M, false);
    return status;
unsup:
    if (!S->why) S->why = M->why ? M->why : "make";
    if (!S->why_arg.n) {   // name what make (or one of its recipes) could not do
        const char *w = S->why ? S->why : "a makefile feature";
        const uint32_t wn = sbx_strlen(w);
        uint8_t *t = (uint8_t *)sbx_alloc(S->C->A, wn + 16);
        if (t) {
            const char *pre = "make: "; uint32_t k = 0;
            if (!(wn >= 5 && sbx_eq((const uint8_t *)w, 5, (const uint8_t *)"make:", 5))) for (; pre[k]; k++) t[k] = (uint8_t)pre[k];
            for (uint32_t i = 0; i < wn; i++) t[k + i] = (uint8_t)w[i];
            S->why_arg = SbxArg{t, k + wn};
        } else S->why_arg = SbxArg{(const uint8_t *)"make (this makefile feature)", 28};
    }
    return SBX_UNSUPPORTED;
}

// ------------------------------------------------------------------ install (GNU coreutils subset, for make install)
// install [-cDdpv] [-m MODE] [-t DIR] SRC DEST | SRC... DIR | -d DIR...   (modes: octal; -o/-g/-s and symbolic modes decline)
SBX_HD static SBX_NOINLINE int bi_install(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SbxVfs *V = S->C->V;
    bool dmode = false, D = false, verbose = false;
    uint32_t mode = 0755; SbxArg tdir{0, 0};
    SbxArg *ops = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 64); int nops = 0;   // arena: off the GPU stack
    if (!ops) return SBX_UNSUPPORTED;
    for (int i = 1; i < argc; i++) {
        SbxArg a = av[i];
        if (a.n >= 2 && a.p[0] == '-' && !(a.n == 2 && a.p[1] == '-')) {
            if (a.p[1] == '-') {
                if (sbx_eqs(a.p, a.n, "--directory")) { dmode = true; continue; }
                if (sbx_eqs(a.p, a.n, "--verbose")) { verbose = true; continue; }
                if (sbx_eqs(a.p, a.n, "--preserve-timestamps") || sbx_eqs(a.p, a.n, "--compare")) continue;
                S->why = "install option"; return SBX_UNSUPPORTED;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'd') dmode = true; else if (c == 'D') D = true; else if (c == 'v') verbose = true;
                else if (c == 'c' || c == 'p' || c == 'C') {}
                else if (c == 'm' || c == 't') {
                    SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
                    if (!v.p) { S->why = "install option"; return SBX_UNSUPPORTED; }
                    if (c == 't') tdir = v;
                    else {
                        uint32_t m = 0;
                        for (uint32_t q = 0; q < v.n; q++) { if (v.p[q] < '0' || v.p[q] > '7') { S->why = "install: symbolic mode"; return SBX_UNSUPPORTED; } m = m * 8 + (v.p[q] - '0'); }
                        if (!v.n || m > 07777) { S->why = "install: mode"; return SBX_UNSUPPORTED; }
                        mode = m;
                    }
                    break;
                } else { S->why = "install option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (a.n == 2 && a.p[0] == '-' && a.p[1] == '-') { for (int k = i + 1; k < argc && nops < 64; k++) ops[nops++] = av[k]; break; }
        if (nops < 64) ops[nops++] = a;
    }
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX), *rel2 = sbx_tmp(S->C->A, SBX_PATH_MAX);
    auto mkdirs = [&](const uint8_t *r, uint32_t n, uint32_t m) -> bool {
        // every missing component gets mode 0755, the last one m
        for (uint32_t k = 1; k <= n; k++) {
            if (k < n && r[k] != '/') continue;
            int idx = sbx_vfs_lookup(V, r, k);
            if (idx >= 0) { if (!(V->ino[idx].flags & SBX_I_DIR)) return false; if (k == n) V->ino[idx].mode = m; continue; }
            int nd = sbx_vfs_get(V, r, k, true);
            if (nd < 0) return false;
            V->ino[nd].mode = k == n ? m : 0755;
        }
        return true;
    };
    if (dmode) {
        if (!nops) { sb_s(io->err, "install: missing operand\nTry 'install --help' for more information.\n"); return 1; }
        for (int k = 0; k < nops; k++) {
            int r = sh_path(S, ops[k], rel);
            if (r < 0) return SBX_UNSUPPORTED;
            if (r == 0) continue;
            if (!mkdirs(rel, (uint32_t)r, mode)) {
                sb_s(io->err, "install: cannot create directory "); sb_quote_any(io->err, ops[k].p, ops[k].n, true); sb_s(io->err, ": File exists\n");
                return 1;
            }
            if (verbose) { sb_s(io->out, "install: creating directory "); sb_quote_any(io->out, ops[k].p, ops[k].n, true); sb_c(io->out, '\n'); }
        }
        return 0;
    }
    if (tdir.p) { if (nops < 1) { sb_s(io->err, "install: missing file operand\nTry 'install --help' for more information.\n"); return 1; } }
    else if (nops < 2) {
        if (nops == 0) sb_s(io->err, "install: missing file operand\n");
        else { sb_s(io->err, "install: missing destination file operand after "); sb_quote_any(io->err, ops[0].p, ops[0].n, true); sb_c(io->err, '\n'); }
        sb_s(io->err, "Try 'install --help' for more information.\n");
        return 1;
    }
    SbxArg dest = tdir.p ? tdir : ops[nops - 1];
    const int nsrc = tdir.p ? nops : nops - 1;
    int dr = sh_path(S, dest, rel2);
    if (dr < 0) return SBX_UNSUPPORTED;
    int didx = dr == 0 ? -2 : sbx_vfs_lookup(V, rel2, (uint32_t)dr);
    bool todir = tdir.p || (didx == -2) || (didx >= 0 && (V->ino[didx].flags & SBX_I_DIR));
    if (D && tdir.p && dr > 0) { if (!mkdirs(rel2, (uint32_t)dr, 0755)) return 1; todir = true; }
    if (!todir && nsrc > 1) {
        sb_s(io->err, "install: target "); sb_quote_any(io->err, dest.p, dest.n, true); sb_s(io->err, " is not a directory\n");
        return 1;
    }
    int st = 0;
    for (int k = 0; k < nsrc; k++) {
        const uint8_t *d; uint32_t n;
        int sr = sh_path(S, ops[k], rel);
        if (sr < 0) return SBX_UNSUPPORTED;
        int sidx = sr == 0 ? -2 : sbx_vfs_lookup(V, rel, (uint32_t)sr);
        if (sidx == -1) { sb_s(io->err, "install: cannot stat "); sb_quote_any(io->err, ops[k].p, ops[k].n, true); sb_s(io->err, ": No such file or directory\n"); st = 1; continue; }
        if (sidx == -2 || (V->ino[sidx].flags & SBX_I_DIR)) { sb_s(io->err, "install: omitting directory "); sb_quote_any(io->err, ops[k].p, ops[k].n, true); sb_c(io->err, '\n'); st = 1; continue; }
        d = sbx_vfs_data(V, sidx); n = V->ino[sidx].size;
        // target path
        uint8_t *t = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t tn = 0;
        SbxArg shown = dest;
        if (todir) {
            uint32_t b = ops[k].n; while (b > 0 && ops[k].p[b - 1] != '/') b--;
            if ((uint32_t)dr + 1 + ops[k].n - b >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
            for (int q = 0; q < dr; q++) t[tn++] = rel2[q];
            if (dr) t[tn++] = '/';
            for (uint32_t q = b; q < ops[k].n; q++) t[tn++] = ops[k].p[q];
            uint8_t *sh = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t shn = 0;
            for (uint32_t q = 0; q < dest.n; q++) sh[shn++] = dest.p[q];
            if (shn && sh[shn - 1] != '/') sh[shn++] = '/';
            for (uint32_t q = b; q < ops[k].n; q++) sh[shn++] = ops[k].p[q];
            shown = SbxArg{sh, shn};
        } else {
            for (int q = 0; q < dr; q++) t[tn++] = rel2[q];
            if (D) { uint32_t pl = tn; while (pl > 0 && t[pl - 1] != '/') pl--; if (pl > 1 && !mkdirs(t, pl - 1, 0755)) return 1; }
        }
        uint32_t pl = tn; while (pl > 0 && t[pl - 1] != '/') pl--;
        if (pl > 1) {
            int pidx = sbx_vfs_lookup(V, t, pl - 1);
            if (pidx < 0 || !(V->ino[pidx].flags & SBX_I_DIR)) {
                sb_s(io->err, "install: cannot create regular file "); sb_quote_any(io->err, shown.p, shown.n, true); sb_s(io->err, ": No such file or directory\n");
                st = 1; continue;
            }
        }
        int w = sbx_vfs_write(V, t, tn, d, n);
        if (w < 0) { S->why = "workspace full"; return SBX_UNSUPPORTED; }
        V->ino[w].mode = mode;
        if (verbose) { sb_quote_any(io->out, ops[k].p, ops[k].n, true); sb_s(io->out, " -> "); sb_quote_any(io->out, shown.p, shown.n, true); sb_c(io->out, '\n'); }
    }
    return st;
}

// The C toolchain's program names (the GPU shell hands them to SBX_CC_RUN)
SBX_HD static inline bool sbx_cc_name(const SbxArg &c) {
    static const char *names[] = {"cc", "gcc", "c99", "c89", "clang", "tcc", "ar", "ranlib", "/usr/bin/cc", "/usr/bin/gcc",
        "/usr/bin/ar", "/usr/bin/ranlib", "x86_64-linux-gnu-gcc", "gcc-9", "gcc-10", "gcc-11", "gcc-12", "cpp"};
    for (unsigned k = 0; k < sizeof(names) / sizeof(names[0]); k++) if (sbx_eqs(c.p, c.n, names[k])) return true;
    return false;
}
