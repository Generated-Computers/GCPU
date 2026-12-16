// sbx_sh_run.h - the GPU shell's executor (see sbx_sh.h): one loop over an explicit stack of frames in the arena.
//
// A frame runs one AST node (list, pipeline, simple command, compound command) or a boundary (subshell, pipeline
// stage, command substitution, function call, script). A step either pushes a child frame and returns, or pops its
// own frame with a status. Arena memory allocated while a frame is on top is released when it pops, so loops run in
// bounded memory; variables, functions and positional parameters live in the shell heap. Output redirections
// buffer in the arena and are written to the VFS when their frame pops (and before any program touches the file
// system, so a later read sees the data). break / continue / return / exit / errexit unwind the stack.
#pragma once
#include "sbx_sysns.h"   // the read-only /usr/bin namespace (sh_sys_rename)

#define SH_MAXSTEPS 2000000ull

struct ShIn { const uint8_t *p; uint32_t n, pos; bool partial; };
struct ShIO { ShIn *in; SbxBuf *out, *err; };
struct ShFile { uint8_t *rel; uint32_t nrel; SbxBuf b; };

enum { F_LIST = 1, F_PIPE, F_STAGE, F_SIMPLE, F_IF, F_FOR, F_FORA, F_WHILE, F_CASE, F_GROUP, F_SUB, F_FUNC, F_FUNCDEF,
       F_ARITH, F_COND, F_CSUB, F_SCRIPT, F_SOURCE, F_EVAL, F_PREP };
enum { CTL_NONE = 0, CTL_BREAK, CTL_CONT, CTL_RET, CTL_EXIT };
#define FF_NOERR 1
#define FF_PREPPED 2            // the node's redirections were applied by an F_PREP frame (process substitution)

struct ShSnap {
    ShVar *var; int nvar; ShFunc *fn; int nfn; SbxArg *pos; int npos; SbxArg arg0; ShOpts o; const uint8_t *srcname; uint32_t nsrcname;
    uint8_t *cwd; uint32_t ncwd; const uint8_t *pfx; uint32_t npfx; bool cmode; int fdepth; int status; int lineno;
    const uint8_t *trap_exit; uint32_t ntrap_exit;
};
struct ShSave { ShVar v; bool had; };          // a variable to restore (locals, temporary assignments)
#define SH_MAXSAVE 48

struct ShFrame {
    uint8_t kind, flags; int16_t state;
    const ShAst *T; int nd;
    int i, n, st;
    ShIO io;
    uint64_t amark;
    bool keep_arena;            // eval / source: functions they define point into their AST
    ShFile *fh[4]; int nfh;     // output redirections owned by this frame
    ShSnap *snap;               // restored at pop (subshell, stage, substitution, script)
    ShSave *save; int nsave;    // restored at pop (function locals, temporary assignments)
    SbxArg *opos; int onpos; SbxArg oarg0; bool setpos;    // positional parameters restored at pop
    int nfd0;                   // <(command) files of the enclosing command (restored when a simple command pops)
    void *x;
    uint64_t t0;                // list frames: start of a `time` pipeline (ns)
    uint64_t tmo_end, dl0;      // run by `timeout`: when it must end (0: no limit), and S->dl outside of it
};
SBX_HD static void sh_time_report(SbxSh *S, ShFrame *F, int mode);   // sbx_tools2b.h
struct ShSim;
SBX_HD static int sh_wrapper(SbxSh *S, ShFrame *F, ShSim *X);
SBX_HD static bool sh_xt_simple(SbxSh *S, ShFrame *F, ShSim *X);
SBX_HD static int sh_type_cmd(SbxSh *S, int argc, SbxArg *av, SbxBuf *out, SbxBuf *err);
SBX_HD static void sh_xt_pfx(SbxSh *S, SbxBuf *e);
SBX_HD static bool sh_xt_for(SbxSh *S, ShFrame *F, const ShWord &v, const SbxArg *it, int n, bool list);
SBX_HD static int sh_trap_step(SbxSh *S, ShFrame *F);
struct ShIO;
SBX_HD static int sh_trap_top(SbxSh *S, int st, const ShIO &io);
SBX_HD static int sh_trap(SbxSh *S, int argc, SbxArg *av, const ShIO &io);
SBX_HD static int sh_mapfile(SbxSh *S, int argc, SbxArg *av, ShIO *io);
SBX_HD static int sh_hash(SbxSh *S, int argc, SbxArg *av, SbxBuf *err);
SBX_HD static int sh_date(SbxSh *S, int argc, SbxArg *av, SbxBuf *out);
SBX_HD static int sh_mktemp(SbxSh *S, int argc, SbxArg *av, SbxBuf *out, SbxBuf *err);
SBX_HD static bool sh_decl_arrays(SbxSh *S, ShFrame *F, ShSim *X);
SBX_HD static int sh_env_print(SbxSh *S, int argc, SbxArg *av, SbxBuf *out, SbxBuf *err);       // sbx_tools2b.h: timeout / env / nohup / nice / command

// ------------------------------------------------------------------ helpers

SBX_HD static SBX_NOINLINE ShSnap *sh_snap(SbxSh *S) {
    SbxArena *A = S->C->A;
    ShSnap *z = (ShSnap *)sbx_alloc(A, sizeof(ShSnap));
    if (!z) return 0;
    z->var = (ShVar *)sbx_alloc(A, sizeof(ShVar) * (S->nvar + 1));
    z->fn = (ShFunc *)sbx_alloc(A, sizeof(ShFunc) * (S->nfn + 1));
    z->cwd = (uint8_t *)sbx_alloc(A, S->ncwd + 1);
    if (!z->var || !z->fn || !z->cwd) return 0;
    for (int k = 0; k < S->nvar; k++) z->var[k] = S->var[k];
    for (int k = 0; k < S->nfn; k++) z->fn[k] = S->fn[k];
    for (uint32_t k = 0; k < S->ncwd; k++) z->cwd[k] = S->cwd[k];
    z->nvar = S->nvar; z->nfn = S->nfn; z->pos = S->pos; z->npos = S->npos; z->arg0 = S->arg0; z->o = S->o;
    z->ncwd = S->ncwd; z->pfx = S->pfx; z->npfx = S->npfx; z->cmode = S->cmode; z->fdepth = S->fdepth; z->status = S->status;
    z->lineno = S->lineno; z->srcname = S->srcname; z->nsrcname = S->nsrcname;
    z->trap_exit = S->trap_exit; z->ntrap_exit = S->ntrap_exit;
    return z;
}
SBX_HD static SBX_NOINLINE void sh_restore(SbxSh *S, const ShSnap *z) {
    for (int k = 0; k < z->nvar; k++) S->var[k] = z->var[k];
    for (int k = 0; k < z->nfn; k++) S->fn[k] = z->fn[k];
    for (uint32_t k = 0; k < z->ncwd; k++) S->cwd[k] = z->cwd[k];
    S->nvar = z->nvar; S->nfn = z->nfn; S->pos = z->pos; S->npos = z->npos; S->arg0 = z->arg0; S->o = z->o;
    S->ncwd = z->ncwd; S->pfx = z->pfx; S->npfx = z->npfx; S->cmode = z->cmode; S->fdepth = z->fdepth;
    S->lineno = z->lineno; S->srcname = z->srcname; S->nsrcname = z->nsrcname;
    S->trap_exit = z->trap_exit; S->ntrap_exit = z->ntrap_exit;
}

// Save a variable of the frame (once) so that pop restores it.
SBX_HD static SBX_NOINLINE bool sh_save_var(SbxSh *S, ShFrame *F, const uint8_t *nm, uint32_t nn) {
    if (!F->save) {
        // only the frame on top may allocate (its memory is released when it pops); function frames get theirs at push
        if (F != &S->fr[S->nfr - 1]) { S->why = "save list"; return false; }
        F->save = (ShSave *)sbx_alloc(S->C->A, sizeof(ShSave) * SH_MAXSAVE);
        if (!F->save) { S->why = "out of memory"; return false; }
    }
    for (int k = 0; k < F->nsave; k++) if (sbx_eq(F->save[k].v.name, F->save[k].v.nlen, nm, nn)) return true;
    if (F->nsave >= SH_MAXSAVE) { S->why = "too many locals"; return false; }
    ShSave &s = F->save[F->nsave++];
    int k = sh_var_find(S, nm, nn);
    s.had = k >= 0;
    if (k >= 0) s.v = S->var[k];
    else { s.v.name = sh_hdup(S, nm, nn); s.v.nlen = nn; s.v.val = 0; s.v.vlen = 0; s.v.flags = 0; if (!s.v.name) return false; }
    return true;
}

// Write an open output redirection's buffered bytes to its file (append).
SBX_HD static SBX_NOINLINE bool sh_flush_file(SbxSh *S, ShFile *f) {
    if (f->b.trunc) { S->why = "redirection larger than the GPU buffer"; return false; }
    if (!f->b.n) return true;
    SbxVfs *V = S->C->V;
    int ex = sbx_vfs_lookup(V, f->rel, f->nrel);
    uint32_t old = ex >= 0 ? V->ino[ex].size : 0;
    uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, (uint64_t)old + f->b.n + 1);
    if (!b) { S->why = "out of memory"; return false; }
    if (ex >= 0) { const uint8_t *d = sbx_vfs_data(V, ex); for (uint32_t z = 0; z < old; z++) b[z] = d[z]; }
    for (uint32_t z = 0; z < f->b.n; z++) b[old + z] = f->b.p[z];
    if (sbx_vfs_write(V, f->rel, f->nrel, b, old + f->b.n) < 0) { S->why = "workspace full"; return false; }
    f->b.n = 0;
    return true;
}
SBX_HD static inline bool sh_flush_all(SbxSh *S) {
    for (int k = 0; k < S->nfiles; k++) if (!sh_flush_file(S, S->files[k])) return false;
    return true;
}

// ------------------------------------------------------------------ frames
SBX_HD static SBX_NOINLINE ShFrame *sh_push(SbxSh *S, int kind, const ShAst *T, int nd, const ShIO &io, uint8_t flags) {
    if (S->nfr >= SH_MAXFR) { S->unsup = true; S->why = "shell nesting too deep"; return 0; }
    ShFrame *F = &S->fr[S->nfr++];
    F->kind = (uint8_t)kind; F->flags = flags; F->state = 0; F->T = T; F->nd = nd;
    F->i = F->n = F->st = 0; F->io = io; F->amark = S->C->A->n; F->keep_arena = false;
    F->nfh = 0; F->snap = 0; F->save = 0; F->nsave = 0; F->setpos = false; F->x = 0; F->nfd0 = S->nfd; F->tmo_end = 0;
    return F;
}

SBX_HD static SBX_NOINLINE void sh_pop(SbxSh *S, int st) {
    ShFrame *F = &S->fr[S->nfr - 1];
    for (int k = 0; k < F->nfh; k++) {
        if (!sh_flush_file(S, F->fh[k])) S->unsup = true;
        for (int j = 0; j < S->nfiles; j++) if (S->files[j] == F->fh[k]) { S->files[j] = S->files[--S->nfiles]; break; }
    }
    for (int k = F->nsave - 1; k >= 0; k--) {
        const ShSave &s = F->save[k];
        if (s.had) {
            int j = sh_var_find(S, s.v.name, s.v.nlen);
            if (j < 0) { if (S->nvar >= SH_MAXVAR) { S->unsup = true; continue; } j = S->nvar++; }
            S->var[j] = s.v;
        } else sh_unsetvar(S, s.v.name, s.v.nlen);
    }
    if (F->setpos) { S->pos = F->opos; S->npos = F->onpos; S->arg0 = F->oarg0; }
    if (F->kind == F_FUNC) S->fdepth--;
    if (F->kind == F_SIMPLE) { S->nfd = F->nfd0; S->simple_seq++; S->simple_st = st; }   // PIPESTATUS
    if (F->snap) sh_restore(S, F->snap);
    if (!F->keep_arena) S->C->A->n = F->amark;
    if (F->tmo_end) S->dl = F->dl0;
    S->nfr--;
    S->ret = st;
}

SBX_HD static inline bool sh_errexit_kind(int k) { return !(k == N_GROUP || k == N_IF || k == N_FOR || k == N_FORA || k == N_WHILE || k == N_CASE); }

SBX_HD static int sh_redirect(SbxSh *S, ShFrame *F, const ShAst *T, int r0, int nr, ShIO *io, ShCs *rcs = 0);

// Push the frame that runs AST node nd (with its redirections, for compound commands).
SBX_HD static SBX_NOINLINE bool sh_push_node(SbxSh *S, const ShAst *T, int nd, const ShIO &io, uint8_t flags) {
    const ShNode &x = T->nd[nd];
    int kind;
    switch (x.kind) {
        case N_LIST: kind = F_LIST; break; case N_PIPE: kind = F_PIPE; break; case N_SIMPLE: kind = F_SIMPLE; break;
        case N_IF: kind = F_IF; break; case N_FOR: kind = F_FOR; break; case N_FORA: kind = F_FORA; break;
        case N_WHILE: kind = F_WHILE; break; case N_CASE: kind = F_CASE; break; case N_GROUP: kind = F_GROUP; break;
        case N_SUB: kind = F_SUB; break; case N_FUNC: kind = F_FUNCDEF; break; case N_ARITH: kind = F_ARITH; break;
        case N_COND: kind = F_COND; break;
        default: S->why = "AST"; S->unsup = true; return false;
    }
    if (x.nr && !(flags & FF_PREPPED)) {
        for (int r = x.r0; r < x.r0 + x.nr; r++) if (T->r[r].op == 'P') kind = F_PREP;
    }
    ShFrame *F = sh_push(S, kind, T, nd, io, flags & ~FF_PREPPED);
    if (!F) return false;
    if (kind == F_PREP) return true;
    if (x.kind != N_SIMPLE && x.kind != N_LIST && x.kind != N_PIPE) S->lineno = T->line0 + x.line + (S->cmode ? 0 : 1);
    if (x.kind == N_SUB) { F->snap = sh_snap(S); if (!F->snap) { S->why = "out of memory"; S->unsup = true; return false; } }
    if (x.nr && x.kind != N_SIMPLE && !(flags & FF_PREPPED)) {
        int r = sh_redirect(S, F, T, x.r0, x.nr, &F->io);
        if (r < 0) { S->unsup = true; return false; }
        if (r > 0) { sh_pop(S, 1); return true; }
    }
    return true;
}

// ------------------------------------------------------------------ redirections
SBX_HD static inline bool sh_has_subst(const uint8_t *p, uint32_t n) {
    for (uint32_t k = 0; k < n; k++) if (p[k] == '`' || (p[k] == '$' && k + 1 < n && p[k + 1] == '(' && !(k + 2 < n && p[k + 2] == '('))) return true;
    return false;
}

SBX_HD static SBX_NOINLINE int sh_redirect(SbxSh *S, ShFrame *F, const ShAst *T, int r0, int nr, ShIO *io, ShCs *rcs) {
    SbxCtx *C = S->C;
    SbxBuf *orig_err = io->err;
    for (int r = r0; r < r0 + nr; r++) {
        const ShRedir &R = T->r[r];
        if (R.op == 'd') {
            if (sbx_eqs(R.t.p, R.t.n, "-")) { S->why = "closing a descriptor"; return -1; }
            long m = 0; for (uint32_t k = 0; k < R.t.n; k++) m = m * 10 + (R.t.p[k] - '0');
            if (R.fd == 0 && m == 0) continue;
            SbxBuf *src = m == 1 ? io->out : m == 2 ? io->err : 0;
            if (!src) { S->why = "redirection to a descriptor > 2"; return -1; }
            if (R.fd == 1) io->out = src; else if (R.fd == 2) io->err = src; else { S->why = "redirection of a descriptor > 2"; return -1; }
            continue;
        }
        if (R.fd > 2 && R.op != 'h') { S->why = "redirection of a descriptor > 2"; return -1; }
        if (R.op == 'P') {
            if (!S->psub) { S->why = "process substitution"; return -1; }
            ShIn *in = (ShIn *)sbx_alloc(C->A, sizeof(ShIn));
            if (!in) return -1;
            in->p = S->psub[S->psub_i].p; in->n = S->psub[S->psub_i].n; in->pos = 0; in->partial = false; S->psub_i++;
            io->in = in;
            continue;
        }
        if (R.op == 'h' || R.op == 'H') {
            if (R.fd != 0 && R.op == 'H') { S->why = "here-string to another descriptor"; return -1; }
            ShIn *in = (ShIn *)sbx_alloc(C->A, sizeof(ShIn));
            if (!in) return -1;
            in->pos = 0; in->partial = false;
            if (R.op == 'h' && R.quoted) { in->p = R.t.p; in->n = R.t.n; }
            else {
                ShCs *cs = rcs ? &rcs[r - r0] : 0;
                if (!cs && sh_has_subst(R.t.p, R.t.n)) { S->why = "command substitution in a heredoc / here-string"; return -1; }
                if (cs) cs->i = 0;
                SbxArg a; int na = 0;
                if (sh_xword(S, R.t.p, R.t.n, R.op == 'h' ? EX_HD : EX_STR, cs, &a, 1, &na) < 0 || na != 1) return -1;
                if (R.op == 'H') {
                    uint8_t *b = (uint8_t *)sbx_alloc(C->A, a.n + 1);
                    if (!b) return -1;
                    for (uint32_t z = 0; z < a.n; z++) b[z] = a.p[z];
                    b[a.n] = '\n'; a.p = b; a.n++;
                }
                in->p = a.p; in->n = a.n;
            }
            io->in = in;
            continue;
        }
        ShCs *cs = rcs ? &rcs[r - r0] : 0;
        if (!cs && sh_has_subst(R.t.p, R.t.n)) { S->why = "command substitution in a redirection target"; return -1; }
        if (cs) cs->i = 0;
        SbxArg tg[2]; int nt = 0;
        if (sh_xword(S, R.t.p, R.t.n, EX_FIELDS, cs, tg, 2, &nt) < 0) return -1;
        if (nt != 1) { S->why = "ambiguous redirect"; return -1; }
        const SbxArg &t = tg[0];
        if (R.op == '<') {
            if (R.fd != 0) { S->why = "input redirection of another descriptor"; return -1; }
            ShIn *in = (ShIn *)sbx_alloc(C->A, sizeof(ShIn));
            if (!in) return -1;
            in->pos = 0; in->partial = false;
            if (sbx_eqs(t.p, t.n, "/dev/null")) { in->p = (const uint8_t *)""; in->n = 0; io->in = in; continue; }
            uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
            int rr = sbx_path_norm(S->cwd, S->ncwd, t.p, t.n, rel);
            if (rr < 0) { S->why = "redirection outside the workspace"; return -1; }
            if (!sh_flush_all(S)) return -1;
            int idx = rr == 0 ? -2 : sbx_vfs_lookup(C->V, rel, (uint32_t)rr);
            if (idx == -2 || (idx >= 0 && (C->V->ino[idx].flags & SBX_I_DIR))) { S->why = "redirection from a directory"; return -1; }
            if (idx < 0) {
                sh_errpfx2(S, orig_err); sb_put(orig_err, t.p, t.n); sb_s(orig_err, ": No such file or directory\n");
                return 1;
            }
            in->p = sbx_vfs_data(C->V, idx); in->n = C->V->ino[idx].size;
            io->in = in;
            continue;
        }
        // output
        SbxBuf *tgt;
        if (sbx_eqs(t.p, t.n, "/dev/null")) tgt = &S->nullb;
        else if (sbx_eqs(t.p, t.n, "/dev/stdout")) tgt = io->out;
        else if (sbx_eqs(t.p, t.n, "/dev/stderr")) tgt = io->err;
        else {
            if (F->nfh >= 4 || S->nfiles >= SH_MAXFILES) { S->why = "too many open redirections"; return -1; }
            uint8_t *rel = (uint8_t *)sbx_alloc(C->A, SBX_PATH_MAX);
            if (!rel) return -1;
            int rr = sbx_path_norm(S->cwd, S->ncwd, t.p, t.n, rel);
            if (rr <= 0) { S->why = "redirection outside the workspace"; return -1; }
            // the same file already open for writing: two descriptors with their own offsets (not modeled)
            for (int k = 0; k < S->nfiles; k++) if (sbx_eq(S->files[k]->rel, S->files[k]->nrel, rel, (uint32_t)rr)) { S->why = "file open twice for writing"; return -1; }
            if (!sh_flush_all(S)) return -1;
            int ex = sbx_vfs_lookup(C->V, rel, (uint32_t)rr);
            if (ex >= 0 && (C->V->ino[ex].flags & SBX_I_DIR)) {
                sh_errpfx2(S, orig_err); sb_put(orig_err, t.p, t.n); sb_s(orig_err, ": Is a directory\n");
                return 1;
            }
            uint32_t pl = (uint32_t)rr; while (pl > 0 && rel[pl - 1] != '/') pl--;
            if (pl > 0) {
                int pd = sbx_vfs_lookup(C->V, rel, pl - 1);
                if (pd < 0 || !(C->V->ino[pd].flags & SBX_I_DIR)) {
                    if (pd >= 0) { S->why = "redirection below a file"; return -1; }
                    sh_errpfx2(S, orig_err); sb_put(orig_err, t.p, t.n); sb_s(orig_err, ": No such file or directory\n");
                    return 1;
                }
            }
            bool app = R.op == 'a' || R.op == 'B';
            if (!app || ex < 0) { if (sbx_vfs_write(C->V, rel, (uint32_t)rr, (const uint8_t *)"", 0) < 0) { S->why = "workspace full"; return -1; } }
            ShFile *f = (ShFile *)sbx_alloc(C->A, sizeof(ShFile));
            if (!f) return -1;
            f->rel = rel; f->nrel = (uint32_t)rr;
            f->b.p = (uint8_t *)sbx_alloc(C->A, SBX_PIPE_CAP); f->b.n = 0; f->b.cap = SBX_PIPE_CAP; f->b.trunc = 0;
            if (!f->b.p) { S->why = "out of memory"; return -1; }
            F->fh[F->nfh++] = f; S->files[S->nfiles++] = f;
            tgt = &f->b;
        }
        if (R.op == 'b' || R.op == 'B') { io->out = io->err = tgt; }
        else if (R.fd == 1) io->out = tgt; else if (R.fd == 2) io->err = tgt;
        else { S->why = "redirection of descriptor 0 to output"; return -1; }
    }
    return 0;
}

// ------------------------------------------------------------------ word expansion with command substitutions
// Expands words in order; before each word, its command substitutions run as child frames (output captured).
enum { XJ_FIELDS = 0, XJ_STR, XJ_ASSIGN, XJ_KEEP };   // KEEP: only run substitutions, keep each word's results
struct ShXJ {
    const ShWord *w; int nw, k; int mode; bool brace, started, waiting, temp, decl, pwait;
    SbxBuf ecap;
    ShCs cs;
    uint32_t cb[16], ce[16]; uint8_t cbt[16]; int ncs;
    SbxBuf cap; uint64_t cap_off;
    SbxArg *out; int nout, ocap;
    ShCs *keep;                     // XJ_KEEP: per word
    ShFrame *owner;                 // XJ_ASSIGN with temp: the frame that saves the old values
};

// Find the command substitutions of a word (top level, in order). Returns false (decline) on forms whose
// evaluation order would differ (substitutions inside ${...} or $((...))).
SBX_HD static SBX_NOINLINE bool sh_find_subst(SbxSh *S, const uint8_t *s, uint32_t n, ShXJ *J, bool hd = false) {
    J->ncs = 0;
    uint32_t i = 0; bool dq = hd;      // a heredoc body scans like the inside of "..." (no quote removal)
    while (i < n) {
        uint8_t c = s[i], nx = i + 1 < n ? s[i + 1] : 0;
        if (c == '\\') { i += 2; continue; }
        if (hd && c == '"') { i++; continue; }
        if (!dq && c == '\'') { i++; while (i < n && s[i] != '\'') i++; i++; continue; }
        if (!dq && c == '$' && nx == '\'') { i += 2; while (i < n && s[i] != '\'') { if (s[i] == '\\') i++; i++; } i++; continue; }
        if (c == '"') { dq = !dq; i++; continue; }
        if (c == '`' || (c == '$' && nx == '(')) {
            bool arith = c == '$' && i + 2 < n && s[i + 2] == '(';
            bool bad = false; uint32_t e;
            if (c == '`') { e = i + 1; while (e < n && s[e] != '`') { if (s[e] == '\\') e++; e++; } e++; }
            else e = sh_scan_from(s, n, i + 2, ')', &bad);
            if (bad || e > n) { S->why = "command substitution syntax"; return false; }
            if (arith) {
                for (uint32_t k = i + 3; k + 1 < e; k++) if (s[k] == '`' || (s[k] == '$' && s[k + 1] == '(' && !(k + 2 < e && s[k + 2] == '('))) { S->why = "command substitution in $(( ))"; return false; }
                i = e; continue;
            }
            if (J->ncs >= 16) { S->why = "too many command substitutions"; return false; }
            J->cb[J->ncs] = c == '`' ? i + 1 : i + 2; J->ce[J->ncs] = e - 1; J->cbt[J->ncs] = c == '`'; J->ncs++;
            i = e; continue;
        }
        if (c == '$' && nx == '{') {
            bool bad = false; uint32_t e = sh_scan_from(s, n, i + 2, dq ? 'Q' : '}', &bad);
            if (bad) { S->why = "${...}"; return false; }
            if (sh_has_subst(s + i, e - i)) { S->why = "command substitution inside ${...}"; return false; }
            i = e; continue;
        }
        i++;
    }
    return true;
}

SBX_HD static bool sh_assign_word(SbxSh *S, const ShWord &w, ShCs *cs, bool temp, ShFrame *owner);
SBX_HD static SBX_NOINLINE int sh_xj_step(SbxSh *S, ShFrame *F, ShXJ *J);
SBX_HD static SBX_NOINLINE bool sh_is_asg(const ShWord &w);

SBX_HD static inline void sh_xj_init(ShXJ *J, const ShWord *w, int nw, int mode, bool brace, SbxArg *out, int ocap) {
    J->w = w; J->nw = nw; J->k = 0; J->mode = mode; J->brace = brace; J->started = false; J->waiting = false; J->temp = false; J->decl = false; J->pwait = false;
    J->cs.n = J->cs.i = 0; J->ncs = 0; J->out = out; J->nout = 0; J->ocap = ocap; J->keep = 0; J->owner = 0;
}

// ------------------------------------------------------------------ builtins that need the shell
SBX_HD static SBX_NOINLINE int sh_read(SbxSh *S, int argc, SbxArg *av, ShIO *io) {
    bool raw = false; uint8_t delim = '\n'; int i = 1; const uint8_t *arr = 0; uint32_t narr = 0;
    for (; i < argc && av[i].n > 1 && av[i].p[0] == '-'; i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "--")) { i++; break; }
        for (uint32_t k = 1; k < a.n; k++) {
            uint8_t c = a.p[k];
            if (c == 'r') raw = true;
            else if (c == 's') {}
            else if (c == 'd' || c == 'p' || c == 'a') {
                const uint8_t *v; uint32_t vn;
                if (k + 1 < a.n) { v = a.p + k + 1; vn = a.n - k - 1; }
                else if (i + 1 < argc) { v = av[i + 1].p; vn = av[i + 1].n; i++; }
                else { S->why = "read option"; return SBX_UNSUPPORTED; }
                if (c == 'd') delim = vn ? v[0] : 0;
                if (c == 'a') { arr = v; narr = vn; }
                k = a.n;
            } else { S->why = "read option"; return SBX_UNSUPPORTED; }
        }
    }
    ShIn *in = io->in;
    if (in->partial && in->pos < in->n) { S->why = "read after a partial reader"; return SBX_UNSUPPORTED; }
    // read up to delim, with backslash processing unless -r
    const uint8_t *d = in->p; uint32_t n = in->n, p = in->pos;
    uint8_t *line = (uint8_t *)sbx_alloc(S->C->A, n - p + 1), *lq = (uint8_t *)sbx_alloc(S->C->A, n - p + 1);
    if (!line || !lq) return SBX_UNSUPPORTED;
    uint32_t L = 0; bool got_delim = false;
    while (p < n) {
        uint8_t c = d[p++];
        if (c == delim) { got_delim = true; break; }
        if (c == 0) { S->why = "read: NUL byte"; return SBX_UNSUPPORTED; }
        if (!raw && c == '\\') {
            if (p >= n) break;
            uint8_t e = d[p++];
            if (e == '\n') continue;
            line[L] = e; lq[L++] = 1; continue;
        }
        line[L] = c; lq[L++] = 0;
    }
    in->pos = p;
    int st = got_delim ? 0 : 1;
    if (!got_delim && L == 0) {
        // EOF: the variables are set empty
    }
    uint32_t ni; const uint8_t *ifs = sh_ifs(S, &ni);
    auto is_ifs = [&](uint8_t c, uint8_t q) { if (q) return false; for (uint32_t t = 0; t < ni; t++) if (ifs[t] == c) return true; return false; };
    auto is_ws = [&](uint8_t c) { return c == ' ' || c == '\t' || c == '\n'; };
    int nn = argc - i;
    if (arr) {
        if (nn) { S->why = "read -a with names"; return SBX_UNSUPPORTED; }
        SbxArg *el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (L + 1)); int ne = 0;
        if (!el) return SBX_UNSUPPORTED;
        uint32_t k = 0;
        while (k < L && is_ifs(line[k], lq[k]) && is_ws(line[k])) k++;
        while (k < L) {
            uint32_t s0 = k; while (k < L && !is_ifs(line[k], lq[k])) k++;
            el[ne++] = SbxArg{line + s0, k - s0};
            uint32_t e = k; while (e < L && is_ifs(line[e], lq[e]) && is_ws(line[e])) e++;
            if (e < L && is_ifs(line[e], lq[e]) && !is_ws(line[e])) { e++; while (e < L && is_ifs(line[e], lq[e]) && is_ws(line[e])) e++; }
            k = e;
        }
        if (!sh_arr_set(S, arr, narr, el, ne)) return SBX_UNSUPPORTED;
        return st;
    }
    if (nn == 0) {
        if (!sh_setvar(S, (const uint8_t *)"REPLY", 5, line, L)) return SBX_UNSUPPORTED;
        return st;
    }
    for (int v = i; v < argc; v++) {
        for (uint32_t k = 0; k < av[v].n; k++) if (!sh_isname(av[v].p[k]) || (k == 0 && !sh_isname0(av[v].p[k]))) {
            sh_errpfx(S, io->err); sb_s(io->err, "read: `"); sb_put(io->err, av[v].p, av[v].n); sb_s(io->err, "': not a valid identifier\n");
            return 1;
        }
    }
    // strip leading IFS whitespace
    uint32_t k = 0;
    while (k < L && is_ifs(line[k], lq[k]) && is_ws(line[k])) k++;
    for (int v = i; v < argc; v++) {
        uint32_t s0 = k, e0;
        if (v == argc - 1) {
            // the rest, without trailing IFS whitespace
            uint32_t e = L;
            while (e > k && is_ifs(line[e - 1], lq[e - 1]) && is_ws(line[e - 1])) e--;
            e0 = e;
            // bash: a single trailing non-whitespace delimiter is removed when the rest is exactly one field + it
            if (e0 > s0 && is_ifs(line[e0 - 1], lq[e0 - 1]) && !is_ws(line[e0 - 1])) {
                bool other = false;
                for (uint32_t t = s0; t + 1 < e0; t++) if (is_ifs(line[t], lq[t])) other = true;
                if (!other) e0--;
            }
            k = L;
        } else {
            while (k < L && !is_ifs(line[k], lq[k])) k++;
            e0 = k;
            uint32_t e = k; while (e < L && is_ifs(line[e], lq[e]) && is_ws(line[e])) e++;
            if (e < L && is_ifs(line[e], lq[e]) && !is_ws(line[e])) { e++; while (e < L && is_ifs(line[e], lq[e]) && is_ws(line[e])) e++; }
            k = e;
        }
        if (!sh_setvar(S, av[v].p, av[v].n, line + s0, e0 - s0)) return SBX_UNSUPPORTED;
    }
    return st;
}

// set [-euo pipefail ...] [-- args]
SBX_HD static SBX_NOINLINE int sh_set(SbxSh *S, int argc, SbxArg *av) {
    if (argc == 1) { S->why = "set without arguments"; return SBX_UNSUPPORTED; }
    int i = 1;
    for (; i < argc; i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "--")) { i++; goto args; }
        if (a.n < 2 || (a.p[0] != '-' && a.p[0] != '+')) break;
        bool on = a.p[0] == '-';
        if (a.p[a.n - 1] == 'o') {
            // -o NAME (possibly bundled: -euo pipefail)
            for (uint32_t k = 1; k + 1 < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'e') S->o.e = on; else if (c == 'u') S->o.u = on; else if (c == 'f') S->o.noglob = on;
                else { S->why = "set option"; return SBX_UNSUPPORTED; }
            }
            if (i + 1 >= argc) { S->why = "set -o"; return SBX_UNSUPPORTED; }
            const SbxArg &o = av[++i];
            if (sbx_eqs(o.p, o.n, "pipefail")) S->o.pipefail = on;
            else if (sbx_eqs(o.p, o.n, "errexit")) S->o.e = on;
            else if (sbx_eqs(o.p, o.n, "nounset")) S->o.u = on;
            else if (sbx_eqs(o.p, o.n, "noglob")) S->o.noglob = on;
            else { S->why = "set -o option"; return SBX_UNSUPPORTED; }
            continue;
        }
        for (uint32_t k = 1; k < a.n; k++) {
            uint8_t c = a.p[k];
            if (c == 'e') S->o.e = on; else if (c == 'u') S->o.u = on; else if (c == 'f') S->o.noglob = on;
            else if (c == 'x') S->o.x = on;
            else if (c == 'h' || c == 'B' || c == 'H') {}
            else { S->why = "set option"; return SBX_UNSUPPORTED; }
        }
    }
    if (i >= argc) return 0;
args:
    {
        int n = argc - i;
        SbxArg *p = (SbxArg *)sh_halloc(S, sizeof(SbxArg) * (n + 1));
        if (!p) return SBX_UNSUPPORTED;
        for (int k = 0; k < n; k++) { const uint8_t *d = sh_hdup(S, av[i + k].p, av[i + k].n); if (!d) return SBX_UNSUPPORTED; p[k] = SbxArg{d, av[i + k].n}; }
        S->pos = p; S->npos = n;
    }
    return 0;
}

// Locale variables: the jail runs C.UTF-8; on a GPU-only system UTF-8 byte order applies uniformly.
SBX_HD static inline bool sh_locale_ok(SbxSh *S) {
    if (S->gpu_only) return true;
    static const char *lv[] = {"LC_ALL", "LC_COLLATE", "LC_CTYPE", "LANG", "LC_NUMERIC", "LC_MESSAGES"};
    for (unsigned k = 0; k < sizeof(lv) / sizeof(lv[0]); k++) {
        const ShVar *v = sh_getvar(S, (const uint8_t *)lv[k], sbx_strlen(lv[k]));
        if (!v || v->vlen == 0) continue;
        if (!(sbx_eqs(v->val, v->vlen, "C") || sbx_eqs(v->val, v->vlen, "POSIX") || sbx_eqs(v->val, v->vlen, "C.UTF-8") || sbx_eqs(v->val, v->vlen, "C.utf8"))) return false;
    }
    return true;
}

SBX_HD static inline const ShFunc *sh_findfn(SbxSh *S, const uint8_t *nm, uint32_t n) {
    for (int k = S->nfn - 1; k >= 0; k--) if (sbx_eq(S->fn[k].name, S->fn[k].nlen, nm, n)) return &S->fn[k];
    return 0;
}

// NAME=value | NAME+=value | NAME=( ... ) | NAME+=( ... ): expand and assign (temp: save the old value in owner).
SBX_HD static SBX_NOINLINE bool sh_assign_word(SbxSh *S, const ShWord &w, ShCs *cs, bool temp, ShFrame *owner) {
    uint32_t e = 0;
    while (e < w.n && sh_isname(w.p[e])) e++;
    const uint8_t *nm = w.p; uint32_t nn = e;
    if (e < w.n && w.p[e] == '[') {
        if (temp) { S->why = "array element assignment before a command"; return false; }
        uint32_t rb = e + 1; int dep = 0;
        while (rb < w.n && !(w.p[rb] == ']' && dep == 0)) { if (w.p[rb] == '[') dep++; else if (w.p[rb] == ']') dep--; rb++; }
        if (rb >= w.n) { S->why = "array element assignment"; return false; }
        bool app = rb + 1 < w.n && w.p[rb + 1] == '+';
        uint32_t vs = rb + (app ? 3 : 2);
        if (vs > w.n || w.p[vs - 1] != '=') { S->why = "array element assignment"; return false; }
        const ShVar *x = sh_getvar(S, nm, nn);
        if (x && (x->flags & SHV_ASSOC)) {
            SbxArg key, val; int nk = 0, nv = 0;
            if (sh_xword(S, w.p + e + 1, rb - e - 1, EX_STR, cs, &key, 1, &nk) < 0 || nk != 1) return false;
            if (sh_xword(S, w.p + vs, w.n - vs, EX_STR, cs, &val, 1, &nv) < 0 || nv != 1) return false;
            return sh_assoc_set_elem(S, nm, nn, key.p, key.n, val.p, val.n, app);
        }
        S->why = "array element assignment"; return false;
    }
    bool app = e < w.n && w.p[e] == '+';
    uint32_t vs = e + (app ? 2 : 1);
    if (temp && !sh_save_var(S, owner, nm, nn)) return false;
    if (w.f & W_ARR) {
        if (temp) { S->why = "array assignment before a command"; return false; }
        const ShVar *xa = sh_getvar(S, nm, nn);
        if (xa && (xa->flags & SHV_ASSOC)) {
            if (!app) { if (!sh_assoc_init(S, nm, nn, xa->flags & SHV_EXPORT)) return false; }
            const uint8_t *b = w.arr; uint32_t n = w.narr, i = 0;
            while (i < n) {
                while (i < n && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n')) i++;
                if (i >= n) break;
                if (b[i] == '#') { S->why = "comment in an array literal"; return false; }
                bool bad = false; uint32_t j = sh_scan_word(b, n, i, &bad);
                if (bad || j == i) { S->why = "array literal"; return false; }
                if (b[i] != '[') { S->why = "assoc array literal without [k]=v"; return false; }
                uint32_t rb = i + 1; int dep = 0;
                while (rb < j && !(b[rb] == ']' && dep == 0)) { if (b[rb] == '[') dep++; else if (b[rb] == ']') dep--; rb++; }
                if (rb >= j || rb + 1 >= j || b[rb + 1] != '=') { S->why = "assoc array [k]=v"; return false; }
                SbxArg key, val; int nk = 0, nv = 0;
                if (sh_xword(S, b + i + 1, rb - i - 1, EX_STR, cs, &key, 1, &nk) < 0 || nk != 1) return false;
                if (sh_xword(S, b + rb + 2, j - rb - 2, EX_STR, cs, &val, 1, &nv) < 0 || nv != 1) return false;
                if (!sh_assoc_set_elem(S, nm, nn, key.p, key.n, val.p, val.n, false)) return false;
                i = j;
            }
            return true;
        }
        // the body: words separated by blanks / newlines, each expanded to fields
        SbxArg *el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 4096); int ne = 0;
        if (!el) return false;
        if (app) {
            const ShVar *x = sh_getvar(S, nm, nn);
            if (x) {
                if (x->flags & SHV_ARRAY) { long L = sh_arr_len(x->val, x->vlen); for (long k = 0; k < L && ne < 4096; k++) sh_arr_get(x->val, x->vlen, k, &el[ne++]); }
                else el[ne++] = SbxArg{x->val, x->vlen};
            }
        }
        const uint8_t *b = w.arr; uint32_t n = w.narr, i = 0;
        while (i < n) {
            while (i < n && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n')) i++;
            if (i >= n) break;
            if (b[i] == '#') { S->why = "comment in an array literal"; return false; }
            bool bad = false; uint32_t j = sh_scan_word(b, n, i, &bad);
            if (bad || j == i) { S->why = "array literal"; return false; }
            if (b[i] == '[') { S->why = "[i]=v in an array literal"; return false; }
            SbxArg *bw = (SbxArg *)sbx_tmp(S->C->A, 256 * sizeof(SbxArg)); int nbw = 0;
            if (sh_brace(S, b + i, j - i, bw, 256, &nbw, 0) < 0) { S->why = "brace expansion"; return false; }
            if (nbw > 1 && cs && cs->n) { S->why = "brace expansion with command substitution"; return false; }
            for (int q = 0; q < nbw; q++) if (sh_xword(S, bw[q].p, bw[q].n, EX_FIELDS, cs, el, 4096, &ne) < 0) return false;
            i = j;
        }
        return sh_arr_set(S, nm, nn, el, ne);
    }
    SbxArg v; int na = 0;
    if (sh_xword(S, w.p + vs, w.n - vs, EX_STR, cs, &v, 1, &na) < 0 || na != 1) return false;
    if (sbx_eqs(nm, nn, "IFS") || sbx_eqs(nm, nn, "PATH") || sbx_eqs(nm, nn, "HOME") || sbx_eqs(nm, nn, "PWD")) {
        if (sbx_eqs(nm, nn, "PATH") || sbx_eqs(nm, nn, "PWD")) {
            const ShVar *o = sh_getvar(S, nm, nn);            // PATH=$PATH cmd: unchanged, fine
            if (app || !o || !sbx_eq(o->val, o->vlen, v.p, v.n)) { S->why = "changing PATH / PWD"; return false; }
        }
    }
    const ShVar *x = sh_getvar(S, nm, nn);
    if (x && (x->flags & SHV_ARRAY)) {
        if (app) { S->why = "+= on an array element"; return false; }
        // NAME=v on an array sets element 0
        long L = sh_arr_len(x->val, x->vlen);
        SbxArg *el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (L + 1));
        if (!el) return false;
        for (long k = 0; k < L; k++) sh_arr_get(x->val, x->vlen, k, &el[k]);
        if (L == 0) L = 1;
        el[0] = v;
        return sh_arr_set(S, nm, nn, el, (int)L);
    }
    if (app && x) {
        uint8_t *c = (uint8_t *)sbx_alloc(S->C->A, (uint64_t)x->vlen + v.n + 1);
        if (!c) return false;
        for (uint32_t k = 0; k < x->vlen; k++) c[k] = x->val[k];
        for (uint32_t k = 0; k < v.n; k++) c[x->vlen + k] = v.p[k];
        v.p = c; v.n = x->vlen + v.n;
    }
    return sh_setvar_f(S, nm, nn, v.p, v.n, temp ? SHV_EXPORT : 0);
}

// sh_xj_step's pieces, out of line: sh_xj_step sits on every expansion chain, so its own frame stays small
SBX_HD static bool sh_assign_word(SbxSh *S, const ShWord &w, ShCs *cs, bool temp, ShFrame *owner);
SBX_HD static SBX_NOINLINE bool sh_is_asg(const ShWord &w);
SBX_HD static SBX_NOINLINE bool sh_xj_word(SbxSh *S, ShXJ *J, const ShWord &w) {
    SbxArena *A = S->C->A;
        J->cs.i = 0;
        if (J->mode == XJ_FIELDS && J->decl && J->k > 0 && sh_is_asg(w)) {
            // local / declare / export NAME=value: expanded like an assignment (no splitting, no globbing)
            // NAME=( ... ): declared here as NAME=, the literal is assigned after the command (sh_decl_arrays)
            if ((w.f & W_ARR) && sh_has_subst(w.arr, w.narr)) { S->why = "declare with an array literal with substitutions"; return false; }
            SbxArg *bw = (SbxArg *)sbx_tmp(A, 256 * sizeof(SbxArg)); int nbw = 0;
            if (sh_brace(S, w.p, w.n, bw, 256, &nbw, 0) < 0) { S->why = "brace expansion"; return false; }
            if (nbw > 1 && J->ncs) { S->why = "brace expansion with command substitution"; return false; }
            for (int b = 0; b < nbw; b++) {
                J->cs.i = 0;
                if (sh_xword(S, bw[b].p, bw[b].n, EX_STR, &J->cs, J->out, J->ocap, &J->nout) < 0) return false;
            }
        } else if (J->mode == XJ_FIELDS) {
            SbxArg *bw = (SbxArg *)sbx_tmp(A, 256 * sizeof(SbxArg)); int nbw = 0;
            if (J->brace) { if (sh_brace(S, w.p, w.n, bw, 256, &nbw, 0) < 0) { S->why = "brace expansion"; return false; } }
            else { bw[0] = SbxArg{w.p, w.n}; nbw = 1; }
            if (nbw > 1 && J->ncs) { S->why = "brace expansion with command substitution"; return false; }
            for (int b = 0; b < nbw; b++) {
                J->cs.i = 0;
                if (sh_xword(S, bw[b].p, bw[b].n, EX_FIELDS, &J->cs, J->out, J->ocap, &J->nout) < 0) return false;
            }
        } else if (J->mode == XJ_STR) {
            if (sh_xword(S, w.p, w.n, EX_STR, &J->cs, J->out, J->ocap, &J->nout) < 0) return false;
        } else if (J->mode == XJ_ASSIGN) {
            if (!sh_assign_word(S, w, &J->cs, J->temp, J->owner)) { if (!S->why) S->why = "assignment"; return false; }
        } else {
            J->keep[J->k] = J->cs;
        }
    return true;
}
SBX_HD static SBX_NOINLINE bool sh_xj_psub(SbxSh *S, ShFrame *F, ShXJ *J, const ShWord &w) {
    SbxArena *A = S->C->A;
            J->ecap.p = (uint8_t *)sbx_alloc(A, 4096); J->ecap.n = 0; J->ecap.cap = 4096; J->ecap.trunc = 0;
            uint8_t *cap = (uint8_t *)sbx_alloc(A, SBX_PIPE_CAP);
            if (!cap || !J->ecap.p) { S->why = "out of memory"; return false; }
            J->cap.p = cap; J->cap.n = 0; J->cap.cap = SBX_PIPE_CAP; J->cap.trunc = 0;
            J->cap_off = (uint64_t)(cap - A->p);
            ShIO cio{F->io.in, &J->cap, &J->ecap};
            ShFrame *C = sh_push(S, F_CSUB, 0, -1, cio, 0);
            if (!C) return false;
            C->snap = sh_snap(S);
            if (!C->snap) return false;
            S->o.e = 0;
            ShAst *T = (ShAst *)sbx_alloc(A, sizeof(ShAst));
            if (!T || !sh_parse(S, w.p + 2, w.n - 3, S->lineno - (S->cmode ? 0 : 1), T)) { if (!S->why) S->why = "process substitution syntax"; return false; }
            C->T = T; C->nd = T->root;
    return true;
}
SBX_HD static SBX_NOINLINE bool sh_xj_csub(SbxSh *S, ShFrame *F, ShXJ *J, const ShWord &w) {
    SbxArena *A = S->C->A;
            int c = J->cs.n;
            uint8_t *cap = (uint8_t *)sbx_alloc(A, SBX_PIPE_CAP);
            if (!cap) { S->why = "out of memory"; return false; }
            J->cap.p = cap; J->cap.n = 0; J->cap.cap = SBX_PIPE_CAP; J->cap.trunc = 0;
            J->cap_off = (uint64_t)(cap - A->p);
            ShIO cio{F->io.in, &J->cap, F->io.err};
            int line = S->lineno - (S->cmode ? 0 : 1);
            ShFrame *C = sh_push(S, F_CSUB, 0, -1, cio, 0);
            if (!C) return false;
            C->snap = sh_snap(S);
            if (!C->snap) { S->why = "out of memory"; return false; }
            S->o.e = 0;
            const uint8_t *txt = ((w.f & W_ARR) ? w.arr : w.p) + J->cb[c]; uint32_t tn = J->ce[c] - J->cb[c];
            if (J->cbt[c]) {        // `...`: \\ \` \$ lose the backslash
                uint8_t *u = (uint8_t *)sbx_alloc(A, tn + 1); uint32_t o = 0;
                if (!u) return false;
                for (uint32_t k = 0; k < tn; k++) {
                    if (txt[k] == '\\' && k + 1 < tn && (txt[k + 1] == '\\' || txt[k + 1] == '`' || txt[k + 1] == '$')) k++;
                    u[o++] = txt[k];
                }
                txt = u; tn = o;
            }
            ShAst *T = (ShAst *)sbx_alloc(A, sizeof(ShAst));
            if (!T || !sh_parse(S, txt, tn, line, T)) { if (!S->why) S->why = "command substitution syntax"; return false; }
            C->T = T; C->nd = T->root;
    return true;
}
SBX_HD static SBX_NOINLINE int sh_xj_step(SbxSh *S, ShFrame *F, ShXJ *J) {
    SbxArena *A = S->C->A;
    for (;;) {
        if (J->pwait) {
            // a <(command) finished: its output is /dev/fd/N for this command
            J->pwait = false;
            if (J->cap.trunc) { S->why = "process substitution larger than the GPU buffer"; return -1; }
            if (J->ecap.n || J->ecap.trunc) { S->why = "process substitution writing to stderr"; return -1; }
            if (A->n == J->cap_off + SBX_PIPE_CAP) A->n = J->cap_off + J->cap.n;
            if (J->nout >= J->ocap || S->nfd >= 4) { S->why = "too many process substitutions"; return -1; }
            S->fdfile[S->nfd] = SbxArg{J->cap.p, J->cap.n};
            uint8_t *nm = (uint8_t *)sbx_alloc(A, 12);
            if (!nm) return -1;
            int fd = 63 - S->nfd++;
            for (int q = 0; q < 8; q++) nm[q] = (uint8_t)"/dev/fd/"[q];
            nm[8] = (uint8_t)('0' + fd / 10); nm[9] = (uint8_t)('0' + fd % 10);
            J->out[J->nout++] = SbxArg{nm, 10};
            J->k++; J->started = false;
            continue;
        }
        if (J->waiting) {
            J->waiting = false;
            if (J->cap.trunc) { S->why = "command substitution larger than the GPU buffer"; return -1; }
            uint32_t L = J->cap.n;
            while (L && J->cap.p[L - 1] == '\n') L--;
            {   // bash drops NUL bytes (with a warning on the shell's stderr)
                uint32_t o = 0; bool nul = false;
                for (uint32_t k = 0; k < L; k++) { if (J->cap.p[k] == 0) { nul = true; continue; } J->cap.p[o++] = J->cap.p[k]; }
                if (nul) { L = o; sh_errpfx2(S, F->io.err); sb_s(F->io.err, "warning: command substitution: ignored null byte in input\n"); }
            }
            J->cs.r[J->cs.n++] = SbxArg{J->cap.p, L};
            S->csub_st = S->ret; S->csub_ran = true; S->status = S->ret;
            if (A->n == J->cap_off + SBX_PIPE_CAP) A->n = J->cap_off + L;     // keep only the result
        }
        if (J->k >= J->nw) return 0;
        const ShWord &w = J->w[J->k];
        if (J->mode == XJ_FIELDS && w.n >= 3 && w.p[0] == '<' && w.p[1] == '(') {
            // <(command): run it with its stdout and stderr captured
            if (!sh_xj_psub(S, F, J, w)) return -1;
            J->pwait = true;
            return 1;
        }
        if (!J->started) {
            J->started = true; J->cs.n = J->cs.i = 0;
            if (w.f & W_ARR) { if (sh_has_subst(w.p, w.n) || !sh_find_subst(S, w.arr, w.narr, J)) { if (!S->why) S->why = "command substitution in an array literal"; return -1; } }
            else if (!sh_find_subst(S, w.p, w.n, J, (w.f & W_HD) != 0)) return -1;
        }
        if (J->cs.n < J->ncs) {
            if (!sh_xj_csub(S, F, J, w)) return -1;
            J->waiting = true;
            return 1;
        }
        if (!sh_xj_word(S, J, w)) return -1;
        J->k++; J->started = false;
    }
}

// ------------------------------------------------------------------ simple commands
struct ShSim { ShXJ J; int nasg; SbxArg *av; int na; bool prepped; ShWord *rw; ShCs *rcs; SbxBuf *xerr; };

SBX_HD static SBX_NOINLINE bool sh_is_asg(const ShWord &w) {
    if (w.f & W_ARR) return true;
    uint32_t e = 0;
    while (e < w.n && sh_isname(w.p[e]) && (e || sh_isname0(w.p[e]))) e++;
    if (e == 0 || e >= w.n) return false;
    if (w.p[e] == '=') return true;
    if (w.p[e] == '+' && e + 1 < w.n && w.p[e + 1] == '=') return true;
    if (w.p[e] == '[') { while (e < w.n && w.p[e] != ']') e++; return e + 1 < w.n && (w.p[e + 1] == '=' || (w.p[e + 1] == '+' && e + 2 < w.n && w.p[e + 2] == '=')); }
    return false;
}

SBX_HD static inline bool sh_pure_builtin(const SbxArg &c) {
    static const char *p[] = {"echo", "printf", "true", "false", ":", "seq", "basename", "dirname", "whoami", "sleep", "pwd"};
    for (unsigned k = 0; k < sizeof(p) / sizeof(p[0]); k++) if (sbx_eqs(c.p, c.n, p[k])) return true;
    return false;
}

SBX_HD static int sh_run_argv(SbxSh *S, int argc, SbxArg *av, SbxIO *io);

// Start running the parsed program T in a new frame of the given kind on top of F (script, eval, source).
SBX_HD static SBX_NOINLINE ShFrame *sh_push_prog(SbxSh *S, int kind, const uint8_t *src, uint32_t n, int line0, const ShIO &io) {
    ShFrame *P = sh_push(S, kind, 0, -1, io, 0);
    if (!P) return 0;
    ShAst *T = (ShAst *)sbx_alloc(S->C->A, sizeof(ShAst));
    if (!T || !sh_parse(S, src, n, line0, T)) { if (!S->why) S->why = "syntax"; S->unsup = true; return 0; }
    P->T = T; P->nd = T->root;
    return P;
}

SBX_HD static inline bool sh_set_pos(SbxSh *S, ShFrame *P, const SbxArg *a, int n) {
    P->setpos = true; P->opos = S->pos; P->onpos = S->npos; P->oarg0 = S->arg0;
    SbxArg *p = (SbxArg *)sh_halloc(S, sizeof(SbxArg) * (n + 1));
    if (!p) return false;
    for (int k = 0; k < n; k++) { const uint8_t *d = sh_hdup(S, a[k].p, a[k].n); if (!d) return false; p[k] = SbxArg{d, a[k].n}; }
    S->pos = p; S->npos = n;
    return true;
}

// `bash [-euxn] [-o opt] (file | -c string [name]) [args]`. Returns the status or SH_PUSHED or SBX_UNSUPPORTED.
#define SH_PUSHED 2000
SBX_HD static SBX_NOINLINE int sh_bash(SbxSh *S, ShFrame *F, int argc, SbxArg *av, const ShIO &io) {
    int i = 1; bool c = false, e = false, u = false, nflag = false, pf = false, xflag = false;
    if (argc >= 2 && sbx_eqs(av[1].p, av[1].n, "--version")) { sb_s(io.out, sbx_version_text((const uint8_t *)"bash", 4)); return 0; }
    for (; i < argc && av[i].n > 1 && (av[i].p[0] == '-' || av[i].p[0] == '+'); i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "--")) { i++; break; }
        if (sbx_eqs(a.p, a.n, "--norc") || sbx_eqs(a.p, a.n, "--noprofile")) continue;
        if (a.p[0] == '+' || a.p[1] == '-') { S->why = "bash option"; return SBX_UNSUPPORTED; }
        for (uint32_t k = 1; k < a.n; k++) {
            uint8_t o = a.p[k];
            if (o == 'c') c = true; else if (o == 'e') e = true; else if (o == 'u') u = true; else if (o == 'n') nflag = true;
            else if (o == 'x') xflag = true;
            else if (o == 'o') { if (k + 1 != a.n || i + 1 >= argc || !sbx_eqs(av[i + 1].p, av[i + 1].n, "pipefail")) { S->why = "bash -o"; return SBX_UNSUPPORTED; } pf = true; i++; }
            else { S->why = "bash option"; return SBX_UNSUPPORTED; }
        }
    }
    if (i >= argc) { S->why = "bash reading stdin"; return SBX_UNSUPPORTED; }
    const uint8_t *src; uint32_t sn; SbxArg name = av[i];
    if (c) {
        src = av[i].p; sn = av[i].n;
        if (i + 1 < argc) { name = av[i + 1]; i += 2; } else { name = av[0]; i += 1; }   // $0: argv[0] (bash, /bin/bash, sh)
    } else {
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, av[i].p, av[i].n, rel);
        if (r < 0) { S->why = "script outside the workspace"; return SBX_UNSUPPORTED; }
        if (!sh_flush_all(S)) return SBX_UNSUPPORTED;
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx < 0 && idx != -2) {
            sb_s(io.err, "bash: "); sb_put(io.err, av[i].p, av[i].n); sb_s(io.err, ": No such file or directory\n");
            return 127;
        }
        if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { S->why = "bash on a directory"; return SBX_UNSUPPORTED; }
        src = sbx_vfs_data(S->C->V, idx); sn = S->C->V->ino[idx].size;
        for (uint32_t k = 0; k < sn; k++) if (src[k] == 0) { S->why = "binary script"; return SBX_UNSUPPORTED; }
        i += 1;
    }
    if (nflag) {
        ShAst *T = (ShAst *)sbx_alloc(S->C->A, sizeof(ShAst));
        if (!T || !sh_parse(S, src, sn, 0, T)) { if (!S->why) S->why = "syntax"; return SBX_UNSUPPORTED; }
        return 0;
    }
    ShFrame *P = sh_push(S, F_SCRIPT, 0, -1, io, 0);
    if (!P) return SBX_UNSUPPORTED;
    P->snap = sh_snap(S);
    if (!P->snap) return SBX_UNSUPPORTED;
    // a new process: exported variables only, no functions, default options
    int nv = 0;
    for (int k = 0; k < S->nvar; k++) if (S->var[k].flags & SHV_EXPORT) S->var[nv++] = S->var[k];
    S->nvar = nv; S->nfn = 0;
    S->o.e = e; S->o.u = u; S->o.pipefail = pf; S->o.nullglob = 0; S->o.noglob = 0; S->o.x = xflag;
    S->trap_exit = 0; S->ntrap_exit = 0;          // traps are not inherited by a new bash
    const uint8_t *pf0 = sh_hdup(S, name.p, name.n);
    if (!pf0) return SBX_UNSUPPORTED;
    S->arg0 = SbxArg{pf0, name.n};
    S->cmode = c; S->fdepth = 0;
    if (c) { S->pfx = (const uint8_t *)"bash"; S->npfx = 4; S->srcname = 0; S->nsrcname = 0; }
    else { S->pfx = pf0; S->npfx = name.n; S->srcname = pf0; S->nsrcname = name.n; }
    SbxArg *p = (SbxArg *)sh_halloc(S, sizeof(SbxArg) * (argc - i + 1));
    if (!p) return SBX_UNSUPPORTED;
    for (int k = i; k < argc; k++) { const uint8_t *d = sh_hdup(S, av[k].p, av[k].n); if (!d) return SBX_UNSUPPORTED; p[k - i] = SbxArg{d, av[k].n}; }
    S->pos = p; S->npos = argc - i;
    // SHLVL is 2 in the child
    sh_setvar(S, (const uint8_t *)"SHLVL", 5, (const uint8_t *)"2", 1);
    ShAst *T = (ShAst *)sbx_alloc(S->C->A, sizeof(ShAst));
    if (!T || !sh_parse(S, src, sn, 0, T)) { if (!S->why) S->why = "syntax"; return SBX_UNSUPPORTED; }
    P->T = T; P->nd = T->root;
    (void)F;
    return SH_PUSHED;
}

// The nearest frame of a kind, not crossing a boundary (subshell, stage, substitution, script).
SBX_HD static inline ShFrame *sh_find_frame(SbxSh *S, int k1, int k2) {
    for (int k = S->nfr - 1; k >= 0; k--) {
        ShFrame *F = &S->fr[k];
        if (F->kind == k1 || F->kind == k2) return F;
        if (F->kind == F_SUB || F->kind == F_STAGE || F->kind == F_CSUB || F->kind == F_SCRIPT) return 0;
    }
    return 0;
}

// /usr/bin/NAME or /bin/NAME of the read-only system namespace (sbx_sysns.h) names the GPU program NAME: av[0]
// becomes NAME (no recursion, nothing on sh_command's frame).
SBX_HD static SBX_NOINLINE void sh_sys_rename(SbxSh *S, SbxArg *av) {
    const SbxArg c = av[0];
    if (c.n < 6 || c.p[0] != '/') return;
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    int r = sbx_path_norm(S->cwd, S->ncwd, c.p, c.n, rel);
    SbxArg nm;
    if (r > 0 && sbx_sys_prog(rel, (uint32_t)r, &nm) && sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) >= 0) av[0] = nm;
}

// Run a workspace ELF (sbx_cc.h's SBX_CC_EXEC) with the command's stdin: kept out of sh_command (its stack frame is
// on every command's path).
SBX_HD static SBX_NOINLINE int sh_exec_elf(SbxSh *S, int idx, int argc, SbxArg *av, const ShIO *io) {
#if defined(SBX_CC_EXEC) && defined(__CUDA_ARCH__)
    ShIn *pin = io->in;
    SbxIO pio{pin->p + pin->pos, pin->n - pin->pos, io->out, io->err};
    if (pin->partial && pin->pos < pin->n) { pio.in = 0; pio.nin = 0; }
    int pst = SBX_CC_EXEC(S, idx, argc, av, &pio);
    if (pst != SBX_UNSUPPORTED && pio.took) pin->pos = pin->n;
    return pst;
#else
    (void)idx; (void)argc; (void)io;
    S->why = "running a program file"; S->why_arg = av[0]; return SBX_UNSUPPORTED;
#endif
}

// Run the command av[0..na) of the simple-command frame F. Returns a status, SH_PUSHED (a frame now runs it) or
// SBX_UNSUPPORTED.
#define SH_GO_LEAF (-7778)
// sh_command's builtins and special forms; SH_GO_LEAF: a GPU program (sh_command_leaf). Kept apart from the leaf call so
// that its stack frame (register saves) is not on the call chain of every program the shell runs (awk, jq, ...).
SBX_HD static SBX_NOINLINE int sh_command_body(SbxSh *S, ShFrame *F, ShSim *X) {
    int argc = X->na; SbxArg *av = X->av;
    if (argc) sh_sys_rename(S, av);   // /usr/bin/make, /bin/bash -> the GPU program
    const SbxArg &c = av[0];
    auto is = [&](const char *s) { return sbx_eqs(c.p, c.n, s); };
    ShIO &io = F->io;
    // functions first (bash looks up functions before builtins)
    const ShFunc *fn = sh_findfn(S, c.p, c.n);
    if (fn) {
        ShFrame *P = sh_push(S, F_FUNC, fn->T, fn->node, io, F->flags);
        if (!P) return SBX_UNSUPPORTED;
        // the locals list belongs to the function frame (allocated now, while it is on top)
        P->save = (ShSave *)sbx_alloc(S->C->A, sizeof(ShSave) * SH_MAXSAVE);
        if (!P->save) return SBX_UNSUPPORTED;
        if (!sh_set_pos(S, P, av + 1, argc - 1)) return SBX_UNSUPPORTED;
        S->fdepth++;
        return SH_PUSHED;
    }
    { int wr = sh_wrapper(S, F, X); if (wr != -7777) return wr; }   // timeout / env / nohup / nice / command CMD
    if (is("exit")) {
        long v = S->status;
        if (argc > 1 && !sh_num(av[1], &v)) { S->why = "exit argument"; return SBX_UNSUPPORTED; }
        if (argc > 2) { S->why = "exit: too many arguments"; return SBX_UNSUPPORTED; }
        S->ctl = CTL_EXIT; S->ctl_st = (int)(v & 255);
        return S->ctl_st;
    }
    if (is("return")) {
        long v = S->status;
        if (argc > 1 && !sh_num(av[1], &v)) { S->why = "return argument"; return SBX_UNSUPPORTED; }
        if (!sh_find_frame(S, F_FUNC, F_SOURCE)) { S->why = "return outside a function"; return SBX_UNSUPPORTED; }
        S->ctl = CTL_RET; S->ctl_st = (int)(v & 255);
        return S->ctl_st;
    }
    if (is("break") || is("continue")) {
        long v = 1;
        if (argc > 1 && (!sh_num(av[1], &v) || v < 1)) { S->why = "break argument"; return SBX_UNSUPPORTED; }
        bool loop = false;
        for (int k = S->nfr - 1; k >= 0 && !loop; k--) {
            int kd = S->fr[k].kind;
            if (kd == F_FOR || kd == F_FORA || kd == F_WHILE) loop = true;
            else if (kd == F_FUNC || kd == F_SUB || kd == F_STAGE || kd == F_CSUB || kd == F_SCRIPT) break;
        }
        if (!loop) { S->why = "break outside a loop"; return SBX_UNSUPPORTED; }
        S->ctl = is("break") ? CTL_BREAK : CTL_CONT; S->ctl_n = (int)v; S->ctl_st = 0;
        return 0;
    }
    if (is("set")) return sh_set(S, argc, av);
    if (is("shift")) {
        long v = 1;
        if (argc > 1 && (!sh_num(av[1], &v) || v < 0)) { S->why = "shift argument"; return SBX_UNSUPPORTED; }
        if (v > S->npos) return 1;
        S->pos += v; S->npos -= (int)v;
        return 0;
    }
    if (is("local") || is("declare") || is("typeset") || is("export")) {
        bool local = is("local"), exp = is("export");
        ShFrame *FF = sh_find_frame(S, F_FUNC, F_FUNC);
        if ((is("declare") || is("typeset")) && FF) local = true;
        if (local && !FF) {
            sh_errpfx(S, io.err); sb_s(io.err, "local: can only be used in a function\n");
            return 1;
        }
        int i = 1;
        bool fx = exp, fa = false, fA = false;
        for (; i < argc && av[i].n > 1 && av[i].p[0] == '-'; i++) {
            if (sbx_eqs(av[i].p, av[i].n, "-x") && !local) { fx = true; continue; }
            if (sbx_eqs(av[i].p, av[i].n, "-a") && !exp) { fa = true; continue; }   // indexed array (an empty one if no value)
            if (sbx_eqs(av[i].p, av[i].n, "-A") && !exp) { fA = true; continue; }   // associative array
            if (sbx_eqs(av[i].p, av[i].n, "--")) { i++; break; }
            S->why = "declare / local / export option"; return SBX_UNSUPPORTED;
        }
        if (i >= argc) { if (local || exp || argc == 1) { S->why = "listing variables"; return SBX_UNSUPPORTED; } }
        for (; i < argc; i++) {
            const SbxArg &a = av[i];
            uint32_t e = 0; while (e < a.n && sh_isname(a.p[e]) && (e || sh_isname0(a.p[e]))) e++;
            if (e == 0 || (e < a.n && a.p[e] != '=')) {
                if (e < a.n && a.p[e] == '+') { S->why = "declare +="; return SBX_UNSUPPORTED; }
                sh_errpfx(S, io.err); sb_s(io.err, is("export") ? "export: `" : local ? "local: `" : "declare: `");
                sb_put(io.err, a.p, a.n); sb_s(io.err, "': not a valid identifier\n");
                S->why = "invalid identifier"; return SBX_UNSUPPORTED;
            }
            if (local && !sh_save_var(S, FF, a.p, e)) return SBX_UNSUPPORTED;
            if (fA) {
                if (!sh_assoc_init(S, a.p, e, fx ? SHV_EXPORT : 0)) return SBX_UNSUPPORTED;
                // If declare -A a=([k]=v) was parsed as W_ARR, sh_decl_arrays will populate it right after this returns.
                if (e < a.n && a.n > e + 1) { S->why = "declare -A scalar value"; return SBX_UNSUPPORTED; }
            }
            else if (e < a.n) { if (!sh_setvar_f(S, a.p, e, a.p + e + 1, a.n - e - 1, fx ? SHV_EXPORT : 0)) return SBX_UNSUPPORTED; }
            else if (local) sh_unsetvar(S, a.p, e);
            else if (fa) {}                                  // declare -a NAME: stays unset until assigned (set -u sees it so)
            else {
                int k = sh_var_find(S, a.p, e);
                if (k >= 0 && fx) S->var[k].flags |= SHV_EXPORT;
                else if (k < 0 && fx) { S->why = "export of an unset variable"; return SBX_UNSUPPORTED; }
            }
            if (fx) { int k = sh_var_find(S, a.p, e); if (k >= 0) S->var[k].flags |= SHV_EXPORT; }
            if (sbx_eqs(a.p, e, "PATH") || sbx_eqs(a.p, e, "PWD")) { S->why = "changing PATH / PWD"; return SBX_UNSUPPORTED; }
        }
        return 0;
    }
    if (is("unset")) {
        int i = 1; bool f = false;
        if (i < argc && sbx_eqs(av[i].p, av[i].n, "-f")) { f = true; i++; }
        else if (i < argc && sbx_eqs(av[i].p, av[i].n, "-v")) i++;
        for (; i < argc; i++) {
            if (sbx_eqs(av[i].p, av[i].n, "PATH") || sbx_eqs(av[i].p, av[i].n, "PWD") || sbx_eqs(av[i].p, av[i].n, "HOME")) { S->why = "unset PATH"; return SBX_UNSUPPORTED; }
            // unset 'a[k]' for associative arrays
            if (!f && av[i].n > 3 && av[i].p[av[i].n - 1] == ']') {
                uint32_t lb = 0; while (lb < av[i].n && sh_isname(av[i].p[lb])) lb++;
                if (lb > 0 && lb < av[i].n && av[i].p[lb] == '[') {
                    const ShVar *xv = sh_getvar(S, av[i].p, lb);
                    if (xv && (xv->flags & SHV_ASSOC)) { sh_assoc_del_elem(S, av[i].p, lb, av[i].p + lb + 1, av[i].n - lb - 2); continue; }
                }
            }
            if (!f && sh_var_find(S, av[i].p, av[i].n) >= 0) { sh_unsetvar(S, av[i].p, av[i].n); continue; }
            for (int k = 0; k < S->nfn; k++) if (sbx_eq(S->fn[k].name, S->fn[k].nlen, av[i].p, av[i].n)) { S->fn[k] = S->fn[--S->nfn]; break; }
        }
        return 0;
    }
    if (is("read")) {
        if (!io.in) { S->why = "read without input"; return SBX_UNSUPPORTED; }
        return sh_read(S, argc, av, &io);
    }
    if (is("shopt")) {
        if (argc < 3 || !(sbx_eqs(av[1].p, av[1].n, "-s") || sbx_eqs(av[1].p, av[1].n, "-u"))) { S->why = "shopt form"; return SBX_UNSUPPORTED; }
        bool on = av[1].p[1] == 's';
        for (int i = 2; i < argc; i++) {
            if (sbx_eqs(av[i].p, av[i].n, "nullglob")) S->o.nullglob = on;
            else if (!on && (sbx_eqs(av[i].p, av[i].n, "extglob") || sbx_eqs(av[i].p, av[i].n, "dotglob") || sbx_eqs(av[i].p, av[i].n, "globstar") || sbx_eqs(av[i].p, av[i].n, "failglob"))) {}
            else { S->why = "shopt option"; return SBX_UNSUPPORTED; }
        }
        return 0;
    }
    if (is("let")) {
        if (argc < 2) { S->why = "let"; return SBX_UNSUPPORTED; }
        int64_t v = 0;
        for (int i = 1; i < argc; i++) if (sh_arith(S, av[i].p, av[i].n, &v, 0) < 0) return SBX_UNSUPPORTED;
        return v ? 0 : 1;
    }
    if (is("wait")) return argc == 1 ? 0 : SBX_UNSUPPORTED;
    if (is("eval")) {
        uint32_t L = 0; for (int i = 1; i < argc; i++) L += av[i].n + 1;
        uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, L + 1); uint32_t o = 0;
        if (!b) return SBX_UNSUPPORTED;
        for (int i = 1; i < argc; i++) { if (i > 1) b[o++] = ' '; for (uint32_t k = 0; k < av[i].n; k++) b[o++] = av[i].p[k]; }
        ShFrame *P = sh_push_prog(S, F_EVAL, b, o, S->lineno - (S->cmode ? 0 : 1), io);
        if (!P) return SBX_UNSUPPORTED;
        P->keep_arena = true; P->flags = F->flags;
        return SH_PUSHED;
    }
    if (is("source") || is(".")) {
        if (argc < 2) { S->why = "source without a file"; return SBX_UNSUPPORTED; }
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        if (!sh_flush_all(S)) return SBX_UNSUPPORTED;
        bool slash = false; for (uint32_t k = 0; k < av[1].n; k++) if (av[1].p[k] == '/') slash = true;
        if (!slash) { S->why = "source searches PATH"; return SBX_UNSUPPORTED; }
        int r = sbx_path_norm(S->cwd, S->ncwd, av[1].p, av[1].n, rel);
        if (r < 0) { S->why = "source outside the workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx < 0 || (S->C->V->ino[idx].flags & SBX_I_DIR)) {
            if (idx == -1) { sh_errpfx(S, io.err); sb_put(io.err, av[1].p, av[1].n); sb_s(io.err, ": No such file or directory\n"); return 1; }
            S->why = "source of a directory"; return SBX_UNSUPPORTED;
        }
        if (!S->cmode) { S->why = "source inside a script"; return SBX_UNSUPPORTED; }
        S->why = "source (line numbers)"; return SBX_UNSUPPORTED;
    }
    if (is("bash")) return sh_bash(S, F, argc, av, io);
    // `sh script.sh args` (make recipes, test runners): the GPU shell runs POSIX sh scripts as bash would
    if ((is("sh") || is("/bin/sh")) && argc >= 2 && av[1].n && av[1].p[0] != '-' && S->gpu_only) return sh_bash(S, F, argc, av, io);   // (with a jail: dash there)
    // sh -c on a GPU-only system: its sh is the GPU bash (sbx_sysns.h lists sh)
    if ((is("sh") || is("/bin/sh")) && argc >= 3 && sbx_eqs(av[1].p, av[1].n, "-c") && S->gpu_only) return sh_bash(S, F, argc, av, io);
    if (is("cd")) {
        if (!sh_flush_all(S)) return SBX_UNSUPPORTED;
        if (argc > 1 && sbx_eqs(av[1].p, av[1].n, "-")) { S->why = "cd -"; return SBX_UNSUPPORTED; }
        if (argc > 1 && sbx_eqs(av[1].p, av[1].n, "--")) { av[1] = av[0]; av++; argc--; }
        if (argc > 1 && av[1].n > 1 && av[1].p[0] == '-' && (sbx_eqs(av[1].p, av[1].n, "-P") || sbx_eqs(av[1].p, av[1].n, "-L"))) { av[1] = av[0]; av++; argc--; }
        if (argc > 1 && av[1].n > 1 && av[1].p[0] == '-') { S->why = "cd option"; return SBX_UNSUPPORTED; }
        if (argc > 2) { S->why = "cd: too many arguments"; return SBX_UNSUPPORTED; }
        SbxIO bio{(const uint8_t *)"", 0, io.out, io.err};
        uint32_t ocwd = S->ncwd;
        uint8_t *old = sbx_tmp(S->C->A, SBX_PATH_MAX); for (uint32_t k = 0; k < ocwd; k++) old[k] = S->cwd[k];
        int st = bi_cd(S, argc, av, &bio);
        if (st == 0) {
            SbxBuf b; b.p = sbx_tmp(S->C->A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
            sb_relpath(&b, old, ocwd);
            if (!sh_setvar(S, (const uint8_t *)"OLDPWD", 6, b.p, b.n)) return SBX_UNSUPPORTED;
            b.n = 0; sb_relpath(&b, S->cwd, S->ncwd);
            int k = sh_var_find(S, (const uint8_t *)"PWD", 3);
            if (k >= 0) { const uint8_t *d = sh_hdup(S, b.p, b.n); if (!d) return SBX_UNSUPPORTED; S->var[k].val = d; S->var[k].vlen = b.n; }
        }
        return st;
    }
    if (is("exec")) {
        if (argc > 1) { S->why = "exec of a program"; return SBX_UNSUPPORTED; }
        ShFrame *P = S->nfr >= 2 ? &S->fr[S->nfr - 2] : 0;
        bool top = P && P->kind == F_LIST && (S->nfr == 2 || S->fr[S->nfr - 3].kind == F_SCRIPT);
        if (!top || F->nfh) { S->why = "exec redirections here"; return SBX_UNSUPPORTED; }
        if (io.in != P->io.in) { S->why = "exec < file"; return SBX_UNSUPPORTED; }
        P->io.out = io.out; P->io.err = io.err;
        return 0;
    }
    if (is("mktemp")) return sh_mktemp(S, argc, av, io.out, io.err);   // sbx_tools2b.h
    // which / command -v: the programs this shell has (on a GPU-only system, nothing else exists)
    if ((is("which") || (is("command") && argc >= 2 && sbx_eqs(av[1].p, av[1].n, "-v"))) && S->gpu_only) {
        const bool cmdv = is("command");
        static const char *bis[] = {"echo", "printf", "cd", "pwd", "true", "false", "test", "[", "export", "unset", "exit", "read",
            "set", "shopt", "let", "wait", "source", "eval", "local", "return", "break", "continue", ":", "mktemp"};
        static const char *progs[] = {"cat", "head", "tail", "wc", "ls", "grep", "egrep", "fgrep", "awk", "mawk", "od", "diff",
            "cmp", "jq", "xxd", "md5sum", "sha256sum", "find", "sort", "uniq", "cut", "tr", "sed", "mkdir", "touch", "rm", "rmdir",
            "cp", "mv", "basename", "dirname", "realpath", "readlink", "tee", "sleep", "chmod", "seq", "tree", "nl", "xargs",
            "env", "printenv", "whoami", "bash", "timeout", "python3", "python", "python3.12", "echo", "printf", "pwd", "true",
            "false", "test", "[", "mktemp", "git", "make", "install", "cc", "gcc", "c99", "ar", "tcc", "stat", "file", "comm", "paste",
            "rev", "tac", "base64", "fold", "bc", "id", "locale", "nproc", "gzip", "gunzip", "zcat", "tar", "type", "hash"};
        int st = 0;
        for (int i = cmdv ? 2 : 1; i < argc; i++) {
            const SbxArg &a = av[i];
            if (!cmdv && a.n && a.p[0] == '-') { if (sbx_eqs(a.p, a.n, "-a")) continue; S->why = "which option"; return SBX_UNSUPPORTED; }
            bool bi = false, pr = false;
            for (unsigned k = 0; k < sizeof(bis) / sizeof(bis[0]); k++) if (sbx_eqs(a.p, a.n, bis[k])) bi = true;
            for (unsigned k = 0; k < sizeof(progs) / sizeof(progs[0]); k++) if (sbx_eqs(a.p, a.n, progs[k])) pr = true;
            if (cmdv && bi) { sb_put(io.out, a.p, a.n); sb_c(io.out, '\n'); continue; }
            if (!pr) { st = 1; continue; }
            sb_s(io.out, "/usr/bin/"); sb_put(io.out, a.p, a.n); sb_c(io.out, '\n');
        }
        return st;
    }
    if (is("trap")) return sh_trap(S, argc, av, io);                  // sbx_tools2b.h
    if (is("date") && S->gpu_only) return sh_date(S, argc, av, io.out);   // sbx_tools2b.h (GPU-only: UTC from the GPU timer)
    if ((is("hash") || is("command")) && argc == 1) return 0;
    if (is("hash") && S->gpu_only) return sh_hash(S, argc, av, io.err);   // sbx_tools2b.h
    if ((is("env") || is("printenv")) && S->gpu_only) return sh_env_print(S, argc, av, io.out, io.err);   // sbx_tools2b.h
    if (is("mapfile") || is("readarray")) return sh_mapfile(S, argc, av, &io);   // sbx_tools2b.h
    if (is("ulimit") && S->gpu_only) {
        if (argc >= 2 && sbx_eqs(av[1].p, av[1].n, "-a")) {
            sb_s(io.out, "core file size          (blocks, -c) 0\n"
                         "data seg size           (kbytes, -d) unlimited\n"
                         "file size               (blocks, -f) unlimited\n"
                         "open files                      (-n) 1024\n"
                         "stack size              (kbytes, -s) 8192\n"
                         "virtual memory          (kbytes, -v) unlimited\n");
        } else {
            sb_s(io.out, "unlimited\n");
        }
        return 0;
    }
    if (is("type")) return sh_type_cmd(S, argc, av, io.out, io.err);   // sbx_tools2b.h
    static const char *decl[] = {"trap", "getopts", "command", "builtin", "type", "hash", "alias", "unalias", "readarray",
        "mapfile", "pushd", "popd", "dirs", "umask", "ulimit", "times", "kill", "jobs", "fg", "bg", "disown", "enable",
        "help", "history", "fc", "compgen", "complete", "caller", "readonly", "sh", "dash", "zsh", "source", "exec",
        "logout", "suspend", "date", "env", "printenv", "which"};
    for (unsigned k = 0; k < sizeof(decl) / sizeof(decl[0]); k++) if (is(decl[k])) { S->why = "not a GPU builtin"; S->why_arg = c; return SBX_UNSUPPORTED; }
    // a path: ./script.sh, build/tool
    bool slash = false; for (uint32_t k = 0; k < c.n; k++) if (c.p[k] == '/') slash = true;
    if (slash) {
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, c.p, c.n, rel);
        if (r < 0) { S->why = "program outside the workspace"; return SBX_UNSUPPORTED; }
        if (!sh_flush_all(S)) return SBX_UNSUPPORTED;
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx == -1) { sh_errpfx2(S, io.err); sb_put(io.err, c.p, c.n); sb_s(io.err, ": No such file or directory\n"); return 127; }
        if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { sh_errpfx2(S, io.err); sb_put(io.err, c.p, c.n); sb_s(io.err, ": Is a directory\n"); return 126; }
        const SbxInode &I = S->C->V->ino[idx];
        if (!(I.mode & 0111)) { sh_errpfx2(S, io.err); sb_put(io.err, c.p, c.n); sb_s(io.err, ": Permission denied\n"); return 126; }
        const uint8_t *d = sbx_vfs_data(S->C->V, idx);
        uint32_t e = 0; while (e < I.size && d[e] != '\n') e++;
        if (sbx_eqs(d, e, "#!/bin/bash") || sbx_eqs(d, e, "#!/usr/bin/env bash") || sbx_eqs(d, e, "#!/usr/bin/bash") ||
            (S->gpu_only && (sbx_eqs(d, e, "#!/bin/sh") || sbx_eqs(d, e, "#!/usr/bin/env sh")))) {   // (GPU-only: POSIX sh scripts run as bash would)
            SbxArg *a2 = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (argc + 1));
            if (!a2) return SBX_UNSUPPORTED;
            a2[0] = SbxArg{(const uint8_t *)"bash", 4};
            for (int k = 0; k < argc; k++) a2[k + 1] = av[k];
            if (argc > 1 && av[1].n && av[1].p[0] == '-') { S->why = "script with an option-like argument"; return SBX_UNSUPPORTED; }
            return sh_bash(S, F, argc + 1, a2, io);
        }
        // a C program the GPU toolchain built (static riscv64 ELF): a cvm job (sbx_cc.h), out of sh_command's frame
        if (I.size >= 4 && d[0] == 0x7f && d[1] == 'E' && d[2] == 'L' && d[3] == 'F') return sh_exec_elf(S, idx, argc, av, &io);
        S->why = "running a program file"; return SBX_UNSUPPORTED;
    }
    return SH_GO_LEAF;
}

// Run a GPU program (a leaf builtin of sh_run_argv) for the simple-command frame F.
SBX_HD static SBX_NOINLINE int sh_command_leaf(SbxSh *S, ShFrame *F, ShSim *X) {
    int argc = X->na; SbxArg *av = X->av;
    const SbxArg &c = av[0];
    ShIO &io = F->io;
    // GPU programs (leaf builtins)
    if (!sh_pure_builtin(c) && !sh_flush_all(S)) return SBX_UNSUPPORTED;
    if (!sh_locale_ok(S)) { S->why = "non-C locale"; return SBX_UNSUPPORTED; }
    ShIn *in = io.in;
    SbxIO bio{in->p + in->pos, in->n - in->pos, io.out, io.err};
    if (in->partial && in->pos < in->n) { bio.in = 0; bio.nin = 0; }
    int st = sh_run_argv(S, argc, av, &bio);
    if (st == SBX_UNSUPPORTED) {
        if (S->late) { S->late = S->unsup = false; S->why = 0; return 137; }      // it ran out of time, like a killed process
        if (!S->why) {
            static const char *pw[] = {"form of cat", "form of head", "form of tail", "form of grep", "form of sort", "form of uniq",
                "form of cut", "form of sed", "form of find", "form of ls", "form of wc", "form of xargs", "form of printf",
                "form of echo", "form of test", "form of [", "form of cp", "form of mv", "form of rm", "form of mkdir", "form of chmod",
                "form of seq", "form of tee", "form of touch", "form of awk", "form of tr", "form of nl", "form of tree"};
            for (unsigned k = 0; k < sizeof(pw) / sizeof(pw[0]); k++) if (sbx_eqs(c.p, c.n, pw[k] + 8)) S->why = pw[k];
        }
        return st;
    }
    if (bio.took) {
        if (in->partial && in->pos < in->n) { S->why = "stdin after a partial reader"; return SBX_UNSUPPORTED; }
        in->pos = in->n;
        if (bio.took == 2) in->partial = true;
    }
    return st;
}

// Run the command av[0..na) of the simple-command frame F. Returns a status, SH_PUSHED (a frame now runs it) or
// SBX_UNSUPPORTED.
SBX_HD static SBX_NOINLINE int sh_command(SbxSh *S, ShFrame *F, ShSim *X) {
    int r = sh_command_body(S, F, X);
    if (r != SH_GO_LEAF) return r;
    return sh_command_leaf(S, F, X);
}

// sh_step_simple's setup steps, out of line (sh_step_simple is on the expansion call chain: keep its frame small)
SBX_HD static SBX_NOINLINE ShSim *sh_simple_init(SbxSh *S, ShFrame *F) {
    const ShNode &x = F->T->nd[F->nd];
    ShSim *X;
        S->lineno = F->T->line0 + x.line + (S->cmode ? 0 : 1);
        X = (ShSim *)sbx_alloc(S->C->A, sizeof(ShSim));
        if (!X) return 0;
        F->x = X;
        X->nasg = 0; X->prepped = S->prepped_next; S->prepped_next = false;
        while (X->nasg < x.nw && sh_is_asg(F->T->w[x.w0 + X->nasg])) X->nasg++;
        X->av = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 4096);
        if (!X->av) return 0;
        S->csub_ran = false;
        sh_xj_init(&X->J, F->T->w + x.w0 + X->nasg, x.nw - X->nasg, XJ_FIELDS, true, X->av, 4096);
        if (X->nasg < x.nw) {
            const ShWord &c0 = F->T->w[x.w0 + X->nasg];
            X->J.decl = sbx_eqs(c0.p, c0.n, "local") || sbx_eqs(c0.p, c0.n, "declare") || sbx_eqs(c0.p, c0.n, "typeset") ||
                        sbx_eqs(c0.p, c0.n, "export") || sbx_eqs(c0.p, c0.n, "readonly");
        }
        return X;
}
SBX_HD static SBX_NOINLINE bool sh_simple_rprep(SbxSh *S, ShFrame *F, ShSim *X) {
    const ShNode &x = F->T->nd[F->nd];
        {
            // command substitutions in redirection targets / heredoc bodies run next, in order
            bool any = false;
            for (int r = x.r0; r < x.r0 + x.nr; r++) { const ShRedir &R = F->T->r[r]; if (R.op != 'd' && !(R.op == 'h' && R.quoted) && sh_has_subst(R.t.p, R.t.n)) any = true; }
            if (any) {
                X->rw = (ShWord *)sbx_alloc(S->C->A, sizeof(ShWord) * x.nr);
                X->rcs = (ShCs *)sbx_alloc(S->C->A, sizeof(ShCs) * x.nr);
                if (!X->rw || !X->rcs) return false;
                for (int r = 0; r < x.nr; r++) {
                    const ShRedir &R = F->T->r[x.r0 + r];
                    X->rw[r] = R.t; X->rw[r].f = R.op == 'h' ? W_HD : 0;
                    if (R.op == 'd' || (R.op == 'h' && R.quoted)) X->rw[r].n = 0;
                    X->rcs[r].n = X->rcs[r].i = 0;
                }
                sh_xj_init(&X->J, X->rw, x.nr, XJ_KEEP, false, 0, 0);
                X->J.keep = X->rcs;
            }
        }
        return true;
}

SBX_HD static SBX_NOINLINE int sh_step_simple(SbxSh *S, ShFrame *F) {
    const ShNode &x = F->T->nd[F->nd];
    ShSim *X = (ShSim *)F->x;
    switch (F->state) {
    case 0: {
        X = sh_simple_init(S, F);
        if (!X) return -1;
        F->state = 1;
    }
    // fallthrough
    case 1: {
        int r = sh_xj_step(S, F, &X->J);
        if (r < 0) return -1;
        if (r == 1) return 0;
        X->na = X->J.nout;
        X->rcs = 0;
        if (x.nr && !X->prepped && !sh_simple_rprep(S, F, X)) return -1;
        F->state = 4;
    }
    // fallthrough
    case 4: {
        if (X->rcs) {
            int r = sh_xj_step(S, F, &X->J);
            if (r < 0) return -1;
            if (r == 1) return 0;
        }
        S->lineno = F->T->line0 + x.line + (S->cmode ? 0 : 1);
        X->xerr = F->io.err;                          // set -x traces go to the stderr before the redirections
        if (x.nr && !X->prepped) {
            int rr = sh_redirect(S, F, F->T, x.r0, x.nr, &F->io, X->rcs);
            if (rr < 0) return -1;
            if (rr > 0) { sh_pop(S, 1); return 0; }
        }
        F->state = 2;
        if (X->nasg) {
            sh_xj_init(&X->J, F->T->w + x.w0, X->nasg, XJ_ASSIGN, false, 0, 0);
            X->J.temp = X->na > 0; X->J.owner = F;
        }
    }
    // fallthrough
    case 2: {
        if (X->nasg) {
            int r = sh_xj_step(S, F, &X->J);
            if (r < 0) return -1;
            if (r == 1) return 0;
        }
        if (S->o.x && !sh_xt_simple(S, F, X)) return -1;          // set -x (sbx_tools2b.h)
        if (X->na == 0) { sh_pop(S, S->csub_ran ? S->csub_st : 0); return 0; }
        S->lineno = F->T->line0 + x.line + (S->cmode ? 0 : 1);
        F->state = 5;               // the command runs from sh_loop (sh_simple_run): this frame is not on its call chain
        return 0;
    }
    case 3:
        sh_pop(S, S->ret);
        return 0;
    }
    return -1;
}

// A simple command whose words, assignments and redirections are done (state 5): run it.
SBX_HD static SBX_NOINLINE int sh_simple_run(SbxSh *S, ShFrame *F) {
    ShSim *X = (ShSim *)F->x;
    F->state = 3;
    int st = sh_command(S, F, X);
    if (st == 0 && X->J.decl && !sh_decl_arrays(S, F, X)) return -1;   // declare NAME=( ... ) (sbx_tools2b.h)
    if (st == SBX_UNSUPPORTED) { if (!S->why) S->why = "unsupported"; return -1; }
    if (st == SH_PUSHED) return 0;
    sh_pop(S, st);
    return 0;
}

// ------------------------------------------------------------------ compound commands
SBX_HD static SBX_NOINLINE int sh_step_list(SbxSh *S, ShFrame *F) {
    const ShAst *T = F->T;
    if (F->state == 0) { F->i = T->nd[F->nd].a; F->st = 0; F->state = 1; }
    if (F->state == 2) {
        const ShNode &it = T->nd[F->i];
        int st = S->ret;
        if (it.tim) sh_time_report(S, F, it.tim);
        if (it.neg) st = st ? 0 : 1;
        S->status = st; F->st = st;
        bool final = !(it.next >= 0 && T->nd[it.next].conn);
        if (st && S->o.e && !(F->flags & FF_NOERR) && !it.neg && final && sh_errexit_kind(it.kind)) {
            S->ctl = CTL_EXIT; S->ctl_st = st;
            return 0;
        }
        F->i = it.next; F->state = 1;
    }
    for (;;) {
        if (F->i < 0) { sh_pop(S, F->st); return 0; }
        const ShNode &it = T->nd[F->i];
        bool run = it.conn == 0 || (it.conn == 'A' && F->st == 0) || (it.conn == 'O' && F->st != 0);
        if (!run) { F->i = it.next; continue; }
        bool noerr = (F->flags & FF_NOERR) || it.neg || (it.next >= 0 && T->nd[it.next].conn);
        F->state = 2;
        if (it.tim) F->t0 = sbx_now_ns();
        return sh_push_node(S, T, F->i, F->io, noerr ? FF_NOERR : 0) ? 0 : -1;
    }
}

struct ShPipe { SbxBuf b[2]; int *st; int nst; ShIn *in; };
SBX_HD static SBX_NOINLINE int sh_step_pipe(SbxSh *S, ShFrame *F) {
    const ShAst *T = F->T;
    ShPipe *P = (ShPipe *)F->x;
    if (F->state == 0) {
        P = (ShPipe *)sbx_alloc(S->C->A, sizeof(ShPipe));
        if (!P) return -1;
        F->x = P;
        int ns = 0; for (int k = T->nd[F->nd].a; k >= 0; k = T->nd[k].next) ns++;
        P->st = (int *)sbx_alloc(S->C->A, sizeof(int) * ns); P->nst = 0;
        for (int k = 0; k < 2; k++) { P->b[k].p = (uint8_t *)sbx_alloc(S->C->A, SBX_PIPE_CAP); P->b[k].n = 0; P->b[k].cap = SBX_PIPE_CAP; P->b[k].trunc = 0; }
        P->in = (ShIn *)sbx_alloc(S->C->A, sizeof(ShIn) * ns);
        if (!P->st || !P->b[0].p || !P->b[1].p || !P->in) { S->why = "out of memory"; return -1; }
        F->i = T->nd[F->nd].a; F->n = 0;
    } else {
        P->st[P->nst++] = S->ret;
        if (P->b[F->n & 1].trunc) { S->why = "pipe larger than the GPU buffer"; return -1; }
        int nx = T->nd[F->i].next;
        if (nx < 0) {
            int st = P->st[P->nst - 1];
            if (S->o.pipefail) { st = 0; for (int k = 0; k < P->nst; k++) if (P->st[k]) st = P->st[k]; }
            S->npst = P->nst < 16 ? P->nst : -1;           // PIPESTATUS of this pipeline (-1: too long to keep)
            for (int k = 0; k < P->nst && k < 16; k++) S->pst[k] = P->st[k];
            sh_pop(S, st);
            S->pst_seq = S->simple_seq;
            return 0;
        }
        F->i = nx; F->n++;
    }
    // start stage F->n
    ShIO io = F->io;
    if (F->n > 0) { ShIn *in = &P->in[F->n]; in->p = P->b[(F->n - 1) & 1].p; in->n = P->b[(F->n - 1) & 1].n; in->pos = 0; in->partial = false; io.in = in; }
    if (T->nd[F->i].next >= 0) { SbxBuf *o = &P->b[F->n & 1]; o->n = 0; o->trunc = 0; io.out = o; }
    F->state = 1;
    ShFrame *G = sh_push(S, F_STAGE, T, F->i, io, F->flags & FF_NOERR);
    if (!G) return -1;
    G->snap = sh_snap(S);
    return G->snap ? 0 : -1;
}

SBX_HD static SBX_NOINLINE int sh_step_misc(SbxSh *S, ShFrame *F) {
    const ShAst *T = F->T;
    switch (F->kind) {
    case F_STAGE: case F_FUNC:
        if (F->state == 0) { F->state = 1; return sh_push_node(S, T, F->nd, F->io, F->flags) ? 0 : -1; }
        sh_pop(S, S->ret); return 0;
    case F_GROUP: case F_SUB:
        if (F->state == 0) { F->state = 1; return sh_push_node(S, T, T->nd[F->nd].a, F->io, F->flags) ? 0 : -1; }
        sh_pop(S, S->ret); return 0;
    case F_CSUB: case F_SCRIPT: case F_SOURCE: case F_EVAL:
        if (F->state == 0) { F->state = 1; return sh_push_node(S, T, F->nd, F->io, F->flags) ? 0 : -1; }
        if (F->kind == F_SCRIPT) { int t = sh_trap_step(S, F); if (t != 1) return t; }   // EXIT trap (sbx_tools2b.h)
        sh_pop(S, S->ret); return 0;
    case F_PREP: {
        // run the < <(command) process substitutions, then the node with its redirections applied
        const ShNode &x = T->nd[F->nd];
        struct Prep { SbxArg out[4]; int np, r; SbxBuf cap, ecap; uint64_t cap_off; };
        Prep *P = (Prep *)F->x;
        if (F->state == 0) {
            P = (Prep *)sbx_alloc(S->C->A, sizeof(Prep));
            if (!P) return -1;
            F->x = P; P->np = 0; P->r = x.r0;
            if (x.kind == N_SIMPLE) for (int w = 0; w < x.nw; w++) if (sh_has_subst(T->w[x.w0 + w].p, T->w[x.w0 + w].n)) { S->why = "process and command substitution in one command"; return -1; }
        } else if (F->state == 1) {
            if (P->ecap.n || P->ecap.trunc) { S->why = "process substitution writing to stderr"; return -1; }
            if (P->cap.trunc) { S->why = "process substitution larger than the GPU buffer"; return -1; }
            P->out[P->np++] = SbxArg{P->cap.p, P->cap.n};
            if (S->C->A->n == P->cap_off + SBX_PIPE_CAP) S->C->A->n = P->cap_off + P->cap.n;
            P->r++;
        } else { sh_pop(S, S->ret); return 0; }
        for (; P->r < x.r0 + x.nr; P->r++) {
            const ShRedir &R = T->r[P->r];
            if (R.op != 'P') continue;
            if (P->np >= 4) { S->why = "too many process substitutions"; return -1; }
            P->ecap.p = (uint8_t *)sbx_alloc(S->C->A, 4096); P->ecap.n = 0; P->ecap.cap = 4096; P->ecap.trunc = 0;
            P->cap.p = (uint8_t *)sbx_alloc(S->C->A, SBX_PIPE_CAP); P->cap.n = 0; P->cap.cap = SBX_PIPE_CAP; P->cap.trunc = 0;
            if (!P->ecap.p || !P->cap.p) { S->why = "out of memory"; return -1; }
            P->cap_off = (uint64_t)(P->cap.p - S->C->A->p);
            ShIO cio{F->io.in, &P->cap, &P->ecap};
            ShFrame *C = sh_push(S, F_CSUB, 0, -1, cio, 0);
            if (!C) return -1;
            C->snap = sh_snap(S);
            if (!C->snap) return -1;
            S->o.e = 0;
            ShAst *T2 = (ShAst *)sbx_alloc(S->C->A, sizeof(ShAst));
            if (!T2 || !sh_parse(S, R.t.p, R.t.n, S->lineno, T2)) { if (!S->why) S->why = "process substitution syntax"; return -1; }
            C->T = T2; C->nd = T2->root;
            F->state = 1;
            return 0;
        }
        // all ran: apply the node's redirections here (this frame owns the files), then run the node
        ShIO io = F->io;
        S->psub = P->out; S->psub_i = 0;
        S->lineno = T->line0 + x.line + (S->cmode ? 0 : 1);
        int r = sh_redirect(S, F, T, x.r0, x.nr, &io);
        S->psub = 0;
        if (r < 0) return -1;
        if (r > 0) { sh_pop(S, 1); return 0; }
        F->state = 2;
        if (x.kind == N_SIMPLE) S->prepped_next = true;
        return sh_push_node(S, T, F->nd, io, F->flags | FF_PREPPED) ? 0 : -1;
    }
    case F_FUNCDEF: {
        const ShNode &x = T->nd[F->nd];
        const ShWord &w = T->w[x.w0];
        ShFunc *f = 0;
        for (int k = 0; k < S->nfn; k++) if (sbx_eq(S->fn[k].name, S->fn[k].nlen, w.p, w.n)) f = &S->fn[k];
        if (!f) { if (S->nfn >= SH_MAXFUNC) { S->why = "too many functions"; return -1; } f = &S->fn[S->nfn++]; }
        f->name = w.p; f->nlen = w.n; f->T = T; f->node = x.a;
        sh_pop(S, 0); return 0;
    }
    case F_IF: {
        const ShNode &x = T->nd[F->nd];
        if (F->state == 0) { F->state = 1; return sh_push_node(S, T, x.a, F->io, FF_NOERR) ? 0 : -1; }
        if (F->state == 1) {
            if (S->ret == 0) { F->state = 2; return sh_push_node(S, T, x.b, F->io, F->flags) ? 0 : -1; }
            if (x.c >= 0) { F->state = 2; return sh_push_node(S, T, x.c, F->io, F->flags) ? 0 : -1; }
            sh_pop(S, 0); return 0;
        }
        sh_pop(S, S->ret); return 0;
    }
    case F_WHILE: {
        const ShNode &x = T->nd[F->nd];
        if (F->state == 0) { F->state = 1; return sh_push_node(S, T, x.a, F->io, FF_NOERR) ? 0 : -1; }
        if (F->state == 1) {
            bool go = x.term ? S->ret != 0 : S->ret == 0;
            if (!go) { sh_pop(S, F->st); return 0; }
            F->state = 2; return sh_push_node(S, T, x.b, F->io, F->flags) ? 0 : -1;
        }
        F->st = S->ret; F->state = 0;
        return 0;
    }
    case F_ARITH: {
        const ShNode &x = T->nd[F->nd];
        const ShWord &w = T->w[x.w0];
        if (sh_has_subst(w.p, w.n)) { S->why = "command substitution in (( ))"; return -1; }
        SbxArg a; int na = 0;
        ShXB X; X.b = X.q = 0; X.n = X.cap = 0; X.at_empty = false;
        if (sh_xpart(S, &X, w.p, w.n, true, false, 0, 0) < 0) return -1;
        a.p = X.b ? X.b : (const uint8_t *)""; a.n = X.n;
        uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, a.n + 1);
        if (!b) return -1;
        for (uint32_t k = 0; k < X.n; k++) if (X.q[k] < 3) b[na++] = X.b[k];
        int64_t v;
        if (S->o.x) { SbxBuf *e = F->io.err; sh_xt_pfx(S, e); sb_s(e, "(( "); sb_put(e, b, (uint32_t)na); sb_s(e, " ))\n"); }
        if (sh_arith(S, b, (uint32_t)na, &v, 0) < 0) return -1;
        sh_pop(S, v ? 0 : 1);
        return 0;
    }
    }
    return -1;
}

struct ShLoop { ShXJ J; SbxArg *items; int n; ShCs *cs; };
SBX_HD static SBX_NOINLINE int sh_step_loop(SbxSh *S, ShFrame *F) {
    const ShAst *T = F->T;
    const ShNode &x = T->nd[F->nd];
    ShLoop *L = (ShLoop *)F->x;
    if (F->kind == F_FOR) {
        if (F->state == 0) {
            L = (ShLoop *)sbx_alloc(S->C->A, sizeof(ShLoop));
            if (!L) return -1;
            F->x = L;
            if (x.term) {
                L->items = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 16384);
                if (!L->items) return -1;
                sh_xj_init(&L->J, T->w + x.w0 + 1, x.nw - 1, XJ_FIELDS, true, L->items, 16384);
            } else {
                L->items = S->pos; L->n = S->npos;
                sh_xj_init(&L->J, T->w, 0, XJ_FIELDS, false, 0, 0);
            }
            F->state = 1;
        }
        if (F->state == 1) {
            int r = sh_xj_step(S, F, &L->J);
            if (r < 0) return -1;
            if (r == 1) return 0;
            if (x.term) L->n = L->J.nout;
            F->i = 0; F->st = 0; F->state = 2;
        } else if (F->state == 3) { F->st = S->ret; F->state = 2; }
        if (F->i >= L->n) { sh_pop(S, F->st); return 0; }
        const ShWord &v = T->w[x.w0];
        if (S->o.x && !sh_xt_for(S, F, v, L->items, L->n, x.term != 0)) return -1;   // set -x
        if (!sh_setvar(S, v.p, v.n, L->items[F->i].p, L->items[F->i].n)) return -1;
        F->i++; F->state = 3;
        return sh_push_node(S, T, x.a, F->io, F->flags) ? 0 : -1;
    }
    if (F->kind == F_FORA) {
        // states: 0 init, 1 test, 2 after body (increment, then test)
        auto ev = [&](int k, int64_t *v, bool *empty) -> bool {
            const ShWord &w = T->w[x.w0 + k];
            *empty = true; for (uint32_t q = 0; q < w.n; q++) if (w.p[q] != ' ' && w.p[q] != '\t') *empty = false;
            if (*empty) { *v = 1; return true; }
            if (sh_has_subst(w.p, w.n)) { S->why = "command substitution in for (( ))"; return false; }
            ShXB X; X.b = X.q = 0; X.n = X.cap = 0; X.at_empty = false;
            if (sh_xpart(S, &X, w.p, w.n, true, false, 0, 0) < 0) return false;
            uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, X.n + 1); uint32_t o = 0;
            if (!b) return false;
            for (uint32_t q = 0; q < X.n; q++) if (X.q[q] < 3) b[o++] = X.b[q];
            return sh_arith(S, b, o, v, 0) >= 0;
        };
        int64_t v; bool empty;
        if (S->o.x) { S->why = "set -x of for (( ))"; return -1; }
        uint64_t mark = S->C->A->n;
        if (F->state == 0) { if (!ev(0, &v, &empty)) return -1; F->st = 0; }
        if (F->state == 2) { F->st = S->ret; if (!ev(2, &v, &empty)) return -1; }
        if (!ev(1, &v, &empty)) return -1;
        S->C->A->n = mark;
        if (!v) { sh_pop(S, F->st); return 0; }
        F->state = 2;
        return sh_push_node(S, T, x.a, F->io, F->flags) ? 0 : -1;
    }
    if (F->kind == F_CASE) {
        if (F->state == 0) {
            L = (ShLoop *)sbx_alloc(S->C->A, sizeof(ShLoop));
            L->items = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 2);
            if (!L || !L->items) return -1;
            F->x = L;
            sh_xj_init(&L->J, T->w + x.w0, 1, XJ_STR, false, L->items, 2);
            F->state = 1;
            if (S->o.x) { SbxBuf *e = F->io.err; sh_xt_pfx(S, e); sb_s(e, "case "); sb_put(e, T->w[x.w0].p, T->w[x.w0].n); sb_s(e, " in\n"); }
        }
        if (F->state == 1) {
            int r = sh_xj_step(S, F, &L->J);
            if (r < 0) return -1;
            if (r == 1) return 0;
            F->i = x.a; F->st = 0; F->state = 2;
        } else if (F->state == 3) {
            // a body finished: ;; ends, ;& runs the next body, ;;& tests the next patterns
            const ShNode &it = T->nd[F->i];
            F->st = S->ret;
            if (it.term == 0 || it.next < 0) { sh_pop(S, F->st); return 0; }
            F->i = it.next;
            if (it.term == 1) { F->state = 3; return sh_push_node(S, T, T->nd[F->i].a, F->io, F->flags) ? 0 : -1; }
            F->state = 2;
        }
        // test items from F->i
        const SbxArg &subj = L->items[0];
        while (F->i >= 0) {
            const ShNode &it = T->nd[F->i];
            bool hit = false;
            for (int k = 0; k < it.nw && !hit; k++) {
                const ShWord &p = T->w[it.w0 + k];
                if (sh_has_subst(p.p, p.n)) { S->why = "command substitution in a case pattern"; return -1; }
                SbxArg pat; int na = 0;
                if (sh_xword(S, p.p, p.n, EX_PAT, 0, &pat, 1, &na) < 0) return -1;
                bool unsure = false;
                hit = sh_pmatch(pat.p, (int)pat.n, subj.p, (int)subj.n, &unsure);
                if (unsure) { S->why = "case pattern on multibyte text"; return -1; }
            }
            if (hit) { F->state = 3; return sh_push_node(S, T, it.a, F->io, F->flags) ? 0 : -1; }
            F->i = it.next;
        }
        sh_pop(S, F->st);
        return 0;
    }
    if (F->kind == F_COND) {
        if (F->state == 0) {
            L = (ShLoop *)sbx_alloc(S->C->A, sizeof(ShLoop));
            if (!L) return -1;
            F->x = L;
            L->cs = (ShCs *)sbx_alloc(S->C->A, sizeof(ShCs) * (x.nw + 1));
            if (!L->cs) return -1;
            bool ops = false;
            for (int k = 0; k < x.nw; k++) if ((T->w[x.w0 + k].f & W_OP) && (sbx_eqs(T->w[x.w0 + k].p, T->w[x.w0 + k].n, "&&") || sbx_eqs(T->w[x.w0 + k].p, T->w[x.w0 + k].n, "||"))) ops = true;
            for (int k = 0; k < x.nw; k++) { L->cs[k].n = L->cs[k].i = 0; if (ops && sh_has_subst(T->w[x.w0 + k].p, T->w[x.w0 + k].n)) { S->why = "command substitution in [[ && ]]"; return -1; } }
            sh_xj_init(&L->J, T->w + x.w0, x.nw, XJ_KEEP, false, 0, 0);
            L->J.keep = L->cs;
            F->state = 1;
        }
        int r = sh_xj_step(S, F, &L->J);
        if (r < 0) return -1;
        if (r == 1) return 0;
        S->lineno = T->line0 + x.line + (S->cmode ? 0 : 1);
        ShCond K; K.S = S; K.w = T->w + x.w0; K.n = x.nw; K.i = 0; K.cs = L->cs; K.err = false; K.noeval = false; K.depth = 0; K.xneg = false;
        S->xerr = F->io.err;
        bool v = cd_or(&K);
        if (K.err || K.i != K.n) { if (!S->why) S->why = "[[ ]] syntax"; return -1; }
        sh_pop(S, v ? 0 : 1);
        return 0;
    }
    return -1;
}

// ------------------------------------------------------------------ the loop
SBX_HD static SBX_NOINLINE int sh_unwind(SbxSh *S) {
    ShFrame *F = &S->fr[S->nfr - 1];
    int k = F->kind;
    bool boundary = k == F_STAGE || k == F_SUB || k == F_CSUB || k == F_SCRIPT;
    switch (S->ctl) {
    case CTL_EXIT:
        if (k == F_SCRIPT && S->trap_exit && F->state != 3) { S->ctl = 0; S->ret = S->ctl_st; F->state = 1; return 0; }   // run the EXIT trap
        sh_pop(S, S->ctl_st);
        if (boundary) S->ctl = 0;
        return 0;
    case CTL_RET:
        if (k == F_FUNC || k == F_SOURCE) { sh_pop(S, S->ctl_st); S->ctl = 0; return 0; }
        if (boundary) { S->why = "return across a subshell"; return -1; }
        sh_pop(S, S->ctl_st);
        return 0;
    case CTL_BREAK: case CTL_CONT:
        if (k == F_FOR || k == F_FORA || k == F_WHILE) {
            if (--S->ctl_n > 0) { sh_pop(S, 0); return 0; }
            if (S->ctl == CTL_BREAK) { S->ctl = 0; sh_pop(S, 0); return 0; }
            S->ctl = 0; S->ret = 0;       // continue: the loop resumes as if its body returned 0
            return 0;
        }
        if (boundary || k == F_FUNC) { S->why = "break across a function"; return -1; }
        sh_pop(S, 0);
        return 0;
    }
    return -1;
}

// Time is up (S->dl). The outermost command under an expired `timeout` ends with status 124; if the time of everything
// in this loop is up (dl0), all of it ends with 137. The frames are unwound as by `exit` (sh_loop): redirections are
// flushed and what the command did so far stays.
SBX_HD static SBX_NOINLINE void sh_expire(SbxSh *S, int base, uint64_t dl0) {
    const uint64_t t = sbx_now_ns();
    int k = base;
    S->kill_st = 137;
    if (!sh_stopped(S) && (!dl0 || t <= dl0)) {
        while (k < S->nfr && !(S->fr[k].tmo_end && t > S->fr[k].tmo_end)) k++;
        if (k == S->nfr) return;
        S->kill_st = 124;
    }
    S->kill_to = k;
}

SBX_HD static SBX_NOINLINE int sh_loop(SbxSh *S, int base) {
    const uint64_t dl0 = S->dl;
    S->kill_to = -1;
    while (S->nfr > base) {
        if (S->kill_to < 0 && sh_late(S)) sh_expire(S, base, dl0);
        if (S->kill_to >= 0) { S->trap_exit = 0; S->ntrap_exit = 0; S->ctl = CTL_EXIT; S->ctl_st = S->kill_st; }
        if (S->unsup || S->C->A->oom) { if (!S->why) S->why = S->C->A->oom ? "out of memory" : "unsupported"; return SBX_UNSUPPORTED; }
        if (++S->steps > SH_MAXSTEPS && !(S->gpu_only && S->dl)) { S->why = "shell step budget"; return SBX_UNSUPPORTED; }   // (time limit: no other limit needed)
        if (S->ctl) {
            if (sh_unwind(S) < 0) return SBX_UNSUPPORTED;
            if (S->kill_to >= 0 && S->nfr <= S->kill_to) { S->kill_to = -1; S->ctl = 0; S->ret = S->kill_st; }
            continue;
        }
        ShFrame *F = &S->fr[S->nfr - 1];
        int r;
        switch (F->kind) {
            case F_SIMPLE: r = F->state == 5 ? sh_simple_run(S, F) : sh_step_simple(S, F); break;
            case F_LIST: r = sh_step_list(S, F); break;
            case F_PIPE: r = sh_step_pipe(S, F); break;
            case F_FOR: case F_FORA: case F_CASE: case F_COND: r = sh_step_loop(S, F); break;
            default: r = sh_step_misc(S, F); break;
        }
        if (r < 0) { if (!S->why) S->why = "unsupported"; return SBX_UNSUPPORTED; }
    }
    if (S->unsup) return SBX_UNSUPPORTED;
    return S->ret;
}

// Run a whole command string as `bash -c` in /workspace would (fresh variables each call, like the jail).
// Output (stdout + stderr, in order) goes to S->C->out. Returns the exit status, or SBX_UNSUPPORTED (the caller
// rolls the workspace back and uses the jail).
SBX_HD static SBX_NOINLINE int sbx_sh_run(SbxSh *S, const uint8_t *cmd, uint32_t n) {
    SbxCtx *C = S->C;
    SbxArena *A = C->A;
    S->exited = false; S->why = 0; S->why_arg = SbxArg{0, 0}; S->unsup = false; S->ctl = 0; S->steps = 0; S->nfiles = 0; S->nfr = 0; S->ret = 0;
    S->heap = (uint8_t *)sbx_alloc(A, SH_HEAP); S->heap_n = 0; S->heap_cap = SH_HEAP;
    S->var = (ShVar *)sbx_alloc(A, sizeof(ShVar) * SH_MAXVAR); S->nvar = 0;
    S->fn = (ShFunc *)sbx_alloc(A, sizeof(ShFunc) * SH_MAXFUNC); S->nfn = 0;
    S->fr = (ShFrame *)sbx_alloc(A, sizeof(ShFrame) * SH_MAXFR);
    if (!S->heap || !S->var || !S->fn || !S->fr) { S->why = "out of memory"; return SBX_UNSUPPORTED; }
    static uint8_t nullbyte[1];
    S->nullb.p = nullbyte; S->nullb.n = 0; S->nullb.cap = 0; S->nullb.trunc = 0;
    S->o.e = S->o.u = S->o.pipefail = S->o.nullglob = S->o.noglob = S->o.x = 0;
    // the jail runs `/bin/bash -c`: $0 and the error prefix are /bin/bash
    S->status = 0; S->pos = 0; S->npos = 0; S->arg0 = SbxArg{(const uint8_t *)"/bin/bash", 9};
    S->pfx = (const uint8_t *)"/bin/bash"; S->npfx = 9; S->cmode = true; S->fdepth = 0; S->lineno = 0;
    S->srcname = 0; S->nsrcname = 0; S->psub = 0; S->psub_i = 0; S->prepped_next = false;
    S->ntmp = 0; S->out0 = C->out->n; S->data0 = C->V->data_used; S->nfd = 0; S->sp0 = sbx_sp();
    S->npst = 0; S->pst_seq = 0; S->simple_seq = 0; S->simple_st = 0; S->tmo_ns = 0; S->trap_exit = 0; S->ntrap_exit = 0;
    S->late = S->said = false; S->dl = 0;
#if defined(SBX_CALL_DEADLINE) && defined(__CUDA_ARCH__)
    S->dl = SBX_CALL_DEADLINE();      // agentd: this tool call's deadline
#endif
    S->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)C->V->data_used * 0x100000001B3ull ^ (uint64_t)C->V->n_ino << 32 ^ (uint64_t)n;
    if (!S->rng) S->rng = 1;
    // the jail's environment (exported), then bash's own variables
    static const char *env[][2] = {{"PWD", SBX_ROOT}, {"HOME", SBX_ROOT}, {"LANG", "C.UTF-8"}, {"TMPDIR", "/tmp"}, {"USER", "agent"},
                                   {"SHLVL", "1"}, {"PATH", "/usr/local/bin:/usr/bin:/bin"}};
    for (unsigned k = 0; k < sizeof(env) / sizeof(env[0]); k++)
        if (!sh_setvar_f(S, (const uint8_t *)env[k][0], sbx_strlen(env[k][0]), (const uint8_t *)env[k][1], sbx_strlen(env[k][1]), SHV_EXPORT)) return SBX_UNSUPPORTED;
    static const char *bv[][2] = {{"HOSTNAME", "agent"}, {"UID", "1000"}, {"EUID", "1000"}, {"OSTYPE", "linux-gnu"},
                                  {"BASH_VERSION", "5.0.17(1)-release"}, {"OPTIND", "1"}};
    for (unsigned k = 0; k < sizeof(bv) / sizeof(bv[0]); k++)
        if (!sh_setvar(S, (const uint8_t *)bv[k][0], sbx_strlen(bv[k][0]), (const uint8_t *)bv[k][1], sbx_strlen(bv[k][1]))) return SBX_UNSUPPORTED;
    if (S->gpu_only && !sh_setvar(S, (const uint8_t *)"SHELL", 5, (const uint8_t *)"/bin/bash", 9)) return SBX_UNSUPPORTED;   // GPU-only: bash is the login shell
    if (S->ncwd) {
        SbxBuf b; b.p = sbx_tmp(A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
        sb_relpath(&b, S->cwd, S->ncwd);
        if (!sh_setvar_f(S, (const uint8_t *)"PWD", 3, b.p, b.n, SHV_EXPORT)) return SBX_UNSUPPORTED;
    }
    ShAst *T = (ShAst *)sbx_alloc(A, sizeof(ShAst));
    if (!T || !sh_parse(S, cmd, n, 0, T)) { if (!S->why) S->why = "syntax"; return SBX_UNSUPPORTED; }
    ShIn *in = (ShIn *)sbx_alloc(A, sizeof(ShIn));
    if (!in) return SBX_UNSUPPORTED;
    in->p = (const uint8_t *)""; in->n = 0; in->pos = 0; in->partial = false;
    ShIO io{in, C->out, C->out};
    ShFrame *F = sh_push(S, F_LIST, T, T->root, io, 0);
    if (!F) return SBX_UNSUPPORTED;
    int st = sh_loop(S, 0);
    if (st == SBX_UNSUPPORTED) return st;
    if (sh_late(S)) {
        if (sh_stopped(S)) sb_s(C->out, "bash: killed: the task was cancelled\n");
        else if (!S->said) sb_s(C->out, "bash: " SH_KILLED_MSG);
        st = 137;
    }
    else st = sh_trap_top(S, st, io);                 // the top-level shell's EXIT trap (sbx_tools2b.h)
    if (st == SBX_UNSUPPORTED) return st;
    if (!sh_flush_all(S)) return SBX_UNSUPPORTED;
    // a mktemp name in the output or in a file written now would differ from the jail's random one
    for (int t = 0; t < (S->gpu_only ? 0 : S->ntmp); t++) {   // GPU-only: no jail to compare with, the name is just random
        const uint8_t *nm = S->tmpnames[t]; uint32_t nn = sbx_strlen((const char *)nm);
        auto has = [&](const uint8_t *d, uint64_t n) { for (uint64_t k = 0; k + nn <= n; k++) if (sbx_eq(d + k, nn, nm, nn)) return true; return false; };
        if (has(C->out->p + S->out0, C->out->n - S->out0)) { S->why = "mktemp name in the output"; return SBX_UNSUPPORTED; }
        SbxVfs *V = C->V;
        for (uint32_t k = 0; k < V->n_ino; k++) {
            const SbxInode &I = V->ino[k];
            if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED || (I.flags & SBX_I_DIR)) continue;
            if (I.data_off >= V->base_data_len + S->data0 && has(sbx_vfs_data(V, (int)k), I.size)) { S->why = "mktemp name in a file"; return SBX_UNSUPPORTED; }
        }
    }
    S->status = st;
    return st;
}
