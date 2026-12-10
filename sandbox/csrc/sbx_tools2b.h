// sbx_tools2b.h - shell parts that need the executor (sbx_sh_run.h): `time`, and the command wrappers
// timeout / env / nohup / nice / command. Included by sbx_sh_exec.h after sbx_sh_run.h.
#pragma once
#ifndef __CUDA_ARCH__
#include <time.h>
#endif

// Wall clock in ns: the GPU's global timer on the device, CLOCK_MONOTONIC on the host build.
SBX_HD static SBX_NOINLINE uint64_t sbx_now_ns() {
#ifdef __CUDA_ARCH__
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

// bash's `time` report on the shell's stderr: TIMEFORMAT's default "\nreal\t%3lR\nuser\t%3lU\nsys\t%3lS", or the
// POSIX form for `time -p`. The pipeline ran on one GPU thread: user time = real time, sys = 0.
SBX_HD static SBX_NOINLINE void sh_time_report(SbxSh *S, ShFrame *F, int mode) {
    uint64_t ns = sbx_now_ns() - F->t0;
    SbxBuf *e = F->io.err;
    if (sh_getvar(S, (const uint8_t *)"TIMEFORMAT", 10)) { S->why = "TIMEFORMAT"; S->unsup = true; return; }
    uint64_t ms = ns / 1000000ull;
    auto put = [&](const char *lab, uint64_t v) {
        if (mode == 2) {
            uint64_t cs = v / 10;                         // %2R: seconds with 2 decimals
            sb_s(e, lab); sb_c(e, ' '); sb_u(e, cs / 100); sb_c(e, '.'); sb_upad(e, cs % 100, 2, '0'); sb_c(e, '\n');
            return;
        }
        sb_s(e, lab); sb_c(e, '\t'); sb_u(e, v / 60000); sb_c(e, 'm'); sb_u(e, (v / 1000) % 60); sb_c(e, '.'); sb_upad(e, v % 1000, 3, '0'); sb_s(e, "s\n");
    };
    if (mode != 2) sb_c(e, '\n');
    put("real", ms); put("user", ms); put("sys", 0);
}

// GNU timeout's DURATION: a number (fraction allowed) with an optional s m h d suffix. false: not one.
SBX_HD static inline bool sh_duration(const SbxArg &a, uint64_t *ns) {
    if (!a.n) return false;
    uint64_t ip = 0, fp = 0, fd = 1; uint32_t i = 0; bool dig = false;
    while (i < a.n && a.p[i] >= '0' && a.p[i] <= '9') { ip = ip * 10 + (a.p[i] - '0'); i++; dig = true; if (ip > 100000000ull) return false; }
    if (i < a.n && a.p[i] == '.') { i++; while (i < a.n && a.p[i] >= '0' && a.p[i] <= '9') { if (fd < 1000000000ull) { fp = fp * 10 + (a.p[i] - '0'); fd *= 10; } i++; dig = true; } }
    if (!dig) return false;
    uint64_t mul = 1;
    if (i < a.n) {
        uint8_t c = a.p[i++];
        mul = c == 's' ? 1 : c == 'm' ? 60 : c == 'h' ? 3600 : c == 'd' ? 86400 : 0;
        if (!mul || i != a.n) return false;
    }
    *ns = (ip * 1000000000ull + fp * 1000000000ull / fd) * mul;
    return true;
}

// Command wrappers that run their operand as a command of this shell (functions, scripts, builtins):
//   timeout [-s SIG] [-k DUR] [--preserve-status] [--foreground] DURATION CMD...  (CMD's budget: S->tmo_ns)
//   env [NAME=VALUE]... CMD...      nohup CMD...      nice [-n N] CMD...      command CMD...
// Returns SBX_T2_NONE when argv is not such a form (sh_command goes on).
SBX_HD static SBX_NOINLINE int sh_wrapper(SbxSh *S, ShFrame *F, ShSim *X) {
    int argc = X->na; SbxArg *av = X->av;
    if (argc < 2) return SBX_T2_NONE;
    const SbxArg &c = av[0];
    auto is = [&](const char *s) { return sbx_eqs(c.p, c.n, s); };
    // the wrappers exec a program: a function or a shell builtin that is no program is "No such file"
    auto noprog = [&](int skip) -> bool {
        if (skip >= argc) return false;
        const SbxArg &t = av[skip];
        if (sh_findfn(S, t.p, t.n)) return true;
        static const char *bi[] = {"cd", "export", "unset", "set", "source", ".", "exit", "return", "break", "continue", "shift",
            "local", "declare", "typeset", "read", "eval", "exec", "let", "alias", "wait", "shopt", "trap", "readonly", "unalias"};
        for (unsigned k = 0; k < sizeof(bi) / sizeof(bi[0]); k++) if (sbx_eqs(t.p, t.n, bi[k])) return true;
        return false;
    };
    auto fail127 = [&](const char *pre, const char *q0, const char *q1, const char *post, int skip) -> int {
        sb_s(F->io.err, pre); sb_s(F->io.err, q0); sb_put(F->io.err, av[skip].p, av[skip].n); sb_s(F->io.err, q1); sb_s(F->io.err, post);
        return 127;
    };
    auto run = [&](int skip) -> int {
        X->av = av + skip; X->na = argc - skip;
        int r = sh_command(S, F, X);
        X->av = av; X->na = argc;
        return r;
    };
    if (is("timeout")) {
        int i = 1;
        while (i < argc && av[i].n > 1 && av[i].p[0] == '-') {
            const SbxArg &o = av[i];
            if (sbx_eqs(o.p, o.n, "-s") || sbx_eqs(o.p, o.n, "-k") || sbx_eqs(o.p, o.n, "--signal") || sbx_eqs(o.p, o.n, "--kill-after")) i += 2;
            else if (sbx_eqs(o.p, o.n, "--preserve-status") || sbx_eqs(o.p, o.n, "--foreground") || sbx_eqs(o.p, o.n, "-v") ||
                     sbx_eqs(o.p, o.n, "--verbose")) i++;
            else if ((o.n > 2 && (o.p[1] == 's' || o.p[1] == 'k')) || (o.n > 9 && sbx_eq(o.p, 9, (const uint8_t *)"--signal=", 9)) ||
                     (o.n > 13 && sbx_eq(o.p, 13, (const uint8_t *)"--kill-after=", 13))) i++;
            else if (sbx_eqs(o.p, o.n, "--")) { i++; break; }
            else return SBX_T2_NONE;
        }
        uint64_t ns;
        if (i + 1 >= argc || !sh_duration(av[i], &ns)) return SBX_T2_NONE;     // sh_run_argv's checks / messages
        if (noprog(i + 1)) return fail127("timeout: failed to run command ", "\xe2\x80\x98", "\xe2\x80\x99", ": No such file or directory\n", i + 1);
        if (ns && sbx_eqs(av[i + 1].p, av[i + 1].n, "sleep") && i + 2 < argc) {      // sleep past the limit: killed (124)
            uint64_t sl = 0, tot = 0; bool ok = true;
            for (int k = i + 2; k < argc; k++) { if (!sh_duration(av[k], &sl)) ok = false; else tot += sl; }
            if (ok && tot >= ns) return 124;
        }
        const uint64_t old = S->tmo_ns;
        if (ns && (!old || ns < old)) S->tmo_ns = ns;
        int r = run(i + 1);
        S->tmo_ns = old;
        return r;
    }
    if (is("nohup")) {
        if (av[1].n && av[1].p[0] == '-') return SBX_T2_NONE;
        if (noprog(1)) return fail127("nohup: failed to run command '", "", "'", ": No such file or directory\n", 1);
        return run(1);
    }
    if (is("nice")) {
        int i = 1;
        if (sbx_eqs(av[1].p, av[1].n, "-n") && argc > 3) i = 3;
        else if (av[1].n > 1 && av[1].p[0] == '-' && av[1].p[1] >= '0' && av[1].p[1] <= '9') i = 2;
        else if (av[1].n && av[1].p[0] == '-') return SBX_T2_NONE;
        if (i >= argc || noprog(i)) return SBX_T2_NONE;
        return run(i);
    }
    if (is("command")) {
        if (av[1].n && av[1].p[0] == '-') return SBX_T2_NONE;           // -v / -V / -p: elsewhere
        if (sh_findfn(S, av[1].p, av[1].n)) { S->why = "command NAME of a function"; return SBX_UNSUPPORTED; }
        return run(1);
    }
    if (is("env")) {
        int i = 1;
        while (i < argc) {
            const SbxArg &a = av[i];
            if (a.n && a.p[0] == '-') return SBX_T2_NONE;               // env -i / -u / ...: declined elsewhere
            uint32_t e = 0; while (e < a.n && a.p[e] != '=') e++;
            if (e >= a.n) break;
            bool name = e > 0 && sh_isname0(a.p[0]);
            for (uint32_t k = 1; k < e; k++) if (!sh_isname(a.p[k])) name = false;
            if (!name) return SBX_T2_NONE;
            i++;
        }
        if (i >= argc) return SBX_T2_NONE;                              // env [NAME=V]... alone prints the environment
        if (noprog(i)) return fail127("env: ", "\xe2\x80\x98", "\xe2\x80\x99", ": No such file or directory\n", i);
        for (int k = 1; k < i; k++) {
            const SbxArg &a = av[k];
            uint32_t e = 0; while (a.p[e] != '=') e++;
            if (sbx_eqs(a.p, e, "PATH") || sbx_eqs(a.p, e, "PWD")) { S->why = "changing PATH / PWD"; return SBX_UNSUPPORTED; }
            if (!sh_save_var(S, F, a.p, e)) return SBX_UNSUPPORTED;
            if (!sh_setvar_f(S, a.p, e, a.p + e + 1, a.n - e - 1, SHV_EXPORT)) return SBX_UNSUPPORTED;
        }
        return run(i);
    }
    return SBX_T2_NONE;
}

// ------------------------------------------------------------------ trap (EXIT; signals never arrive on the GPU)
// trap [--] ACTION SIGNAL...: EXIT / 0 sets the exit trap of the running shell process (the top-level shell or a
// `bash script` child); INT TERM HUP QUIT PIPE USR1 USR2 ALRM CHLD are accepted (no signal reaches a GPU call);
// ERR / DEBUG / RETURN, listing (trap, trap -p) and traps set inside subshells decline.
SBX_HD static SBX_NOINLINE int sh_trap(SbxSh *S, int argc, SbxArg *av, const ShIO &io) {
    (void)io;
    int i = 1;
    if (i < argc && sbx_eqs(av[i].p, av[i].n, "--")) i++;
    if (argc - i < 2) { S->why = "trap listing / reset form"; return SBX_UNSUPPORTED; }
    for (int k = S->nfr - 1; k >= 0; k--) {
        int kd = S->fr[k].kind;
        if (kd == F_SCRIPT) break;
        if (kd == F_SUB || kd == F_STAGE || kd == F_CSUB) { S->why = "trap in a subshell"; return SBX_UNSUPPORTED; }
    }
    const SbxArg act = av[i];
    bool reset = sbx_eqs(act.p, act.n, "-");
    for (int k = i + 1; k < argc; k++) {
        const SbxArg &g = av[k];
        if (sbx_eqs(g.p, g.n, "EXIT") || sbx_eqs(g.p, g.n, "0") || sbx_eqs(g.p, g.n, "SIGEXIT")) {
            if (reset || act.n == 0) { S->trap_exit = 0; S->ntrap_exit = 0; continue; }
            const uint8_t *d = sh_hdup(S, act.p, act.n);
            if (!d) return SBX_UNSUPPORTED;
            S->trap_exit = d; S->ntrap_exit = act.n;
            continue;
        }
        static const char *sig[] = {"INT", "TERM", "HUP", "QUIT", "PIPE", "USR1", "USR2", "ALRM", "CHLD", "SIGINT", "SIGTERM",
                                    "SIGHUP", "SIGQUIT", "SIGPIPE", "2", "15", "1", "3", "13"};
        bool ok = false; for (unsigned q = 0; q < sizeof(sig) / sizeof(sig[0]); q++) if (sbx_eqs(g.p, g.n, sig[q])) ok = true;
        if (!ok) { S->why = "trap ERR / DEBUG / RETURN"; return SBX_UNSUPPORTED; }
    }
    return 0;
}

// F_SCRIPT frame whose body finished: run its EXIT trap (state 3), then pop with the script's status.
// Returns 0 (frame work done), -1 (error), 1 (no trap: the caller pops).
SBX_HD static SBX_NOINLINE int sh_trap_step(SbxSh *S, ShFrame *F) {
    if (F->state == 3) { sh_pop(S, F->st); return 0; }
    if (!S->trap_exit) return 1;
    const uint8_t *t = S->trap_exit; uint32_t n = S->ntrap_exit;
    S->trap_exit = 0; S->ntrap_exit = 0;
    F->st = S->ret; S->status = S->ret; F->state = 3;
    return sh_push_prog(S, F_EVAL, t, n, S->lineno, F->io) ? 0 : -1;
}

// The top-level shell finished with status st: run its EXIT trap. The status stays st unless the trap exits.
SBX_HD static SBX_NOINLINE int sh_trap_top(SbxSh *S, int st, const ShIO &io) {
    if (!S->trap_exit) return st;
    const uint8_t *t = S->trap_exit; uint32_t n = S->ntrap_exit;
    S->trap_exit = 0; S->ntrap_exit = 0;
    S->ctl = 0; S->status = st; S->ret = st;
    if (!sh_push_prog(S, F_EVAL, t, n, S->lineno, io)) return SBX_UNSUPPORTED;
    int st2 = sh_loop(S, 0);
    if (st2 == SBX_UNSUPPORTED) return st2;
    if (S->ctl == CTL_EXIT) { S->ctl = 0; return st2; }
    return st;
}

// mapfile / readarray [-t] [-d DELIM] [-n COUNT] [-s SKIP] [ARRAY]: stdin's lines into ARRAY (default MAPFILE)
SBX_HD static SBX_NOINLINE int sh_mapfile(SbxSh *S, int argc, SbxArg *av, ShIO *io) {
    bool strip = false; uint8_t delim = '\n'; long cnt = 0, skip = 0; int i = 1;
    for (; i < argc && av[i].n > 1 && av[i].p[0] == '-'; i++) {
        const SbxArg &a = av[i];
        for (uint32_t k = 1; k < a.n; k++) {
            uint8_t c = a.p[k];
            if (c == 't') strip = true;
            else if (c == 'd' || c == 'n' || c == 's') {
                SbxArg v;
                if (k + 1 < a.n) v = SbxArg{a.p + k + 1, a.n - k - 1}; else if (i + 1 < argc) v = av[++i]; else { S->why = "mapfile option"; return SBX_UNSUPPORTED; }
                k = a.n;
                if (c == 'd') delim = v.n ? v.p[0] : 0;
                else { long x; if (!sh_num(v, &x) || x < 0) { S->why = "mapfile option"; return SBX_UNSUPPORTED; } if (c == 'n') cnt = x; else skip = x; }
            } else { S->why = "mapfile option"; return SBX_UNSUPPORTED; }
        }
    }
    if (argc - i > 1) { S->why = "mapfile operands"; return SBX_UNSUPPORTED; }
    SbxArg name = i < argc ? av[i] : SbxArg{(const uint8_t *)"MAPFILE", 7};
    if (!io->in) { S->why = "mapfile without input"; return SBX_UNSUPPORTED; }
    ShIn *in = io->in;
    if (in->partial && in->pos < in->n) { S->why = "mapfile after a partial reader"; return SBX_UNSUPPORTED; }
    const uint8_t *d = in->p; uint32_t n = in->n, p = in->pos;
    int cap = 1024; SbxArg *el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * cap); int ne = 0;
    if (!el) return SBX_UNSUPPORTED;
    long line = 0;
    while (p < n && (!cnt || ne < cnt)) {
        uint32_t e = p; while (e < n && d[e] != delim) e++;
        uint32_t end = e < n ? e + 1 : e;
        if (line++ >= skip) {
            if (ne >= cap) {
                SbxArg *nb = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * cap * 2);
                if (!nb || cap > (1 << 20)) { S->why = "mapfile: too many lines"; return SBX_UNSUPPORTED; }
                for (int k = 0; k < ne; k++) nb[k] = el[k];
                el = nb; cap *= 2;
            }
            el[ne++] = SbxArg{d + p, (strip ? e : end) - p};
        }
        p = end;
    }
    in->pos = p;
    for (uint32_t k = 0; k < name.n; k++) if (!sh_isname(name.p[k]) || (k == 0 && !sh_isname0(name.p[k]))) { S->why = "mapfile array name"; return SBX_UNSUPPORTED; }
    if (!sh_arr_set(S, name.p, name.n, el, ne)) { if (!S->why) S->why = "shell heap full"; return SBX_UNSUPPORTED; }
    return 0;
}

// type NAME... from sh_command (kept out of sh_command's frame)
SBX_HD static SBX_NOINLINE int sh_type_cmd(SbxSh *S, int argc, SbxArg *av, SbxBuf *out, SbxBuf *err) {
    SbxIO tio{(const uint8_t *)"", 0, out, err};
    return bi_type(S, argc, av, &tio);
}

// ------------------------------------------------------------------ set -x (bash 5.0 xtrace)
// PS4 "+ ", its '+' repeated once per command substitution level.
SBX_HD static SBX_NOINLINE void sh_xt_pfx(SbxSh *S, SbxBuf *e) {
    int lv = 1;
    for (int k = 0; k < S->nfr; k++) if (S->fr[k].kind == F_CSUB) lv++;
    for (int k = 0; k < lv; k++) sb_c(e, '+');
    sb_c(e, ' ');
}
// One word as xtrace shows it: '' when empty, single-quoted when it holds a shell metacharacter. false: a control
// character (bash would use $'...').
SBX_HD static SBX_NOINLINE bool sh_xt_word(SbxBuf *e, const uint8_t *p, uint32_t n) {
    if (!n) { sb_s(e, "''"); return true; }
    bool meta = false;
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = p[k];
        if ((c < 32 && c != '\t' && c != '\n') || c == 127) return false;
        switch (c) {
        case ' ': case '\t': case '\n': case '\'': case '"': case '\\': case '|': case '&': case ';': case '(': case ')':
        case '<': case '>': case '!': case '{': case '}': case '*': case '[': case '?': case ']': case '^': case '$': case '`':
            meta = true; break;
        case '~': if (k == 0 || p[k - 1] == '=' || p[k - 1] == ':') meta = true; break;
        case '#': if (k == 0) meta = true; break;
        }
    }
    if (!meta) { sb_put(e, p, n); return true; }
    sb_c(e, '\'');
    for (uint32_t k = 0; k < n; k++) { if (p[k] == '\'') sb_s(e, "'\\''"); else sb_c(e, (char)p[k]); }
    sb_c(e, '\'');
    return true;
}
// A simple command after its expansions: the assignments (one line each, with their values), then the words.
SBX_HD static SBX_NOINLINE bool sh_xt_simple(SbxSh *S, ShFrame *F, ShSim *X) {
    const ShNode &x = F->T->nd[F->nd];
    SbxBuf *e = X->xerr ? X->xerr : F->io.err;
    for (int k = 0; k < X->nasg; k++) {
        const ShWord &w = F->T->w[x.w0 + k];
        uint32_t q = 0; while (q < w.n && sh_isname(w.p[q])) q++;
        if (q < w.n && w.p[q] == '+') { S->why = "set -x of +="; return false; }
        sh_xt_pfx(S, e);
        if (w.f & W_ARR) { sb_put(e, w.p, q); sb_s(e, "=("); sb_put(e, w.arr, w.narr); sb_s(e, ")\n"); continue; }
        const ShVar *v = sh_getvar(S, w.p, q);
        sb_put(e, w.p, q); sb_c(e, '=');
        if (v && !sh_xt_word(e, v->val, v->vlen)) { S->why = "set -x of a control character"; return false; }
        sb_c(e, '\n');
    }
    if (!X->na) return true;
    const SbxArg &c = X->av[0];
    bool dbl = sbx_eqs(c.p, c.n, "export") || sbx_eqs(c.p, c.n, "readonly");
    if (sbx_eqs(c.p, c.n, "declare") || sbx_eqs(c.p, c.n, "typeset")) {
        for (int k = 1; k < X->na; k++) for (uint32_t q = 0; q < X->av[k].n; q++) if (X->av[k].p[q] == '=') { S->why = "set -x of declare NAME=VALUE"; return false; }
    }
    sh_xt_pfx(S, e);
    for (int k = 0; k < X->na; k++) {
        if (k) sb_c(e, ' ');
        if (!sh_xt_word(e, X->av[k].p, X->av[k].n)) { S->why = "set -x of a control character"; return false; }
    }
    sb_c(e, '\n');
    if (dbl) for (int k = 1; k < X->na; k++) {      // export / readonly NAME=VALUE: the assignment is traced too
        const SbxArg &a = X->av[k];
        uint32_t q = 0; while (q < a.n && a.p[q] != '=') q++;
        if (q >= a.n) continue;
        sh_xt_pfx(S, e); sb_put(e, a.p, q); sb_c(e, '=');
        if (!sh_xt_word(e, a.p + q + 1, a.n - q - 1)) { S->why = "set -x of a control character"; return false; }
        sb_c(e, '\n');
    }
    return true;
}
SBX_HD static SBX_NOINLINE bool sh_xt_for(SbxSh *S, ShFrame *F, const ShWord &v, const SbxArg *it, int n, bool list) {
    if (!list) { S->why = "set -x of for NAME (no list)"; return false; }
    SbxBuf *e = F->io.err;
    (void)it; (void)n;
    const ShNode &x = F->T->nd[F->nd];
    sh_xt_pfx(S, e); sb_s(e, "for "); sb_put(e, v.p, v.n); sb_s(e, " in");   // bash shows the list as written
    for (int k = 1; k < x.nw; k++) { sb_c(e, ' '); sb_put(e, F->T->w[x.w0 + k].p, F->T->w[x.w0 + k].n); }
    sb_c(e, '\n');
    return true;
}
// [[ ]]: each test as it is evaluated; operands as they expanded ('' when empty)
SBX_HD static SBX_NOINLINE void sh_xt_cond(SbxSh *S, const SbxArg *a, const uint8_t *op, uint32_t nop, const SbxArg *b) {
    SbxBuf *e = S->xerr; if (!e) return;
    sh_xt_pfx(S, e); sb_s(e, "[[ ");
    if (a) { if (a->n) sb_put(e, a->p, a->n); else sb_s(e, "''"); sb_c(e, ' '); }
    sb_put(e, op, nop); sb_c(e, ' ');
    if (b->n) sb_put(e, b->p, b->n); else sb_s(e, "''");
    sb_s(e, " ]]\n");
}

// hash NAME... on a GPU-only system: the GPU's programs are found; others "not found" (status 1)
SBX_HD static SBX_NOINLINE int sh_hash(SbxSh *S, int argc, SbxArg *av, SbxBuf *err) {
    int st = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n && a.p[0] == '-') { S->why = "hash option"; return SBX_UNSUPPORTED; }
        bool prog = false;
        for (unsigned k = 0; sbx_sys_prog_name(k); k++) if (sbx_eqs(a.p, a.n, sbx_sys_prog_name(k))) prog = true;
        if (prog) continue;
        sh_errpfx(S, err); sb_s(err, "hash: "); sb_put(err, a.p, a.n); sb_s(err, ": not found\n"); st = 1;
    }
    return st;
}

// env / printenv on a GPU-only system: the exported variables in the order they were made (then _ for env)
SBX_HD static SBX_NOINLINE int sh_env_print(SbxSh *S, int argc, SbxArg *av, SbxBuf *out, SbxBuf *err) {
    (void)err;
    const bool pe = sbx_eqs(av[0].p, av[0].n, "printenv");
    if (pe && argc > 1) {
        int st = 0;
        for (int i = 1; i < argc; i++) {
            if (av[i].n && av[i].p[0] == '-') { S->why = "printenv option"; return SBX_UNSUPPORTED; }
            const ShVar *v = sh_getvar(S, av[i].p, av[i].n);
            if (!v || !(v->flags & SHV_EXPORT) || (v->flags & SHV_ARRAY)) { st = 1; continue; }
            sb_put(out, v->val, v->vlen); sb_c(out, '\n');
        }
        return st;
    }
    if (argc > 1) { S->why = "env options / assignments without a command"; return SBX_UNSUPPORTED; }
    for (int k = 0; k < S->nvar; k++) {
        const ShVar &v = S->var[k];
        if (!(v.flags & SHV_EXPORT) || (v.flags & SHV_ARRAY)) continue;
        sb_put(out, v.name, v.nlen); sb_c(out, '='); sb_put(out, v.val, v.vlen); sb_c(out, '\n');
    }
    if (!pe) sb_s(out, "_=/usr/bin/env\n");
    else sb_s(out, "_=/usr/bin/printenv\n");
    return 0;
}

// declare / local / typeset NAME=( ... ): the command ran with NAME= (declared, local); now the array literal
SBX_HD static SBX_NOINLINE bool sh_decl_arrays(SbxSh *S, ShFrame *F, ShSim *X) {
    const ShNode &x = F->T->nd[F->nd];
    for (int k = X->nasg; k < x.nw; k++) {
        const ShWord &w = F->T->w[x.w0 + k];
        if (!(w.f & W_ARR)) continue;
        if (w.n >= 2 && w.p[w.n - 2] == '+') { S->why = "declare NAME+=( ... )"; return false; }
        const uint8_t *c = X->av[0].p; uint32_t cn = X->av[0].n;
        if (sbx_eqs(c, cn, "readonly") || sbx_eqs(c, cn, "export")) { S->why = "readonly / export of an array"; return false; }
        for (int q = 1; q < X->na; q++) if (X->av[q].n > 1 && X->av[q].p[0] == '-') {
            for (uint32_t z = 1; z < X->av[q].n; z++) if (X->av[q].p[z] != 'a') { S->why = "declare option with an array literal"; return false; }
        }
        if (!sh_assign_word(S, w, 0, false, F)) { if (!S->why) S->why = "array literal"; return false; }
    }
    return true;
}
