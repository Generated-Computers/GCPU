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

// sh_wrapper's helpers (out of line: sh_wrapper is on the shell's call chain)
SBX_HD static SBX_NOINLINE bool sh_wr_noprog(SbxSh *S, int argc, SbxArg *av, int skip) {
    // the wrappers exec a program: a function or a shell builtin that is no program is "No such file"
    if (skip >= argc) return false;
    const SbxArg &t = av[skip];
    for (int k = 0; k < S->nfn; k++) if (sbx_eq(S->fn[k].name, S->fn[k].nlen, t.p, t.n)) return true;
    static const char *bi[] = {"cd", "export", "unset", "set", "source", ".", "exit", "return", "break", "continue", "shift",
        "local", "declare", "typeset", "read", "eval", "exec", "let", "alias", "wait", "shopt", "trap", "readonly", "unalias"};
    for (unsigned k = 0; k < sizeof(bi) / sizeof(bi[0]); k++) if (sbx_eqs(t.p, t.n, bi[k])) return true;
    return false;
}
SBX_HD static SBX_NOINLINE int sh_wr_fail(SbxBuf *e, const char *pre, const char *q0, const char *q1, const char *post, const SbxArg &a) {
    sb_s(e, pre); sb_s(e, q0); sb_put(e, a.p, a.n); sb_s(e, q1); sb_s(e, post);
    return 127;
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
    auto noprog = [&](int skip) -> bool { return sh_wr_noprog(S, argc, av, skip); };
    auto fail127 = [&](const char *pre, const char *q0, const char *q1, const char *post, int skip) -> int { return sh_wr_fail(F->io.err, pre, q0, q1, post, av[skip]); };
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
    if (is("exec")) {                 // exec CMD: CMD replaces the shell (its status ends it)
        if (av[1].n && av[1].p[0] == '-') return SBX_T2_NONE;
        if (noprog(1)) return SBX_T2_NONE;
        int r = run(1);
        if (r == SH_PUSHED) { S->why = "exec of a script or function"; return SBX_UNSUPPORTED; }
        if (r == SBX_UNSUPPORTED) return r;
        S->ctl = CTL_EXIT; S->ctl_st = r & 255;
        return r;
    }
    if (is("ifne")) {
        int i = 1; bool neg = false;
        if (i < argc && sbx_eqs(av[i].p, av[i].n, "-n")) { neg = true; i++; }
        if (i >= argc) return SBX_T2_NONE;
        bool has_in = F->io.in && F->io.in->pos < F->io.in->n;
        if (has_in == neg) return 0;
        return run(i);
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
// An array literal as bash's trace shows it: its words as written, one space apart
SBX_HD static SBX_NOINLINE bool sh_xt_arrlit(SbxBuf *e, const uint8_t *p, uint32_t n) {
    uint32_t i = 0; bool first = true;
    for (;;) {
        while (i < n && (p[i] == ' ' || p[i] == '\t' || p[i] == '\n')) i++;
        if (i >= n) return true;
        if (p[i] == '#') return false;
        uint32_t st = i; uint8_t q = 0;
        while (i < n) {
            uint8_t c = p[i];
            if (q) { if (c == '\\' && q == '"' && i + 1 < n) { i += 2; continue; } if (c == q) q = 0; i++; continue; }
            if (c == '\\' && i + 1 < n) { i += 2; continue; }
            if (c == '\'' || c == '"') { q = c; i++; continue; }
            if (c == ' ' || c == '\t' || c == '\n') break;
            i++;
        }
        if (!first) sb_c(e, ' ');
        sb_put(e, p + st, i - st); first = false;
    }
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
    // declare / local / typeset NAME=( ... ): bash traces "NAME=( ... )" (as written) first, then the command with NAME
    bool arrs = false;
    for (int k = X->nasg; k < x.nw; k++) if (F->T->w[x.w0 + k].f & W_ARR) arrs = true;
    if (arrs) {
        if (X->na != x.nw - X->nasg) { S->why = "set -x of declare with an array literal"; return false; }
        for (int k = 1; k < X->na; k++) {
            const ShWord &w = F->T->w[x.w0 + X->nasg + k];
            if (!(w.f & W_ARR)) continue;
            sh_xt_pfx(S, e); sb_put(e, w.p, w.n); sb_c(e, '(');
            if (!sh_xt_arrlit(e, w.arr, w.narr)) { S->why = "set -x of an array literal with a comment"; return false; }
            sb_s(e, ")\n");
        }
    }
    sh_xt_pfx(S, e);
    for (int k = 0; k < X->na; k++) {
        if (k) sb_c(e, ' ');
        const SbxArg &a = X->av[k];
        bool arr = arrs && k && (F->T->w[x.w0 + X->nasg + k].f & W_ARR);
        if (!sh_xt_word(e, a.p, arr && a.n && a.p[a.n - 1] == '=' ? a.n - 1 : a.n)) { S->why = "set -x of a control character"; return false; }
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
SBX_HD SBX_EXT SBX_NOINLINE void sh_xt_cond(SbxSh *S, const SbxArg *a, const uint8_t *op, uint32_t nop, const SbxArg *b, bool neg) {
    SbxBuf *e = S->xerr; if (!e) return;
    sh_xt_pfx(S, e); sb_s(e, neg ? "[[ ! " : "[[ ");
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
            if (!v || !(v->flags & SHV_EXPORT) || (v->flags & SHV_ANY_ARR)) { st = 1; continue; }
            sb_put(out, v->val, v->vlen); sb_c(out, '\n');
        }
        return st;
    }
    // env NAME=VALUE...: the environment with these set (existing names keep their place, new ones follow)
    for (int i = 1; i < argc; i++) {
        uint32_t e = 0; while (e < av[i].n && av[i].p[e] != '=') e++;
        if (e == 0 || e >= av[i].n || av[i].p[0] == '-') { S->why = "env options without a command"; return SBX_UNSUPPORTED; }
    }
    auto override = [&](const uint8_t *nm, uint32_t nn, const SbxArg **val) -> bool {
        bool hit = false;
        for (int i = 1; i < argc; i++) { uint32_t e = 0; while (av[i].p[e] != '=') e++; if (sbx_eq(av[i].p, e, nm, nn)) { *val = &av[i]; hit = true; } }
        return hit;
    };
    for (int k = 0; k < S->nvar; k++) {
        const ShVar &v = S->var[k];
        if (!(v.flags & SHV_EXPORT) || (v.flags & SHV_ANY_ARR)) continue;
        const SbxArg *ov = 0;
        if (override(v.name, v.nlen, &ov)) { sb_put(out, ov->p, ov->n); sb_c(out, '\n'); continue; }
        sb_put(out, v.name, v.nlen); sb_c(out, '='); sb_put(out, v.val, v.vlen); sb_c(out, '\n');
    }
    for (int i = 1; i < argc; i++) {
        uint32_t e = 0; while (av[i].p[e] != '=') e++;
        const ShVar *x = sh_getvar(S, av[i].p, e);
        if (x && (x->flags & SHV_EXPORT) && !(x->flags & SHV_ANY_ARR)) continue;
        bool later = false; for (int j = i + 1; j < argc; j++) { uint32_t f = 0; while (av[j].p[f] != '=') f++; if (sbx_eq(av[j].p, f, av[i].p, e)) later = true; }
        if (later) continue;
        sb_put(out, av[i].p, av[i].n); sb_c(out, '\n');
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
            for (uint32_t z = 1; z < X->av[q].n; z++) if (X->av[q].p[z] != 'a' && X->av[q].p[z] != 'A') { S->why = "declare option with an array literal"; return false; }
        }
        if (!sh_assign_word(S, w, 0, false, F)) { if (!S->why) S->why = "array literal"; return false; }
    }
    return true;
}

// ------------------------------------------------------------------ date (GPU-only: UTC from the GPU's global timer)
SBX_HD static SBX_NOINLINE uint64_t sbx_wall_s() {
#ifdef __CUDA_ARCH__
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t / 1000000000ull;   // ns since the Unix epoch
#else
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return (uint64_t)ts.tv_sec;
#endif
}
SBX_HD static SBX_NOINLINE void sh_date_fmt(SbxBuf *o, uint64_t t, const uint8_t *f, uint32_t n) {
    static const char *wd[] = {"Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"};
    static const char *mo[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    int64_t days = (int64_t)(t / 86400); uint64_t sod = t % 86400;
    int64_t z = days + 719468, era = z / 146097; uint64_t doe = (uint64_t)(z - era * 146097);
    uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; int64_t y = (int64_t)yoe + era * 400;
    uint64_t doy0 = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy0 + 2) / 153, dd = doy0 - (153 * mp + 2) / 5 + 1, mm = mp < 10 ? mp + 3 : mp - 9;
    if (mm <= 2) y++;
    // day of the year (1-based)
    static const int cum[] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    uint64_t yday = cum[mm - 1] + dd + (leap && mm > 2 ? 1 : 0);
    uint64_t H = sod / 3600, M = (sod / 60) % 60, Sx = sod % 60;
    for (uint32_t k = 0; k < n; k++) {
        if (f[k] != '%' || k + 1 >= n) { sb_c(o, (char)f[k]); continue; }
        switch (f[++k]) {
        case 'Y': sb_u(o, (uint64_t)y); break;
        case 'y': sb_upad(o, (uint64_t)(y % 100), 2, '0'); break;
        case 'm': sb_upad(o, mm, 2, '0'); break;
        case 'd': sb_upad(o, dd, 2, '0'); break;
        case 'e': sb_upad(o, dd, 2, ' '); break;
        case 'H': sb_upad(o, H, 2, '0'); break;
        case 'M': sb_upad(o, M, 2, '0'); break;
        case 'S': sb_upad(o, Sx, 2, '0'); break;
        case 's': sb_u(o, t); break;
        case 'F': sb_u(o, (uint64_t)y); sb_c(o, '-'); sb_upad(o, mm, 2, '0'); sb_c(o, '-'); sb_upad(o, dd, 2, '0'); break;
        case 'T': sb_upad(o, H, 2, '0'); sb_c(o, ':'); sb_upad(o, M, 2, '0'); sb_c(o, ':'); sb_upad(o, Sx, 2, '0'); break;
        case 'D': sb_upad(o, mm, 2, '0'); sb_c(o, '/'); sb_upad(o, dd, 2, '0'); sb_c(o, '/'); sb_upad(o, (uint64_t)(y % 100), 2, '0'); break;
        case 'R': sb_upad(o, H, 2, '0'); sb_c(o, ':'); sb_upad(o, M, 2, '0'); break;
        case 'a': sb_s(o, wd[days % 7]); break;
        case 'b': case 'h': sb_s(o, mo[mm - 1]); break;
        case 'j': sb_upad(o, yday, 3, '0'); break;
        case 'Z': sb_s(o, "UTC"); break;
        case 'z': sb_s(o, "+0000"); break;
        case 'N': sb_s(o, "000000000"); break;
        case 'u': sb_u(o, (uint64_t)((days + 3) % 7 + 1)); break;
        case 'n': sb_c(o, '\n'); break;
        case 't': sb_c(o, '\t'); break;
        case '%': sb_c(o, '%'); break;
        default: sb_c(o, '%'); sb_c(o, (char)f[k]); break;
        }
    }
}
SBX_HD static SBX_NOINLINE int sh_date(SbxSh *S, int argc, SbxArg *av, SbxBuf *out) {
    uint64_t t = sbx_wall_s();
    const uint8_t *fmt = (const uint8_t *)"%a %b %e %H:%M:%S %Z %Y"; uint32_t nf = 23;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n && a.p[0] == '+') { fmt = a.p + 1; nf = a.n - 1; continue; }
        if (sbx_eqs(a.p, a.n, "-u") || sbx_eqs(a.p, a.n, "--utc") || sbx_eqs(a.p, a.n, "-U")) continue;
        if (sbx_eqs(a.p, a.n, "-I") || sbx_eqs(a.p, a.n, "--iso-8601") || sbx_eqs(a.p, a.n, "-Idate")) { fmt = (const uint8_t *)"%F"; nf = 2; continue; }
        if (sbx_eqs(a.p, a.n, "-Iseconds") || sbx_eqs(a.p, a.n, "--iso-8601=seconds")) { fmt = (const uint8_t *)"%FT%T+00:00"; nf = 11; continue; }
        if (sbx_eqs(a.p, a.n, "-R") || sbx_eqs(a.p, a.n, "--rfc-email")) { fmt = (const uint8_t *)"%a, %d %b %Y %T %z"; nf = 18; continue; }
        if ((sbx_eqs(a.p, a.n, "-d") || sbx_eqs(a.p, a.n, "--date")) && i + 1 < argc) {
            const SbxArg &v = av[++i];
            // @EPOCH, YYYY-MM-DD, YYYY-MM-DD HH:MM[:SS] (UTC)
            if (v.n > 1 && v.p[0] == '@') { long e; if (!sh_num(SbxArg{v.p + 1, v.n - 1}, &e) || e < 0) { S->why = "date -d form"; return SBX_UNSUPPORTED; } t = (uint64_t)e; continue; }
            uint32_t k = 0; long Y = 0, Mo = 0, D = 0, h = 0, mi = 0, se = 0;
            auto num = [&](uint32_t w, long *x) -> bool { if (k + w > v.n) return false; long r = 0; for (uint32_t z = 0; z < w; z++) { if (v.p[k + z] < '0' || v.p[k + z] > '9') return false; r = r * 10 + (v.p[k + z] - '0'); } *x = r; k += w; return true; };
            bool ok = num(4, &Y) && k < v.n && v.p[k++] == '-' && num(2, &Mo) && k < v.n && v.p[k++] == '-' && num(2, &D);
            if (ok && k < v.n) { ok = (v.p[k] == ' ' || v.p[k] == 'T') && (++k, num(2, &h)) && k < v.n && v.p[k++] == ':' && num(2, &mi); if (ok && k < v.n) ok = v.p[k++] == ':' && num(2, &se); }
            if (!ok || k != v.n || Mo < 1 || Mo > 12 || D < 1 || D > 31 || h > 23 || mi > 59 || se > 60 || Y < 1970) { S->why = "date -d form"; return SBX_UNSUPPORTED; }
            int64_t yy = Y - (Mo <= 2); int64_t era = yy / 400; int64_t yoe = yy - era * 400;
            int64_t doy = (153 * (Mo + (Mo > 2 ? -3 : 9)) + 2) / 5 + D - 1; int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            t = (uint64_t)((era * 146097 + doe - 719468) * 86400 + h * 3600 + mi * 60 + se);
            continue;
        }
        S->why = "date option"; return SBX_UNSUPPORTED;
    }
    sh_date_fmt(out, t, fmt, nf); sb_c(out, '\n');
    return 0;
}

// ------------------------------------------------------------------ mktemp (GNU coreutils 8.x)
// [-d] [-q] [-u] [-p DIR | --tmpdir[=DIR]] [-t] [--suffix=S] [TEMPLATE]: a fresh random name (letters and digits like
// the jail's). With a jail to compare with, the name must stay in /tmp and out of the output (sh_run's final check);
// GPU-only, the name is just random and the file may go anywhere in the workspace.
SBX_HD static SBX_NOINLINE int sh_mktemp(SbxSh *S, int argc, SbxArg *av, SbxBuf *out, SbxBuf *err) {
    bool dir = false, quiet = false, dry = false, topt = false, tmpdir = false, opts = true;
    const uint8_t *pdir = 0; uint32_t npdir = 0; const uint8_t *suf = 0; uint32_t nsuf = 0; bool hsuf = false;
    SbxArg tmpl{(const uint8_t *)"tmp.XXXXXXXXXX", 14}; int nt = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (opts && a.n >= 2 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
            if (a.p[1] == '-') {
                if (sbx_eqs(a.p, a.n, "--directory")) dir = true;
                else if (sbx_eqs(a.p, a.n, "--quiet")) quiet = true;
                else if (sbx_eqs(a.p, a.n, "--dry-run")) dry = true;
                else if (sbx_eqs(a.p, a.n, "--tmpdir")) tmpdir = true;
                else if (a.n > 9 && sbx_eq(a.p, 9, (const uint8_t *)"--tmpdir=", 9)) { tmpdir = true; pdir = a.p + 9; npdir = a.n - 9; }
                else if (a.n >= 9 && sbx_eq(a.p, 9, (const uint8_t *)"--suffix=", 9)) { suf = a.p + 9; nsuf = a.n - 9; hsuf = true; }
                else if (sbx_eqs(a.p, a.n, "--suffix") && i + 1 < argc) { suf = av[i + 1].p; nsuf = av[i + 1].n; hsuf = true; i++; }
                else { S->why = "mktemp option"; return SBX_UNSUPPORTED; }
                continue;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'd') dir = true; else if (c == 'q') quiet = true; else if (c == 'u') dry = true; else if (c == 't') topt = true;
                else if (c == 'p') {
                    tmpdir = true;
                    if (k + 1 < a.n) { pdir = a.p + k + 1; npdir = a.n - k - 1; }
                    else if (i + 1 < argc) { pdir = av[i + 1].p; npdir = av[i + 1].n; i++; }
                    else { S->why = "mktemp -p without a directory"; return SBX_UNSUPPORTED; }
                    break;
                } else { S->why = "mktemp option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (nt++) { sb_s(err, "mktemp: too many templates\nTry 'mktemp --help' for more information.\n"); return 1; }
        tmpl = a;
    }
    if (!nt) tmpdir = true;                                  // no template: tmp.XXXXXXXXXX in the temporary directory
    if (hsuf) {
        for (uint32_t k = 0; k < nsuf; k++) if (suf[k] == '/') { S->why = "mktemp suffix with a slash"; return SBX_UNSUPPORTED; }
        if (!tmpl.n || tmpl.p[tmpl.n - 1] != 'X') {
            sb_s(err, "mktemp: with --suffix, template \xe2\x80\x98"); sb_put(err, tmpl.p, tmpl.n); sb_s(err, "\xe2\x80\x99 must end in X\n"); return 1;
        }
    }
    // the directory: -t: $TMPDIR, else -p DIR, else /tmp; -p DIR / --tmpdir: DIR, else $TMPDIR, else /tmp
    const uint8_t *dd = 0; uint32_t ndd = 0;
    if (topt || tmpdir) {
        const ShVar *tv = sh_getvar(S, (const uint8_t *)"TMPDIR", 6);
        bool env = tv && !(tv->flags & SHV_ANY_ARR) && tv->vlen;
        if (topt) { if (env) { dd = tv->val; ndd = tv->vlen; } else if (npdir) { dd = pdir; ndd = npdir; } }
        else { if (npdir) { dd = pdir; ndd = npdir; } else if (env) { dd = tv->val; ndd = tv->vlen; } }
        if (!dd) { dd = (const uint8_t *)"/tmp"; ndd = 4; }
        bool sl = false; for (uint32_t k = 0; k < tmpl.n; k++) if (tmpl.p[k] == '/') sl = true;
        if (topt && sl) {
            sb_s(err, "mktemp: invalid template, \xe2\x80\x98"); sb_put(err, tmpl.p, tmpl.n); sb_s(err, "\xe2\x80\x99, contains directory separator\n"); return 1;
        }
        if (!topt && tmpl.n && tmpl.p[0] == '/') {
            sb_s(err, "mktemp: invalid template, \xe2\x80\x98"); sb_put(err, tmpl.p, tmpl.n); sb_s(err, "\xe2\x80\x99; with --tmpdir, it may not be absolute\n"); return 1;
        }
    }
    uint8_t *path = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t np = 0;
    if (ndd + tmpl.n + nsuf + 2 >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
    if (dd) { for (uint32_t k = 0; k < ndd; k++) path[np++] = dd[k]; if (path[np - 1] != '/') path[np++] = '/'; }
    for (uint32_t k = 0; k < tmpl.n; k++) path[np++] = tmpl.p[k];
    for (uint32_t k = 0; k < nsuf; k++) path[np++] = suf[k];
    // the X's: the last run of them (before --suffix, or before the text after the last X)
    uint32_t xe = np - nsuf;
    if (!hsuf) { while (xe > np - tmpl.n && path[xe - 1] != 'X') xe--; }
    uint32_t nx = 0; while (nx < xe && path[xe - 1 - nx] == 'X') nx++;
    if (nx < 3) { sb_s(err, "mktemp: too few X's in template \xe2\x80\x98"); sb_put(err, tmpl.p, tmpl.n); sb_put(err, suf, nsuf); sb_s(err, "\xe2\x80\x99\n"); return 1; }
    if (nx > 64) { S->why = "mktemp template"; return SBX_UNSUPPORTED; }
    if (!S->gpu_only && (S->ntmp >= 4 || nx > 23)) { S->why = "mktemp template"; return SBX_UNSUPPORTED; }
    static const char al[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    for (int tries = 0; tries < 16; tries++) {
        for (uint32_t k = 0; k < nx; k++) {
            S->rng ^= S->rng << 13; S->rng ^= S->rng >> 7; S->rng ^= S->rng << 17;
            path[xe - nx + k] = (uint8_t)al[S->rng % 62];
        }
        int r = sbx_path_norm(S->cwd, S->ncwd, path, np, rel);
        if (r <= 0) { S->why = "mktemp outside the workspace and /tmp"; return SBX_UNSUPPORTED; }
        if (!S->gpu_only && rel[0] != SBX_TMP_MARK) { S->why = "mktemp outside /tmp"; return SBX_UNSUPPORTED; }
        if (sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) >= 0) continue;
        uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
        if (pl > 0) {
            int pd = sbx_vfs_lookup(S->C->V, rel, pl - 1);
            if (pd == -1 && S->gpu_only) {
                // the template (its X's as given)
                for (uint32_t k = 0; k < nx; k++) path[xe - nx + k] = 'X';
                if (!quiet) { sb_s(err, dir ? "mktemp: failed to create directory via template \xe2\x80\x98" : "mktemp: failed to create file via template \xe2\x80\x98");
                              sb_put(err, path, np); sb_s(err, "\xe2\x80\x99: No such file or directory\n"); }
                return 1;
            }
            if (pd < 0 || !(S->C->V->ino[pd].flags & SBX_I_DIR)) { S->why = "mktemp in a missing directory"; return SBX_UNSUPPORTED; }
        }
        if (!dry) {
            int ix;
            if (dir) ix = sbx_vfs_get(S->C->V, rel, (uint32_t)r, true);
            else ix = sbx_vfs_write(S->C->V, rel, (uint32_t)r, (const uint8_t *)"", 0);
            if (ix < 0) { S->why = "workspace full"; return SBX_UNSUPPORTED; }
            S->C->V->ino[ix].mode = dir ? 0700 : 0600;
        }
        if (!S->gpu_only) {
            for (uint32_t k = 0; k < nx; k++) S->tmpnames[S->ntmp][k] = path[xe - nx + k];
            S->tmpnames[S->ntmp][nx] = 0; S->ntmp++;
        }
        sb_put(out, path, np); sb_c(out, '\n');
        return 0;
    }
    S->why = "mktemp collisions"; return SBX_UNSUPPORTED;
}

// Run `sh -c CMD [arg0 [args...]]` as a child shell (used by xargs, find -exec, timeout).
SBX_HD static SBX_NOINLINE int bi_subsh_c(SbxSh *P, int argc, SbxArg *av, SbxIO *io) {
    if (argc < 3 || !sbx_eqs(av[1].p, av[1].n, "-c")) { P->why = "subshell form"; return SBX_UNSUPPORTED; }
#ifdef __CUDA_ARCH__
    {
        uint32_t room = P->stack_room ? P->stack_room : (uint32_t)SBX_SH_STACK;
        uintptr_t used = P->sp0 > sbx_sp() ? P->sp0 - sbx_sp() : 0;
        if (used + 1600 > room) { P->why = "subshell nested too deep for GPU stack"; return SBX_UNSUPPORTED; }
    }
#endif
    if (!sh_flush_all(P)) return SBX_UNSUPPORTED;
    SbxCtx *C = P->C; SbxArena *A = C->A;
    const uint64_t mark = A->n;
    SbxSh *S = (SbxSh *)sbx_alloc(A, sizeof(SbxSh));
    if (!S) { P->why = "out of memory"; return SBX_UNSUPPORTED; }
    for (uint32_t b = 0; b < sizeof(SbxSh); b++) ((uint8_t *)S)[b] = 0;
    S->C = C; S->gpu_only = P->gpu_only; S->stack_room = P->stack_room; S->sp0 = P->sp0; S->net = P->net;
    for (uint32_t k = 0; k < P->ncwd; k++) S->cwd[k] = P->cwd[k];
    S->ncwd = P->ncwd;
    S->heap = (uint8_t *)sbx_alloc(A, SH_HEAP); S->heap_n = 0; S->heap_cap = SH_HEAP;
    S->var = (ShVar *)sbx_alloc(A, sizeof(ShVar) * SH_MAXVAR);
    S->fn = (ShFunc *)sbx_alloc(A, sizeof(ShFunc) * SH_MAXFUNC);
    S->fr = (ShFrame *)sbx_alloc(A, sizeof(ShFrame) * SH_MAXFR);
    if (!S->heap || !S->var || !S->fn || !S->fr) { P->why = "out of memory"; A->n = mark; return SBX_UNSUPPORTED; }
    static uint8_t nullbyte[1];
    S->nullb.p = nullbyte; S->nullb.n = 0; S->nullb.cap = 0; S->nullb.trunc = 0;
    S->arg0 = argc >= 4 ? av[3] : av[0];
    S->pfx = S->arg0.p; S->npfx = S->arg0.n; S->cmode = true;
    S->out0 = C->out->n; S->data0 = C->V->data_used;
    S->rng = P->rng ^ 0x5bd1e995u ^ (uint64_t)av[2].n; if (!S->rng) S->rng = 1;
    bool ok = true;
    for (int k = 0; k < P->nvar && ok; k++) {
        if ((P->var[k].flags & SHV_EXPORT) && !(P->var[k].flags & SHV_ANY_ARR))
            ok = sh_setvar_f(S, P->var[k].name, P->var[k].nlen, P->var[k].val, P->var[k].vlen, SHV_EXPORT);
    }
    if (ok && argc > 4) {
        S->npos = argc - 4;
        S->pos = (SbxArg *)sbx_alloc(A, sizeof(SbxArg) * S->npos);
        if (!S->pos) ok = false;
        else for (int k = 0; k < S->npos; k++) S->pos[k] = av[4 + k];
    }
    ShAst *T = ok ? (ShAst *)sbx_alloc(A, sizeof(ShAst)) : 0;
    ShIn *in = ok ? (ShIn *)sbx_alloc(A, sizeof(ShIn)) : 0;
    int st = SBX_UNSUPPORTED;
    if (ok && T && in && sh_parse(S, av[2].p, av[2].n, 0, T)) {
        in->p = io->in ? io->in : (const uint8_t *)""; in->n = io->nin; in->pos = 0; in->partial = false;
        ShIO sio{in, io->out, io->err};
        if (sh_push(S, F_LIST, T, T->root, sio, 0)) {
            st = sh_loop(S, 0);
            if (st != SBX_UNSUPPORTED) st = sh_trap_top(S, st, sio);
            if (st != SBX_UNSUPPORTED && !sh_flush_all(S)) st = SBX_UNSUPPORTED;
        }
        if (in->pos > 0) io->took = 1;
    }
    if (st == SBX_UNSUPPORTED) { if (!P->why) P->why = S->why ? S->why : "subshell"; if (!P->why_arg.p) P->why_arg = S->why_arg; }
    A->n = mark;
    return st;
}
