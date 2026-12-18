// sbx_sh_exec.h - the rest of the GPU shell's builtins and the executor (see sbx_sh.h).
#pragma once
#include "sbx_sh.h"
#include "sbx_bin.h"
#include "sbx_versions.h"
#ifdef SBX_RDC
SBX_HD int bi_awk(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
SBX_HD int bi_jq(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
SBX_HD int bi_git(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
#else
#include "sbx_awk.h"
#include "sbx_jq.h"
#include "sbx_git.h"      // git on the GPU (bi_git)
#endif
#include "sbx_tools2.h"   // sed, stat, file, gzip / tar, comm, paste, ... (sbx_tools2_run)

// ------------------------------------------------------------------ VFS transaction (rollback on UNSUPPORTED)
struct SbxMark { SbxInode *saved; uint32_t n_ino, paths_used, clock, root_head; uint64_t data_used, data_live; };
SBX_HD static inline bool sbx_vfs_mark(SbxVfs *V, SbxArena *A, SbxMark *M) {
    M->saved = (SbxInode *)sbx_alloc(A, sizeof(SbxInode) * (V->n_ino + 1));
    if (!M->saved) return false;
    for (uint32_t k = 0; k < V->n_ino; k++) M->saved[k] = V->ino[k];
    M->n_ino = V->n_ino; M->paths_used = V->paths_used; M->clock = V->clock; M->root_head = V->root_head;
    M->data_used = V->data_used; M->data_live = V->data_live;
    return true;
}
// Entries added after the mark sit in slots that were empty at mark time, so clearing them restores every
// older probe chain exactly.
SBX_HD static inline void sbx_vfs_rollback(SbxVfs *V, const SbxMark *M) {
    for (uint32_t h = 0; h < V->hcap; h++) if (V->htab[h] > M->n_ino) V->htab[h] = 0;
    for (uint32_t k = 0; k < M->n_ino; k++) V->ino[k] = M->saved[k];
    V->n_ino = M->n_ino; V->paths_used = M->paths_used; V->clock = M->clock; V->root_head = M->root_head;
    V->data_used = M->data_used; V->data_live = M->data_live; V->err = 0;
    V->ws_nonce = 0;                                 // (the clock went back: python3's copy may be of other contents)
}

// ------------------------------------------------------------------ grep / rg
SBX_HD SBX_EXT SBX_NOINLINE int bi_grep(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool rg) {
    bool num = rg ? false : false, icase = false, inv = false, cnt = false, list = false, listn = false, only = false;
    bool word = false, xline = false, rec = rg, noname = false, withname = false, ext = rg, fixed = false, quiet = false;
    bool perl = false;
    int after = 0, before = 0; long maxc = -1;
    const uint8_t *pat = 0; uint32_t npat = 0; int npats = 0;
    const uint8_t *inc[8]; uint32_t ninc[8]; int ni = 0;
    const uint8_t *exc[8]; uint32_t nexc[8]; int ne = 0;
    const uint8_t *exd[8]; uint32_t nexd[8]; int nd = 0;
    int files[64], nf = 0;
    bool opts_done = false;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!opts_done && a.n >= 2 && a.p[0] == '-' && a.p[1] == '-') {
            if (a.n == 2) { opts_done = true; continue; }
            const uint8_t *o = a.p + 2; uint32_t on = a.n - 2;
            uint32_t eq = 0; while (eq < on && o[eq] != '=') eq++;
            const uint8_t *val = eq < on ? o + eq + 1 : 0; uint32_t vn = eq < on ? on - eq - 1 : 0;
            auto is = [&](const char *s) { return sbx_eq(o, eq, (const uint8_t *)s, sbx_strlen(s)); };
            if (is("include") || is("glob") || is("iglob")) {
                if (!val && i + 1 < argc) { val = av[i + 1].p; vn = av[i + 1].n; i++; }
                if (!val || ni >= 8) return SBX_UNSUPPORTED;
                if (vn && val[0] == '!') { if (ne >= 8) return SBX_UNSUPPORTED; exc[ne] = val + 1; nexc[ne++] = vn - 1; }
                else { inc[ni] = val; ninc[ni++] = vn; }
            } else if (is("exclude")) { if (!val || ne >= 8) return SBX_UNSUPPORTED; exc[ne] = val; nexc[ne++] = vn; }
            else if (is("exclude-dir")) {
                if (!val && i + 1 < argc) { val = av[i + 1].p; vn = av[i + 1].n; i++; }
                if (!val || nd >= 8 || rg) return SBX_UNSUPPORTED;
                exd[nd] = val; nexd[nd++] = vn;
            }
            else if (is("binary-files")) { if (!val || !(sbx_eqs(val, vn, "without-match") || sbx_eqs(val, vn, "binary"))) return SBX_UNSUPPORTED; }
            else if (is("invert-match")) inv = true;
            else if (is("only-matching")) only = true;
            else if (is("word-regexp")) word = true;
            else if (is("line-regexp")) xline = true;
            else if (is("quiet") || is("silent")) quiet = true;
            else if (is("extended-regexp")) ext = true;
            else if (is("recursive")) rec = true;
            else if (is("files-without-match")) listn = true;
            else if (is("color") || is("colour") || is("no-messages")) {}
            else if (is("line-number")) num = true;
            else if (is("ignore-case")) icase = true;
            else if (is("count")) cnt = true;
            else if (is("files-with-matches")) list = true;
            else if (is("no-heading") || is("with-filename")) withname = true;
            else if (is("no-filename")) noname = true;
            else if (is("fixed-strings")) fixed = true;
            else return SBX_UNSUPPORTED;
            continue;
        }
        if (!opts_done && a.n >= 2 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                long *tgt = 0; int *ti = 0;
                switch (c) {
                case 'n': num = true; break; case 'i': icase = true; break; case 'v': inv = true; break;
                case 'c': cnt = true; break; case 'l': list = true; break; case 'L': listn = true; break;
                case 'o': only = true; break; case 'w': word = true; break; case 'x': xline = true; break;
                case 'r': case 'R': rec = true; break; case 'h': noname = true; break; case 'H': withname = true; break;
                case 'E': ext = true; break; case 'F': fixed = true; break; case 'G': ext = false; break; case 'P': ext = true; perl = true; break;
                case 'q': quiet = true; break; case 's': case 'I': case 'a': break;
                case 'N': num = false; break;
                case 'e': {
                    const uint8_t *v; uint32_t vn;
                    if (k + 1 < a.n) { v = a.p + k + 1; vn = a.n - k - 1; } else if (i + 1 < argc) { v = av[i + 1].p; vn = av[i + 1].n; i++; } else return SBX_UNSUPPORTED;
                    pat = v; npat = vn; npats++; k = a.n; break;
                }
                case 'A': case 'B': case 'C': case 'm': {
                    SbxArg v;
                    if (k + 1 < a.n) v = SbxArg{a.p + k + 1, a.n - k - 1}; else if (i + 1 < argc) v = av[++i]; else return SBX_UNSUPPORTED;
                    long x; if (!sh_num(v, &x)) return SBX_UNSUPPORTED;
                    if (x > 1000000000) x = 1000000000;     // more lines than any workspace file has
                    if (c == 'A') after = (int)x; else if (c == 'B') before = (int)x; else if (c == 'C') after = before = (int)x; else maxc = x;
                    k = a.n; (void)tgt; (void)ti; break;
                }
                default: S->why = "grep flag"; return SBX_UNSUPPORTED;
                }
            }
            continue;
        }
        if (!pat && !npats) { pat = a.p; npat = a.n; npats = 1; continue; }
        if (nf < 64) files[nf++] = i;
    }
    if (npats != 1) { S->why = "grep pattern count"; return SBX_UNSUPPORTED; }
    // -w / -x: wrap the pattern
    uint8_t *wp = 0; uint32_t wn = npat;
    if (word || xline) {
        if (fixed) { S->why = "grep -wF"; return SBX_UNSUPPORTED; }
        wp = (uint8_t *)sbx_alloc(S->C->A, npat + 16);
        if (!wp) return SBX_UNSUPPORTED;
        uint32_t o = 0;
        const char *pre = xline ? (ext ? "^(" : "^\\(") : (ext ? "\\b(" : "\\b\\(");
        const char *post = xline ? (ext ? ")$" : "\\)$") : (ext ? ")\\b" : "\\)\\b");
        for (const char *q = pre; *q; q++) wp[o++] = (uint8_t)*q;
        for (uint32_t k = 0; k < npat; k++) wp[o++] = pat[k];
        for (const char *q = post; *q; q++) wp[o++] = (uint8_t)*q;
        pat = wp; wn = o;
    }
    if (!sbx_re_compile(S->C->re, pat, (int)wn, ext, icase, fixed, !rg && !perl)) {   // -P: Perl escapes inside []
        // a syntax error or a pattern beyond the engine's size: the real grep in the jail answers exactly
        S->why = "regex not compiled on the GPU"; return SBX_UNSUPPORTED;
    }
    if (rg && !num) num = false;
    SbxVfs *V = S->C->V;
    // file list: (display name, data)
    struct F { const uint8_t *name; uint32_t nn; int idx; };
    int cap = (int)V->n_ino + 66;
    F *fl = (F *)sbx_alloc(S->C->A, sizeof(F) * cap);
    if (!fl) return SBX_UNSUPPORTED;
    int nfl = 0, st_err = 0;
    bool from_stdin = false;
    if (!nf && !rec) from_stdin = true;
    SbxArg dot{(const uint8_t *)".", 1};
    int nops = nf ? nf : (rec ? 1 : 0);
    uint64_t gwork = 0;
    for (int k = 0; k < nops; k++) {
        const SbxArg &a = nf ? av[files[k]] : dot;
        if (a.n == 1 && a.p[0] == '-') { from_stdin = true; continue; }
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sh_path(S, a, rel);
        if (r < 0) { S->why = "grep outside workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(V, rel, (uint32_t)r);
        if (idx == -1) { if (!quiet) { sb_s(io->err, "grep: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": No such file or directory\n"); } st_err = 2; continue; }
        bool dir = idx == -2 || (V->ino[idx].flags & SBX_I_DIR);
        if (!dir) { if (nfl >= cap) return SBX_UNSUPPORTED; fl[nfl++] = F{a.p, a.n, idx}; continue; }
        if (!rec) { sb_s(io->err, "grep: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": Is a directory\n"); st_err = 2; continue; }
        // recursive: files under rel, sorted by path; display = operand prefix + relative path (no prefix if implicit)
        int *ix = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1));
        if (!ix) return SBX_UNSUPPORTED;
        int m = 0;
        for (uint32_t q = 0; q < V->n_ino; q++) {
            if (!sbx_vfs_under(V, (int)q, rel, (uint32_t)r, false) || (V->ino[q].flags & SBX_I_DIR)) continue;
            const SbxInode &I = V->ino[q];
            const uint8_t *pp = V->paths + I.path_off;
            uint32_t b = I.path_len; while (b > 0 && pp[b - 1] != '/') b--;
            bool skip = false;
            // hidden files: rg skips them, grep -r does not; both skip .git for rg only
            if (rg) { for (uint32_t z = (r ? r + 1 : 0); z < I.path_len; z++) if (pp[z] == '.' && (z == 0 || pp[z - 1] == '/')) { skip = true; break; } }
            if (!skip && ni) { skip = true; for (int g = 0; g < ni; g++) if (sbx_glob_any(inc[g], (int)ninc[g], pp + b, (int)(I.path_len - b), true, S->C->A, 0, 0, &gwork)) skip = false; }
            for (int g = 0; g < ne && !skip; g++) if (sbx_glob_any(exc[g], (int)nexc[g], pp + b, (int)(I.path_len - b), true, S->C->A, 0, 0, &gwork)) skip = true;
            // --exclude-dir: a directory below the operand whose name matches
            for (uint32_t z0 = (r ? r + 1 : 0), z = z0; z < b && !skip && nd; z++) {
                if (z != z0 && pp[z - 1] != '/') continue;
                uint32_t e = z; while (e < b && pp[e] != '/') e++;
                if (e >= b) break;
                for (int g = 0; g < nd && !skip; g++) if (sbx_glob_any(exd[g], (int)nexd[g], pp + z, (int)(e - z), true, S->C->A, 0, 0, &gwork)) skip = true;
            }
            if (gwork > SBX_MATCH_WORK) { S->why = "grep --include too expensive"; return SBX_UNSUPPORTED; }
            if (!skip) ix[m++] = (int)q;
        }
        sbx_sort(ix, m, [&](int x, int y) {
            return sbx_cmp(V->paths + V->ino[x].path_off, V->ino[x].path_len, V->paths + V->ino[y].path_off, V->ino[y].path_len) < 0;
        });
        if (nfl + m > cap) return SBX_UNSUPPORTED;
        for (int q = 0; q < m; q++) {
            const SbxInode &I = V->ino[ix[q]];
            uint32_t s0 = r ? r + 1 : 0;
            uint32_t L = I.path_len - s0 + (nf ? a.n + 1 : 0);
            uint8_t *nm = (uint8_t *)sbx_alloc(S->C->A, L + 1);
            if (!nm) return SBX_UNSUPPORTED;
            uint32_t o = 0;
            if (nf) { for (uint32_t z = 0; z < a.n; z++) nm[o++] = a.p[z]; if (!(a.n && a.p[a.n - 1] == '/')) nm[o++] = '/'; }
            for (uint32_t z = s0; z < I.path_len; z++) nm[o++] = V->paths[I.path_off + z];
            fl[nfl++] = F{nm, o, ix[q]};
        }
    }
    bool show_name = !noname && (withname || rec || nfl + (from_stdin ? 1 : 0) > 1);
    long total_sel = 0;
    SbxBuf *o = io->out;
    int nsrc = nfl + (from_stdin ? 1 : 0);
    for (int f = 0; f < nsrc; f++) {
        const uint8_t *d; uint32_t len; const uint8_t *name; uint32_t nn;
        if (f < nfl) { d = sbx_vfs_data(V, fl[f].idx); len = V->ino[fl[f].idx].size; name = fl[f].name; nn = fl[f].nn; }
        else { d = io->in; len = io->nin; name = (const uint8_t *)"(standard input)"; nn = 16; }
        bool binary = false;
        for (uint32_t z = 0; z < len && z < 32768; z++) if (d[z] == 0) { binary = true; break; }
        long sel = 0; long last_printed = -1; long lineno = 0;
        long pending_after = 0;
        // ring of the previous `before` line starts
        for (uint32_t i = 0; i < len;) {
            uint32_t e = i; while (e < len && d[e] != '\n') e++;
            lineno++;
            int ms, me;
            bool m = sbx_re_search(S->C->re, d + i, (int)(e - i), 0, &ms, &me, S->C->re_scratch);
            if (m != inv && (maxc < 0 || sel < maxc)) {
                sel++;
                if (!quiet && !cnt && !list && !listn && !binary) {
                    // before-context
                    if (before > 0) {
                        long from = lineno - before; if (from <= last_printed) from = last_printed + 1; if (from < 1) from = 1;
                        if (last_printed >= 0 && from > last_printed + 1) sb_s(o, "--\n");
                        // walk back to line `from`
                        uint32_t b = i; long ln = lineno;
                        while (ln > from) { uint32_t q = b - 1; while (q > 0 && d[q - 1] != '\n') q--; b = q; ln--; }
                        while (ln < lineno) {
                            uint32_t be = b; while (be < len && d[be] != '\n') be++;
                            if (show_name) { sb_put(o, name, nn); sb_c(o, '-'); }
                            if (num) { sb_u(o, (uint64_t)ln); sb_c(o, '-'); }
                            sb_put(o, d + b, be - b); sb_c(o, '\n');
                            b = be + 1; ln++;
                        }
                    } else if ((after > 0 || before > 0) && last_printed >= 0 && lineno > last_printed + 1) sb_s(o, "--\n");
                    if (only && !inv) {
                        int from = 0;
                        while (from <= (int)(e - i) && sbx_re_search(S->C->re, d + i, (int)(e - i), from, &ms, &me, S->C->re_scratch)) {
                            if (me == ms) { from = me + 1; continue; }
                            if (show_name) { sb_put(o, name, nn); sb_c(o, ':'); }
                            if (num) { sb_u(o, (uint64_t)lineno); sb_c(o, ':'); }
                            sb_put(o, d + i + ms, (uint32_t)(me - ms)); sb_c(o, '\n');
                            from = me;
                        }
                    } else if (!only) {
                        if (show_name) { sb_put(o, name, nn); sb_c(o, ':'); }
                        if (num) { sb_u(o, (uint64_t)lineno); sb_c(o, ':'); }
                        sb_put(o, d + i, e - i); sb_c(o, '\n');
                    }
                    last_printed = lineno;
                    pending_after = after;
                }
            } else if (pending_after > 0 && !quiet && !cnt && !list && !listn && !binary) {
                if (show_name) { sb_put(o, name, nn); sb_c(o, '-'); }
                if (num) { sb_u(o, (uint64_t)lineno); sb_c(o, '-'); }
                sb_put(o, d + i, e - i); sb_c(o, '\n');
                last_printed = lineno; pending_after--;
            }
            if (maxc >= 0 && sel >= maxc && pending_after == 0) break;
            i = e + 1;
        }
        total_sel += sel;
        if (quiet) { if (sel && !S->C->re->over) return 0; continue; }
        if (cnt) { if (show_name) { sb_put(o, name, nn); sb_c(o, ':'); } sb_u(o, (uint64_t)sel); sb_c(o, '\n'); }
        else if (list) { if (sel) { sb_put(o, name, nn); sb_c(o, '\n'); } }
        else if (listn) { if (!sel) { sb_put(o, name, nn); sb_c(o, '\n'); } }
        else if (binary && sel) { sb_s(o, "grep: "); sb_put(o, name, nn); sb_s(o, ": binary file matches\n"); }
    }
    if (S->C->re->over) { S->why = "grep: regex budget"; return SBX_UNSUPPORTED; }
    if (st_err && !total_sel) return 2;
    return total_sel ? (st_err ? 2 : 0) : 1;
}

// ------------------------------------------------------------------ find
// GNU find 4.7 over the workspace: tests -name -iname -path -ipath -wholename -type -empty -true -false, operators
// ! -not ( ) -a -and -o -or (short-circuit), actions -print -print0 -printf -prune -exec ... {} + / \; -delete; the
// implicit -print. Entries are visited in sorted path order (the shell harnesses compare find output sorted:
// real find follows directory order).
struct SbxFind {
    const SbxArg *t; int n; int pos; uint64_t *work;
    int skip;                       // inside a branch that does not run (no side effects)
    bool prune;                     // -prune fired on this entry
    SbxBuf *out;
    SbxArg *xs; int nxs;            // -exec ... + collected paths
    int *del; int ndel;             // -delete collected inodes
    const uint8_t *root; uint32_t nroot;    // the starting point as given (for %P)
    int ret;                        // -exec \; failure (SBX_UNSUPPORTED)
};
SBX_HD static bool find_or(SbxSh *S, SbxFind *F, const uint8_t *rel, uint32_t nr, const uint8_t *disp, uint32_t nd, int idx, int depth, bool *bad);
SBX_HD static int sh_run_argv(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
SBX_HD static SBX_NOINLINE bool find_printf(SbxSh *S, SbxFind *F, const SbxArg &fmt, const uint8_t *disp, uint32_t nd, int idx, int depth, bool *bad) {
    SbxBuf *o = F->out;
    SbxVfs *V = S->C->V;
    bool dir = idx < 0 || (V->ino[idx].flags & SBX_I_DIR);
    for (uint32_t k = 0; k < fmt.n; k++) {
        uint8_t c = fmt.p[k];
        if (c == '\\' && k + 1 < fmt.n) {
            uint8_t e = fmt.p[++k];
            if (e == 'n') sb_c(o, '\n'); else if (e == 't') sb_c(o, '\t'); else if (e == '0') sb_c(o, 0); else if (e == '\\') sb_c(o, '\\');
            else { *bad = true; return false; }
            continue;
        }
        if (c != '%' || k + 1 >= fmt.n) { sb_c(o, (char)c); continue; }
        uint8_t d = fmt.p[++k];
        uint32_t b = nd; while (b > 0 && disp[b - 1] != '/') b--;
        switch (d) {
            case '%': sb_c(o, '%'); break;
            case 'p': sb_put(o, disp, nd); break;
            case 'P': { uint32_t s0 = F->nroot; if (nd > s0 && disp[s0] == '/') s0++; if (nd > s0) sb_put(o, disp + s0, nd - s0); break; }
            case 'f': if (b == 0 || b == nd) sb_put(o, disp, nd); else sb_put(o, disp + b, nd - b); break;
            case 'h': if (b == 0) sb_c(o, '.'); else { uint32_t e = b; while (e > 1 && disp[e - 1] == '/') e--; sb_put(o, disp, e); } break;
            case 'd': sb_u(o, (uint64_t)depth); break;
            case 'y': sb_c(o, dir ? 'd' : 'f'); break;
            case 's': if (dir) { *bad = true; return false; } sb_u(o, V->ino[idx].size); break;
            default: *bad = true; return false;
        }
    }
    return true;
}
SBX_HD static SBX_NOINLINE bool find_prim(SbxSh *S, SbxFind *F, const uint8_t *rel, uint32_t nr, const uint8_t *disp, uint32_t nd, int idx, int depth, bool *bad) {
    if (F->pos >= F->n) return true;
    const SbxArg &a = F->t[F->pos++];
    SbxVfs *V = S->C->V;
    bool dir = idx < 0 || (V->ino[idx].flags & SBX_I_DIR);
    auto arg = [&]() -> SbxArg { if (F->pos >= F->n) { *bad = true; return SbxArg{(const uint8_t *)"", 0}; } return F->t[F->pos++]; };
    if (sbx_eqs(a.p, a.n, "!") || sbx_eqs(a.p, a.n, "-not")) return !find_prim(S, F, rel, nr, disp, nd, idx, depth, bad);
    if (sbx_eqs(a.p, a.n, "(")) {
        bool r = find_or(S, F, rel, nr, disp, nd, idx, depth, bad);
        if (F->pos < F->n && sbx_eqs(F->t[F->pos].p, F->t[F->pos].n, ")")) F->pos++; else *bad = true;
        return r;
    }
    if (sbx_eqs(a.p, a.n, "-name") || sbx_eqs(a.p, a.n, "-iname")) {
        SbxArg v = arg();
        uint32_t b = nd; while (b > 1 && disp[b - 1] == '/') b--;
        uint32_t e = b; while (b > 0 && disp[b - 1] != '/') b--;
        const uint8_t *base = disp + b; uint32_t nb = e - b;
        if (nb == 0) { base = disp; nb = nd; }
        if (a.p[1] == 'i') return sbx_fnmatch(v.p, (int)v.n, base, (int)nb, true, F->work);
        bool unsure = false;
        bool m = sh_pmatch(v.p, (int)v.n, base, (int)nb, &unsure);
        if (unsure) { *bad = true; S->why = "find -name on multibyte names"; }
        return m;
    }
    if (sbx_eqs(a.p, a.n, "-path") || sbx_eqs(a.p, a.n, "-ipath") || sbx_eqs(a.p, a.n, "-wholename")) {
        SbxArg v = arg();
        if (a.p[1] == 'i') return sbx_fnmatch(v.p, (int)v.n, disp, (int)nd, true, F->work);
        bool unsure = false;
        bool m = sh_pmatch(v.p, (int)v.n, disp, (int)nd, &unsure);      // '*' matches '/' too
        if (unsure) { *bad = true; S->why = "find -path on multibyte names"; }
        return m;
    }
    if (sbx_eqs(a.p, a.n, "-newer")) {        // the VFS's write clock orders modifications
        SbxArg v = arg();
        uint8_t *rr = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, v.p, v.n, rr);
        int ri = r > 0 ? sbx_vfs_lookup(V, rr, (uint32_t)r) : -1;
        if (ri < 0) { *bad = true; S->why = "find -newer of a missing file"; return false; }
        if (!S->gpu_only) { *bad = true; S->why = "find -newer (host file times)"; return false; }
        if (idx < 0 || (V->ino[idx].flags & SBX_I_DIR)) {
            // directory times follow their entries on a real file system, not here: only with -type f in the expression
            bool tf = false;
            for (int q = 0; q + 1 < F->n; q++) if (sbx_eqs(F->t[q].p, F->t[q].n, "-type") && sbx_eqs(F->t[q + 1].p, F->t[q + 1].n, "f")) tf = true;
            if (!tf) { *bad = true; S->why = "find -newer on directories"; }
            return false;
        }
        return V->ino[idx].mtime > V->ino[ri].mtime;
    }
    if (sbx_eqs(a.p, a.n, "-type")) {
        SbxArg v = arg();
        if (v.n != 1) { *bad = true; return false; }
        if (v.p[0] == 'f') return !dir;
        if (v.p[0] == 'd') return dir;
        if (v.p[0] == 'l' || v.p[0] == 'p' || v.p[0] == 's' || v.p[0] == 'b' || v.p[0] == 'c') return false;
        *bad = true; return false;
    }
    if (sbx_eqs(a.p, a.n, "-empty")) {
        if (!dir) return V->ino[idx].size == 0;
        for (uint32_t ce = idx < 0 ? V->root_head : V->ino[idx].child_head; ce && ce <= V->n_ino; ce = V->ino[ce - 1].next_sib)
            if ((V->ino[ce - 1].flags & (SBX_I_USED | SBX_I_DEAD)) == SBX_I_USED) return false;
        return true;
    }
    if (sbx_eqs(a.p, a.n, "-true")) return true;
    if (sbx_eqs(a.p, a.n, "-false")) return false;
    if (sbx_eqs(a.p, a.n, "-maxdepth") || sbx_eqs(a.p, a.n, "-mindepth")) { arg(); return true; }   // handled up front
    if (sbx_eqs(a.p, a.n, "-print") || sbx_eqs(a.p, a.n, "-print0")) {
        if (!F->skip) { sb_put(F->out, disp, nd); sb_c(F->out, a.n == 6 ? '\n' : '\0'); }
        return true;
    }
    if (sbx_eqs(a.p, a.n, "-printf")) {
        SbxArg f = arg();
        if (!F->skip && !find_printf(S, F, f, disp, nd, idx, depth, bad)) return false;
        return true;
    }
    if (sbx_eqs(a.p, a.n, "-prune")) { if (!F->skip && dir) F->prune = true; return true; }
    if (sbx_eqs(a.p, a.n, "-delete")) {
        if (!F->skip) { if (idx < 0) { *bad = true; S->why = "find -delete of the starting point"; return false; } F->del[F->ndel++] = idx; }
        return true;
    }
    if (sbx_eqs(a.p, a.n, "-exec")) {
        int s0 = F->pos;
        while (F->pos < F->n && !sbx_eqs(F->t[F->pos].p, F->t[F->pos].n, ";") && !sbx_eqs(F->t[F->pos].p, F->t[F->pos].n, "+")) F->pos++;
        if (F->pos >= F->n || F->pos == s0) { *bad = true; return false; }
        bool plus = F->t[F->pos].p[0] == '+';
        int e0 = F->pos++;
        if (plus) {
            if (!(e0 - 1 > s0 && sbx_eqs(F->t[e0 - 1].p, F->t[e0 - 1].n, "{}"))) { *bad = true; return false; }
            if (!F->skip) {
                uint8_t *c = (uint8_t *)sbx_alloc(S->C->A, nd + 1);
                if (!c || F->nxs >= 4096) { *bad = true; return false; }
                for (uint32_t k = 0; k < nd; k++) c[k] = disp[k];
                F->xs[F->nxs++] = SbxArg{c, nd};
            }
            return true;
        }
        if (F->skip) return true;
        // -exec cmd ... \; : only commands that leave the tree alone (or sh/bash -c)
        static const char *ro[] = {"grep", "egrep", "fgrep", "cat", "head", "tail", "wc", "echo", "basename", "dirname", "ls", "md5sum", "sha256sum", "printf",
                                   "stat", "file", "xxd", "od", "jq", "cut", "sort", "uniq", "nl", "rev", "tac", "base64", "comm", "realpath", "readlink",
                                   "test", "[", "true", "false", "zcat", "diff", "cmp", "sh", "bash", "/bin/sh", "/bin/bash"};
        bool ok = false;
        for (unsigned k = 0; k < sizeof(ro) / sizeof(ro[0]); k++) if (sbx_eqs(F->t[s0].p, F->t[s0].n, ro[k])) ok = true;
        if (!ok) { *bad = true; S->why = "find -exec ... \\; of this command"; return false; }
        SbxArg *av2 = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (e0 - s0 + 1));
        if (!av2) { *bad = true; return false; }
        for (int k = s0; k < e0; k++) {
            const SbxArg &x = F->t[k];
            // {} anywhere in an argument is replaced
            uint32_t cnt = 0; for (uint32_t q = 0; q + 1 < x.n; q++) if (x.p[q] == '{' && x.p[q + 1] == '}') cnt++;
            if (!cnt) { av2[k - s0] = x; continue; }
            uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, x.n + cnt * nd + 1); uint32_t o = 0;
            if (!b) { *bad = true; return false; }
            for (uint32_t q = 0; q < x.n; q++) { if (q + 1 < x.n && x.p[q] == '{' && x.p[q + 1] == '}') { for (uint32_t z = 0; z < nd; z++) b[o++] = disp[z]; q++; } else b[o++] = x.p[q]; }
            av2[k - s0] = SbxArg{b, o};
        }
        SbxIO sub{(const uint8_t *)"", 0, F->out, F->out};
        int r = sh_run_argv(S, e0 - s0, av2, &sub);
        if (r == SBX_UNSUPPORTED) { F->ret = r; *bad = true; return false; }
        return r == 0;
    }
    *bad = true;
    return false;
}
SBX_HD static bool find_and(SbxSh *S, SbxFind *F, const uint8_t *rel, uint32_t nr, const uint8_t *disp, uint32_t nd, int idx, int depth, bool *bad) {
    bool r = find_prim(S, F, rel, nr, disp, nd, idx, depth, bad);
    while (F->pos < F->n && !*bad) {
        const SbxArg &a = F->t[F->pos];
        if (sbx_eqs(a.p, a.n, "-o") || sbx_eqs(a.p, a.n, "-or") || sbx_eqs(a.p, a.n, ")")) break;
        if (sbx_eqs(a.p, a.n, "-a") || sbx_eqs(a.p, a.n, "-and")) F->pos++;
        if (!r) F->skip++;
        bool x = find_prim(S, F, rel, nr, disp, nd, idx, depth, bad);
        if (!r) F->skip--;
        r = r && x;
    }
    return r;
}
SBX_HD static bool find_or(SbxSh *S, SbxFind *F, const uint8_t *rel, uint32_t nr, const uint8_t *disp, uint32_t nd, int idx, int depth, bool *bad) {
    bool r = find_and(S, F, rel, nr, disp, nd, idx, depth, bad);
    while (F->pos < F->n && !*bad && (sbx_eqs(F->t[F->pos].p, F->t[F->pos].n, "-o") || sbx_eqs(F->t[F->pos].p, F->t[F->pos].n, "-or"))) {
        F->pos++;
        if (r) F->skip++;
        bool x = find_and(S, F, rel, nr, disp, nd, idx, depth, bad);
        if (r) F->skip--;
        r = r || x;
    }
    return r;
}
SBX_HD static SBX_NOINLINE int bi_find(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    int i = 1; int roots[32], nroots = 0;
    while (i < argc && !(av[i].n && (av[i].p[0] == '-' || av[i].p[0] == '(' || av[i].p[0] == '!')) && nroots < 32) roots[nroots++] = i++;
    int e0 = i;
    long maxd = 1 << 30, mind = 0;
    int nest = 0;                      // ( ! -not: the expression evaluator recurses on them (GPU stack)
    bool action = false, seen_test = false, has_delete = false, has_output = false;
    for (int k = e0; k < argc; k++) {
        const SbxArg &a = av[k];
        if (sbx_eqs(a.p, a.n, "(") || sbx_eqs(a.p, a.n, "!") || sbx_eqs(a.p, a.n, "-not")) nest++;
        static const char *ok[] = {"-name", "-iname", "-path", "-ipath", "-wholename", "-type", "-empty", "-print", "-true", "-false",
                                   "-not", "!", "(", ")", "-o", "-or", "-a", "-and", "-maxdepth", "-mindepth", "-print0", "-printf",
                                   "-prune", "-exec", "-delete", "-newer"};
        bool known = false;
        for (unsigned q = 0; q < sizeof(ok) / sizeof(ok[0]); q++) if (sbx_eqs(a.p, a.n, ok[q])) known = true;
        if (!known && a.n && a.p[0] == '-') { S->why = "find predicate"; return SBX_UNSUPPORTED; }
        bool global = sbx_eqs(a.p, a.n, "-maxdepth") || sbx_eqs(a.p, a.n, "-mindepth");
        // a global option after a test: find warns only when stdin is a terminal (never here)
        if (!global && known) seen_test = true;
        if (sbx_eqs(a.p, a.n, "-maxdepth") && k + 1 < argc) { if (!sh_num(av[k + 1], &maxd)) return SBX_UNSUPPORTED; }
        if (sbx_eqs(a.p, a.n, "-mindepth") && k + 1 < argc) { if (!sh_num(av[k + 1], &mind)) return SBX_UNSUPPORTED; }
        if (sbx_eqs(a.p, a.n, "-print") || sbx_eqs(a.p, a.n, "-print0") || sbx_eqs(a.p, a.n, "-printf") || sbx_eqs(a.p, a.n, "-exec")) { action = true; has_output = true; }
        if (sbx_eqs(a.p, a.n, "-delete")) { action = true; has_delete = true; }
        if (sbx_eqs(a.p, a.n, "-exec")) { while (k + 1 < argc && !sbx_eqs(av[k + 1].p, av[k + 1].n, ";") && !sbx_eqs(av[k + 1].p, av[k + 1].n, "+")) k++; k++; continue; }
        if ((sbx_eqs(a.p, a.n, "-name") || sbx_eqs(a.p, a.n, "-iname") || sbx_eqs(a.p, a.n, "-path") || sbx_eqs(a.p, a.n, "-ipath") ||
             sbx_eqs(a.p, a.n, "-type") || sbx_eqs(a.p, a.n, "-maxdepth") || sbx_eqs(a.p, a.n, "-mindepth") || sbx_eqs(a.p, a.n, "-wholename") ||
             sbx_eqs(a.p, a.n, "-printf"))) k++;
    }
    if (nest > 4) { S->why = "find expression nesting"; return SBX_UNSUPPORTED; }
    if (has_delete && has_output) { S->why = "find -delete with output (depth order)"; return SBX_UNSUPPORTED; }
    // the expression; without an action: ( expr ) -print
    SbxArg *expr = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (argc - e0 + 4));
    if (!expr) return SBX_UNSUPPORTED;
    int ne = 0;
    if (!action && argc > e0) expr[ne++] = SbxArg{(const uint8_t *)"(", 1};
    for (int k = e0; k < argc; k++) expr[ne++] = av[k];
    if (!action) { if (argc > e0) expr[ne++] = SbxArg{(const uint8_t *)")", 1}; expr[ne++] = SbxArg{(const uint8_t *)"-print", 6}; }
    SbxArg dot{(const uint8_t *)".", 1};
    SbxVfs *V = S->C->V;
    int st = 0;
    int *ix = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1));
    SbxArg *xs = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 4096);
    int *del = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1));
    uint32_t *prune_at = (uint32_t *)sbx_alloc(S->C->A, 4ull * 256); int nprune = 0;
    if (!ix || !xs || !del || !prune_at) return SBX_UNSUPPORTED;
    uint64_t fwork = 0;
    SbxFind F; F.t = expr; F.n = ne; F.pos = 0; F.work = &fwork; F.skip = 0; F.prune = false; F.out = io->out; F.xs = xs; F.nxs = 0;
    F.del = del; F.ndel = 0; F.ret = 0;
    for (int r = 0; r < (nroots ? nroots : 1); r++) {
        const SbxArg &a = nroots ? av[roots[r]] : dot;
        F.root = a.p; F.nroot = a.n;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int nr = sh_path(S, a, rel);
        if (nr < 0) { S->why = "find outside workspace"; return SBX_UNSUPPORTED; }
        int ridx = nr == 0 ? -1 : sbx_vfs_lookup(V, rel, (uint32_t)nr);
        if (nr > 0 && ridx < 0) { sb_s(io->err, "find: ‘"); sb_put(io->err, a.p, a.n); sb_s(io->err, "’: No such file or directory\n"); st = 1; continue; }
        // the root itself, then every entry below it in path order
        int m = 0;
        if (nr == 0 || (V->ino[ridx].flags & SBX_I_DIR)) for (uint32_t q = 0; q < V->n_ino; q++) if (sbx_vfs_under(V, (int)q, rel, (uint32_t)nr, false)) ix[m++] = (int)q;
        sbx_sort(ix, m, [&](int x, int y) {
            return sbx_cmp(V->paths + V->ino[x].path_off, V->ino[x].path_len, V->paths + V->ino[y].path_off, V->ino[y].path_len) < 0;
        });
        nprune = 0;
        for (int q = -1; q < m; q++) {
            int idx = q < 0 ? ridx : ix[q];
            if (q >= 0) {
                const SbxInode &I = V->ino[idx];
                bool pruned = false;
                for (int z = 0; z < nprune && !pruned; z++) {
                    const SbxInode &D = V->ino[prune_at[z]];
                    if (I.path_len > D.path_len && V->paths[I.path_off + D.path_len] == '/' && sbx_eq(V->paths + I.path_off, D.path_len, V->paths + D.path_off, D.path_len)) pruned = true;
                }
                if (pruned) continue;
            }
            int depth = 0;
            uint8_t *disp = sbx_tmp(S->C->A, SBX_PATH_MAX + 64); uint32_t nd = 0;
            for (uint32_t z = 0; z < a.n && nd < SBX_PATH_MAX; z++) disp[nd++] = a.p[z];
            if (q >= 0) {
                const SbxInode &I = V->ino[idx];
                uint32_t s0 = nr ? nr + 1 : 0;
                for (uint32_t z = s0; z < I.path_len; z++) if (V->paths[I.path_off + z] == '/') depth++;
                depth++;
                if (!(nd && disp[nd - 1] == '/')) disp[nd++] = '/';
                for (uint32_t z = s0; z < I.path_len && nd < SBX_PATH_MAX + 60; z++) disp[nd++] = V->paths[I.path_off + z];
            }
            if (depth > maxd) continue;
            if (depth >= mind) {
                F.pos = 0; F.skip = 0; F.prune = false;
                bool bad = false;
                find_or(S, &F, q < 0 ? rel : V->paths + V->ino[idx].path_off, q < 0 ? (uint32_t)nr : V->ino[idx].path_len, disp, nd, idx, depth, &bad);
                if (F.ret == SBX_UNSUPPORTED) return SBX_UNSUPPORTED;
                if (bad || F.pos < F.n) { if (!S->why) S->why = "find expression"; return SBX_UNSUPPORTED; }
                if (fwork > SBX_MATCH_WORK) { S->why = "find: pattern too expensive"; return SBX_UNSUPPORTED; }
                if (F.prune && idx >= 0) { if (nprune >= 256) return SBX_UNSUPPORTED; prune_at[nprune++] = (uint32_t)idx; }
                if (F.prune && idx < 0) break;           // pruning the workspace root
            }
        }
    }
    // deferred actions: -exec ... {} + then -delete (children first)
    if (F.nxs) {
        int s0 = -1, e0x = -1;
        for (int k = 0; k < ne; k++) if (sbx_eqs(expr[k].p, expr[k].n, "-exec")) { s0 = k + 1; e0x = s0; while (e0x < ne && !sbx_eqs(expr[e0x].p, expr[e0x].n, "+")) e0x++; break; }
        if (s0 < 0 || e0x >= ne) return SBX_UNSUPPORTED;
        int nb = e0x - 1 - s0;                           // fixed arguments before {}
        SbxArg *av2 = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (nb + F.nxs + 1));
        if (!av2) return SBX_UNSUPPORTED;
        for (int k = 0; k < nb; k++) av2[k] = expr[s0 + k];
        for (int k = 0; k < F.nxs; k++) av2[nb + k] = F.xs[k];
        SbxIO sub{(const uint8_t *)"", 0, io->out, io->err};
        int r = sh_run_argv(S, nb + F.nxs, av2, &sub);
        if (r == SBX_UNSUPPORTED) return r;
        if (r) st = 1;
    }
    for (int k = F.ndel - 1; k >= 0; k--) {
        int idx = F.del[k];
        const SbxInode &I = V->ino[idx];
        if (I.flags & SBX_I_DEAD) continue;
        if (I.flags & SBX_I_DIR) {
            for (uint32_t ce = I.child_head; ce && ce <= V->n_ino; ce = V->ino[ce - 1].next_sib)
                if ((V->ino[ce - 1].flags & (SBX_I_USED | SBX_I_DEAD)) == SBX_I_USED) { S->why = "find -delete of a non-empty directory"; return SBX_UNSUPPORTED; }
        }
        sbx_vfs_unlink(V, idx);
    }
    return st;
}

// ------------------------------------------------------------------ sort / uniq / cut / tr
SBX_HD static inline double sh_numval(const uint8_t *p, uint32_t n) {
    uint32_t i = 0; while (i < n && (p[i] == ' ' || p[i] == '\t')) i++;
    bool neg = false; if (i < n && p[i] == '-') { neg = true; i++; }
    double v = 0; bool any = false;
    while (i < n && p[i] >= '0' && p[i] <= '9') { v = v * 10 + (p[i] - '0'); i++; any = true; }
    if (i < n && p[i] == '.') { i++; double f = 0.1; while (i < n && p[i] >= '0' && p[i] <= '9') { v += (p[i] - '0') * f; f *= 0.1; i++; any = true; } }
    if (!any) return 0;
    return neg ? -v : v;
}

// GNU sort (coreutils 8.30) in the C.UTF-8 locale (code point = byte order): keys -k F[.C][opts][,F[.C][opts]] with
// GNU's field rules (a field starts with its leading blanks unless b), -t -n -g -r -u -s -f -d -i -b -z, the
// last-resort whole-line comparison, a stable merge sort. Declined: -h -M -R -V -m -c -o, -g on long mantissas.
#define SK_B 1      // skip blanks at the start
#define SK_EB 2     // skip blanks at the end position
#define SK_N 4
#define SK_G 8
#define SK_R 16
#define SK_F 32
#define SK_D 64
#define SK_I 128
#define SK_V 256
struct SortKey { uint32_t sword, schar, eword, echar; uint32_t f; };   // sword / eword == 0xFFFFFFFF: line start / end
SBX_HD static inline bool sk_blank(uint8_t c) { return c == ' ' || c == '\t'; }
SBX_HD static inline const uint8_t *sk_beg(const uint8_t *p, const uint8_t *lim, const SortKey &k, int tab) {
    uint32_t sw = k.sword;
    if (tab >= 0) { while (p < lim && sw--) { while (p < lim && *p != tab) ++p; if (p < lim) ++p; } }
    else { while (p < lim && sw--) { while (p < lim && sk_blank(*p)) ++p; while (p < lim && !sk_blank(*p)) ++p; } }
    if (k.f & SK_B) while (p < lim && sk_blank(*p)) ++p;
    p = (lim - p) < (long)k.schar ? lim : p + k.schar;
    return p;
}
SBX_HD static inline const uint8_t *sk_lim(const uint8_t *p, const uint8_t *lim, const SortKey &k, int tab) {
    uint32_t ew = k.eword, ec = k.echar;
    if (ec == 0) ew++;
    if (tab >= 0) { while (p < lim && ew--) { while (p < lim && *p != tab) ++p; if (p < lim && (ew || ec)) ++p; } }
    else { while (p < lim && ew--) { while (p < lim && sk_blank(*p)) ++p; while (p < lim && !sk_blank(*p)) ++p; } }
    if (ec != 0) {
        if (k.f & SK_EB) while (p < lim && sk_blank(*p)) ++p;
        p = (lim - p) < (long)ec ? lim : p + ec;
    }
    return p;
}
// GNU numcompare: [blanks][-]digits[.digits], anything else is 0
SBX_HD static SBX_NOINLINE int sk_numcmp(const uint8_t *a, const uint8_t *ae, const uint8_t *b, const uint8_t *be) {
    struct N { bool neg; const uint8_t *i; int ni; const uint8_t *f; int nf; };
    auto parse = [](const uint8_t *p, const uint8_t *e) {
        N x; x.neg = false; x.ni = 0; x.nf = 0; x.i = p; x.f = p;
        while (p < e && sk_blank(*p)) p++;
        if (p < e && *p == '-') { x.neg = true; p++; }
        while (p < e && *p == '0') p++;
        x.i = p; while (p < e && *p >= '0' && *p <= '9') { p++; x.ni++; }
        if (p < e && *p == '.') { p++; x.f = p; while (p < e && *p >= '0' && *p <= '9') { p++; x.nf++; } while (x.nf && x.f[x.nf - 1] == '0') x.nf--; }
        if (!x.ni && !x.nf) x.neg = false;
        return x;
    };
    N x = parse(a, ae), y = parse(b, be);
    int sgn = 1;
    if (x.neg != y.neg) return x.neg ? -1 : 1;
    if (x.neg) sgn = -1;
    int c = 0;
    if (x.ni != y.ni) c = x.ni < y.ni ? -1 : 1;
    else {
        for (int k = 0; k < x.ni && !c; k++) if (x.i[k] != y.i[k]) c = x.i[k] < y.i[k] ? -1 : 1;
        for (int k = 0; !c && (k < x.nf || k < y.nf); k++) {
            uint8_t u = k < x.nf ? x.f[k] : '0', w = k < y.nf ? y.f[k] : '0';
            if (u != w) c = u < w ? -1 : 1;
        }
    }
    return sgn * c;
}
// GNU general_numcompare (strtold) via exact decimals; false: decline (forms long double would treat differently)
SBX_HD static SBX_NOINLINE bool sk_gencmp(const uint8_t *a, const uint8_t *ae, const uint8_t *b, const uint8_t *be, int *res, NumDec *X, NumDec *Y) {
    auto parse = [](const uint8_t *p, const uint8_t *e, NumDec *D, bool *ok) -> bool {
        *ok = true;
        while (p < e && (sk_blank(*p) || *p == '\n' || *p == '\r' || *p == '\f' || *p == '\v')) p++;
        const uint8_t *q = p;
        if (q < e && (*q == '+' || *q == '-')) q++;
        if (q < e && ((*q | 32) == 'i' || (*q | 32) == 'n')) { *ok = false; return false; }
        if (q + 1 < e && *q == '0' && (q[1] | 32) == 'x') { *ok = false; return false; }
        const uint8_t *r = q; bool dig = false;
        while (r < e && *r >= '0' && *r <= '9') { r++; dig = true; }
        if (r < e && *r == '.') { r++; while (r < e && *r >= '0' && *r <= '9') { r++; dig = true; } }
        if (!dig) return false;
        if (r < e && (*r | 32) == 'e') {
            const uint8_t *t = r + 1;
            if (t < e && (*t == '+' || *t == '-')) t++;
            if (t < e && *t >= '0' && *t <= '9') { r = t; while (r < e && *r >= '0' && *r <= '9') r++; }
        }
        if (!num_dec_parse(p, (uint32_t)(r - p), D)) { *ok = false; return false; }
        if (D->nd > 17 || D->dp > 4000 || D->dp < -4000) { *ok = false; return false; }
        return true;
    };
    bool oka, okb;
    bool na = parse(a, ae, X, &oka), nb = parse(b, be, Y, &okb);
    if (!oka || !okb) return false;
    if (!na) { *res = nb ? -1 : 0; return true; }
    if (!nb) { *res = 1; return true; }
    bool za = X->nd == 1 && X->d[0] == 0, zb = Y->nd == 1 && Y->d[0] == 0;
    bool xn = X->neg && !za, yn = Y->neg && !zb;
    if (za && zb) { *res = 0; return true; }
    if (xn != yn) { *res = xn ? -1 : 1; return true; }
    int c;
    if (za || zb) c = za ? -1 : 1;
    else if (X->dp != Y->dp) c = X->dp < Y->dp ? -1 : 1;
    else {
        c = 0;
        for (int k = 0; !c && (k < X->nd || k < Y->nd); k++) {
            int u = k < X->nd ? X->d[k] : 0, w = k < Y->nd ? Y->d[k] : 0;
            if (u != w) c = u < w ? -1 : 1;
        }
    }
    *res = xn ? -c : c;
    return true;
}

// gnulib filevercmp (coreutils 8.30, sort -V): suffixes /(\.[A-Za-z~][A-Za-z0-9~]*)*$/ cut, dpkg-style compare
SBX_HD static inline bool vc_alpha(uint8_t c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
SBX_HD static inline bool vc_digit(uint8_t c) { return c >= '0' && c <= '9'; }
SBX_HD static inline int vc_order(uint8_t c) { return vc_digit(c) ? 0 : vc_alpha(c) ? c : c == '~' ? -1 : (int)c + 256; }
SBX_HD static SBX_NOINLINE int sk_vercmp(const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    int simple = sbx_cmp(a, na, b, nb);
    if (simple == 0) return 0;
    if (!na) return -1;
    if (!nb) return 1;
    if (sbx_eqs(a, na, ".")) return -1;
    if (sbx_eqs(b, nb, ".")) return 1;
    if (sbx_eqs(a, na, "..")) return -1;
    if (sbx_eqs(b, nb, "..")) return 1;
    if (a[0] == '.' && b[0] != '.') return -1;
    if (a[0] != '.' && b[0] == '.') return 1;
    if (a[0] == '.' && b[0] == '.') { a++; na--; b++; nb--; }
    auto suffix = [](const uint8_t *p, uint32_t n) -> uint32_t {      // start of the suffix (n: none)
        uint32_t match = n; bool have = false, read_alpha = false;
        for (uint32_t i = 0; i < n; i++) {
            uint8_t c = p[i];
            if (read_alpha) { read_alpha = false; if (!vc_alpha(c) && c != '~') have = false; }
            else if (c == '.') { read_alpha = true; if (!have) { match = i; have = true; } }
            else if (!(vc_alpha(c) || vc_digit(c)) && c != '~') have = false;
        }
        return have ? match : n;
    };
    uint32_t sa = suffix(a, na), sb = suffix(b, nb);
    uint32_t la = sa, lb = sb;
    if ((sa < na || sb < nb) && la == lb && sbx_eq(a, la, b, lb)) { la = na; lb = nb; }
    // verrevcmp; the digit loops may look past the cut (the C code reads up to the NUL)
    auto at = [](const uint8_t *p, uint32_t n, uint32_t i) -> uint8_t { return i < n ? p[i] : 0; };
    uint32_t i = 0, j = 0;
    while (i < la || j < lb) {
        int first = 0;
        while ((i < la && !vc_digit(a[i])) || (j < lb && !vc_digit(b[j]))) {
            int c1 = i == la ? 0 : vc_order(a[i]), c2 = j == lb ? 0 : vc_order(b[j]);
            if (c1 != c2) return c1 - c2;
            i++; j++;
        }
        while (at(a, na, i) == '0') i++;
        while (at(b, nb, j) == '0') j++;
        while (vc_digit(at(a, na, i)) && vc_digit(at(b, nb, j))) { if (!first) first = (int)at(a, na, i) - (int)at(b, nb, j); i++; j++; }
        if (vc_digit(at(a, na, i))) return 1;
        if (vc_digit(at(b, nb, j))) return -1;
        if (first) return first;
    }
    return simple;
}

SBX_HD static SBX_NOINLINE int bi_sort(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    // tables in the arena (GPU stack)
    SortKey *key = (SortKey *)sbx_alloc(S->C->A, sizeof(SortKey) * 16);
    int *files = (int *)sbx_alloc(S->C->A, sizeof(int) * 64);
    const uint8_t **src = (const uint8_t **)sbx_alloc(S->C->A, sizeof(uint8_t *) * 65);
    uint32_t *sn = (uint32_t *)sbx_alloc(S->C->A, sizeof(uint32_t) * 65);
    if (!key || !files || !src || !sn) return SBX_UNSUPPORTED;
    int nk = 0; uint32_t gf = 0; int tab = -1; bool uniq = false, stable = false, zero = false;
    int nf = 0; int check = 0;          // -c 1, -C / --check=quiet 2
    auto parse_count = [](const uint8_t *p, uint32_t n, uint32_t *i, uint32_t *v) -> bool {
        uint64_t x = 0; bool any = false;
        while (*i < n && p[*i] >= '0' && p[*i] <= '9') { x = x * 10 + (p[*i] - '0'); if (x > 0xFFFFFFF0ull) x = 0xFFFFFFF0ull; (*i)++; any = true; }
        *v = (uint32_t)x; return any;
    };
    auto set_ord = [&](const uint8_t *p, uint32_t n, uint32_t *i, uint32_t *f, bool start) -> bool {
        while (*i < n) {
            uint8_t c = p[*i];
            if (c == 'b') *f |= start ? SK_B : SK_EB; else if (c == 'n') *f |= SK_N; else if (c == 'g') *f |= SK_G;
            else if (c == 'r') *f |= SK_R; else if (c == 'f') *f |= SK_F; else if (c == 'd') *f |= SK_D; else if (c == 'i') *f |= SK_I;
            else if (c == 'V') *f |= SK_V;
            else if (c == ',' || c == '.') return true;
            else return false;
            (*i)++;
        }
        return true;
    };
    bool opts = true;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!opts || a.n < 2 || a.p[0] != '-') { if (nf < 64) files[nf++] = i; else return SBX_UNSUPPORTED; continue; }
        if (sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
        if (a.p[1] == '-') {
            const char *lo[][2] = {{"--reverse", "r"}, {"--numeric-sort", "n"}, {"--unique", "u"}, {"--stable", "s"},
                                   {"--ignore-case", "f"}, {"--general-numeric-sort", "g"}, {"--ignore-leading-blanks", "b"},
                                   {"--zero-terminated", "z"}, {"--dictionary-order", "d"}, {"--version-sort", "V"}};
            bool ok = false;
            for (unsigned k = 0; k < sizeof(lo) / sizeof(lo[0]); k++) if (sbx_eqs(a.p, a.n, lo[k][0])) {
                char c = lo[k][1][0]; ok = true;
                if (c == 'u') uniq = true; else if (c == 's') stable = true; else if (c == 'z') zero = true;
                else { uint32_t q = 0, ff = 0; uint8_t cc = (uint8_t)c; set_ord(&cc, 1, &q, &ff, true); gf |= ff; }
            }
            if (sbx_eqs(a.p, a.n, "--check") || sbx_eqs(a.p, a.n, "--check=diagnose-first")) { check = 1; ok = true; }
            if (sbx_eqs(a.p, a.n, "--check=quiet") || sbx_eqs(a.p, a.n, "--check=silent")) { check = 2; ok = true; }
            if (!ok) { S->why = "sort long option"; return SBX_UNSUPPORTED; }
            continue;
        }
        for (uint32_t k = 1; k < a.n; k++) {
            uint8_t c = a.p[k];
            if (c == 'u') uniq = true; else if (c == 's') stable = true; else if (c == 'z') zero = true;
            else if (c == 'c') { if (check != 2) check = 1; } else if (c == 'C') check = 2;
            else if (c == 'b' || c == 'n' || c == 'g' || c == 'r' || c == 'f' || c == 'd' || c == 'i' || c == 'V') {
                uint32_t q = 0, ff = 0; set_ord(&c, 1, &q, &ff, true); gf |= ff; if (c == 'b') gf |= SK_EB;
            } else if (c == 't' || c == 'k' || c == 'S' || c == 'T') {
                SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
                if (!v.p) { S->why = "sort option argument"; return SBX_UNSUPPORTED; }
                k = a.n;
                if (c == 'S' || c == 'T') break;
                if (c == 't') {
                    if (v.n != 1 || v.p[0] == 0) { S->why = "sort -t"; return SBX_UNSUPPORTED; }
                    tab = v.p[0]; break;
                }
                if (nk >= 16) return SBX_UNSUPPORTED;
                SortKey &K = key[nk++]; K.f = 0; K.schar = 0; K.echar = 0;
                uint32_t q = 0;
                if (!parse_count(v.p, v.n, &q, &K.sword) || K.sword == 0) { S->why = "sort -k"; return SBX_UNSUPPORTED; }
                K.sword--;
                if (q < v.n && v.p[q] == '.') { q++; if (!parse_count(v.p, v.n, &q, &K.schar) || K.schar == 0) { S->why = "sort -k"; return SBX_UNSUPPORTED; } K.schar--; }
                if (!K.sword && !K.schar) K.sword = 0xFFFFFFFFu;
                if (!set_ord(v.p, v.n, &q, &K.f, true)) { S->why = "sort key option"; return SBX_UNSUPPORTED; }
                if (q >= v.n || v.p[q] != ',') { K.eword = 0xFFFFFFFFu; K.echar = 0; }
                else {
                    q++;
                    if (!parse_count(v.p, v.n, &q, &K.eword) || K.eword == 0) { S->why = "sort -k"; return SBX_UNSUPPORTED; }
                    K.eword--;
                    if (q < v.n && v.p[q] == '.') { q++; if (!parse_count(v.p, v.n, &q, &K.echar)) { S->why = "sort -k"; return SBX_UNSUPPORTED; } }
                    if (!set_ord(v.p, v.n, &q, &K.f, false)) { S->why = "sort key option"; return SBX_UNSUPPORTED; }
                }
                if (q != v.n) { S->why = "sort -k"; return SBX_UNSUPPORTED; }
                break;
            } else { S->why = "sort flag"; return SBX_UNSUPPORTED; }
        }
    }
    // keys without ordering options inherit the global ones
    uint32_t ordmask = SK_B | SK_EB | SK_N | SK_G | SK_F | SK_D | SK_I | SK_V;
    for (int k = 0; k < nk; k++) if (!(key[k].f & ordmask) && !(key[k].f & SK_R)) key[k].f |= gf;
    if (!nk && (gf & ordmask)) { SortKey &K = key[nk++]; K.sword = 0xFFFFFFFFu; K.eword = 0xFFFFFFFFu; K.schar = K.echar = 0; K.f = gf; }
    for (int k = 0; k < nk; k++) if ((key[k].f & SK_N) && (key[k].f & SK_G)) { S->why = "sort -n with -g"; return SBX_UNSUPPORTED; }
    bool grev = gf & SK_R;
    uint8_t eol = zero ? 0 : '\n';
    // input
    int ns = 0;
    if (!nf) { src[ns] = io->in; sn[ns++] = io->nin; io->took = 1; }
    for (int f = 0; f < nf; f++) {
        const uint8_t *d; uint32_t n;
        if (sbx_eqs(av[files[f]].p, av[files[f]].n, "-")) { d = io->in; n = io->nin; io->took = 1; }
        else {
            SbxBuf eb; uint8_t tmp[8]; eb.p = tmp; eb.n = 0; eb.cap = 0; eb.trunc = 0;
            SbxIO eio{0, 0, io->out, &eb};
            if (!sh_readfile(S, &eio, "sort", av[files[f]], &d, &n)) {
                if (S->unsup) return SBX_UNSUPPORTED;
                sb_s(io->err, check ? "sort: open failed: " : "sort: cannot read: "); sb_put(io->err, av[files[f]].p, av[files[f]].n); sb_s(io->err, ": No such file or directory\n");
                return 2;
            }
        }
        src[ns] = d; sn[ns++] = n;
    }
    uint32_t nl = 0;
    for (int q = 0; q < ns; q++) { for (uint32_t k = 0; k < sn[q]; k++) if (src[q][k] == eol) nl++; if (sn[q] && src[q][sn[q] - 1] != eol) nl++; }
    SbxArg *ln = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (nl + 1));
    int *ix = (int *)sbx_alloc(S->C->A, 4ull * (nl + 1)), *tmp = (int *)sbx_alloc(S->C->A, 4ull * (nl + 1));
    NumDec *DX = (NumDec *)sbx_alloc(S->C->A, 2 * sizeof(NumDec));
    uint8_t *ta = (uint8_t *)sbx_alloc(S->C->A, 2ull * 65536);
    if (!ln || !ix || !tmp || !DX || !ta) return SBX_UNSUPPORTED;
    uint32_t m = 0;
    for (int q = 0; q < ns; q++) for (uint32_t k = 0; k < sn[q];) {
        uint32_t e = k; while (e < sn[q] && src[q][e] != eol) e++;
        ln[m] = SbxArg{src[q] + k, e - k}; ix[m] = (int)m; m++;
        k = e + 1;
    }
    bool bad = false;
    auto keycmp = [&](const SbxArg &x, const SbxArg &y) -> int {
        for (int q = 0; q < nk; q++) {
            const SortKey &K = key[q];
            const uint8_t *xl = x.p + x.n, *yl = y.p + y.n;
            const uint8_t *la = K.eword == 0xFFFFFFFFu ? xl : sk_lim(x.p, xl, K, tab), *lb = K.eword == 0xFFFFFFFFu ? yl : sk_lim(y.p, yl, K, tab);
            const uint8_t *ta0, *tb0;
            if (K.sword != 0xFFFFFFFFu) { ta0 = sk_beg(x.p, xl, K, tab); tb0 = sk_beg(y.p, yl, K, tab); }
            else { ta0 = x.p; tb0 = y.p; if (K.f & SK_B) { while (ta0 < la && sk_blank(*ta0)) ta0++; while (tb0 < lb && sk_blank(*tb0)) tb0++; } }
            if (la < ta0) la = ta0;
            if (lb < tb0) lb = tb0;
            int d = 0;
            if ((K.f & SK_V) && (K.f & (SK_F | SK_D | SK_I))) { bad = true; return 0; }
            if (K.f & SK_V) d = sk_vercmp(ta0, (uint32_t)(la - ta0), tb0, (uint32_t)(lb - tb0));
            else if (K.f & SK_N) d = sk_numcmp(ta0, la, tb0, lb);
            else if (K.f & SK_G) { if (!sk_gencmp(ta0, la, tb0, lb, &d, DX, DX + 1)) { bad = true; return 0; } }
            else {
                // transformed copies (-f -d -i), then byte order
                const uint8_t *pa = ta0, *pb = tb0; uint32_t na = (uint32_t)(la - ta0), nb2 = (uint32_t)(lb - tb0);
                if (K.f & (SK_F | SK_D | SK_I)) {
                    if (na > 65536 || nb2 > 65536) { bad = true; return 0; }
                    uint8_t *A2 = ta, *B2 = ta + 65536; uint32_t oa = 0, ob = 0;
                    for (uint32_t z = 0; z < na; z++) {
                        uint8_t c = pa[z];
                        if ((K.f & SK_D) && !(sk_blank(c) || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'))) continue;
                        if ((K.f & SK_I) && !(c >= 32 && c < 127)) continue;
                        A2[oa++] = (K.f & SK_F) && c >= 'a' && c <= 'z' ? c - 32 : c;
                    }
                    for (uint32_t z = 0; z < nb2; z++) {
                        uint8_t c = pb[z];
                        if ((K.f & SK_D) && !(sk_blank(c) || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'))) continue;
                        if ((K.f & SK_I) && !(c >= 32 && c < 127)) continue;
                        B2[ob++] = (K.f & SK_F) && c >= 'a' && c <= 'z' ? c - 32 : c;
                    }
                    d = sbx_cmp(A2, oa, B2, ob);
                } else d = sbx_cmp(pa, na, pb, nb2);
            }
            if (d) return (K.f & SK_R) ? -d : d;
        }
        return 0;
    };
    auto cmp = [&](int a, int b) -> int {
        int d = 0;
        if (nk) { d = keycmp(ln[a], ln[b]); if (d || uniq || stable) return d; }
        d = sbx_cmp(ln[a].p, ln[a].n, ln[b].p, ln[b].n);
        return grev ? -d : d;
    };
    if (check) {                         // -c / -C: report the first line out of order (GNU: "FILE:LINE: disorder: TEXT")
        if (nf > 1) { S->why = "sort -c of several files"; return SBX_UNSUPPORTED; }
        for (uint32_t k = 1; k < m; k++) {
            int d = cmp((int)k - 1, (int)k);
            if (bad) { S->why = "sort key form"; return SBX_UNSUPPORTED; }
            if (d > 0 || (uniq && d == 0)) {
                if (check == 1) {
                    sb_s(io->err, "sort: ");
                    if (nf) sb_put(io->err, av[files[0]].p, av[files[0]].n); else sb_c(io->err, '-');
                    sb_c(io->err, ':'); sb_u(io->err, k + 1); sb_s(io->err, ": disorder: "); sb_put(io->err, ln[k].p, ln[k].n); sb_c(io->err, '\n');
                }
                return 1;
            }
        }
        return 0;
    }
    // stable bottom-up merge sort
    for (uint32_t w = 1; w < m && !bad; w *= 2) {
        for (uint32_t lo = 0; lo < m; lo += 2 * w) {
            uint32_t mid = lo + w < m ? lo + w : m, hi = lo + 2 * w < m ? lo + 2 * w : m;
            uint32_t i = lo, j = mid, o = lo;
            while (i < mid && j < hi) { if (cmp(ix[j], ix[i]) < 0) tmp[o++] = ix[j++]; else tmp[o++] = ix[i++]; }
            while (i < mid) tmp[o++] = ix[i++];
            while (j < hi) tmp[o++] = ix[j++];
        }
        int *t = ix; ix = tmp; tmp = t;
        if (S->C->A->oom) return SBX_UNSUPPORTED;
    }
    if (bad) { S->why = "sort key form"; return SBX_UNSUPPORTED; }
    for (uint32_t k = 0; k < m; k++) {
        if (uniq && k > 0 && cmp(ix[k - 1], ix[k]) == 0) continue;
        sb_put(io->out, ln[ix[k]].p, ln[ix[k]].n); sb_c(io->out, (char)eol);
    }
    if (bad) { S->why = "sort key form"; return SBX_UNSUPPORTED; }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_uniq(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool c = false, d = false, u = false, icase = false; int nf = 0; const uint8_t *in = io->in; uint32_t nin = io->nin;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') { for (uint32_t k = 1; k < a.n; k++) { if (a.p[k] == 'c') c = true; else if (a.p[k] == 'd') d = true; else if (a.p[k] == 'u') u = true; else if (a.p[k] == 'i') icase = true; else return SBX_UNSUPPORTED; } }
        else { if (nf++) return SBX_UNSUPPORTED; if (!sh_readfile(S, io, "uniq", a, &in, &nin)) return 1; }
    }
    const uint8_t *prev = 0; uint32_t pn = 0; long count = 0;
    auto emit = [&]() {
        if (!prev) return;
        if ((d && count < 2) || (u && count > 1)) return;
        if (c) { sb_upad(io->out, (uint64_t)count, 7, ' '); sb_c(io->out, ' '); }
        sb_put(io->out, prev, pn); sb_c(io->out, '\n');
    };
    for (uint32_t k = 0; k < nin;) {
        uint32_t e = k; while (e < nin && in[e] != '\n') e++;
        bool same = prev && pn == e - k;
        if (same) for (uint32_t z = 0; z < pn; z++) { uint8_t x = prev[z], y = in[k + z]; if (icase) { x = sbx_lower(x); y = sbx_lower(y); } if (x != y) { same = false; break; } }
        if (same) count++; else { emit(); prev = in + k; pn = e - k; count = 1; }
        k = e + 1;
    }
    emit();
    return 0;
}

// LIST like 1,3-5,7- ; returns false on syntax error
SBX_HD static inline bool sh_inlist(const SbxArg &l, uint32_t v) {
    uint32_t i = 0;
    while (i < l.n) {
        uint32_t a = 0, b = 0; bool ha = false, hb = false, range = false;
        while (i < l.n && l.p[i] >= '0' && l.p[i] <= '9') { a = a * 10 + (l.p[i++] - '0'); ha = true; }
        if (i < l.n && l.p[i] == '-') { range = true; i++; while (i < l.n && l.p[i] >= '0' && l.p[i] <= '9') { b = b * 10 + (l.p[i++] - '0'); hb = true; } }
        if (!range) { if (v == a) return true; }
        else { uint32_t lo = ha ? a : 1, hi = hb ? b : 0xFFFFFFFFu; if (v >= lo && v <= hi) return true; }
        if (i < l.n && l.p[i] == ',') i++; else if (i < l.n) return false;
    }
    return false;
}
SBX_HD static SBX_NOINLINE int bi_cut(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    uint8_t dlm = '\t'; SbxArg list{0, 0}; bool fields = false, chars = false, onlyd = false; int nf = 0;
    const uint8_t *in = io->in; uint32_t nin = io->nin;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n >= 2 && a.p[0] == '-') {
            uint8_t c = a.p[1];
            SbxArg v = a.n > 2 ? SbxArg{a.p + 2, a.n - 2} : (i + 1 < argc ? av[i + 1] : SbxArg{0, 0});
            if (c == 's') { onlyd = true; continue; }
            if (a.n == 2) i++;
            if (c == 'd') { if (v.n != 1) return SBX_UNSUPPORTED; dlm = v.p[0]; }
            else if (c == 'f') { fields = true; list = v; }
            else if (c == 'c' || c == 'b') { chars = true; list = v; }
            else return SBX_UNSUPPORTED;
        } else { if (nf++) return SBX_UNSUPPORTED; if (!sh_readfile(S, io, "cut", a, &in, &nin)) return 1; }
    }
    if (fields == chars) { sb_s(io->err, "cut: you must specify a list of bytes, characters, or fields\n"); return 1; }
    for (uint32_t k = 0; k < nin;) {
        uint32_t e = k; while (e < nin && in[e] != '\n') e++;
        if (chars) { for (uint32_t z = k; z < e; z++) if (sh_inlist(list, z - k + 1)) sb_c(io->out, (char)in[z]); sb_c(io->out, '\n'); }
        else {
            bool hasd = false; for (uint32_t z = k; z < e; z++) if (in[z] == dlm) { hasd = true; break; }
            if (!hasd) { if (!onlyd) { sb_put(io->out, in + k, e - k); sb_c(io->out, '\n'); } k = e + 1; continue; }
            uint32_t f = 1, s = k; bool first = true;
            for (uint32_t z = k; z <= e; z++) {
                if (z == e || in[z] == dlm) {
                    if (sh_inlist(list, f)) { if (!first) sb_c(io->out, (char)dlm); sb_put(io->out, in + s, z - s); first = false; }
                    f++; s = z + 1;
                }
            }
            sb_c(io->out, '\n');
        }
        k = e + 1;
    }
    return 0;
}

SBX_HD static inline int sh_trset(const SbxArg &a, uint8_t *out) {   // expand a tr SET into bytes (max 256)
    int n = 0;
    for (uint32_t i = 0; i < a.n && n < 256;) {
        if (a.p[i] == '[' && i + 1 < a.n && a.p[i + 1] == ':') {
            uint32_t e = i + 2; while (e + 1 < a.n && !(a.p[e] == ':' && a.p[e + 1] == ']')) e++;
            if (e + 1 >= a.n) return -1;
            uint32_t b[8] = {0};
            if (!re_posix(b, a.p + i + 2, (int)(e - i - 2))) return -1;
            for (int c = 0; c < 256 && n < 256; c++) if ((b[c >> 5] >> (c & 31)) & 1) out[n++] = (uint8_t)c;
            i = e + 2; continue;
        }
        if (a.p[i] == '[' && i + 2 < a.n && (a.p[i + 1] == '=' || (a.p[i + 2] == '*'))) return -1;   // [=c=] [c*n]
        auto one = [&](uint32_t *j) -> uint8_t {
            uint8_t c = a.p[*j];
            if (c != '\\' || *j + 1 >= a.n) { (*j)++; return c; }
            uint8_t e = a.p[*j + 1];
            if (e >= '0' && e <= '7') {
                int v = 0, k = 0; uint32_t q = *j + 1;
                while (k < 3 && q < a.n && a.p[q] >= '0' && a.p[q] <= '7') { v = v * 8 + (a.p[q] - '0'); q++; k++; }
                *j = q; return (uint8_t)v;
            }
            *j += 2;
            switch (e) { case 'n': return '\n'; case 't': return '\t'; case 'r': return '\r'; case 'a': return 7; case 'b': return 8;
                         case 'f': return 12; case 'v': return 11; default: return e; }
        };
        uint8_t c = one(&i);
        if (i + 1 < a.n && a.p[i] == '-') {
            i++;
            uint8_t hi = one(&i);
            if (hi < c) return -1;
            for (int x = c; x <= hi && n < 256; x++) out[n++] = (uint8_t)x;
        } else out[n++] = c;
    }
    return n;
}
SBX_HD static SBX_NOINLINE int bi_tr(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool del = false, sq = false, comp = false; int i = 1;
    for (; i < argc && av[i].n > 1 && av[i].p[0] == '-'; i++)
        for (uint32_t k = 1; k < av[i].n; k++) { if (av[i].p[k] == 'd') del = true; else if (av[i].p[k] == 's') sq = true; else if (av[i].p[k] == 'c' || av[i].p[k] == 'C') comp = true; else return SBX_UNSUPPORTED; }
    uint8_t *s1 = sbx_tmp(S->C->A, 256), *s2 = sbx_tmp(S->C->A, 256); int n1 = -1, n2 = 0;
    if (i < argc) n1 = sh_trset(av[i++], s1);
    if (i < argc) n2 = sh_trset(av[i++], s2);
    if (n1 < 0 || n2 < 0 || i != argc) return SBX_UNSUPPORTED;
    if (comp) {
        if (!del && n2 > 1 && !sq) { S->why = "tr -c with a translation"; return SBX_UNSUPPORTED; }   // (one target character: every byte outside SET1 becomes it)
        bool in[256]; for (int c = 0; c < 256; c++) in[c] = false;
        for (int k = 0; k < n1; k++) in[s1[k]] = true;
        n1 = 0; for (int c = 0; c < 256; c++) if (!in[c]) s1[n1++] = (uint8_t)c;
    }
    io->took = 1;
    uint8_t *map = sbx_tmp(S->C->A, 256); bool *inset1 = (bool *)sbx_tmp(S->C->A, 256), *inset2 = (bool *)sbx_tmp(S->C->A, 256);
    for (int c = 0; c < 256; c++) { map[c] = (uint8_t)c; inset1[c] = false; inset2[c] = false; }
    for (int k = 0; k < n1; k++) inset1[s1[k]] = true;
    if (!del && n2) for (int k = 0; k < n1; k++) map[s1[k]] = s2[k < n2 ? k : n2 - 1];
    for (int k = 0; k < n2; k++) inset2[s2[k]] = true;
    if (!del && !sq && !n2) { sb_s(io->err, "tr: missing operand\n"); return 1; }
    int last = -1;
    for (uint32_t k = 0; k < io->nin; k++) {
        uint8_t c = io->in[k];
        if (del && inset1[c]) continue;
        uint8_t o = del ? c : map[c];
        bool sqset = n2 && !del ? inset2[o] : inset1[c];
        if (del && n2) sqset = inset2[o];
        if (sq && last == o && sqset) continue;
        sb_c(io->out, (char)o); last = o;
    }
    return 0;
}

// ------------------------------------------------------------------ sed (s p d q = with line/regex/$ addresses)
struct SedAddr { int kind; long line; SbxRe *re; };   // kind: 0 none, 1 line, 2 last, 3 regex
struct SedCmd { SedAddr a1, a2; bool neg; uint8_t op; SbxRe *re; const uint8_t *rep; uint32_t nrep; bool g, p, icase; long nth; bool in_range; };

SBX_HD static SBX_NOINLINE int bi_sed(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool quiet = false, inplace = false, ext = false;
    const uint8_t *scripts[8]; uint32_t sl[8]; int nsc = 0; int files[32], nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-' && nsc + nf >= 0) {
            if (sbx_eqs(a.p, a.n, "--quiet") || sbx_eqs(a.p, a.n, "--silent")) { quiet = true; continue; }
            if (a.p[1] == '-') return SBX_UNSUPPORTED;
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'n') quiet = true; else if (c == 'i') { inplace = true; if (k + 1 < a.n) return SBX_UNSUPPORTED; }
                else if (c == 'E' || c == 'r') ext = true;
                else if (c == 'e') { if (i + 1 >= argc || nsc >= 8) return SBX_UNSUPPORTED; scripts[nsc] = av[i + 1].p; sl[nsc++] = av[i + 1].n; i++; k = a.n; }
                else return SBX_UNSUPPORTED;
            }
            continue;
        }
        if (!nsc) { scripts[0] = a.p; sl[0] = a.n; nsc = 1; continue; }
        if (nf < 32) files[nf++] = i;
    }
    if (!nsc) { sb_s(io->err, "Usage: sed [OPTION]... {script-only-if-no-other-script} [input-file]...\n"); return 1; }
    SedCmd *cmds = (SedCmd *)sbx_alloc(S->C->A, sizeof(SedCmd) * 64);
    if (!cmds) return SBX_UNSUPPORTED;
    int nc = 0;
    auto new_re = [&](const uint8_t *p, uint32_t n, bool icase) -> SbxRe * {
        SbxRe *R = (SbxRe *)sbx_alloc(S->C->A, sizeof(SbxRe));
        if (!R || !sbx_re_compile(R, p, (int)n, ext, icase, false, true)) return (SbxRe *)0;
        return R;
    };
    for (int s = 0; s < nsc; s++) {
        const uint8_t *p = scripts[s]; uint32_t n = sl[s], i = 0;
        while (i < n) {
            while (i < n && (p[i] == ' ' || p[i] == '\n' || p[i] == ';' || p[i] == '\t')) i++;
            if (i >= n) break;
            if (nc >= 64) return SBX_UNSUPPORTED;
            SedCmd &C = cmds[nc]; C.a1.kind = C.a2.kind = 0; C.neg = false; C.g = C.p = C.icase = false; C.nth = 1; C.in_range = false; C.re = 0;
            auto addr = [&](SedAddr &A) -> bool {
                if (i < n && p[i] >= '0' && p[i] <= '9') { A.kind = 1; A.line = 0; while (i < n && p[i] >= '0' && p[i] <= '9') { A.line = A.line > 99999999999L ? A.line : A.line * 10 + (p[i] - '0'); i++; } return true; }
                if (i < n && p[i] == '$') { A.kind = 2; i++; return true; }
                if (i < n && (p[i] == '/' || p[i] == '\\')) {
                    if (p[i] == '\\' && i + 1 >= n) return false;
                    uint8_t d = p[i] == '\\' ? p[++i] : '/'; i++;
                    uint32_t st = i; while (i < n && p[i] != d) { if (p[i] == '\\') i++; i++; }
                    if (i >= n) return false;
                    A.kind = 3; A.re = new_re(p + st, i - st, false); i++;
                    if (i < n && p[i] == 'I') { i++; return false; }
                    return A.re != 0;
                }
                return true;
            };
            if (!addr(C.a1)) return SBX_UNSUPPORTED;
            if (C.a1.kind && i < n && p[i] == ',') { i++; if (!addr(C.a2) || !C.a2.kind) return SBX_UNSUPPORTED; }
            while (i < n && p[i] == ' ') i++;
            if (i < n && p[i] == '!') { C.neg = true; i++; }
            if (i >= n) return SBX_UNSUPPORTED;
            C.op = p[i++];
            if (C.op == 's') {
                if (i >= n) return SBX_UNSUPPORTED;
                uint8_t d = p[i++];
                uint32_t rs = i; while (i < n && p[i] != d) { if (p[i] == '\\') i++; i++; }
                if (i >= n) return SBX_UNSUPPORTED;
                uint32_t re_n = i - rs; i++;
                uint32_t ps = i; while (i < n && p[i] != d) { if (p[i] == '\\') i++; i++; }
                if (i >= n) return SBX_UNSUPPORTED;
                C.rep = p + ps; C.nrep = i - ps; i++;
                for (uint32_t z = 0; z + 1 < C.nrep; z++) if (C.rep[z] == '\\' && C.rep[z + 1] >= '1' && C.rep[z + 1] <= '9') { S->why = "sed backreference"; return SBX_UNSUPPORTED; }
                while (i < n && p[i] != ';' && p[i] != '\n' && p[i] != '}') {
                    if (p[i] == 'g') C.g = true; else if (p[i] == 'p') C.p = true; else if (p[i] == 'I' || p[i] == 'i') C.icase = true;
                    else if (p[i] >= '1' && p[i] <= '9') { C.nth = 0; while (i < n && p[i] >= '0' && p[i] <= '9') { C.nth = C.nth > 99999999999L ? C.nth : C.nth * 10 + (p[i] - '0'); i++; } continue; }
                    else if (p[i] == ' ') {} else return SBX_UNSUPPORTED;
                    i++;
                }
                // the delimiter may be escaped inside the regex: unescape it
                uint8_t *rp = (uint8_t *)sbx_alloc(S->C->A, re_n + 1); uint32_t rn = 0;
                if (!rp) return SBX_UNSUPPORTED;
                for (uint32_t z = 0; z < re_n; z++) { if (p[rs + z] == '\\' && z + 1 < re_n && p[rs + z + 1] == d && d != '\\') { rp[rn++] = d; z++; } else rp[rn++] = p[rs + z]; }
                C.re = new_re(rp, rn, C.icase);
                if (!C.re) return SBX_UNSUPPORTED;
            } else if (C.op == 'p' || C.op == 'd' || C.op == 'q' || C.op == '=') {
            } else { S->why = "sed command"; return SBX_UNSUPPORTED; }
            nc++;
        }
    }
    int nsrc = nf ? nf : 1;
    int st = 0;
    auto re_over = [&]() {
        for (int c = 0; c < nc; c++)
            if ((cmds[c].re && cmds[c].re->over) || (cmds[c].a1.kind == 3 && cmds[c].a1.re->over) || (cmds[c].a2.kind == 3 && cmds[c].a2.re->over)) return true;
        return false;
    };
    for (int f = 0; f < nsrc; f++) {
        const uint8_t *d; uint32_t len;
        if (!nf) { if (inplace) { sb_s(io->err, "sed: no input files\n"); return 1; } d = io->in; len = io->nin; }
        else if (!sh_readfile(S, io, "sed", av[files[f]], &d, &len)) { st = 2; continue; }
        SbxBuf tmp; SbxBuf *o = io->out;
        if (inplace) { tmp.p = (uint8_t *)sbx_alloc(S->C->A, (uint64_t)len * 4 + 4096); tmp.n = 0; tmp.cap = len * 4 + 4096; tmp.trunc = 0; if (!tmp.p) return SBX_UNSUPPORTED; o = &tmp; }
        long total = 0; for (uint32_t k = 0; k < len; k++) if (d[k] == '\n') total++;
        if (len && d[len - 1] != '\n') total++;
        for (int c = 0; c < nc; c++) cmds[c].in_range = false;
        long ln = 0; bool quit = false;
        const uint64_t patcap = (uint64_t)len * 4 + 4096;
        uint8_t *pat = (uint8_t *)sbx_alloc(S->C->A, patcap);
        if (!pat) return SBX_UNSUPPORTED;
        for (uint32_t k = 0; k < len && !quit;) {
            uint32_t e = k; while (e < len && d[e] != '\n') e++;
            bool had_nl = e < len;
            ln++;
            uint32_t pn = 0; for (uint32_t z = k; z < e; z++) pat[pn++] = d[z];
            bool deleted = false;
            for (int c = 0; c < nc && !deleted && !quit; c++) {
                SedCmd &C = cmds[c];
                auto hit = [&](SedAddr &A) -> bool {
                    int ms, me;
                    if (A.kind == 1) return ln == A.line;
                    if (A.kind == 2) return ln == total;
                    if (A.kind == 3) return sbx_re_search(A.re, pat, (int)pn, 0, &ms, &me, S->C->re_scratch);
                    return true;
                };
                bool sel;
                if (!C.a1.kind) sel = true;
                else if (!C.a2.kind) sel = hit(C.a1);
                else {
                    if (!C.in_range) { sel = hit(C.a1); if (sel) { C.in_range = true; if (C.a2.kind == 1 && C.a2.line <= ln) C.in_range = false; } }
                    else { sel = true; if (hit(C.a2)) C.in_range = false; }
                }
                if (sel == C.neg) continue;
                if (C.op == 'p') { sb_put(o, pat, pn); sb_c(o, '\n'); }
                else if (C.op == 'd') deleted = true;
                else if (C.op == '=') { sb_u(o, (uint64_t)ln); sb_c(o, '\n'); }
                else if (C.op == 'q') { quit = true; }
                else if (C.op == 's') {
                    const uint64_t npcap = (uint64_t)pn * 2 + C.nrep * 64 + 64;
                    uint8_t *np = (uint8_t *)sbx_alloc(S->C->A, npcap);
                    if (!np) return SBX_UNSUPPORTED;
                    uint32_t nn = 0, from = 0; long occ = 0; bool did = false, ovf = false;
                    auto put = [&](uint8_t ch) { if (nn < npcap) np[nn++] = ch; else ovf = true; };
                    int ms, me;
                    while (!ovf && from <= pn && sbx_re_search(C.re, pat, (int)pn, (int)from, &ms, &me, S->C->re_scratch)) {
                        occ++;
                        for (uint32_t z = from; z < (uint32_t)ms; z++) put(pat[z]);
                        if (occ >= C.nth && (C.g || occ == C.nth)) {
                            for (uint32_t z = 0; z < C.nrep; z++) {
                                uint8_t ch = C.rep[z];
                                if (ch == '&') { for (int q = ms; q < me; q++) put(pat[q]); continue; }
                                if (ch == '\\' && z + 1 < C.nrep) { uint8_t e2 = C.rep[++z]; put(e2 == 'n' ? '\n' : e2 == 't' ? '\t' : e2); continue; }
                                put(ch);
                            }
                            did = true;
                        } else for (int q = ms; q < me; q++) put(pat[q]);
                        if (me == ms) { if ((uint32_t)me < pn) put(pat[me]); from = (uint32_t)me + 1; }
                        else from = (uint32_t)me;
                        if (!C.g && occ >= C.nth) break;
                    }
                    for (uint32_t z = from; z < pn; z++) put(pat[z]);
                    if (ovf || nn > patcap) { S->why = "sed: line grows too long"; return SBX_UNSUPPORTED; }
                    if (did) { for (uint32_t z = 0; z < nn; z++) pat[z] = np[z]; pn = nn; if (C.p) { sb_put(o, pat, pn); sb_c(o, '\n'); } }
                }
            }
            if (!deleted && !quiet) { sb_put(o, pat, pn); if (had_nl || true) { if (had_nl) sb_c(o, '\n'); } }
            k = e + 1;
        }
        if (re_over()) { S->why = "sed: regex budget"; return SBX_UNSUPPORTED; }
        if (inplace) {
            if (tmp.trunc) { S->why = "sed -i: output too long"; return SBX_UNSUPPORTED; }
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sh_path(S, av[files[f]], rel);
            if (r <= 0 || sbx_vfs_write(S->C->V, rel, (uint32_t)r, tmp.p, tmp.n) < 0) return SBX_UNSUPPORTED;
        }
    }
    return st;
}

// ------------------------------------------------------------------ small builtins
// test / [ : POSIX argument-count rules (0-4 arguments), bash's messages; -a -o and longer forms decline.
SBX_HD static SBX_NOINLINE int bi_test(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool bracket) {
    int n = argc - 1;
    if (bracket) { if (!n || !sbx_eqs(av[argc - 1].p, av[argc - 1].n, "]")) { sh_errpfx(S, io->err); sb_s(io->err, "[: missing `]'\n"); return 2; } n--; }
    SbxArg *a = av + 1;
    const char *nm = bracket ? "[: " : "test: ";
    auto err = [&](const SbxArg &x, const char *msg) -> int {
        for (uint32_t k = 0; k < x.n; k++) if (x.p[k] == '\n') { S->why = "test message with a newline"; return SBX_UNSUPPORTED; }
        sh_errpfx(S, io->err); sb_s(io->err, nm); sb_put(io->err, x.p, x.n); sb_s(io->err, msg); return 2;
    };
    auto isbin = [&](const SbxArg &o) {
        static const char *ops[] = {"=", "==", "!=", "<", ">", "-eq", "-ne", "-lt", "-le", "-gt", "-ge", "-nt", "-ot", "-ef"};
        for (unsigned k = 0; k < sizeof(ops) / sizeof(ops[0]); k++) if (sbx_eqs(o.p, o.n, ops[k])) return true;
        return false;
    };
    auto isun = [&](const SbxArg &o) { return o.n == 2 && o.p[0] == '-' && o.p[1] >= 'a' && o.p[1] <= 'z' && !(o.p[1] == 'a' || o.p[1] == 'o'); };
    // one test of 1..3 arguments; *r result; returns status (0) or an error status / SBX_UNSUPPORTED
    auto t1 = [&](const SbxArg &x, bool *r) -> int { *r = x.n > 0; return 0; };
    auto t2 = [&](const SbxArg &op, const SbxArg &x, bool *r) -> int {
        if (sbx_eqs(op.p, op.n, "!")) { *r = x.n == 0; return 0; }
        if (!isun(op)) return err(op, ": unary operator expected\n");
        uint8_t c = op.p[1];
        if (c == 'z') { *r = x.n == 0; return 0; }
        if (c == 'n') { *r = x.n != 0; return 0; }
        if (c == 't') { long fd; if (!sh_num(x, &fd)) { S->why = "test -t of a non-number"; return SBX_UNSUPPORTED; } *r = false; return 0; }   // no terminal anywhere
        if (c == 'v') { if (!x.n || !sh_isname0(x.p[0])) { S->why = "test -v form"; return SBX_UNSUPPORTED; } for (uint32_t z = 0; z < x.n; z++) if (!sh_isname(x.p[z])) { S->why = "test -v form"; return SBX_UNSUPPORTED; } *r = sh_getvar(S, x.p, x.n) != 0; return 0; }
        if (c == 'v' || c == 't' || c == 'o' || c == 'R' || c == 'N' || c == 'O' || c == 'G' || c == 'u' || c == 'g' || c == 'k') { S->why = "test operator"; return SBX_UNSUPPORTED; }
        if (!sh_file_test(S, c, x, r)) { S->unsup = true; return SBX_UNSUPPORTED; }
        return 0;
    };
    auto t3 = [&](const SbxArg &x, const SbxArg &op, const SbxArg &y, bool *r) -> int {
        if (isbin(op)) {
            if (sbx_eqs(op.p, op.n, "=") || sbx_eqs(op.p, op.n, "==")) { *r = sbx_eq(x.p, x.n, y.p, y.n); return 0; }
            if (sbx_eqs(op.p, op.n, "!=")) { *r = !sbx_eq(x.p, x.n, y.p, y.n); return 0; }
            if (sbx_eqs(op.p, op.n, "<")) { *r = sbx_cmp(x.p, x.n, y.p, y.n) < 0; return 0; }
            if (sbx_eqs(op.p, op.n, ">")) { *r = sbx_cmp(x.p, x.n, y.p, y.n) > 0; return 0; }
            if (op.p[1] == 'n' && op.p[2] == 't') { S->why = "test -nt"; return SBX_UNSUPPORTED; }
            if (op.p[1] == 'o' || op.p[1] == 'e' && op.p[2] == 'f') { S->why = "test -ot / -ef"; return SBX_UNSUPPORTED; }
            long u, v;
            // bash: leading / trailing blanks are allowed around integers
            auto num = [&](const SbxArg &s0, long *o) -> bool {
                uint32_t b = 0, e = s0.n;
                while (b < e && (s0.p[b] == ' ' || s0.p[b] == '\t')) b++;
                while (e > b && (s0.p[e - 1] == ' ' || s0.p[e - 1] == '\t')) e--;
                SbxArg t{s0.p + b, e - b};
                return sh_num(t, o);
            };
            if (!num(x, &u)) return err(x, ": integer expression expected\n");
            if (!num(y, &v)) return err(y, ": integer expression expected\n");
            if (sbx_eqs(op.p, op.n, "-eq")) *r = u == v; else if (sbx_eqs(op.p, op.n, "-ne")) *r = u != v;
            else if (sbx_eqs(op.p, op.n, "-lt")) *r = u < v; else if (sbx_eqs(op.p, op.n, "-le")) *r = u <= v;
            else if (sbx_eqs(op.p, op.n, "-gt")) *r = u > v; else *r = u >= v;
            return 0;
        }
        if (sbx_eqs(x.p, x.n, "!")) { int e = t2(op, y, r); *r = !*r; return e; }
        if (sbx_eqs(x.p, x.n, "(") && sbx_eqs(y.p, y.n, ")")) return t1(op, r);
        if (sbx_eqs(op.p, op.n, "-a") || sbx_eqs(op.p, op.n, "-o")) { S->why = "test -a / -o"; return SBX_UNSUPPORTED; }
        return err(op, ": binary operator expected\n");
    };
    bool r = false; int e = 0;
    if (n == 0) r = false;
    else if (n == 1) e = t1(a[0], &r);
    else if (n == 2) e = t2(a[0], a[1], &r);
    else if (n == 3) e = t3(a[0], a[1], a[2], &r);
    else if (n == 4 && sbx_eqs(a[0].p, a[0].n, "!")) { e = t3(a[1], a[2], a[3], &r); r = !r; }
    else if (n == 4 && sbx_eqs(a[0].p, a[0].n, "(") && sbx_eqs(a[3].p, a[3].n, ")")) e = t2(a[1], a[2], &r);
    else {
        // no -a / -o / ! / ( ): bash parses one test and finds arguments left over
        for (int k = 0; k < n; k++) {
            const SbxArg &x = a[k];
            if (sbx_eqs(x.p, x.n, "-a") || sbx_eqs(x.p, x.n, "-o") || sbx_eqs(x.p, x.n, "!") || sbx_eqs(x.p, x.n, "(") || sbx_eqs(x.p, x.n, ")")) { S->why = "test with -a / -o / ( )"; return SBX_UNSUPPORTED; }
        }
        // the first test must parse (else its own message comes first)
        if (isun(a[0]) || isbin(a[1])) { S->why = "test with more than 3 arguments"; return SBX_UNSUPPORTED; }
        sh_errpfx(S, io->err); sb_s(io->err, nm); sb_s(io->err, "too many arguments\n");
        return 2;
    }
    if (e) return e;
    return r ? 0 : 1;
}

SBX_HD static SBX_NOINLINE int bi_tee(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool app = false;
    for (int i = 1; i < argc; i++) {
        if (sbx_eqs(av[i].p, av[i].n, "-a")) { app = true; continue; }
        if (av[i].n > 1 && av[i].p[0] == '-') return SBX_UNSUPPORTED;
        if (sbx_eqs(av[i].p, av[i].n, "/dev/null")) continue;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sh_path(S, av[i], rel);
        if (r <= 0) return SBX_UNSUPPORTED;
        int e = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (app && e >= 0) {
            uint32_t old = S->C->V->ino[e].size;
            uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, (uint64_t)old + io->nin + 1);
            if (!b) return SBX_UNSUPPORTED;
            const uint8_t *d = sbx_vfs_data(S->C->V, e);
            for (uint32_t k = 0; k < old; k++) b[k] = d[k];
            for (uint32_t k = 0; k < io->nin; k++) b[old + k] = io->in[k];
            if (sbx_vfs_write(S->C->V, rel, (uint32_t)r, b, old + io->nin) < 0) return SBX_UNSUPPORTED;
        } else if (sbx_vfs_write(S->C->V, rel, (uint32_t)r, io->in, io->nin) < 0) return SBX_UNSUPPORTED;
    }
    sb_put(io->out, io->in, io->nin);
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_chmod(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    int i = 1, st = 0; bool rec = false;
    while (i < argc && av[i].n > 1 && av[i].p[0] == '-' && !(av[i].p[1] == 'r' || av[i].p[1] == 'w' || av[i].p[1] == 'x')) {
        if (sbx_eqs(av[i].p, av[i].n, "-R")) rec = true; else return SBX_UNSUPPORTED;
        i++;
    }
    if (i >= argc) return SBX_UNSUPPORTED;
    const SbxArg &m = av[i++];
    for (; i < argc; i++) {
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sh_path(S, av[i], rel);
        if (r < 0) return SBX_UNSUPPORTED;
        int e = r == 0 ? -1 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (r > 0 && e < 0) { sb_s(io->err, "chmod: cannot access "); sb_quote_any(io->err, av[i].p, av[i].n, true); sb_s(io->err, ": No such file or directory\n"); st = 1; continue; }
        if (e < 0) continue;
        if (S->C->V->sealed && SBX_SEALED(rel[0])) { S->why = "read-only /skills or /usr"; return SBX_UNSUPPORTED; }
        uint32_t mode = S->C->V->ino[e].mode;
        if (m.n && m.p[0] >= '0' && m.p[0] <= '7') { mode = 0; for (uint32_t k = 0; k < m.n; k++) { if (m.p[k] < '0' || m.p[k] > '7') return SBX_UNSUPPORTED; mode = mode * 8 + (m.p[k] - '0'); } }
        else {
            uint32_t k = 0, who = 0;
            while (k < m.n && (m.p[k] == 'u' || m.p[k] == 'g' || m.p[k] == 'o' || m.p[k] == 'a')) { who |= m.p[k] == 'u' ? 0700 : m.p[k] == 'g' ? 070 : m.p[k] == 'o' ? 07 : 0777; k++; }
            if (!who) who = 0777 & ~022;
            if (k >= m.n) return SBX_UNSUPPORTED;
            uint8_t op = m.p[k++]; uint32_t bits = 0;
            for (; k < m.n; k++) { if (m.p[k] == 'r') bits |= 0444; else if (m.p[k] == 'w') bits |= 0222; else if (m.p[k] == 'x') bits |= 0111; else return SBX_UNSUPPORTED; }
            if (op == '+') mode |= bits & who; else if (op == '-') mode &= ~(bits & who); else if (op == '=') mode = (mode & ~who) | (bits & who); else return SBX_UNSUPPORTED;
        }
        S->C->V->ino[e].mode = mode & 07777;
        (void)rec;
    }
    return st;
}

// GNU basename / dirname (options -a -s -z --).
SBX_HD static SBX_NOINLINE int bi_basename(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool dir) {
    const char *nm = dir ? "dirname" : "basename";
    int i = 1; bool multi = dir, z = false; const uint8_t *suf = 0; uint32_t nsuf = 0;
    for (; i < argc && av[i].n > 1 && av[i].p[0] == '-'; i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "--")) { i++; break; }
        if (sbx_eqs(a.p, a.n, "-z") || sbx_eqs(a.p, a.n, "--zero")) { z = true; continue; }
        if (!dir && (sbx_eqs(a.p, a.n, "-a") || sbx_eqs(a.p, a.n, "--multiple"))) { multi = true; continue; }
        if (!dir && sbx_eqs(a.p, a.n, "-s") && i + 1 < argc) { suf = av[i + 1].p; nsuf = av[i + 1].n; multi = true; i++; continue; }
        S->why = "basename/dirname option"; return SBX_UNSUPPORTED;
    }
    int nop = argc - i;
    if (nop < 1) { sb_s(io->err, nm); sb_s(io->err, ": missing operand\nTry '"); sb_s(io->err, nm); sb_s(io->err, " --help' for more information.\n"); return 1; }
    if (!multi && nop > 2) { sb_s(io->err, "basename: extra operand "); sb_quote_any(io->err, av[i + 2].p, av[i + 2].n, true); sb_s(io->err, "\nTry 'basename --help' for more information.\n"); return 1; }
    if (!multi && nop == 2) { suf = av[i + 1].p; nsuf = av[i + 1].n; nop = 1; }
    for (int k = i; k < i + nop; k++) {
        const SbxArg &a = av[k];
        if (!dir) {
            uint32_t e = a.n; while (e > 1 && a.p[e - 1] == '/') e--;
            uint32_t b = e; while (b > 0 && a.p[b - 1] != '/') b--;
            if (e == 1 && a.p[0] == '/') b = 0;
            uint32_t ne = e;
            if (nsuf && nsuf < e - b && sbx_eq(a.p + e - nsuf, nsuf, suf, nsuf)) ne = e - nsuf;
            sb_put(io->out, a.p + b, ne - b);
        } else {
            uint32_t e = a.n; while (e > 1 && a.p[e - 1] == '/') e--;          // trailing slashes
            uint32_t b = e; while (b > 0 && a.p[b - 1] != '/') b--;            // start of the last component
            if (b == 0) sb_c(io->out, a.n && a.p[0] == '/' ? '/' : '.');
            else { uint32_t d = b; while (d > 1 && a.p[d - 1] == '/') d--; sb_put(io->out, a.p, d); }
        }
        sb_c(io->out, z ? 0 : '\n');
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_seq(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    long a = 1, step = 1, b;
    if (argc == 2) { if (!sh_num(av[1], &b)) return SBX_UNSUPPORTED; }
    else if (argc == 3) { if (!sh_num(av[1], &a) || !sh_num(av[2], &b)) return SBX_UNSUPPORTED; }
    else if (argc == 4) { if (!sh_num(av[1], &a) || !sh_num(av[2], &step) || !sh_num(av[3], &b) || !step) return SBX_UNSUPPORTED; }
    else return SBX_UNSUPPORTED;
    for (long v = a; step > 0 ? v <= b : v >= b; v += step) { sb_i(io->out, v); sb_c(io->out, '\n'); if (io->out->trunc) break; }
    (void)S;
    return 0;
}

SBX_HD static inline void sh_tree_rec(SbxSh *S, SbxBuf *o, const uint8_t *rel, uint32_t nr, uint8_t *prefix, uint32_t np, long *nd, long *nf, int depth) {
    SbxVfs *V = S->C->V;
    int *kids = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1));
    if (!kids) return;
    if (depth > 8) { S->unsup = true; S->why = "tree: nesting too deep for the GPU stack"; return; }
    int m = 0;
    for (uint32_t ce = sbx_vfs_child_head(V, rel, nr); ce && ce <= V->n_ino; ce = V->ino[ce - 1].next_sib) {
        uint32_t k = ce - 1;
        if ((V->ino[k].flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
        uint32_t s0 = nr ? nr + 1 : 0;
        if (V->paths[V->ino[k].path_off + s0] == '.') continue;
        kids[m++] = (int)k;
    }
    sbx_sort(kids, m, [&](int x, int y) {
        uint32_t s0 = nr ? nr + 1 : 0;
        return sbx_cmp(V->paths + V->ino[x].path_off + s0, V->ino[x].path_len - s0, V->paths + V->ino[y].path_off + s0, V->ino[y].path_len - s0) < 0;
    });
    for (int k = 0; k < m; k++) {
        const SbxInode &I = V->ino[kids[k]];
        uint32_t s0 = nr ? nr + 1 : 0;
        bool last = k == m - 1;
        sb_put(o, prefix, np);
        sb_s(o, last ? "\xe2\x94\x94\xe2\x94\x80\xe2\x94\x80 " : "\xe2\x94\x9c\xe2\x94\x80\xe2\x94\x80 ");
        sb_put(o, V->paths + I.path_off + s0, I.path_len - s0);
        sb_c(o, '\n');
        if (I.flags & SBX_I_DIR) {
            (*nd)++;
            const char *add = last ? "    " : "\xe2\x94\x82\xc2\xa0\xc2\xa0 ";   // GNU tree in UTF-8: NBSPs
            uint32_t al = sbx_strlen(add);
            if (np + al < 1024) {
                for (uint32_t z = 0; z < al; z++) prefix[np + z] = (uint8_t)add[z];
                sh_tree_rec(S, o, V->paths + I.path_off, I.path_len, prefix, np + al, nd, nf, depth + 1);
            }
        } else (*nf)++;
    }
}

SBX_HD static SBX_NOINLINE int bi_tree(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SbxArg root{(const uint8_t *)".", 1};
    for (int i = 1; i < argc; i++) { if (av[i].n && av[i].p[0] == '-') return SBX_UNSUPPORTED; root = av[i]; }
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    int r = sh_path(S, root, rel);
    if (r < 0) return SBX_UNSUPPORTED;
    sb_put(io->out, root.p, root.n); sb_c(io->out, '\n');
    uint8_t *prefix = (uint8_t *)sbx_alloc(S->C->A, 1024);
    if (!prefix) return SBX_UNSUPPORTED;
    long nd = 0, nf = 0;
    sh_tree_rec(S, io->out, rel, (uint32_t)r, prefix, 0, &nd, &nf, 0);
    sb_c(io->out, '\n'); sb_i(io->out, nd); sb_s(io->out, nd == 1 ? " directory, " : " directories, ");
    sb_i(io->out, nf); sb_s(io->out, nf == 1 ? " file\n" : " files\n");
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_nl(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const uint8_t *d = io->in; uint32_t n = io->nin;
    if (argc > 2) return SBX_UNSUPPORTED;
    if (argc == 2 && !sh_readfile(S, io, "nl", av[1], &d, &n)) return 1;
    long ln = 1;
    for (uint32_t k = 0; k < n;) {
        uint32_t e = k; while (e < n && d[e] != '\n') e++;
        if (e > k) { sb_upad(io->out, (uint64_t)ln++, 6, ' '); sb_c(io->out, '\t'); }
        else sb_s(io->out, "       ");
        sb_put(io->out, d + k, e - k); sb_c(io->out, '\n');
        k = e + 1;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_env(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    (void)argc; (void)av; (void)io;
    S->why = "env";             // bash's environment order is not modeled
    return SBX_UNSUPPORTED;
}

// ------------------------------------------------------------------ dispatch / executor
SBX_HD static int sh_run_argv(SbxSh *S, int argc, SbxArg *av, SbxIO *io);

SBX_HD static SBX_NOINLINE int bi_xargs(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    int i = 1; long per = 0; bool nul = false, noempty = false, nldelim = false; const uint8_t *rep = 0; uint32_t nrep = 0;
    while (i < argc && av[i].n > 1 && av[i].p[0] == '-') {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "--")) { i++; break; }
        if (sbx_eqs(a.p, a.n, "--null")) { nul = true; i++; continue; }
        if (sbx_eqs(a.p, a.n, "--no-run-if-empty")) { noempty = true; i++; continue; }
        if (a.p[1] == '-') { S->why = "xargs long option"; return SBX_UNSUPPORTED; }
        bool stop = false;
        for (uint32_t k = 1; k < a.n && !stop; k++) {
            uint8_t c = a.p[k];
            if (c == '0') nul = true;
            else if (c == 'r') noempty = true;
            else if (c == 'n' || c == 'I' || c == 'd') {
                SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
                if (!v.p) return SBX_UNSUPPORTED;
                if (c == 'n') { if (!sh_num(v, &per) || per < 1) return SBX_UNSUPPORTED; }
                else if (c == 'I') { rep = v.p; nrep = v.n; if (!nrep) return SBX_UNSUPPORTED; }
                else { if (sbx_eqs(v.p, v.n, "\\n") || sbx_eqs(v.p, v.n, "\n")) nldelim = true; else return SBX_UNSUPPORTED; }
                stop = true;
            } else { S->why = "xargs option"; return SBX_UNSUPPORTED; }
        }
        i++;
    }
    if (io->nin > 100000) { S->why = "xargs input past one command line"; return SBX_UNSUPPORTED; }
    io->took = 1;
    SbxArg echo{(const uint8_t *)"echo", 4};
    int nbase = argc - i;
    SbxArg *base = av + i;
    if (!nbase) { base = &echo; nbase = 1; }
    if (sbx_eqs(base[0].p, base[0].n, "xargs")) { S->why = "nested xargs"; return SBX_UNSUPPORTED; }   // recursion (GPU stack)
    {
        static const char *shell_only[] = {"cd", "read", "export", "set", "unset", "exit", "return", "local", "declare", "source", ".",
                                           "eval", "shift", "shopt", "let", "break", "continue", "exec", "wait", "true", "false", ":"};
        for (unsigned k = 0; k < sizeof(shell_only) / sizeof(shell_only[0]); k++) if (sbx_eqs(base[0].p, base[0].n, shell_only[k])) { S->why = "xargs of a shell builtin"; return SBX_UNSUPPORTED; }
    }
    // tokens from stdin
    int cap = 4096;
    SbxArg *tok = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * cap);
    if (!tok) return SBX_UNSUPPORTED;
    int nt = 0;
    for (uint32_t k = 0; k < io->nin && nt < cap;) {
        if (nldelim) { uint32_t e = k; while (e < io->nin && io->in[e] != '\n') e++; tok[nt++] = SbxArg{io->in + k, e - k}; k = e + 1; continue; }
        if (nul) { uint32_t e = k; while (e < io->nin && io->in[e]) e++; if (e > k) tok[nt++] = SbxArg{io->in + k, e - k}; k = e + 1; continue; }
        if (rep) { uint32_t e = k; while (e < io->nin && io->in[e] != '\n') e++; if (e > k) tok[nt++] = SbxArg{io->in + k, e - k}; k = e + 1; continue; }
        while (k < io->nin && (io->in[k] == ' ' || io->in[k] == '\n' || io->in[k] == '\t')) k++;
        uint32_t e = k; while (e < io->nin && io->in[e] != ' ' && io->in[e] != '\n' && io->in[e] != '\t') { if (io->in[e] == '\'' || io->in[e] == '"' || io->in[e] == '\\') return SBX_UNSUPPORTED; e++; }
        if (e > k) tok[nt++] = SbxArg{io->in + k, e - k};
        k = e;
    }
    SbxArg *argv2 = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (nbase + nt + 1));
    if (!argv2) return SBX_UNSUPPORTED;
    int st = 0;
    SbxIO sub{(const uint8_t *)"", 0, io->out, io->err};
    if (rep) {
        for (int t = 0; t < nt; t++) {
            for (int b = 0; b < nbase; b++) {
                // replace occurrences of rep in base[b]
                const SbxArg &x = base[b];
                uint8_t *buf = (uint8_t *)sbx_alloc(S->C->A, x.n * (tok[t].n + 1) + 1);
                if (!buf) return SBX_UNSUPPORTED;
                uint32_t o = 0;
                for (uint32_t z = 0; z < x.n;) {
                    if (z + nrep <= x.n && sbx_eq(x.p + z, nrep, rep, nrep)) { for (uint32_t q = 0; q < tok[t].n; q++) buf[o++] = tok[t].p[q]; z += nrep; }
                    else buf[o++] = x.p[z++];
                }
                argv2[b] = SbxArg{buf, o};
            }
            int r = sh_run_argv(S, nbase, argv2, &sub);
            if (r == SBX_UNSUPPORTED) return r;
            if (r) st = 123;
        }
        return st;
    }
    if (!nt) { if (noempty || rep) return 0; int r = sh_run_argv(S, nbase, base, &sub); return r == SBX_UNSUPPORTED ? r : (r ? 123 : 0); }
    long chunk = per > 0 && per < nt ? per : nt;      // (int) of a huge -n would wrap negative
    for (int t = 0; t < nt; t += (int)chunk) {
        int a = 0;
        for (int b = 0; b < nbase; b++) argv2[a++] = base[b];
        for (int q = t; q < nt && q < t + chunk; q++) argv2[a++] = tok[q];
        int r = sh_run_argv(S, a, argv2, &sub);
        if (r == SBX_UNSUPPORTED) return r;
        if (r) st = 123;
    }
    return st;
}

// GCPU's C toolchain programs (sbx_make.h, included below)
SBX_HD static SBX_NOINLINE int sbx_make_main(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
SBX_HD static SBX_NOINLINE int bi_install(SbxSh *S, int argc, SbxArg *av, SbxIO *io);
SBX_HD static inline bool sbx_cc_name(const SbxArg &c);

// diff / cmp: only the answers that do not depend on a diff algorithm (kept out of sh_run_argv's frame)
SBX_HD static SBX_NOINLINE int bi_diffcmp(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const SbxArg &c = av[0];
    auto is = [&](const char *s) { return sbx_eqs(c.p, c.n, s); };
        // only the answers that do not depend on a diff algorithm: identical inputs, or -q / cmp -s
        bool brief = false, silent = false; int ops[2], no = 0;
        for (int i = 1; i < argc; i++) {
            if (sbx_eqs(av[i].p, av[i].n, "-q") || sbx_eqs(av[i].p, av[i].n, "--brief")) brief = true;
            else if (is("cmp") && (sbx_eqs(av[i].p, av[i].n, "-s") || sbx_eqs(av[i].p, av[i].n, "--quiet") || sbx_eqs(av[i].p, av[i].n, "--silent"))) silent = true;
            else if (av[i].n > 1 && av[i].p[0] == '-' && !(sbx_eqs(av[i].p, av[i].n, "-u") && is("diff"))) { S->why = "diff option"; return SBX_UNSUPPORTED; }
            else if (av[i].n > 1 && av[i].p[0] == '-') {}
            else { if (no >= 2) return SBX_UNSUPPORTED; ops[no++] = i; }
        }
        if (no != 2) return SBX_UNSUPPORTED;
        const uint8_t *d[2]; uint32_t n[2];
        for (int k = 0; k < 2; k++) {
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            const SbxArg &a = av[ops[k]];
            if (!(a.n == 10 && sbx_eq(a.p, 8, (const uint8_t *)"/dev/fd/", 8)) && !(a.n == 1 && a.p[0] == '-')) {
                int r = sh_path(S, a, rel);
                if (r < 0) return SBX_UNSUPPORTED;
                int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
                if (idx < 0) { S->why = "diff of a missing file or a directory"; return SBX_UNSUPPORTED; }
                if (S->C->V->ino[idx].flags & SBX_I_DIR) { S->why = "diff of a directory"; return SBX_UNSUPPORTED; }
            }
            SbxIO eio = *io;
            if (!sh_readfile(S, &eio, "diff", a, &d[k], &n[k])) return SBX_UNSUPPORTED;
        }
        if (sbx_eq(d[0], n[0], d[1], n[1])) return 0;
        if (is("cmp") && silent) return 1;
        if (is("diff") && brief) {
            sb_s(io->out, "Files "); sb_put(io->out, av[ops[0]].p, av[ops[0]].n); sb_s(io->out, " and ");
            sb_put(io->out, av[ops[1]].p, av[ops[1]].n); sb_s(io->out, " differ\n");
            return 1;
        }
        S->why = "diff of different inputs";
        return SBX_UNSUPPORTED;
}

SBX_HD static SBX_NOINLINE int bi_subsh_c(SbxSh *P, int argc, SbxArg *av, SbxIO *io);   // sbx_tools2b.h
SBX_HD static SBX_NOINLINE int sh_run_argv(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (argc == 0) return 0;
    const SbxArg &c = av[0];
    auto is = [&](const char *s) { return sbx_eqs(c.p, c.n, s); };
    if (argc == 2 && sbx_eqs(av[1].p, av[1].n, "--version")) {
        const char *t = sbx_version_text(c.p, c.n);
        if (t) { sb_s(io->out, t); return 0; }
        if (is("awk") || is("mawk")) { sb_s(io->err, is("awk") ? "awk: not an option: --version\n" : "mawk: not an option: --version\n"); return 2; }
        if (is("xxd")) { sb_s(io->err, "xxd V1.10 27oct98 by Juergen Weigert\n"); return 0; }
    }
    if ((is("awk") || is("mawk")) && argc == 2 && (sbx_eqs(av[1].p, av[1].n, "-Wversion") || sbx_eqs(av[1].p, av[1].n, "-Wv"))) goto mawk_version;
    if ((is("awk") || is("mawk")) && argc == 3 && sbx_eqs(av[1].p, av[1].n, "-W") && (sbx_eqs(av[2].p, av[2].n, "version") || sbx_eqs(av[2].p, av[2].n, "v"))) {
    mawk_version:
        sb_s(io->out, "mawk 1.3.4 20200120\nCopyright 2008-2019,2020, Thomas E. Dickey\nCopyright 1991-1996,2014, Michael D. Brennan\n\n");
        sb_s(io->err, "random-funcs:       srandom/random\nregex-funcs:        internal\ncompiled limits:\nsprintf buffer      8192\nmaximum-integer     2147483647\n");
        return 0;
    }
    if (is("xxd") && argc == 2 && sbx_eqs(av[1].p, av[1].n, "-v")) { sb_s(io->err, "xxd V1.10 27oct98 by Juergen Weigert\n"); return 0; }
    { int r2 = sbx_tools2_run(S, argc, av, io); if (r2 != SBX_T2_NONE) return r2; }   // sbx_tools2.h
    if (is("echo")) return bi_echo(S, argc, av, io);
    if (is("printf")) return bi_printf(S, argc, av, io);
    if (is("cd")) return bi_cd(S, argc, av, io);
    if (is("pwd")) { sh_pwd(S, io->out); sb_c(io->out, '\n'); return 0; }
    if (is("cat")) return bi_cat(S, argc, av, io);
    if (is("head")) return bi_headtail(S, argc, av, io, false);
    if (is("tail")) {
        for (int i = 1; i < argc; i++) if (sbx_eqs(av[i].p, av[i].n, "-f") || sbx_eqs(av[i].p, av[i].n, "-F")) { S->why = "tail -f"; return SBX_UNSUPPORTED; }
        return bi_headtail(S, argc, av, io, true);
    }
    if (is("wc")) return bi_wc(S, argc, av, io);
    if (is("ls")) return bi_ls(S, argc, av, io);
    if (is("grep") || is("egrep") || is("fgrep")) {
        if (is("egrep") || is("fgrep")) {   // egrep = grep -E, fgrep = grep -F
            SbxArg *a2 = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (argc + 1));
            if (!a2) return SBX_UNSUPPORTED;
            a2[0] = SbxArg{(const uint8_t *)"grep", 4}; a2[1] = SbxArg{(const uint8_t *)(is("egrep") ? "-E" : "-F"), 2};
            for (int i = 1; i < argc; i++) a2[i + 1] = av[i];
            return bi_grep(S, argc + 1, a2, io, false);
        }
        return bi_grep(S, argc, av, io, false);
    }
    if (is("rg")) return bi_grep(S, argc, av, io, true);
    if (is("awk") || is("mawk")) return bi_awk(S, argc, av, io);
    if (is("od")) return bi_od(S, argc, av, io);
    if (is("diff") || is("cmp")) return bi_diffcmp(S, argc, av, io);
    if (is("jq")) return bi_jq(S, argc, av, io);
    if (is("xxd")) return bi_xxd(S, argc, av, io);
    if (is("md5sum")) return bi_digest(S, argc, av, io, false);
    if (is("sha256sum")) return bi_digest(S, argc, av, io, true);
    if (is("find")) return bi_find(S, argc, av, io);
    if (is("sort")) return bi_sort(S, argc, av, io);
    if (is("uniq")) return bi_uniq(S, argc, av, io);
    if (is("cut")) return bi_cut(S, argc, av, io);
    if (is("tr")) return bi_tr(S, argc, av, io);
    if (is("sed")) return bi_sed(S, argc, av, io);
    if (is("mkdir")) return bi_mkdir(S, argc, av, io);
    if (is("touch")) return bi_touch(S, argc, av, io);
    if (is("rm")) return bi_rm(S, argc, av, io, false);
    if (is("rmdir")) return bi_rm(S, argc, av, io, true);
    if (is("cp")) return bi_cpmv(S, argc, av, io, false);
    if (is("mv")) return bi_cpmv(S, argc, av, io, true);
    if (is("basename")) return bi_basename(S, argc, av, io, false);
    if (is("dirname")) return bi_basename(S, argc, av, io, true);
    if (is("realpath") || is("readlink")) {
        for (int i = 1; i < argc; i++) {
            if (av[i].n && av[i].p[0] == '-') { if (is("readlink") && sbx_eqs(av[i].p, av[i].n, "-f")) continue; return SBX_UNSUPPORTED; }
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX); int r = sh_path(S, av[i], rel);
            if (r < 0) return SBX_UNSUPPORTED;
            sb_relpath(io->out, rel, (uint32_t)r); sb_c(io->out, '\n');
        }
        return 0;
    }
    if (is("true") || is(":")) return 0;
    if (is("false")) return 1;
    if (is("test")) return bi_test(S, argc, av, io, false);
    if (is("[")) return bi_test(S, argc, av, io, true);
    if (is("tee")) return bi_tee(S, argc, av, io);
    if (is("sleep")) return 0;          // nothing else runs in this agent's world while it waits
    if (is("chmod")) return bi_chmod(S, argc, av, io);
    if (is("seq")) return bi_seq(S, argc, av, io);
    if (is("tree")) return bi_tree(S, argc, av, io);
    if (is("nl")) return bi_nl(S, argc, av, io);
    if (is("xargs")) return bi_xargs(S, argc, av, io);
    if (is("env") || is("printenv")) return bi_env(S, argc, av, io);
    if (is("whoami")) { sb_s(io->out, "agent\n"); return 0; }
    if (is("export")) {
        for (int i = 1; i < argc; i++) {
            uint32_t e = 0; while (e < av[i].n && av[i].p[e] != '=') e++;
            if (e < av[i].n && !sh_setvar(S, av[i].p, e, av[i].p + e + 1, av[i].n - e - 1)) return SBX_UNSUPPORTED;
        }
        return 0;
    }
    if (is("unset")) {
        for (int i = 1; i < argc; i++) for (int k = 0; k < S->nvar; k++)
            if (sbx_eq(S->var[k].name, S->var[k].nlen, av[i].p, av[i].n)) { S->var[k] = S->var[--S->nvar]; break; }
        return 0;
    }
    if (is("exit")) { long v = 0; if (argc > 1 && !sh_num(av[1], &v)) { S->why = "exit argument"; return SBX_UNSUPPORTED; } S->exited = true; return (int)(v & 255); }
    // timeout DURATION COMMAND...: the command (a GPU call cannot hang: python3 has an instruction budget)
    if (is("timeout")) {
        int i = 1;
        while (i < argc && av[i].n > 1 && av[i].p[0] == '-') {
            if (sbx_eqs(av[i].p, av[i].n, "-s") || sbx_eqs(av[i].p, av[i].n, "-k")) i += 2;
            else if (sbx_eqs(av[i].p, av[i].n, "--preserve-status") || sbx_eqs(av[i].p, av[i].n, "--foreground")) i++;
            else { S->why = "timeout option"; return SBX_UNSUPPORTED; }
        }
        if (i + 1 >= argc) { S->why = "timeout form"; return SBX_UNSUPPORTED; }
        return sh_run_argv(S, argc - i - 1, av + i + 1, io);
    }
    // sh -c / bash -c invoked via xargs, find -exec, or timeout
    if ((is("sh") || is("bash") || is("/bin/sh") || is("/bin/bash")) && argc >= 3 && sbx_eqs(av[1].p, av[1].n, "-c"))
        return bi_subsh_c(S, argc, av, io);
    // git: native GPU git (sbx_git.h); never declines (unsupported forms answer "not available on this GPU system")
    if (is("git") || is("/usr/bin/git")) return bi_git(S, argc, av, io);
    // sqlite3: routed to GPU CPython's built-in _sqlite3 (SQLite 3.55.0 on the GPU)
    if ((is("sqlite3") || is("/usr/bin/sqlite3")) && S->gpu_only) {
#if defined(SBX_PY_RUN) && defined(__CUDA_ARCH__)
        static const char kSqlCli[] =
            "import sys, sqlite3, csv\n"
            "args = sys.argv[1:]\n"
            "hdr = False; mode = 'list'; sep = '|'; cmds = []; pos = []\n"
            "i = 0\n"
            "while i < len(args):\n"
            "  a = args[i]\n"
            "  if a in ('-header', '--header'): hdr = True\n"
            "  elif a in ('-noheader', '--noheader'): hdr = False\n"
            "  elif a in ('-csv', '--csv'): mode = 'csv'\n"
            "  elif a in ('-column', '--column'): mode = 'col'\n"
            "  elif a in ('-list', '--list', '-batch', '--batch'): pass\n"
            "  elif a in ('-separator', '--separator') and i + 1 < len(args): i += 1; sep = args[i]\n"
            "  elif a in ('-cmd', '--cmd') and i + 1 < len(args): i += 1; cmds.append(args[i])\n"
            "  elif a.startswith('-'): pass\n"
            "  else: pos.append(a)\n"
            "  i += 1\n"
            "db = pos[0] if pos else ':memory:'\n"
            "sqls = cmds + (pos[1:] if len(pos) > 1 else [sys.stdin.read()])\n"
            "con = sqlite3.connect(db)\n"
            "cur = con.cursor()\n"
            "for s in sqls:\n"
            "  for st in [x.strip() for x in s.split(';') if x.strip()]:\n"
            "    cur.execute(st)\n"
            "    if cur.description:\n"
            "      cols = [d[0] for d in cur.description]\n"
            "      rows = cur.fetchall()\n"
            "      if mode == 'csv':\n"
            "        w = csv.writer(sys.stdout, lineterminator='\\n')\n"
            "        if hdr: w.writerow(cols)\n"
            "        for r in rows: w.writerow(['' if v is None else v for v in r])\n"
            "      else:\n"
            "        s2 = '  ' if mode == 'col' else sep\n"
            "        if hdr: print(s2.join(cols))\n"
            "        for r in rows: print(s2.join('' if v is None else str(v) for v in r))\n"
            "con.commit(); con.close()\n";
        SbxArg *pav = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (argc + 3));
        if (!pav) return SBX_UNSUPPORTED;
        pav[0] = SbxArg{(const uint8_t *)"python3", 7};
        pav[1] = SbxArg{(const uint8_t *)"-c", 2};
        pav[2] = SbxArg{(const uint8_t *)kSqlCli, sizeof(kSqlCli) - 1};
        for (int k = 1; k < argc; k++) pav[k + 2] = av[k];
        return SBX_PY_RUN(S, argc + 2, pav, io);
#else
        S->why = "python3 is not available here"; S->why_arg = c;
        return SBX_UNSUPPORTED;
#endif
    }
    // python3: CPython 3.12 on the GPU (agentd's pyvm: SBX_PY_RUN); declined where it is not available
    if (is("python3") || is("python") || is("python3.12") || is("/usr/bin/python3") || is("/usr/bin/python") ||
        is("/usr/local/bin/python3")) {
#if defined(SBX_PY_RUN) && defined(__CUDA_ARCH__)
        return SBX_PY_RUN(S, argc, av, io);
#else
        S->why = "python3 is not available here"; S->why_arg = c;
        return SBX_UNSUPPORTED;
#endif
    }
    // make / install / cc, gcc, ar: GCPU's C toolchain (sbx_make.h; compiles and C programs run in agentd's cvm: SBX_CC_RUN)
    if (is("make") || is("gmake") || is("/usr/bin/make")) return sbx_make_main(S, argc, av, io);
    if (is("install") || is("/usr/bin/install")) return bi_install(S, argc, av, io);
    if (sbx_cc_name(c)) {
#if defined(SBX_CC_RUN) && defined(__CUDA_ARCH__)
        return SBX_CC_RUN(S, argc, av, io);
#else
        S->why = "the C toolchain is not available here"; S->why_arg = c;
        return SBX_UNSUPPORTED;
#endif
    }
#ifdef SBX_NET_RUN
    // curl: GCPU's GPU network stack (sbx_net.h: TCP/IP, TLS 1.3, HTTP/1.1 in device code)
    if (is("curl") || is("/usr/bin/curl")) return SBX_NET_RUN(S, argc, av, io);
#endif
    static const char *known[] = {"not a GPU builtin: od", "not a GPU builtin: xxd", "not a GPU builtin: jq", "not a GPU builtin: diff",
        "not a GPU builtin: cmp", "not a GPU builtin: md5sum", "not a GPU builtin: sha256sum", "not a GPU builtin: file",
        "not a GPU builtin: bc", "not a GPU builtin: stat", "not a GPU builtin: du", "not a GPU builtin: comm",
        "not a GPU builtin: paste", "not a GPU builtin: join", "not a GPU builtin: column", "not a GPU builtin: rev",
        "not a GPU builtin: tac", "not a GPU builtin: hexdump", "not a GPU builtin: base64", "not a GPU builtin: shellcheck",
        "not a GPU builtin: busybox", "not a GPU builtin: gawk", "not a GPU builtin: expr", "not a GPU builtin: fold",
        "not a GPU builtin: ps", "not a GPU builtin: cksum", "not a GPU builtin: install",
        "not a GPU builtin: ln", "not a GPU builtin: tr", "not a GPU builtin: iconv", "not a GPU builtin: strings"};
    for (unsigned k = 0; k < sizeof(known) / sizeof(known[0]); k++) if (is(known[k] + 19)) { S->why = known[k]; S->why_arg = c; return SBX_UNSUPPORTED; }
    S->why = "not a GPU builtin"; S->why_arg = c;
    return SBX_UNSUPPORTED;
}

#include "sbx_sh_run.h"
#include "sbx_tools2b.h"   // time, timeout / env / nohup wrappers (need the executor)
#include "sbx_make.h"   // make, install, the C toolchain names
