// sbx_git_diff.h - GPU git, part 2: ignore rules, work-tree scan, diff queues, rename detection (diffcore-rename +
// diffcore-delta ports) and the diff output formats (patch, --stat, --numstat, --name-only, --name-status, summary).
#pragma once
#include "sbx_git_core.h"

// ------------------------------------------------------------------ path quoting (core.quotePath = true)
SBX_HD static inline bool gneeds_quote(const uint8_t *p, uint32_t n) {
    for (uint32_t k = 0; k < n; k++) { uint8_t c = p[k]; if (c < 0x20 || c == '"' || c == '\\' || c >= 0x7f) return true; }
    return false;
}
SBX_HD static SBX_NOINLINE void gquote_body(SbxBuf *b, const uint8_t *p, uint32_t n) {
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = p[k];
        if (c == '"' || c == '\\') { sb_c(b, '\\'); sb_c(b, (char)c); }
        else if (c == '\n') sb_s(b, "\\n");
        else if (c == '\t') sb_s(b, "\\t");
        else if (c == '\a') sb_s(b, "\\a");
        else if (c == '\b') sb_s(b, "\\b");
        else if (c == '\f') sb_s(b, "\\f");
        else if (c == '\r') sb_s(b, "\\r");
        else if (c == '\v') sb_s(b, "\\v");
        else if (c < 0x20 || c >= 0x7f) { sb_c(b, '\\'); sb_c(b, (char)('0' + (c >> 6))); sb_c(b, (char)('0' + ((c >> 3) & 7))); sb_c(b, (char)('0' + (c & 7))); }
        else sb_c(b, (char)c);
    }
}
SBX_HD static inline void gquote_sp(SbxBuf *b, const uint8_t *p, uint32_t n) {
    bool sp = false; for (uint32_t k = 0; k < n; k++) if (p[k] == ' ') sp = true;
    if (!sp && !gneeds_quote(p, n)) { sb_put(b, p, n); return; }
    sb_c(b, '"'); gquote_body(b, p, n); sb_c(b, '"');
}
SBX_HD static inline void gquote_c(SbxBuf *b, const uint8_t *p, uint32_t n) {
    if (!gneeds_quote(p, n)) { sb_put(b, p, n); return; }
    sb_c(b, '"'); gquote_body(b, p, n); sb_c(b, '"');
}
// "a/" + path, quoted as one string when needed
SBX_HD static inline void gquote_pfx(SbxBuf *b, const char *pfx, const uint8_t *p, uint32_t n) {
    if (!gneeds_quote(p, n)) { sb_s(b, pfx); sb_put(b, p, n); return; }
    sb_c(b, '"'); sb_s(b, pfx); gquote_body(b, p, n); sb_c(b, '"');
}
// a repo path shown relative to the cwd prefix (status): "../x" etc.
SBX_HD static SBX_NOINLINE void grelpath(G *g, SbxBuf *b, const uint8_t *p, uint32_t n, bool quote, bool quote_sp = false) {
    uint32_t c = 0;
    // common leading directories
    uint32_t i = 0;
    while (i < g->npfx && i < n && g->pfx[i] == p[i]) { if (p[i] == '/') c = i + 1; i++; }
    uint8_t *t = (uint8_t *)sbx_alloc(g->A, n + 3 * 64 + 4);
    if (!t) { gquote_c(b, p, n); return; }
    uint32_t o = 0;
    for (uint32_t k = c; k < g->npfx; k++) if (g->pfx[k] == '/') { if (o + 3 > 3 * 64) break; t[o++] = '.'; t[o++] = '.'; t[o++] = '/'; }
    for (uint32_t k = c; k < n; k++) t[o++] = p[k];
    if (o == 0) { t[o++] = '.'; t[o++] = '/'; }
    if (quote_sp) gquote_sp(b, t, o); else if (quote) gquote_c(b, t, o); else sb_put(b, t, o);
}

// ------------------------------------------------------------------ wildmatch (git's dowild semantics, iterative)
#define GWM_PATHNAME 1
#define GWM_CASEFOLD 2
SBX_HD static SBX_NOINLINE bool gwildmatch(const uint8_t *p, uint32_t np, const uint8_t *t, uint32_t nt, int flags, uint64_t *work) {
    struct Bt { uint32_t pi, ti; uint8_t ms; };
    Bt bt[16]; int nbt = 0;     // backtrack points (one per pending star): 16 bounds the GPU stack frame
    uint32_t pi = 0, ti = 0;
    bool pathname = flags & GWM_PATHNAME;
    for (;;) {
        if (work && ++*work > SBX_MATCH_WORK) return false;
        bool fail = false;
        if (pi >= np) { if (ti >= nt) return true; fail = true; }
        else {
            uint8_t c = p[pi];
            if (c == '*') {
                uint32_t ps = pi; while (pi < np && p[pi] == '*') pi++;
                bool ms;
                if (pathname && pi - ps >= 2) {
                    if ((ps == 0 || p[ps - 1] == '/') && (pi >= np || p[pi] == '/')) {
                        ms = true;
                        if (pi < np && p[pi] == '/' && nbt < 16) bt[nbt++] = Bt{pi + 1, ti, 2};   // "**/" matches no directory
                    } else ms = false;
                } else ms = !pathname;
                if (pi >= np) {
                    if (!ms) { for (uint32_t k = ti; k < nt; k++) if (t[k] == '/') { fail = true; break; } }
                    if (!fail) return true;
                } else {
                    // try the star consuming 0 chars now; resume with one more char on failure
                    if (ti < nt && (ms || t[ti] != '/') && nbt < 16) bt[nbt++] = Bt{ps, ti + 1, (uint8_t)(ms ? 1 : 0)};
                    continue;
                }
            } else if (ti >= nt) fail = true;
            else if (c == '?') { if (pathname && t[ti] == '/') fail = true; else { pi++; ti++; continue; } }
            else if (c == '[') {
                uint32_t j = pi + 1; bool neg = false, ok = false;
                if (j < np && (p[j] == '!' || p[j] == '^')) { neg = true; j++; }
                uint8_t x = t[ti]; if (flags & GWM_CASEFOLD) x = glower(x);
                bool first = true;
                while (j < np && (p[j] != ']' || first)) {
                    first = false;
                    if (p[j] == '[' && j + 1 < np && p[j + 1] == ':') {
                        uint32_t e = j + 2; while (e + 1 < np && !(p[e] == ':' && p[e + 1] == ']')) e++;
                        const uint8_t *cl = p + j + 2; uint32_t cn = e - j - 2; uint8_t y = t[ti];
                        bool m = false;
                        if (sbx_eqs(cl, cn, "alpha")) m = (y | 32) >= 'a' && (y | 32) <= 'z';
                        else if (sbx_eqs(cl, cn, "digit")) m = y >= '0' && y <= '9';
                        else if (sbx_eqs(cl, cn, "alnum")) m = ((y | 32) >= 'a' && (y | 32) <= 'z') || (y >= '0' && y <= '9');
                        else if (sbx_eqs(cl, cn, "space")) m = y == ' ' || (y >= 9 && y <= 13);
                        else if (sbx_eqs(cl, cn, "upper")) m = y >= 'A' && y <= 'Z';
                        else if (sbx_eqs(cl, cn, "lower")) m = y >= 'a' && y <= 'z';
                        else if (sbx_eqs(cl, cn, "xdigit")) m = ghexv(y) >= 0;
                        else if (sbx_eqs(cl, cn, "punct")) m = (y >= 33 && y <= 47) || (y >= 58 && y <= 64) || (y >= 91 && y <= 96) || (y >= 123 && y <= 126);
                        if (m) ok = true;
                        j = e + 2; continue;
                    }
                    uint8_t lo = p[j]; if (lo == '\\' && j + 1 < np) lo = p[++j];
                    uint8_t hi = lo;
                    if (j + 2 < np && p[j + 1] == '-' && p[j + 2] != ']') { hi = p[j + 2]; if (hi == '\\' && j + 3 < np) { hi = p[j + 3]; j++; } j += 3; } else j++;
                    if (flags & GWM_CASEFOLD) { lo = glower(lo); hi = glower(hi); }
                    if (x >= lo && x <= hi) ok = true;
                }
                if (j >= np) fail = true;
                else if (ok == neg || (pathname && t[ti] == '/')) fail = true;
                else { pi = j + 1; ti++; continue; }
            } else {
                if (c == '\\' && pi + 1 < np) c = p[++pi];
                uint8_t x = t[ti];
                if ((flags & GWM_CASEFOLD) ? glower(c) == glower(x) : c == x) { pi++; ti++; continue; }
                fail = true;
            }
        }
        if (fail) {
            if (!nbt) return false;
            Bt b = bt[--nbt];
            if (b.ms == 2) { pi = b.pi; ti = b.ti; continue; }
            // resume a star at pattern ps with text position ti: re-scan the stars and continue after them
            uint32_t ps = b.pi; uint32_t pe = ps; while (pe < np && p[pe] == '*') pe++;
            if (b.ti < nt && (b.ms || t[b.ti] != '/') && nbt < 16) bt[nbt++] = Bt{ps, b.ti + 1, b.ms};
            pi = pe; ti = b.ti;
        }
    }
}

// ------------------------------------------------------------------ ignore rules
struct GIgn { const uint8_t *pat; uint32_t n; const uint8_t *base; uint32_t nbase; uint8_t neg, dironly, noslash; GStr src; uint32_t line; const uint8_t *raw; uint32_t nraw; };
struct GIgnSet { GIgn *r; int n, cap; bool loaded; };
SBX_HD static SBX_NOINLINE void gign_parse(G *g, GIgnSet *s, const uint8_t *d, uint32_t n, const uint8_t *base, uint32_t nbase, GStr src = GStr{0, 0}) {
    uint32_t i = 0, lineno = 0;
    while (i < n) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        uint32_t a = i, b = e;
        i = e + 1; lineno++;
        if (b > a && d[b - 1] == '\r') b--;
        if (a >= b || d[a] == '#') continue;
        // trailing spaces unless escaped
        while (b > a && d[b - 1] == ' ' && !(b - 1 > a && d[b - 2] == '\\')) b--;
        if (a >= b) continue;
        GIgn r; r.neg = 0; r.dironly = 0; r.noslash = 1; r.base = base; r.nbase = nbase; r.src = src; r.line = lineno; r.raw = d + a; r.nraw = b - a;
        if (d[a] == '!') { r.neg = 1; a++; }
        else if (d[a] == '\\' && a + 1 < b && (d[a + 1] == '!' || d[a + 1] == '#')) a++;
        if (a >= b) continue;
        if (d[b - 1] == '/') { r.dironly = 1; b--; }
        if (a >= b) continue;
        for (uint32_t k = a; k < b; k++) if (d[k] == '/') r.noslash = 0;
        if (!r.noslash && d[a] == '/') a++;
        r.pat = d + a; r.n = b - a;
        if (s->n >= s->cap) {
            int nc = s->cap * 2 + 16;
            GIgn *nr = (GIgn *)gal(g, sizeof(GIgn) * nc); if (!nr) return;
            for (int k = 0; k < s->n; k++) nr[k] = s->r[k];
            s->r = nr; s->cap = nc;
        }
        s->r[s->n++] = r;
    }
}
SBX_HD static SBX_NOINLINE void gign_load(G *g, GIgnSet *s) {
    if (s->loaded) return;
    s->loaded = true;
    const uint8_t *d; uint32_t n;
    const GitCfgE *xf = gcfg_get(g, "core.excludesFile");
    if (xf) {
        uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX);
        int r = rel ? sbx_path_norm(g->S->cwd, g->S->ncwd, xf->val.p, xf->val.n, rel) : -1;
        if (xf->val.n > 2 && xf->val.p[0] == '~' && xf->val.p[1] == '/') { GStr h = ghome_path(g, ""); uint8_t *q = (uint8_t *)gal(g, h.n + xf->val.n); if (q) { gcpy(q, h.p, h.n); gcpy(q + h.n, xf->val.p + 2, xf->val.n - 2); rel = q; r = (int)(h.n + xf->val.n - 2); } }
        if (r > 0 && gv_read(g, GStr{rel, (uint32_t)r}, &d, &n)) gign_parse(g, s, d, n, (const uint8_t *)"", 0);
    } else {
        GStr x = ghome_path(g, ".config/git/ignore");
        if (x.n && gv_read(g, x, &d, &n)) gign_parse(g, s, d, n, (const uint8_t *)"", 0);
    }
    if (gv_read(g, gpath(g, "info/exclude"), &d, &n)) gign_parse(g, s, d, n, (const uint8_t *)"", 0, gs(".git/info/exclude"));
    // .gitignore files of the work tree, shallow first
    int cnt = 0;
    for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, g->wt, g->nwt, false)) cnt++;
    int *ix = (int *)gal(g, 4ull * (cnt + 1)); int m = 0;
    if (!ix) return;
    for (uint32_t k = 0; k < g->V->n_ino; k++) {
        if (!sbx_vfs_under(g->V, (int)k, g->wt, g->nwt, false)) continue;
        const SbxInode &I = g->V->ino[k];
        if (I.flags & SBX_I_DIR) continue;
        const uint8_t *p = g->V->paths + I.path_off; uint32_t pn = I.path_len;
        if (pn < 10 || !sbx_eq(p + pn - 10, 10, (const uint8_t *)".gitignore", 10) || (pn > 10 && p[pn - 11] != '/')) continue;
        if (pn - 10 > g->ngd - 4 && gpre(p + (g->nwt ? g->nwt + 1 : 0), pn, ".git/")) continue;
        ix[m++] = (int)k;
    }
    auto depth = [&](int k) { const SbxInode &I = g->V->ino[k]; int c = 0; for (uint32_t j = 0; j < I.path_len; j++) if (g->V->paths[I.path_off + j] == '/') c++; return c; };
    for (int a = 1; a < m; a++) { int t = ix[a], b = a - 1; while (b >= 0 && depth(ix[b]) > depth(t)) { ix[b + 1] = ix[b]; b--; } ix[b + 1] = t; }
    uint32_t skip = g->nwt ? g->nwt + 1 : 0;
    for (int a = 0; a < m; a++) {
        const SbxInode &I = g->V->ino[ix[a]];
        const uint8_t *p = g->V->paths + I.path_off + skip; uint32_t pn = I.path_len - skip;
        gign_parse(g, s, sbx_vfs_data(g->V, ix[a]), I.size, p, pn - 10, GStr{p, pn});
    }
}
// is the repo path (a directory when isdir) excluded by one rule set? -1 no decision, 0 re-included, 1 excluded
SBX_HD static SBX_NOINLINE int gign_match1(G *g, GIgnSet *s, const uint8_t *p, uint32_t n, bool isdir) {
    uint32_t bs = n; while (bs > 0 && p[bs - 1] != '/') bs--;
    for (int k = s->n - 1; k >= 0; k--) {
        const GIgn &r = s->r[k];
        if (r.dironly && !isdir) continue;
        if (r.nbase) { if (n <= r.nbase || !sbx_eq(p, r.nbase, r.base, r.nbase)) continue; }
        bool m;
        if (r.noslash) m = gwildmatch(r.pat, r.n, p + bs, n - bs, 0, &g->work);
        else m = gwildmatch(r.pat, r.n, p + r.nbase, n - r.nbase, GWM_PATHNAME, &g->work);
        if (m) return r.neg ? 0 : 1;
    }
    return -1;
}
SBX_HD static SBX_NOINLINE bool gignored(G *g, GIgnSet *s, const uint8_t *p, uint32_t n, bool isdir) {
    gign_load(g, s);
    if (!s->n) return false;
    for (uint32_t k = 0; k < n; k++) if (p[k] == '/' && gign_match1(g, s, p, k, true) == 1) return true;
    return gign_match1(g, s, p, n, isdir) == 1;
}

// ------------------------------------------------------------------ work-tree scan
struct GWFile { const uint8_t *path; uint32_t n; int32_t ino; uint8_t nested; };   // nested: a nested repository (shown as dir/)
SBX_HD static SBX_NOINLINE int gscan_wt(G *g, GWFile **out) {
    uint32_t skip = g->nwt ? g->nwt + 1 : 0;
    int cnt = 0;
    for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, g->wt, g->nwt, false)) cnt++;
    GWFile *f = (GWFile *)gal(g, sizeof(GWFile) * (cnt + 1));
    int *ord = (int *)gal(g, 4ull * (cnt + 1));
    if (!f || !ord) return 0;
    // nested repositories: directories holding a .git
    int n = 0;
    for (uint32_t k = 0; k < g->V->n_ino; k++) {
        if (!sbx_vfs_under(g->V, (int)k, g->wt, g->nwt, false)) continue;
        const SbxInode &I = g->V->ino[k];
        const uint8_t *p = g->V->paths + I.path_off + skip; uint32_t pn = I.path_len - skip;
        // skip our .git and anything in a .git
        bool inside = false;
        for (uint32_t j = 0; j + 4 <= pn; j++) if ((j == 0 || p[j - 1] == '/') && sbx_eq(p + j, 4, (const uint8_t *)".git", 4) && (j + 4 == pn || p[j + 4] == '/')) { inside = true; break; }
        if (inside) {
            // a nested repo: "<dir>/.git" itself -> record "<dir>" as nested (once)
            if (pn > 5 && sbx_eq(p + pn - 5, 5, (const uint8_t *)"/.git", 5)) {
                bool deeper = false;
                for (uint32_t j = 0; j + 5 < pn - 5; j++) if (sbx_eq(p + j, 5, (const uint8_t *)"/.git", 5) || (j == 0 && sbx_eq(p, 5, (const uint8_t *)".git/", 5))) deeper = true;
                if (!deeper) { f[n].path = p; f[n].n = pn - 5; f[n].ino = (int32_t)k; f[n].nested = 1; n++; }
            }
            continue;
        }
        if (I.flags & SBX_I_DIR) continue;
        f[n].path = p; f[n].n = pn; f[n].ino = (int32_t)k; f[n].nested = 0; n++;
    }
    // drop files inside nested repositories
    int m = 0;
    for (int a = 0; a < n; a++) {
        bool in = false;
        if (!f[a].nested) for (int b = 0; b < n; b++) if (f[b].nested && f[a].n > f[b].n && f[a].path[f[b].n] == '/' && sbx_eq(f[a].path, f[b].n, f[b].path, f[b].n)) { in = true; break; }
        if (!in) f[m++] = f[a];
    }
    n = m;
    for (int a = 0; a < n; a++) ord[a] = a;
    sbx_sort(ord, n, [&](int x, int y) { return sbx_cmp(f[x].path, f[x].n, f[y].path, f[y].n) < 0; });
    GWFile *s = (GWFile *)gal(g, sizeof(GWFile) * (n + 1));
    if (!s) return 0;
    for (int a = 0; a < n; a++) s[a] = f[ord[a]];
    *out = s;
    return n;
}

// ------------------------------------------------------------------ pathspecs
struct GSpec { const uint8_t *p; uint32_t n; uint8_t glob; uint8_t used; };
struct GSpecs { GSpec *s; int n; };
SBX_HD static inline bool ghas_glob(const uint8_t *p, uint32_t n) { for (uint32_t k = 0; k < n; k++) if (p[k] == '*' || p[k] == '?' || p[k] == '[') return true; return false; }
// normalize a command-line path (relative to the cwd) into a repo path; false if outside the work tree
SBX_HD static SBX_NOINLINE bool grepo_path(G *g, const uint8_t *a, uint32_t na, GStr *out) {
    uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX);
    if (!rel) return false;
    int r = sbx_path_norm(g->S->cwd, g->S->ncwd, a, na, rel);
    if (r < 0) return false;
    uint32_t rn = (uint32_t)r;
    if (g->nwt) {
        if (rn < g->nwt || !sbx_eq(rel, g->nwt, g->wt, g->nwt) || (rn > g->nwt && rel[g->nwt] != '/')) return false;
        uint32_t s = rn == g->nwt ? rn : g->nwt + 1;
        *out = GStr{rel + s, rn - s};
    } else {
        if (rn && SBX_RESERVED(rel[0])) return false;
        *out = GStr{rel, rn};
    }
    return true;
}
SBX_HD static SBX_NOINLINE bool gspecs_build(G *g, int argc, const SbxArg *av, GSpecs *out) {
    out->s = (GSpec *)gal(g, sizeof(GSpec) * (argc + 1)); out->n = 0;
    if (!out->s) return false;
    for (int i = 0; i < argc; i++) {
        GStr r;
        const uint8_t *a = av[i].p; uint32_t na = av[i].n;
        bool top = false;
        if (na >= 2 && a[0] == ':' && a[1] == '/') { top = true; a += 2; na -= 2; }
        if (top) { r = GStr{a, na}; while (r.n && r.p[r.n - 1] == '/') r.n--; }
        else if (ghas_glob(a, na)) {
            // glob: relative to the cwd prefix, not normalized
            uint8_t *q = (uint8_t *)gal(g, g->npfx + na + 1); if (!q) return false;
            gcpy(q, g->pfx, g->npfx); gcpy(q + g->npfx, a, na);
            r = GStr{q, g->npfx + na};
            out->s[out->n++] = GSpec{r.p, r.n, 1, 0};
            continue;
        } else if (!grepo_path(g, a, na, &r)) {
            sb_s(g->err, "fatal: "); sb_put(g->err, av[i].p, av[i].n); sb_s(g->err, ": '"); sb_put(g->err, av[i].p, av[i].n);
            sb_s(g->err, "' is outside repository at '"); sb_relpath(g->err, g->wt, g->nwt); sb_s(g->err, "'\n");
            return false;
        }
        out->s[out->n++] = GSpec{r.p, r.n, 0, 0};
    }
    return true;
}
SBX_HD static SBX_NOINLINE bool gspec_match(G *g, GSpecs *ps, const uint8_t *p, uint32_t n, bool isdir_prefix = false) {
    if (!ps || ps->n == 0) return true;
    bool any = false;
    for (int k = 0; k < ps->n; k++) {
        GSpec &s = ps->s[k];
        bool m;
        if (s.glob) {
            m = gwildmatch(s.p, s.n, p, n, 0, &g->work);
            // a glob also matches a leading directory literally ("dir/*" style prefixes)
            if (!m) { uint32_t lit = 0; while (lit < s.n && !(s.p[lit] == '*' || s.p[lit] == '?' || s.p[lit] == '[')) lit++; (void)lit; }
        } else m = s.n == 0 || (n == s.n && sbx_eq(p, n, s.p, s.n)) || (n > s.n && p[s.n] == '/' && sbx_eq(p, s.n, s.p, s.n));
        if (!m && isdir_prefix && !s.glob) m = s.n > n && s.p[n] == '/' && sbx_eq(p, n, s.p, n);
        if (m) { s.used = 1; any = true; }
    }
    return any;
}

// ------------------------------------------------------------------ diff queue
struct GFile { const uint8_t *path; uint32_t n; uint32_t mode; uint8_t sha[20]; int32_t ino; uint8_t valid, sha_ok; };
struct GPair { GFile a, b; char st; int score; };
struct GQ { GPair *p; int n, cap; };
SBX_HD static SBX_NOINLINE bool gq_push(G *g, GQ *q, const GPair &x) {
    if (q->n >= q->cap) {
        int nc = q->cap * 2 + 32;
        GPair *np = (GPair *)gal(g, sizeof(GPair) * nc); if (!np) return false;
        for (int k = 0; k < q->n; k++) np[k] = q->p[k];
        q->p = np; q->cap = nc;
    }
    q->p[q->n++] = x;
    return true;
}
SBX_HD static inline GFile gf_none() { GFile f; f.path = (const uint8_t *)""; f.n = 0; f.mode = 0; for (int k = 0; k < 20; k++) f.sha[k] = 0; f.ino = -1; f.valid = 0; f.sha_ok = 1; return f; }
SBX_HD static inline GFile gf_ent(const GitEnt &e) { GFile f; f.path = e.path; f.n = e.n; f.mode = e.mode; gcpy(f.sha, e.sha, 20); f.ino = -1; f.valid = 1; f.sha_ok = 1; return f; }
SBX_HD static inline GFile gf_ie(const GitIE &e) { GFile f; f.path = e.path; f.n = e.n; f.mode = e.mode; gcpy(f.sha, e.sha, 20); f.ino = -1; f.valid = 1; f.sha_ok = 1; return f; }
SBX_HD static inline GFile gf_wt(G *g, const uint8_t *p, uint32_t n, int ino) { GFile f; f.path = p; f.n = n; f.mode = gmode_of(g, ino); for (int k = 0; k < 20; k++) f.sha[k] = 0; f.ino = ino; f.valid = 1; f.sha_ok = 0; return f; }
SBX_HD static inline void gf_sha(G *g, GFile *f) { if (!f->sha_ok && f->ino >= 0) { ghash_file(g, f->ino, f->sha); f->sha_ok = 1; } }
SBX_HD static SBX_NOINLINE bool gf_data(G *g, GFile *f, const uint8_t **d, uint32_t *n) {
    if (!f->valid) { *d = (const uint8_t *)""; *n = 0; return true; }
    if (f->ino >= 0) { *d = sbx_vfs_data(g->V, f->ino); *n = g->V->ino[f->ino].size; return true; }
    if ((f->mode & 0170000) == 0160000) { *d = (const uint8_t *)""; *n = 0; return true; }
    GitObj o;
    if (!gread_obj(g, f->sha, &o)) { sb_s(g->err, "fatal: unable to read "); ghex(g->err, f->sha); sb_c(g->err, '\n'); return false; }
    *d = o.d; *n = o.n;
    return true;
}
// tree/index side lists -> pairs (both sorted)
SBX_HD static SBX_NOINLINE bool gdiff_lists(G *g, const GitEnt *a, int na, const GitEnt *b, int nb, GQ *q, GSpecs *ps) {
    int i = 0, j = 0;
    while (i < na || j < nb) {
        int c = i >= na ? 1 : j >= nb ? -1 : sbx_cmp(a[i].path, a[i].n, b[j].path, b[j].n);
        GPair x; x.score = 0;
        if (c < 0) { if (gspec_match(g, ps, a[i].path, a[i].n)) { x.a = gf_ent(a[i]); x.b = gf_none(); x.st = 'D'; if (!gq_push(g, q, x)) return false; } i++; }
        else if (c > 0) { if (gspec_match(g, ps, b[j].path, b[j].n)) { x.a = gf_none(); x.b = gf_ent(b[j]); x.st = 'A'; if (!gq_push(g, q, x)) return false; } j++; }
        else {
            if ((!gsheq(a[i].sha, b[j].sha) || a[i].mode != b[j].mode) && gspec_match(g, ps, a[i].path, a[i].n)) {
                x.a = gf_ent(a[i]); x.b = gf_ent(b[j]);
                x.st = ((a[i].mode ^ b[j].mode) & 0170000) ? 'T' : 'M';
                if (!gq_push(g, q, x)) return false;
            }
            i++; j++;
        }
    }
    return true;
}
SBX_HD static SBX_NOINLINE bool gidx_ents(G *g, GitEnt **out, int *n) {
    GitEnt *e = (GitEnt *)gal(g, sizeof(GitEnt) * (g->nie + 1));
    if (!e) return false;
    int m = 0;
    for (int k = 0; k < g->nie; k++) {
        if (g->ie[k].flags & 0x3000) continue;    // unmerged stages
        e[m].path = g->ie[k].path; e[m].n = g->ie[k].n; e[m].mode = g->ie[k].mode; gcpy(e[m].sha, g->ie[k].sha, 20); e[m].ino = -1; e[m].has_sha = 1; m++;
    }
    *out = e; *n = m;
    return true;
}
// index vs work tree (diff-files). refresh: update the stat data of clean entries (written by the caller)
SBX_HD static SBX_NOINLINE bool gdiff_files(G *g, GQ *q, GSpecs *ps, bool *refreshed) {
    for (int k = 0; k < g->nie; k++) {
        GitIE &e = g->ie[k];
        if (e.flags & 0x3000) continue;
        if (!gspec_match(g, ps, e.path, e.n)) continue;
        int ino = gwt_ino(g, e.path, e.n);
        GPair x; x.score = 0;
        if (ino < 0) { x.a = gf_ie(e); x.b = gf_none(); x.st = 'D'; if (!gq_push(g, q, x)) return false; continue; }
        uint32_t m = gmode_of(g, ino);
        bool modech = (e.mode & 0170000) == 0100000 && m != e.mode;
        if (!modech && gidx_stat_clean(g, e, ino)) continue;
        uint8_t sha[20];
        if ((e.mode & 0170000) == 0120000 || (e.mode & 0170000) == 0160000) continue;
        ghash_file(g, ino, sha);
        if (gsheq(sha, e.sha) && !modech) {
            if (refreshed) {
                const SbxInode &I = g->V->ino[ino];
                e.st[4] = GIT_DEV_MAGIC; e.st[5] = (uint32_t)ino; e.st[3] = I.mtime; e.st[9] = I.size;
                *refreshed = true;
            }
            continue;
        }
        x.a = gf_ie(e); x.b = gf_wt(g, e.path, e.n, ino); gcpy(x.b.sha, sha, 20); x.b.sha_ok = 1;
        x.st = 'M';
        if (!gq_push(g, q, x)) return false;
    }
    return true;
}
// tree vs work tree through the index (diff-index without --cached)
SBX_HD static SBX_NOINLINE bool gdiff_tree_wt(G *g, const GitEnt *a, int na, GQ *q, GSpecs *ps) {
    GitEnt *b; int nb;
    if (!gidx_ents(g, &b, &nb)) return false;
    int i = 0, j = 0;
    while (i < na || j < nb) {
        int c = i >= na ? 1 : j >= nb ? -1 : sbx_cmp(a[i].path, a[i].n, b[j].path, b[j].n);
        GPair x; x.score = 0;
        if (c < 0) { if (gspec_match(g, ps, a[i].path, a[i].n)) { x.a = gf_ent(a[i]); x.b = gf_none(); x.st = 'D'; if (!gq_push(g, q, x)) return false; } i++; continue; }
        const GitEnt &ie = b[j];
        if (!gspec_match(g, ps, ie.path, ie.n)) { if (c == 0) i++; j++; continue; }
        int ino = gwt_ino(g, ie.path, ie.n);
        if (c > 0) {
            if (ino >= 0) { x.a = gf_none(); x.b = gf_wt(g, ie.path, ie.n, ino); x.st = 'A'; if (!gq_push(g, q, x)) return false; }
            j++; continue;
        }
        if (ino < 0) { x.a = gf_ent(a[i]); x.b = gf_none(); x.st = 'D'; if (!gq_push(g, q, x)) return false; i++; j++; continue; }
        GFile w = gf_wt(g, ie.path, ie.n, ino);
        // the index entry's stat data says whether the work tree still holds the index blob
        int pos = gidx_pos(g, ie.path, ie.n);
        if (pos >= 0 && gidx_stat_clean(g, g->ie[pos], ino)) { gcpy(w.sha, g->ie[pos].sha, 20); w.sha_ok = 1; }
        else gf_sha(g, &w);
        if (!gsheq(w.sha, a[i].sha) || w.mode != a[i].mode) {
            x.a = gf_ent(a[i]); x.b = w; x.st = ((a[i].mode ^ w.mode) & 0170000) ? 'T' : 'M';
            if (!gq_push(g, q, x)) return false;
        }
        i++; j++;
    }
    return true;
}

// ------------------------------------------------------------------ rename detection (diffcore-rename, diffcore-delta)
#define G_MAX_SCORE 60000
struct GSpan { uint32_t h, cnt; };
SBX_HD static inline bool gis_binary(const uint8_t *d, uint32_t n) {
    uint32_t m = n < 8000 ? n : 8000;
    for (uint32_t k = 0; k < m; k++) if (!d[k]) return true;
    return false;
}
// hash_chars: sorted (hashval, count) spans of a file
SBX_HD static SBX_NOINLINE int gspans(G *g, const uint8_t *buf, uint32_t sz, GSpan **out) {
    bool is_text = !gis_binary(buf, sz);
    int cap = (int)(sz / 1 + 2); if (cap > (int)sz + 2) cap = (int)sz + 2;
    GSpan *s = (GSpan *)gal(g, sizeof(GSpan) * (cap + 1));
    if (!s) return -1;
    int n = 0;
    uint32_t accum1 = 0, accum2 = 0, cnt = 0;
    for (uint32_t i = 0; i < sz; i++) {
        uint32_t c = buf[i];
        uint32_t old_1 = accum1;
        if (is_text && c == '\r' && i + 1 < sz && buf[i + 1] == '\n') continue;
        accum1 = (accum1 << 7) ^ (accum2 >> 25);
        accum2 = (accum2 << 7) ^ (old_1 >> 25);
        accum1 += c;
        if (++cnt < 64 && c != '\n') continue;
        s[n].h = (accum1 + accum2 * 0x61) % 107927; s[n].cnt = cnt; n++;
        cnt = 0; accum1 = accum2 = 0;
    }
    if (cnt > 0) { s[n].h = (accum1 + accum2 * 0x61) % 107927; s[n].cnt = cnt; n++; }
    // sort by hash, merge equal
    int *ord = (int *)gal(g, 4ull * (n + 1)); if (!ord) return -1;
    for (int k = 0; k < n; k++) ord[k] = k;
    sbx_sort(ord, n, [&](int a, int b) { return s[a].h < s[b].h; });
    GSpan *r = (GSpan *)gal(g, sizeof(GSpan) * (n + 1)); if (!r) return -1;
    int m = 0;
    for (int k = 0; k < n; k++) {
        const GSpan &x = s[ord[k]];
        if (m && r[m - 1].h == x.h) r[m - 1].cnt += x.cnt; else r[m++] = x;
    }
    *out = r;
    return m;
}
SBX_HD static SBX_NOINLINE int gsimilarity(G *g, GFile *src, GFile *dst, int minimum_score) {
    if ((src->mode & 0170000) != 0100000 || (dst->mode & 0170000) != 0100000) return 0;
    const uint8_t *sd, *dd; uint32_t sn, dn;
    uint64_t mark = g->A->n;
    if (!gf_data(g, src, &sd, &sn) || !gf_data(g, dst, &dd, &dn)) return 0;
    uint64_t max_size = sn > dn ? sn : dn, base_size = sn < dn ? sn : dn, delta_size = max_size - base_size;
    if (max_size * (G_MAX_SCORE - minimum_score) < delta_size * G_MAX_SCORE) { g->A->n = mark; return 0; }
    GSpan *s, *d; int ns = gspans(g, sd, sn, &s), nd = gspans(g, dd, dn, &d);
    if (ns < 0 || nd < 0) { g->A->n = mark; return 0; }
    uint64_t sc = 0, la = 0; int i = 0, j = 0;
    for (; i < ns; i++) {
        while (j < nd && d[j].h < s[i].h) { la += d[j].cnt; j++; }
        uint32_t src_cnt = s[i].cnt, dst_cnt = 0;
        if (j < nd && d[j].h == s[i].h) { dst_cnt = d[j].cnt; j++; }
        if (src_cnt < dst_cnt) { la += dst_cnt - src_cnt; sc += src_cnt; } else sc += dst_cnt;
    }
    g->A->n = mark;
    if (!dn) return 0;
    return (int)(sc * G_MAX_SCORE / max_size);
}
SBX_HD static inline bool gbasename_same(const GFile &a, const GFile &b) {
    uint32_t x = a.n; while (x > 0 && a.path[x - 1] != '/') x--;
    uint32_t y = b.n; while (y > 0 && b.path[y - 1] != '/') y--;
    return sbx_eq(a.path + x, a.n - x, b.path + y, b.n - y);
}
SBX_HD static SBX_NOINLINE bool gdetect_renames(G *g, GQ *q) {
    int nsrc = 0, ndst = 0;
    for (int k = 0; k < q->n; k++) { if (q->p[k].st == 'D') nsrc++; else if (q->p[k].st == 'A') ndst++; }
    if (!nsrc || !ndst) return true;
    int *src = (int *)gal(g, 4ull * nsrc), *dst = (int *)gal(g, 4ull * ndst);
    int *dmatch = (int *)gal(g, 4ull * ndst), *dscore = (int *)gal(g, 4ull * ndst); uint8_t *sused = (uint8_t *)gal(g, nsrc);
    if (!src || !dst || !dmatch || !dscore || !sused) return false;
    nsrc = ndst = 0;
    for (int k = 0; k < q->n; k++) { if (q->p[k].st == 'D') src[nsrc++] = k; else if (q->p[k].st == 'A') dst[ndst++] = k; }
    for (int k = 0; k < ndst; k++) { dmatch[k] = -1; dscore[k] = 0; }
    for (int k = 0; k < nsrc; k++) sused[k] = 0;
    for (int k = 0; k < nsrc; k++) gf_sha(g, &q->p[src[k]].a);
    for (int k = 0; k < ndst; k++) gf_sha(g, &q->p[dst[k]].b);
    // exact renames (prefer the same basename)
    for (int d = 0; d < ndst; d++) {
        GFile &D = q->p[dst[d]].b;
        int best = -1;
        for (int s = 0; s < nsrc; s++) {
            if (sused[s]) continue;
            GFile &Sf = q->p[src[s]].a;
            if (!gsheq(Sf.sha, D.sha) || ((Sf.mode ^ D.mode) & 0170000)) continue;
            if (best < 0) best = s;
            if (gbasename_same(Sf, D)) { best = s; break; }
        }
        if (best >= 0) { dmatch[d] = best; dscore[d] = G_MAX_SCORE; sused[best] = 1; }
    }
    // inexact: basename-unique pairs first (find_basename_matches), then the full matrix
    const int minimum_score = 30000;
    int rs = 0, rd = 0;
    for (int s = 0; s < nsrc; s++) if (!sused[s]) rs++;
    for (int d = 0; d < ndst; d++) if (dmatch[d] < 0) rd++;
    if (rs && rd && (uint64_t)rs * rd <= 1000ull * 1000ull) {
        const int min_basename_score = minimum_score + (G_MAX_SCORE - minimum_score) / 2;
        for (int d = 0; d < ndst; d++) {
            if (dmatch[d] >= 0) continue;
            GFile &D = q->p[dst[d]].b;
            int cs = -1, nsame = 0, ndsame = 0;
            for (int s = 0; s < nsrc; s++) if (!sused[s] && gbasename_same(q->p[src[s]].a, D)) { cs = s; nsame++; }
            for (int e = 0; e < ndst; e++) if (dmatch[e] < 0 && gbasename_same(q->p[dst[e]].b, D)) ndsame++;
            if (nsame != 1 || ndsame != 1) continue;
            int sc = gsimilarity(g, &q->p[src[cs]].a, &D, minimum_score);
            if (sc >= min_basename_score) { dmatch[d] = cs; dscore[d] = sc; sused[cs] = 1; }
        }
        // full matrix: candidates sorted by score (then same basename), assigned greedily
        struct Cand { int s, d, score, name; };
        int nc = 0, capc = 0;
        for (int d = 0; d < ndst; d++) if (dmatch[d] < 0) capc += 4;
        Cand *c = (Cand *)gal(g, sizeof(Cand) * (capc + 1));
        if (!c) return false;
        for (int d = 0; d < ndst; d++) {
            if (dmatch[d] >= 0) continue;
            Cand top[4]; int nt = 0;
            for (int s = 0; s < nsrc; s++) {
                if (sused[s]) continue;
                int sc = gsimilarity(g, &q->p[src[s]].a, &q->p[dst[d]].b, minimum_score);
                if (sc < minimum_score) continue;
                Cand x{s, d, sc, gbasename_same(q->p[src[s]].a, q->p[dst[d]].b) ? 1 : 0};
                // keep the 4 best (score, then name)
                int pos = nt;
                while (pos > 0 && (top[pos - 1].score < x.score || (top[pos - 1].score == x.score && top[pos - 1].name < x.name))) pos--;
                if (pos >= 4) continue;
                for (int k = (nt < 4 ? nt : 3); k > pos; k--) top[k] = top[k - 1];
                top[pos] = x; if (nt < 4) nt++;
            }
            for (int k = 0; k < nt; k++) c[nc++] = top[k];
        }
        int *ord = (int *)gal(g, 4ull * (nc + 1)); if (!ord) return false;
        for (int k = 0; k < nc; k++) ord[k] = k;
        // stable insertion sort: score desc, then name desc
        for (int a = 1; a < nc; a++) { int t = ord[a], b = a - 1; while (b >= 0 && (c[ord[b]].score < c[t].score || (c[ord[b]].score == c[t].score && c[ord[b]].name < c[t].name))) { ord[b + 1] = ord[b]; b--; } ord[b + 1] = t; }
        for (int k = 0; k < nc; k++) {
            const Cand &x = c[ord[k]];
            if (dmatch[x.d] >= 0 || sused[x.s]) continue;
            dmatch[x.d] = x.s; dscore[x.d] = x.score; sused[x.s] = 1;
        }
    }
    // rebuild the queue: renames at the destination's position, matched sources dropped
    GPair *np = (GPair *)gal(g, sizeof(GPair) * (q->n + 1));
    if (!np) return false;
    int m = 0, di = 0, si = 0;
    for (int k = 0; k < q->n; k++) {
        GPair &x = q->p[k];
        if (x.st == 'D') { int s = si++; if (sused[s]) continue; np[m++] = x; continue; }
        if (x.st == 'A') {
            int d = di++;
            if (dmatch[d] >= 0) { GPair r; r.a = q->p[src[dmatch[d]]].a; r.b = x.b; r.st = 'R'; r.score = dscore[d]; np[m++] = r; continue; }
        }
        np[m++] = x;
    }
    q->p = np; q->n = m;
    return true;
}

// ------------------------------------------------------------------ output formats
struct GDiffOpt {
    bool patch, stat, numstat, shortstat, name_only, name_status, summary, quiet, exit_code, renames, binary, full_index, no_prefix;
    int ctx; bool has_ctx;
    int stat_width; bool raw;
};
SBX_HD static inline void gdiffopt_init(GDiffOpt *o) {
    o->patch = o->stat = o->numstat = o->shortstat = o->name_only = o->name_status = o->summary = o->quiet = o->exit_code = false;
    o->renames = true; o->binary = false; o->full_index = false; o->no_prefix = false; o->ctx = 3; o->has_ctx = false; o->stat_width = 80; o->raw = false;
}
// parse one diff-output option; returns 1 consumed, 0 not a diff option, -1 bad value
SBX_HD static SBX_NOINLINE int gdiffopt_arg(GDiffOpt *o, const SbxArg &a) {
    if (gis(a, "-p") || gis(a, "-u") || gis(a, "--patch")) { o->patch = true; return 1; }
    if (gis(a, "--stat")) { o->stat = true; return 1; }
    if (gargpre(a, "--stat=")) { o->stat = true; long w = 0; for (uint32_t k = 7; k < a.n && a.p[k] >= '0' && a.p[k] <= '9'; k++) w = w * 10 + (a.p[k] - '0'); if (w > 0) o->stat_width = (int)w; return 1; }
    if (gis(a, "--numstat")) { o->numstat = true; return 1; }
    if (gis(a, "--shortstat")) { o->shortstat = true; return 1; }
    if (gis(a, "--name-only")) { o->name_only = true; return 1; }
    if (gis(a, "--name-status")) { o->name_status = true; return 1; }
    if (gis(a, "--summary")) { o->summary = true; return 1; }
    if (gis(a, "--quiet")) { o->quiet = true; o->exit_code = true; return 1; }
    if (gis(a, "--exit-code")) { o->exit_code = true; return 1; }
    if (gis(a, "-M") || gis(a, "--find-renames") || gargpre(a, "-M") || gargpre(a, "--find-renames=")) { o->renames = true; return 1; }
    if (gis(a, "--no-renames")) { o->renames = false; return 1; }
    if (gis(a, "--patch-with-stat")) { o->patch = true; o->stat = true; return 1; }
    if (gis(a, "--binary")) { o->binary = true; o->patch = true; return 1; }
    if (gis(a, "--full-index")) { o->full_index = true; return 1; }
    if (gis(a, "--no-prefix")) { o->no_prefix = true; return 1; }
    if (gis(a, "--no-color") || gis(a, "--color=never") || gis(a, "--no-ext-diff") || gis(a, "--indent-heuristic") || gis(a, "--no-textconv")) return 1;
    if (gis(a, "--color") || gis(a, "--color=always") || gis(a, "--color=auto")) return 1;   // not a terminal: auto/always differ; always is declined below
    if (gargpre(a, "-U") || gargpre(a, "--unified=")) {
        uint32_t s = a.p[1] == 'U' ? 2 : 10; long v = 0;
        if (s >= a.n) return -1;
        for (uint32_t k = s; k < a.n; k++) { if (a.p[k] < '0' || a.p[k] > '9') return -1; v = v * 10 + (a.p[k] - '0'); }
        o->ctx = (int)v; o->has_ctx = true; o->patch = true; return 1;
    }
    return 0;
}
// pprint_rename
SBX_HD static SBX_NOINLINE void gpprint_rename(SbxBuf *b, const uint8_t *a, uint32_t la, const uint8_t *c, uint32_t lb) {
    if (gneeds_quote(a, la) || gneeds_quote(c, lb)) { gquote_c(b, a, la); sb_s(b, " => "); gquote_c(b, c, lb); return; }
    int pfx = 0; uint32_t i = 0;
    while (i < la && i < lb && a[i] == c[i]) { if (a[i] == '/') pfx = (int)i + 1; i++; }
    int sfx = 0;
    int adj = pfx ? 1 : 0;
    int64_t oa = la, ob = lb;     // positions (la/lb = the terminating NUL)
    while (pfx - adj <= oa && pfx - adj <= ob) {
        uint8_t x = oa < (int64_t)la ? a[oa] : 0, y = ob < (int64_t)lb ? c[ob] : 0;
        if (x != y) break;
        if (x == '/') sfx = (int)(la - oa);
        oa--; ob--;
    }
    int am = (int)la - pfx - sfx, bm = (int)lb - pfx - sfx;
    if (am < 0) am = 0;
    if (bm < 0) bm = 0;
    if (pfx + sfx) { sb_put(b, a, (uint32_t)pfx); sb_c(b, '{'); }
    sb_put(b, a + pfx, (uint32_t)am); sb_s(b, " => "); sb_put(b, c + pfx, (uint32_t)bm);
    if (pfx + sfx) { sb_c(b, '}'); sb_put(b, a + la - sfx, (uint32_t)sfx); }
}
struct GStatF { const uint8_t *name; uint32_t nname; uint64_t add, del; bool bin, interesting; };
// line counts of a pair (xdiff with no context, trimmed tail); binary: sizes
SBX_HD static SBX_NOINLINE bool gpair_counts(G *g, GPair *x, uint64_t *add, uint64_t *del, bool *bin) {
    const uint8_t *ad, *bd; uint32_t an, bn;
    uint64_t mark = g->A->n;
    if (!gf_data(g, &x->a, &ad, &an) || !gf_data(g, &x->b, &bd, &bn)) return false;
    *bin = gis_binary(ad, an) || gis_binary(bd, bn);
    if (*bin) { *add = x->b.valid ? bn : 0; *del = x->a.valid ? an : 0; if (x->a.valid && x->b.valid && an == bn && sbx_eq(ad, an, bd, bn)) { *add = *del = 0; } g->A->n = mark; return true; }
    *add = *del = 0;
    if (x->a.valid && x->b.valid && an == bn && sbx_eq(ad, an, bd, bn)) { g->A->n = mark; return true; }
    XdResult R;
    if (!xd_diff(g->A, ad, an, bd, bn, &R, true, true)) { g->oom = true; return false; }
    for (int k = 0; k < R.nch; k++) { *add += (uint64_t)R.ch[k].chg2; *del += (uint64_t)R.ch[k].chg1; }
    g->A->n = mark;
    return true;
}
SBX_HD static inline int gdecw(uint64_t v) { int w = 1; while (v >= 10) { v /= 10; w++; } return w; }
SBX_HD static inline void gspaces(SbxBuf *b, int n) { for (int k = 0; k < n; k++) sb_c(b, ' '); }
SBX_HD static SBX_NOINLINE void gstat_summary_line(SbxBuf *o, int files, uint64_t ins, uint64_t dels) {
    if (!files) { sb_s(o, " 0 files changed\n"); return; }
    sb_c(o, ' '); sb_u(o, (uint64_t)files); sb_s(o, files == 1 ? " file changed" : " files changed");
    if (ins || dels == 0) { sb_s(o, ", "); sb_u(o, ins); sb_s(o, ins == 1 ? " insertion(+)" : " insertions(+)"); }
    if (dels || ins == 0) { sb_s(o, ", "); sb_u(o, dels); sb_s(o, dels == 1 ? " deletion(-)" : " deletions(-)"); }
    sb_c(o, '\n');
}
SBX_HD static SBX_NOINLINE bool gshow_stats(G *g, GQ *q, const GDiffOpt *opt, SbxBuf *o, bool stat, bool shortstat, bool numstat) {
    if (q->n == 0) return true;
    GStatF *f = (GStatF *)gal(g, sizeof(GStatF) * q->n);
    if (!f) return false;
    for (int k = 0; k < q->n; k++) {
        GPair &x = q->p[k];
        if (!gpair_counts(g, &x, &f[k].add, &f[k].del, &f[k].bin)) return false;
        f[k].interesting = x.st != 'M' || f[k].add || f[k].del || ((x.a.mode ^ x.b.mode) != 0);
        // print name
        SbxBuf nb; nb.p = (uint8_t *)gal(g, 3 * (x.a.n + x.b.n) + 64); nb.n = 0; nb.cap = 3 * (x.a.n + x.b.n) + 64; nb.trunc = 0;
        if (!nb.p) return false;
        const GFile &nf = x.b.valid ? x.b : x.a;
        if (x.st == 'R' || (x.a.valid && x.b.valid && !sbx_eq(x.a.path, x.a.n, x.b.path, x.b.n))) gpprint_rename(&nb, x.a.path, x.a.n, x.b.path, x.b.n);
        else gquote_c(&nb, nf.path, nf.n);
        f[k].name = nb.p; f[k].nname = nb.n;
    }
    if (numstat) {
        for (int k = 0; k < q->n; k++) {
            if (!f[k].interesting && f[k].add + f[k].del == 0 && q->p[k].st == 'M') continue;
            if (f[k].bin) sb_s(o, "-\t-\t"); else { sb_u(o, f[k].add); sb_c(o, '\t'); sb_u(o, f[k].del); sb_c(o, '\t'); }
            sb_put(o, f[k].name, f[k].nname); sb_c(o, '\n');
        }
    }
    uint64_t max_change = 0, max_len = 0; int number_width = 0, bin_width = 0;
    int total_files = q->n;
    for (int k = 0; k < q->n; k++) {
        uint64_t change = f[k].add + f[k].del;
        if (!f[k].interesting && change == 0) continue;
        // display width: UTF-8 characters
        uint64_t len = 0; for (uint32_t j = 0; j < f[k].nname; j++) if ((f[k].name[j] & 0xC0) != 0x80) len++;
        if (max_len < len) max_len = len;
        if (f[k].bin) { int w = 14 + gdecw(f[k].add) + gdecw(f[k].del); if (bin_width < w) bin_width = w; number_width = 3; continue; }
        if (max_change < change) max_change = change;
    }
    if (stat) {
        int width = opt->stat_width;
        if (gdecw(max_change) > number_width) number_width = gdecw(max_change);
        if (width < 16 + 6 + number_width) width = 16 + 6 + number_width;
        int64_t graph_width = (int64_t)max_change + 4 > bin_width ? (int64_t)max_change : bin_width - 4;
        int64_t name_width = (int64_t)max_len;
        if (name_width + number_width + 6 + graph_width > width) {
            if (graph_width > width * 3 / 8 - number_width - 6) { graph_width = width * 3 / 8 - number_width - 6; if (graph_width < 6) graph_width = 6; }
            if (name_width > width - number_width - 6 - graph_width) name_width = width - number_width - 6 - graph_width;
            else graph_width = width - number_width - 6 - name_width;
        }
        for (int k = 0; k < q->n; k++) {
            uint64_t added = f[k].add, deleted = f[k].del;
            if (!f[k].interesting && added + deleted == 0) continue;
            const uint8_t *name = f[k].name; uint32_t nn = f[k].nname;
            const char *prefix = "";
            int64_t len = name_width;
            int64_t name_len = 0; for (uint32_t j = 0; j < nn; j++) if ((name[j] & 0xC0) != 0x80) name_len++;
            if (name_width < name_len) {
                prefix = "..."; len -= 3; if (len < 0) len = 0;
                while (name_len > len) { // drop one UTF-8 character
                    uint32_t step = 1; while (step < nn && (name[step] & 0xC0) == 0x80) step++;
                    name += step; nn -= step; name_len--;
                }
                for (uint32_t j = 0; j < nn; j++) if (name[j] == '/') { name += j; nn -= j; break; }
            }
            int64_t w = 0; for (uint32_t j = 0; j < nn; j++) if ((name[j] & 0xC0) != 0x80) w++;
            int64_t padding = len - w; if (padding < 0) padding = 0;
            if (f[k].bin) {
                sb_c(o, ' '); sb_s(o, prefix); sb_put(o, name, nn); gspaces(o, (int)padding); sb_s(o, " | ");
                gspaces(o, number_width - 3); sb_s(o, "Bin");
                if (!added && !deleted) { sb_c(o, '\n'); continue; }
                sb_c(o, ' '); sb_u(o, deleted); sb_s(o, " -> "); sb_u(o, added); sb_s(o, " bytes\n");
                continue;
            }
            uint64_t add = added, del = deleted;
            if (graph_width <= (int64_t)max_change) {
                auto scale = [&](uint64_t it) -> uint64_t { if (!it) return 0; return 1 + (it * (uint64_t)(graph_width - 1) / max_change); };
                uint64_t total = scale(add + del);
                if (total < 2 && add && del) total = 2;
                if (add < del) { add = scale(add); del = total - add; }
                else { del = scale(del); add = total - del; }
            }
            sb_c(o, ' '); sb_s(o, prefix); sb_put(o, name, nn); gspaces(o, (int)padding); sb_s(o, " | ");
            int dw = gdecw(added + deleted); gspaces(o, number_width - dw); sb_u(o, added + deleted);
            if (added + deleted) sb_c(o, ' ');
            for (uint64_t j = 0; j < add; j++) sb_c(o, '+');
            for (uint64_t j = 0; j < del; j++) sb_c(o, '-');
            sb_c(o, '\n');
        }
    }
    if (stat || shortstat) {
        uint64_t adds = 0, dels = 0;
        for (int k = 0; k < q->n; k++) {
            if (!f[k].interesting && f[k].add + f[k].del == 0) { total_files--; continue; }
            if (!f[k].bin) { adds += f[k].add; dels += f[k].del; }
        }
        gstat_summary_line(o, total_files, adds, dels);
    }
    return true;
}
SBX_HD static inline void gmode_out(SbxBuf *o, uint32_t m) { char t[8]; int tn = 0; do { t[tn++] = (char)('0' + (m & 7)); m >>= 3; } while (m); while (tn < 6) t[tn++] = '0'; while (tn) sb_c(o, t[--tn]); }
SBX_HD static SBX_NOINLINE void gshow_summary(G *g, GQ *q, SbxBuf *o) {
    (void)g;
    for (int k = 0; k < q->n; k++) {
        GPair &x = q->p[k];
        if (x.st == 'A') { sb_s(o, " create mode "); gmode_out(o, x.b.mode); sb_c(o, ' '); gquote_c(o, x.b.path, x.b.n); sb_c(o, '\n'); continue; }
        if (x.st == 'D') { sb_s(o, " delete mode "); gmode_out(o, x.a.mode); sb_c(o, ' '); gquote_c(o, x.a.path, x.a.n); sb_c(o, '\n'); continue; }
        bool show_name = true;
        if (x.st == 'R') {
            sb_s(o, " rename "); gpprint_rename(o, x.a.path, x.a.n, x.b.path, x.b.n);
            sb_s(o, " ("); sb_u(o, (uint64_t)(x.score * 100 / G_MAX_SCORE)); sb_s(o, "%)\n");
            show_name = false;
        }
        if (x.a.mode && x.b.mode && x.a.mode != x.b.mode) {
            sb_s(o, " mode change "); gmode_out(o, x.a.mode); sb_s(o, " => "); gmode_out(o, x.b.mode);
            if (show_name) { sb_c(o, ' '); gquote_c(o, x.b.path, x.b.n); }
            sb_c(o, '\n');
        }
    }
}
SBX_HD static SBX_NOINLINE bool gshow_patch(G *g, GPair *x, const GDiffOpt *opt, SbxBuf *o) {
    uint64_t mark = g->A->n;
    const char *ap = opt->no_prefix ? "" : "a/", *bp = opt->no_prefix ? "" : "b/";
    const GFile &A = x->a, &B = x->b;
    const uint8_t *an = A.valid ? A.path : B.path; uint32_t ann = A.valid ? A.n : B.n;
    const uint8_t *bn = B.valid ? B.path : A.path; uint32_t bnn = B.valid ? B.n : A.n;
    sb_s(o, "diff --git "); gquote_pfx(o, ap, an, ann); sb_c(o, ' '); gquote_pfx(o, bp, bn, bnn); sb_c(o, '\n');
    gf_sha(g, &x->a); gf_sha(g, &x->b);
    bool same_content = A.valid && B.valid && gsheq(x->a.sha, x->b.sha);
    if (!A.valid) { sb_s(o, "new file mode "); gmode_out(o, B.mode); sb_c(o, '\n'); }
    else if (!B.valid) { sb_s(o, "deleted file mode "); gmode_out(o, A.mode); sb_c(o, '\n'); }
    else {
        if (A.mode != B.mode) { sb_s(o, "old mode "); gmode_out(o, A.mode); sb_s(o, "\nnew mode "); gmode_out(o, B.mode); sb_c(o, '\n'); }
        if (x->st == 'R') {
            sb_s(o, "similarity index "); sb_u(o, (uint64_t)(x->score * 100 / G_MAX_SCORE)); sb_s(o, "%\n");
            sb_s(o, "rename from "); gquote_c(o, A.path, A.n); sb_s(o, "\nrename to "); gquote_c(o, B.path, B.n); sb_c(o, '\n');
        }
    }
    if (same_content) { g->A->n = mark; return true; }
    const uint8_t *ad, *bd; uint32_t al, bl;
    if (!gf_data(g, &x->a, &ad, &al) || !gf_data(g, &x->b, &bd, &bl)) return false;
    sb_s(o, "index ");
    if (opt->full_index) { ghex(o, x->a.sha); sb_s(o, ".."); ghex(o, x->b.sha); }
    else { gabbrev(g, o, x->a.sha); sb_s(o, ".."); gabbrev(g, o, x->b.sha); }
    if (A.valid && B.valid && A.mode == B.mode) { sb_c(o, ' '); gmode_out(o, A.mode); }
    sb_c(o, '\n');
    if (al == 0 && bl == 0) { g->A->n = mark; return true; }
    if (gis_binary(ad, al) || gis_binary(bd, bl)) {
        sb_s(o, "Binary files ");
        if (A.valid) gquote_pfx(o, ap, A.path, A.n); else sb_s(o, "/dev/null");
        sb_s(o, " and ");
        if (B.valid) gquote_pfx(o, bp, B.path, B.n); else sb_s(o, "/dev/null");
        sb_s(o, " differ\n");
        g->A->n = mark;
        return true;
    }
    auto has_sp = [](const uint8_t *p, uint32_t n) { for (uint32_t k = 0; k < n; k++) if (p[k] == ' ') return true; return false; };
    sb_s(o, "--- "); if (A.valid) { gquote_pfx(o, ap, A.path, A.n); if (has_sp(A.path, A.n)) sb_c(o, '\t'); } else sb_s(o, "/dev/null"); sb_c(o, '\n');
    sb_s(o, "+++ "); if (B.valid) { gquote_pfx(o, bp, B.path, B.n); if (has_sp(B.path, B.n)) sb_c(o, '\t'); } else sb_s(o, "/dev/null"); sb_c(o, '\n');
    XdResult R;
    if (!xd_diff(g->A, ad, al, bd, bl, &R, true, false)) { g->oom = true; return false; }
    uint8_t *fb = (uint8_t *)gal(g, 96); if (!fb) return false;
    xd_emit(&R, opt->ctx, o, fb);
    g->A->n = mark;
    return true;
}
// emit a queue in the requested formats (stat/numstat/shortstat/summary first, then names or patches)
SBX_HD static SBX_NOINLINE bool gemit_queue(G *g, GQ *q, const GDiffOpt *opt, SbxBuf *o, bool sep_line = false) {
    bool st = opt->stat || opt->numstat || opt->shortstat;
    if (st && !gshow_stats(g, q, opt, o, opt->stat, opt->shortstat && !opt->stat, opt->numstat)) return false;
    if (opt->summary) gshow_summary(g, q, o);
    if (opt->name_only || opt->name_status) {
        for (int k = 0; k < q->n; k++) {
            GPair &x = q->p[k];
            if (opt->name_status) {
                sb_c(o, x.st);
                if (x.st == 'R') { sb_upad(o, (uint64_t)(x.score * 100 / G_MAX_SCORE), 3, '0'); sb_c(o, '\t'); gquote_c(o, x.a.path, x.a.n); }
                sb_c(o, '\t');
            }
            const GFile &f = x.b.valid ? x.b : x.a;
            gquote_c(o, f.path, f.n); sb_c(o, '\n');
        }
    }
    if (opt->patch) {
        if (sep_line && (st || opt->summary) && q->n) sb_c(o, '\n');
        for (int k = 0; k < q->n; k++) if (!gshow_patch(g, &q->p[k], opt, o)) return false;
    }
    return true;
}
