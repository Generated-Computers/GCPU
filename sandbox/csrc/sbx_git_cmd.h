// sbx_git_cmd.h - GPU git, part 3: revisions, status, add / rm / mv / commit, diff, log / show and plumbing.
#pragma once
#include "sbx_git_diff.h"

// ------------------------------------------------------------------ revisions
SBX_HD static SBX_NOINLINE int gfind_prefix(G *g, const uint8_t *hex, uint32_t n, uint8_t *sha) {
    // unique object with this hex prefix (n >= 4): 1 found, 0 none, -1 ambiguous
    if (n < 4 || n > 40) return 0;
    for (uint32_t k = 0; k < n; k++) if (ghexv(hex[k]) < 0) return 0;
    int found = 0; uint8_t best[20];
    uint8_t lh[2] = {(uint8_t)glower(hex[0]), (uint8_t)glower(hex[1])};
    GStr dir = gpath(g, "objects/", lh, 2);
    for (uint32_t k = 0; k < g->V->n_ino; k++) {
        if (!sbx_vfs_under(g->V, (int)k, dir.p, dir.n, true)) continue;
        const SbxInode &I = g->V->ino[k];
        const uint8_t *p = g->V->paths + I.path_off + dir.n + 1; uint32_t pn = I.path_len - dir.n - 1;
        if (pn != 38) continue;
        bool m = true; for (uint32_t j = 2; j < n; j++) if (glower(hex[j]) != p[j - 2]) { m = false; break; }
        if (!m) continue;
        uint8_t full[40]; full[0] = lh[0]; full[1] = lh[1]; gcpy(full + 2, p, 38);
        uint8_t s[20]; if (!gunhex(full, s)) continue;
        if (found && !gsheq(s, best)) return -1;
        gcpy(best, s, 20); found = 1;
    }
    gload_packs(g);
    for (int k = 0; k < g->npack; k++) {
        const GitPack &P = g->packs[k];
        const uint8_t *shas = P.idx + 8 + 1024;
        int b0 = ghexv(hex[0]) << 4 | ghexv(hex[1]);
        uint32_t lo = b0 ? gbe32(P.idx + 8 + 4 * (b0 - 1)) : 0, hi = gbe32(P.idx + 8 + 4 * b0);
        for (uint32_t i = lo; i < hi; i++) {
            uint8_t oh[41]; ghex_to(oh, shas + 20ull * i);
            bool m = true; for (uint32_t j = 0; j < n; j++) if (glower(hex[j]) != oh[j]) { m = false; break; }
            if (!m) continue;
            if (found && !gsheq(shas + 20ull * i, best)) return -1;
            gcpy(best, shas + 20ull * i, 20); found = 1;
        }
    }
    if (found) gcpy(sha, best, 20);
    return found;
}
SBX_HD static SBX_NOINLINE bool gpeel(G *g, uint8_t *sha, int want) {
    // peel tags; want: GOBJ_COMMIT / GOBJ_TREE / 0 (any non-tag)
    for (int d = 0; d < 10; d++) {
        GitObj o;
        if (!gread_obj(g, sha, &o)) return false;
        if (o.type == GOBJ_TAG) { if (o.n < 47 || !gunhex(o.d + 7, sha)) return false; continue; }
        if (want == 0 || o.type == want) return true;
        if (want == GOBJ_TREE && o.type == GOBJ_COMMIT) { GitCommit c; if (!gparse_commit(g, o, &c)) return false; gcpy(sha, c.tree, 20); return true; }
        return false;
    }
    return false;
}
// reflog entry n (0 = newest) of a ref: the new sha and the message
SBX_HD static SBX_NOINLINE bool greflog_entry(G *g, GStr ref, int n, uint8_t *sha, GStr *msg, int *total) {
    const uint8_t *d; uint32_t len;
    if (!gv_read(g, gpath(g, "logs/", ref.p, ref.n), &d, &len)) { if (total) *total = 0; return false; }
    int cnt = 0; for (uint32_t k = 0; k < len; k++) if (d[k] == '\n') cnt++;
    if (total) *total = cnt;
    if (n < 0 || n >= cnt) return false;
    int want = cnt - 1 - n, line = 0;
    uint32_t i = 0;
    while (i < len) {
        uint32_t e = i; while (e < len && d[e] != '\n') e++;
        if (line == want) {
            if (e - i < 82 || !gunhex(d + i + 41, sha)) return false;
            uint32_t t = i; while (t < e && d[t] != '\t') t++;
            if (msg) *msg = GStr{d + (t < e ? t + 1 : e), t < e ? e - t - 1 : 0};
            return true;
        }
        line++; i = e + 1;
    }
    return false;
}
SBX_HD static SBX_NOINLINE bool gdwim_ref(G *g, const uint8_t *s, uint32_t n, uint8_t *sha, GStr *full) {
    static const char *rules[] = {"", "refs/", "refs/tags/", "refs/heads/", "refs/remotes/", "refs/remotes/"};
    for (int r = 0; r < 6; r++) {
        uint32_t rl = sbx_strlen(rules[r]);
        uint8_t *nm = (uint8_t *)gal(g, rl + n + 6); if (!nm) return false;
        gcpy(nm, (const uint8_t *)rules[r], rl); gcpy(nm + rl, s, n);
        uint32_t nn = rl + n;
        if (r == 5) { gcpy(nm + nn, (const uint8_t *)"/HEAD", 5); nn += 5; }
        if (r == 0) {
            // only special names directly under the git dir
            bool upper = true; for (uint32_t k = 0; k < n; k++) if (!((s[k] >= 'A' && s[k] <= 'Z') || s[k] == '_')) upper = false;
            if (!upper && !gpre(s, n, "refs/")) continue;
        }
        if (gresolve_ref(g, GStr{nm, nn}, sha)) { if (full) *full = GStr{nm, nn}; return true; }
    }
    return false;
}
// resolve a revision expression to an object id. Supports: sha / prefix, refs (dwim), @, rev~n rev^n rev^{type},
// ref@{n} (reflog), stash@{n}, rev:path, :path (index), @{-1}.
SBX_HD static bool grev(G *g, const uint8_t *s, uint32_t n, uint8_t *sha);
SBX_HD static SBX_NOINLINE bool glookup_path_in_tree(G *g, const uint8_t *tree, const uint8_t *p, uint32_t n, uint8_t *sha, uint32_t *mode) {
    uint8_t cur[20]; gcpy(cur, tree, 20);
    if (n == 0) { gcpy(sha, cur, 20); if (mode) *mode = 040000; return true; }
    uint32_t i = 0;
    while (i < n) {
        uint32_t e = i; while (e < n && p[e] != '/') e++;
        GitObj o;
        if (!gread_obj(g, cur, &o) || o.type != GOBJ_TREE) return false;
        bool found = false; uint32_t k = 0;
        while (k < o.n) {
            uint32_t md = 0; while (k < o.n && o.d[k] != ' ') { md = md * 8 + (o.d[k] - '0'); k++; }
            uint32_t ns = ++k; while (k < o.n && o.d[k]) k++;
            if (sbx_eq(o.d + ns, k - ns, p + i, e - i)) { gcpy(cur, o.d + k + 1, 20); if (mode) *mode = md; found = true; break; }
            k += 21;
        }
        if (!found) return false;
        i = e + 1;
        if (e == n) break;
    }
    gcpy(sha, cur, 20);
    return true;
}
SBX_HD static SBX_NOINLINE bool grev(G *g, const uint8_t *s, uint32_t n, uint8_t *sha) {
    if (n == 0) return false;
    // :path -> index
    if (s[0] == ':' && n > 1 && s[1] != '/') {
        const uint8_t *p = s + 1; uint32_t pn = n - 1;
        if (pn >= 2 && p[0] >= '0' && p[0] <= '3' && p[1] == ':') { p += 2; pn -= 2; }
        if (!gidx_load(g)) return false;
        GStr rp; if (!grepo_path(g, p, pn, &rp)) rp = GStr{p, pn};
        if (pn && p[0] != '.' ) { /* repo-relative unless ./ */ if (!(pn >= 2 && p[0] == '.' && p[1] == '/')) rp = GStr{p, pn}; }
        int pos = gidx_pos(g, rp.p, rp.n);
        if (pos < 0) return false;
        gcpy(sha, g->ie[pos].sha, 20);
        return true;
    }
    // rev:path
    for (uint32_t k = 0; k < n; k++) if (s[k] == ':') {
        uint8_t t[20];
        if (!grev(g, s, k, t) || !gpeel(g, t, GOBJ_TREE)) return false;
        const uint8_t *p = s + k + 1; uint32_t pn = n - k - 1;
        GStr rp{p, pn};
        if (pn >= 2 && p[0] == '.' && (p[1] == '/' || (pn == 1))) { if (!grepo_path(g, p, pn, &rp)) return false; }
        while (rp.n && rp.p[rp.n - 1] == '/') rp.n--;
        if (glookup_path_in_tree(g, t, rp.p, rp.n, sha, 0)) return true;
        g->rp_rev = s; g->rp_nrev = n; g->rp_path = rp; g->rp_tree = GStr{s, k};
        g->rp_err = gv_lookup(g, gwpath(g, rp.p, rp.n)) >= 0 ? 1 : 2;
        return false;
    }
    // base: up to the first ~ or ^ (an @{...} is part of the base)
    uint32_t b = 0;
    while (b < n && s[b] != '~' && s[b] != '^') { if (s[b] == '@' && b + 1 < n && s[b + 1] == '{') { while (b < n && s[b] != '}') b++; } b++; }
    if (b > n) b = n;
    const uint8_t *bs = s; uint32_t bn = b;
    bool ok = false;
    // reflog selector
    uint32_t at = bn;
    for (uint32_t k = 0; k + 1 < bn; k++) if (bs[k] == '@' && bs[k + 1] == '{') { at = k; break; }
    if (at < bn) {
        uint32_t e = at + 2; long num = 0; bool neg = false;
        if (e < bn && bs[e] == '-') { neg = true; e++; }
        bool dig = false;
        while (e < bn && bs[e] >= '0' && bs[e] <= '9') { num = num * 10 + (bs[e] - '0'); e++; dig = true; }
        if (!dig || e >= bn || bs[e] != '}') return false;
        if (neg) {
            // @{-N}: the N-th previously checked-out branch (HEAD reflog "checkout: moving from X to Y")
            const uint8_t *d; uint32_t len;
            if (at != 0 || !gv_read(g, gpath(g, "logs/HEAD"), &d, &len)) return false;
            long seen = 0; int64_t i = (int64_t)len - 1;
            while (i >= 0) {
                int64_t e2 = i; int64_t st = i; while (st > 0 && d[st - 1] != '\n') st--;
                const uint8_t *L = d + st; uint32_t ln = (uint32_t)(e2 - st + (d[e2] == '\n' ? 0 : 1));
                uint32_t t = 0; while (t < ln && L[t] != '\t') t++;
                if (t < ln && gpre(L + t + 1, ln - t - 1, "checkout: moving from ")) {
                    const uint8_t *m = L + t + 1 + 22; uint32_t mn = ln - t - 1 - 22;
                    uint32_t to = 0; while (to + 4 <= mn && !sbx_eq(m + to, 4, (const uint8_t *)" to ", 4)) to++;
                    if (++seen == num) return gdwim_ref(g, m, to, sha, 0) || grev(g, m, to, sha);
                }
                i = st - 2;
            }
            return false;
        }
        GStr ref;
        if (at == 0) ref = gs("HEAD");
        else {
            uint8_t tmp[20]; GStr full;
            if (!gdwim_ref(g, bs, at, tmp, &full)) return false;
            ref = full;
        }
        ok = greflog_entry(g, ref, (int)num, sha, 0, 0);
        if (!ok) return false;
    } else if (bn == 1 && bs[0] == '@') ok = gresolve_ref(g, gs("HEAD"), sha);
    else if (bn == 40 && gunhex(bs, sha)) ok = true;
    else {
        ok = gdwim_ref(g, bs, bn, sha, 0);
        if (!ok) { int r = gfind_prefix(g, bs, bn, sha); ok = r == 1; }
    }
    if (!ok) return false;
    // suffixes
    uint32_t i = b;
    while (i < n) {
        if (s[i] == '~') {
            i++; long k = 1;
            if (i < n && s[i] >= '0' && s[i] <= '9') { k = 0; while (i < n && s[i] >= '0' && s[i] <= '9') k = k * 10 + (s[i++] - '0'); }
            for (long j = 0; j < k; j++) {
                GitCommit c;
                if (!gpeel(g, sha, GOBJ_COMMIT) || !gread_commit(g, sha, &c) || c.npar < 1) return false;
                gcpy(sha, c.par[0], 20);
            }
        } else if (s[i] == '^') {
            i++;
            if (i < n && s[i] == '{') {
                uint32_t e = i; while (e < n && s[e] != '}') e++;
                if (e >= n) return false;
                const uint8_t *t = s + i + 1; uint32_t tn = e - i - 1;
                i = e + 1;
                int want = sbx_eqs(t, tn, "commit") ? GOBJ_COMMIT : sbx_eqs(t, tn, "tree") ? GOBJ_TREE : tn == 0 ? 0 : -1;
                if (sbx_eqs(t, tn, "blob")) { GitObj o; if (!gpeel(g, sha, 0) || !gread_obj(g, sha, &o) || o.type != GOBJ_BLOB) return false; continue; }
                if (want < 0) return false;
                if (!gpeel(g, sha, want)) return false;
                continue;
            }
            long k = 1;
            if (i < n && s[i] >= '0' && s[i] <= '9') { k = 0; while (i < n && s[i] >= '0' && s[i] <= '9') k = k * 10 + (s[i++] - '0'); }
            if (!gpeel(g, sha, GOBJ_COMMIT)) return false;
            if (k == 0) continue;
            GitCommit c;
            if (!gread_commit(g, sha, &c) || c.npar < k) return false;
            gcpy(sha, c.par[k - 1], 20);
        } else return false;
    }
    return true;
}
SBX_HD static SBX_NOINLINE void gbad_rev(G *g, const SbxArg &a) {
    if (g->rp_err && g->rp_rev == a.p && g->rp_nrev == a.n) {
        sb_s(g->err, "fatal: path '"); sb_gs(g->err, g->rp_path);
        sb_s(g->err, g->rp_err == 1 ? "' exists on disk, but not in '" : "' does not exist in '"); sb_gs(g->err, g->rp_tree); sb_s(g->err, "'\n");
        return;
    }
    sb_s(g->err, "fatal: ambiguous argument '"); sb_put(g->err, a.p, a.n);
    sb_s(g->err, "': unknown revision or path not in the working tree.\nUse '--' to separate paths from revisions, like this:\n'git <command> [<revision>...] -- [<file>...]'\n");
}
SBX_HD static SBX_NOINLINE bool gcommit_tree_of(G *g, const uint8_t *commit, uint8_t *tree) {
    GitCommit c;
    if (!gread_commit(g, commit, &c)) return false;
    gcpy(tree, c.tree, 20);
    return true;
}
// subject line of a commit message ("%s": the first paragraph, lines joined with spaces)
SBX_HD static SBX_NOINLINE void gsubject(SbxBuf *b, GStr msg) {
    uint32_t i = 0;
    while (i < msg.n && (msg.p[i] == '\n')) i++;
    bool first = true;
    while (i < msg.n) {
        uint32_t e = i; while (e < msg.n && msg.p[e] != '\n') e++;
        // blank line ends the subject
        uint32_t t = i; while (t < e && (msg.p[t] == ' ' || msg.p[t] == '\t')) t++;
        if (t == e) break;
        uint32_t le = e; while (le > i && (msg.p[le - 1] == ' ' || msg.p[le - 1] == '\t' || msg.p[le - 1] == '\r')) le--;
        if (!first) sb_c(b, ' ');
        sb_put(b, msg.p + i, le - i);
        first = false;
        i = e + 1;
    }
}
// body ("%b"): everything after the subject paragraph and the blank lines that follow it
SBX_HD static SBX_NOINLINE GStr gbody(GStr msg) {
    uint32_t i = 0;
    while (i < msg.n && msg.p[i] == '\n') i++;
    while (i < msg.n) {
        uint32_t e = i; while (e < msg.n && msg.p[e] != '\n') e++;
        uint32_t t = i; while (t < e && (msg.p[t] == ' ' || msg.p[t] == '\t')) t++;
        if (t == e) break;
        i = e + 1;
    }
    while (i < msg.n) {
        uint32_t e = i; while (e < msg.n && msg.p[e] != '\n') e++;
        uint32_t t = i; while (t < e && (msg.p[t] == ' ' || msg.p[t] == '\t')) t++;
        if (t != e) break;
        i = e + 1;
    }
    if (i > msg.n) i = msg.n;
    return GStr{msg.p + i, msg.n - i};
}

// ------------------------------------------------------------------ status
struct GUnt { const uint8_t *p; uint32_t n; };
struct GStatus {
    GQ staged, unstaged; GUnt *unt; int nunt;
    bool initial, detached, born; GStr branch; uint8_t head[20]; uint8_t head_tree[20];
    bool refreshed;
};
SBX_HD static SBX_NOINLINE bool gidx_has_under(G *g, const uint8_t *d, uint32_t n) {
    // any index entry inside directory d (n bytes, no trailing '/')
    int pos = gidx_pos(g, d, n);
    int i = pos < 0 ? -pos - 1 : pos;
    for (; i < g->nie; i++) {
        const GitIE &e = g->ie[i];
        int c = sbx_cmp(e.path, e.n < n ? e.n : n, d, n);
        if (c > 0) return false;
        if (e.n > n && sbx_eq(e.path, n, d, n)) { if (e.path[n] == '/') return true; if (e.path[n] > '/') return false; }
        else if (e.n <= n && c == 0 && e.n == n) continue;
    }
    return false;
}
SBX_HD static SBX_NOINLINE bool guntracked(G *g, GIgnSet *ign, GSpecs *ps, int mode, GUnt **out, int *nout) {
    GWFile *w; int nw = gscan_wt(g, &w);
    GUnt *u = (GUnt *)gal(g, sizeof(GUnt) * (nw + 1));
    if (!u) return false;
    int n = 0;
    for (int k = 0; k < nw; k++) {
        const uint8_t *p = w[k].path; uint32_t pn = w[k].n;
        if (gidx_pos(g, p, pn) >= 0) continue;
        if (w[k].nested) {
            if (gignored(g, ign, p, pn, true)) continue;
            if (!gspec_match(g, ps, p, pn)) continue;
            uint8_t *q = (uint8_t *)gal(g, pn + 1); if (!q) return false;
            gcpy(q, p, pn); q[pn] = '/';
            u[n++] = GUnt{q, pn + 1};
            continue;
        }
        if (gignored(g, ign, p, pn, false)) continue;
        if (!gspec_match(g, ps, p, pn)) continue;
        uint32_t rep = pn;
        if (mode == 1) {
            for (uint32_t j = 0; j < pn; j++) if (p[j] == '/' && !gidx_has_under(g, p, j)) {
                // a pathspec naming something inside the directory lists the files themselves (git shows the dir only when the spec covers it)
                bool deeper = false;
                if (ps && ps->n) for (int s = 0; s < ps->n; s++) if (!ps->s[s].glob && ps->s[s].n > j && sbx_eq(ps->s[s].p, j, p, j) && ps->s[s].p[j] == '/') deeper = true;
                if (deeper) continue;
                rep = j + 1; break;
            }
        }
        if (n && u[n - 1].n == rep && sbx_eq(u[n - 1].p, rep, p, rep)) continue;
        u[n++] = GUnt{p, rep};
    }
    *out = u; *nout = n;
    return true;
}
SBX_HD static SBX_NOINLINE bool gstatus_collect(G *g, GStatus *st, GSpecs *ps, int umode, bool renames = true) {
    st->staged = GQ{0, 0, 0}; st->unstaged = GQ{0, 0, 0}; st->unt = 0; st->nunt = 0; st->refreshed = false;
    st->born = ghead(g, st->head, &st->branch, &st->detached);
    st->initial = !st->born;
    if (!gidx_load(g)) return false;
    GitEnt *he = 0; int nh = 0;
    if (st->born) {
        if (!gcommit_tree_of(g, st->head, st->head_tree)) { gfatal(g, "bad HEAD commit"); return false; }
        if (!gflatten_tree(g, st->head_tree, &he, &nh)) return false;
    }
    GitEnt *ie; int ni;
    if (!gidx_ents(g, &ie, &ni)) return false;
    if (!gdiff_lists(g, he, nh, ie, ni, &st->staged, ps)) return false;
    if (renames && !gdetect_renames(g, &st->staged)) return false;
    if (!gdiff_files(g, &st->unstaged, ps, &st->refreshed)) return false;
    if (umode) {
        GIgnSet ign{0, 0, 0, false};
        if (!guntracked(g, &ign, ps, umode, &st->unt, &st->nunt)) return false;
    }
    return true;
}
SBX_HD static SBX_NOINLINE void gstatus_header(G *g, GStatus *st, SbxBuf *o) {
    if (st->detached) {
        // HEAD detached at/from: the last "checkout: moving from X to Y" of the HEAD reflog (git's grab_1st_switch)
        const uint8_t *d; uint32_t len; bool done = false;
        if (gv_read(g, gpath(g, "logs/HEAD"), &d, &len)) {
            int64_t i = (int64_t)len - 1;
            while (i >= 0 && !done) {
                int64_t st0 = i; while (st0 > 0 && d[st0 - 1] != '\n') st0--;
                const uint8_t *L = d + st0; uint32_t ln = (uint32_t)(i - st0 + (d[i] == '\n' ? 0 : 1));
                uint32_t t = 0; while (t < ln && L[t] != '\t') t++;
                uint8_t noid[20];
                if (t < ln && ln >= 82 && gpre(L + t + 1, ln - t - 1, "checkout: moving from ") && gunhex(L + 41, noid)) {
                    const uint8_t *m = L + t + 1 + 22; uint32_t mn = ln - t - 1 - 22;
                    uint32_t to = 0; while (to + 4 <= mn && !sbx_eq(m + to, 4, (const uint8_t *)" to ", 4)) to++;
                    const uint8_t *y = m + to + 4; uint32_t yn = to + 4 <= mn ? mn - to - 4 : 0;
                    sb_s(o, gsheq(noid, st->head) ? "HEAD detached at " : "HEAD detached from ");
                    uint8_t rs[20]; GStr full;
                    bool named = !sbx_eqs(y, yn, "HEAD") && gdwim_ref(g, y, yn, rs, &full);
                    if (named) { uint8_t pc[20]; gcpy(pc, rs, 20); named = gsheq(rs, noid) || (gpeel(g, pc, GOBJ_COMMIT) && gsheq(pc, noid)); }
                    if (named) {
                        GStr f = full;
                        if (gpre(f.p, f.n, "refs/tags/")) f = GStr{f.p + 10, f.n - 10}; else if (gpre(f.p, f.n, "refs/remotes/")) f = GStr{f.p + 13, f.n - 13};
                        sb_gs(o, f);
                    } else gabbrev(g, o, noid);
                    sb_c(o, '\n'); done = true;
                }
                i = st0 - 2;
            }
        }
        if (!done) { sb_s(o, "Not currently on any branch.\n"); }
    } else { sb_s(o, "On branch "); GStr b = gshort_ref(st->branch); sb_gs(o, b); sb_c(o, '\n'); }
}
SBX_HD static inline const char *gstatus_label(char c) {
    return c == 'A' ? "new file:   " : c == 'D' ? "deleted:    " : c == 'M' ? "modified:   " : c == 'R' ? "renamed:    " : c == 'T' ? "typechange: " : c == 'C' ? "copied:     " : "unknown:    ";
}
SBX_HD static SBX_NOINLINE void gstatus_long(G *g, GStatus *st, SbxBuf *o, bool commit_hint, bool no_untracked = false, bool amend = false) {
    gstatus_header(g, st, o);
    if (st->initial) sb_s(o, commit_hint ? "\nInitial commit\n\n" : "\nNo commits yet\n\n");
    if (st->staged.n) {
        sb_s(o, "Changes to be committed:\n");
        sb_s(o, st->initial ? "  (use \"git rm --cached <file>...\" to unstage)\n" : "  (use \"git restore --staged <file>...\" to unstage)\n");
        for (int k = 0; k < st->staged.n; k++) {
            GPair &x = st->staged.p[k];
            sb_c(o, '\t'); sb_s(o, gstatus_label(x.st));
            if (x.st == 'R') { grelpath(g, o, x.a.path, x.a.n, true); sb_s(o, " -> "); grelpath(g, o, x.b.path, x.b.n, true); }
            else { const GFile &f = x.b.valid ? x.b : x.a; grelpath(g, o, f.path, f.n, true); }
            sb_c(o, '\n');
        }
        sb_c(o, '\n');
    }
    if (st->unstaged.n) {
        bool del = false; for (int k = 0; k < st->unstaged.n; k++) if (st->unstaged.p[k].st == 'D') del = true;
        sb_s(o, "Changes not staged for commit:\n");
        sb_s(o, del ? "  (use \"git add/rm <file>...\" to update what will be committed)\n" : "  (use \"git add <file>...\" to update what will be committed)\n");
        sb_s(o, "  (use \"git restore <file>...\" to discard changes in working directory)\n");
        for (int k = 0; k < st->unstaged.n; k++) {
            GPair &x = st->unstaged.p[k];
            sb_c(o, '\t'); sb_s(o, gstatus_label(x.st));
            grelpath(g, o, x.a.path, x.a.n, true); sb_c(o, '\n');
        }
        sb_c(o, '\n');
    }
    if (st->nunt) {
        sb_s(o, "Untracked files:\n  (use \"git add <file>...\" to include in what will be committed)\n");
        for (int k = 0; k < st->nunt; k++) { sb_c(o, '\t'); grelpath(g, o, st->unt[k].p, st->unt[k].n, true); sb_c(o, '\n'); }
        sb_c(o, '\n');
    }
    if (no_untracked && st->staged.n) sb_s(o, "Untracked files not listed (use -u option to show untracked files)\n");
    if (st->staged.n) {
    } else if (amend) sb_s(o, "No changes\n");
    else if (st->unstaged.n) sb_s(o, "no changes added to commit (use \"git add\" and/or \"git commit -a\")\n");
    else if (st->nunt) sb_s(o, "nothing added to commit but untracked files present (use \"git add\" to track)\n");
    else if (st->initial) sb_s(o, no_untracked ? "nothing to commit (create/copy files and use \"git add\" to track)\n" : "nothing to commit (create/copy files and use \"git add\" to track)\n");
    else sb_s(o, no_untracked ? "nothing to commit (use -u to show untracked files)\n" : "nothing to commit, working tree clean\n");
}
SBX_HD static SBX_NOINLINE void gstatus_short(G *g, GStatus *st, SbxBuf *o, bool porcelain, bool branch, bool z) {
    if (branch) {
        sb_s(o, "## ");
        if (st->detached) sb_s(o, "HEAD (no branch)");
        else if (st->initial) { sb_s(o, "No commits yet on "); sb_gs(o, gshort_ref(st->branch)); }
        else sb_gs(o, gshort_ref(st->branch));
        sb_c(o, z ? '\0' : '\n');
    }
    // merge staged and unstaged by path (staged renames keyed by the new path)
    int i = 0, j = 0;
    auto key = [&](GPair &x) -> GStr { const GFile &f = x.b.valid ? x.b : x.a; return GStr{f.path, f.n}; };
    while (i < st->staged.n || j < st->unstaged.n) {
        int c;
        if (i >= st->staged.n) c = 1; else if (j >= st->unstaged.n) c = -1;
        else { GStr a = key(st->staged.p[i]), b = key(st->unstaged.p[j]); c = sbx_cmp(a.p, a.n, b.p, b.n); }
        char X = ' ', Y = ' '; GPair *sx = 0;
        GStr path;
        if (c <= 0) { sx = &st->staged.p[i]; X = sx->st; path = key(*sx); }
        if (c >= 0) { Y = st->unstaged.p[j].st; path = key(st->unstaged.p[j]); }
        if (c <= 0) i++;
        if (c >= 0) j++;
        sb_c(o, X); sb_c(o, Y); sb_c(o, ' ');
        if (sx && sx->st == 'R') {
            if (z) { sb_put(o, sx->b.path, sx->b.n); sb_c(o, '\0'); sb_put(o, sx->a.path, sx->a.n); sb_c(o, '\0'); continue; }
            if (porcelain) gquote_sp(o, sx->a.path, sx->a.n); else grelpath(g, o, sx->a.path, sx->a.n, true, true);
            sb_s(o, " -> ");
        }
        if (z) { sb_put(o, path.p, path.n); sb_c(o, '\0'); continue; }
        if (porcelain) gquote_sp(o, path.p, path.n); else grelpath(g, o, path.p, path.n, true, true);
        sb_c(o, '\n');
    }
    for (int k = 0; k < st->nunt; k++) {
        sb_s(o, "?? ");
        if (z) { sb_put(o, st->unt[k].p, st->unt[k].n); sb_c(o, '\0'); continue; }
        if (porcelain) gquote_sp(o, st->unt[k].p, st->unt[k].n); else grelpath(g, o, st->unt[k].p, st->unt[k].n, true, true);
        sb_c(o, '\n');
    }
}
SBX_HD static SBX_NOINLINE int gcmd_status(G *g, int argc, SbxArg *av) {
    bool sh = false, por = false, br = false, z = false; int umode = 1; int nspec = 0; SbxArg *spec = 0;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "--")) { spec = av + i + 1; nspec = argc - i - 1; break; }
        if (gis(a, "-s") || gis(a, "--short")) sh = true;
        else if (gis(a, "--porcelain") || gis(a, "--porcelain=v1") || gis(a, "--porcelain=1")) por = true;
        else if (gis(a, "-b") || gis(a, "--branch")) br = true;
        else if (gis(a, "-sb") || gis(a, "-bs")) { sh = true; br = true; }
        else if (gis(a, "-z")) { z = true; por = true; }
        else if (gis(a, "--no-branch") || gis(a, "--long") || gis(a, "--no-ahead-behind") || gis(a, "--ahead-behind") || gis(a, "--no-renames") || gis(a, "--renames")) { if (gis(a, "--long")) sh = false; }
        else if (gis(a, "-u") || gis(a, "-uall") || gis(a, "--untracked-files") || gis(a, "--untracked-files=all")) umode = 2;
        else if (gis(a, "-uno") || gis(a, "--untracked-files=no")) umode = 0;
        else if (gis(a, "-unormal") || gis(a, "--untracked-files=normal")) umode = 1;
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "status", &a);
        else { spec = av + i; nspec = argc - i; break; }
    }
    GSpecs ps{0, 0};
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    GStatus st;
    if (!gstatus_collect(g, &st, nspec ? &ps : 0, umode)) return 128;
    if (st.refreshed) gidx_write(g);
    if (sh || por) gstatus_short(g, &st, g->out, por, br, z);
    else gstatus_long(g, &st, g->out, false, umode == 0);
    return 0;
}

// ------------------------------------------------------------------ add / rm / mv
SBX_HD static SBX_NOINLINE int gcmd_add(G *g, int argc, SbxArg *av) {
    bool all = false, upd = false, force = false, dry = false, verbose = false, ita = false, no_all = false, ignore_missing = false;
    int nspec = 0; SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1));
    if (!spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "-A") || gis(a, "--all")) all = true;
            else if (gis(a, "-u") || gis(a, "--update")) upd = true;
            else if (gis(a, "-f") || gis(a, "--force")) force = true;
            else if (gis(a, "-n") || gis(a, "--dry-run")) dry = true;
            else if (gis(a, "-v") || gis(a, "--verbose")) verbose = true;
            else if (gis(a, "-N") || gis(a, "--intent-to-add")) ita = true;
            else if (gis(a, "--no-all") || gis(a, "--ignore-removal")) no_all = true;
            else if (gis(a, "--ignore-missing")) ignore_missing = true;
            else if (gis(a, "-q") || gis(a, "--quiet")) {}
            else if (gis(a, "-Av") || gis(a, "-vA")) { all = true; verbose = true; }
            else if (gis(a, "-An") || gis(a, "-nA")) { all = true; dry = true; }
            else return gunavail(g, "add", &a);
            continue;
        }
        spec[nspec++] = a;
    }
    (void)ignore_missing;
    if (ita) return gunavail(g, "add -N");
    if (!nspec && !all && !upd) {
        sb_s(g->err, "Nothing specified, nothing added.\nhint: Maybe you wanted to say 'git add .'?\nhint: Disable this message with \"git config set advice.addEmptyPathspec false\"\n");
        return 0;
    }
    GSpecs ps{0, 0};
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    if (!gidx_load(g)) return 128;
    GIgnSet ign{0, 0, 0, false};
    // which pathspecs match anything (work-tree files or index entries)
    GWFile *w; int nw = upd ? 0 : gscan_wt(g, &w);
    if (nspec) {
        for (int k = 0; k < nw; k++) gspec_match(g, &ps, w[k].path, w[k].n);
        for (int k = 0; k < g->nie; k++) gspec_match(g, &ps, g->ie[k].path, g->ie[k].n);
        for (int s = 0; s < ps.n; s++) if (!ps.s[s].used && !(ps.s[s].n == 0) && (ps.s[s].glob || gv_lookup(g, gwpath(g, ps.s[s].p, ps.s[s].n)) < 0)) {
            sb_s(g->err, "fatal: pathspec '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' did not match any files\n");
            return 128;
        }
    }
    // ignored paths named explicitly
    int ign_n = 0; GStr *ign_list = (GStr *)gal(g, sizeof(GStr) * (nspec + 1));
    if (!ign_list) return 128;
    if (!force && nspec && !upd) {
        for (int s = 0; s < ps.n; s++) {
            if (ps.s[s].glob || ps.s[s].n == 0) continue;
            // a spec that names an ignored path (or a path inside an ignored directory) with no tracked files there
            GStr sp{ps.s[s].p, ps.s[s].n};
            int pos = gidx_pos(g, sp.p, sp.n);
            if (pos >= 0 || gidx_has_under(g, sp.p, sp.n)) continue;
            bool isdir = gv_isdir(g, gwpath(g, sp.p, sp.n));
            if (gignored(g, &ign, sp.p, sp.n, isdir)) {
                // git names the outermost excluded directory
                GStr at = sp;
                for (uint32_t k = 0; k < sp.n; k++) if (sp.p[k] == '/' && gign_match1(g, &ign, sp.p, k, true) == 1) { at = GStr{sp.p, k}; break; }
                bool dup = false; for (int j = 0; j < ign_n; j++) if (sbx_eq(ign_list[j].p, ign_list[j].n, at.p, at.n)) dup = true;
                if (!dup) ign_list[ign_n++] = at;
            }
        }
    }
    bool changed = false;
    SbxBuf *o = g->out;
    // phase 1 (git's add_files_to_cache): tracked paths in index order: modified -> add, missing -> remove
    for (int k = 0; k < g->nie;) {
        GitIE &e = g->ie[k];
        if (nspec && !gspec_match(g, &ps, e.path, e.n)) { k++; continue; }
        if (!nspec && !all && !upd) { k++; continue; }
        int ino = gwt_ino(g, e.path, e.n);
        if (ino < 0) {
            if (no_all) { k++; continue; }
            if (dry || verbose) { sb_s(o, "remove '"); grelpath(g, o, e.path, e.n, false); sb_s(o, "'\n"); }
            if (dry) { k++; continue; }
            gidx_remove_at(g, k); changed = true; continue;
        }
        uint32_t mode = gmode_of(g, ino);
        if (gidx_stat_clean(g, e, ino) && e.mode == mode) { k++; continue; }
        uint8_t sha[20]; ghash_file(g, ino, sha);
        if (gsheq(sha, e.sha) && e.mode == mode) { if (!dry) { GStr p{e.path, e.n}; gidx_add(g, p.p, p.n, mode, sha, ino); changed = true; } k++; continue; }
        if (dry || verbose) { sb_s(o, "add '"); grelpath(g, o, e.path, e.n, false); sb_s(o, "'\n"); }
        if (!dry) {
            uint8_t ws[20];
            if (!gwrite_obj(g, GOBJ_BLOB, sbx_vfs_data(g->V, ino), g->V->ino[ino].size, ws)) return 128;
            GStr p{e.path, e.n};
            if (!gidx_add(g, p.p, p.n, mode, ws, ino)) return 128;
            changed = true;
        }
        k++;
    }
    // phase 2: new files of the work tree (not with -u)
    for (int k = 0; k < nw; k++) {
        const GWFile &f = w[k];
        if (f.nested) continue;
        if (nspec && !gspec_match(g, &ps, f.path, f.n)) continue;
        if (gidx_pos(g, f.path, f.n) >= 0) continue;
        if (!force && gignored(g, &ign, f.path, f.n, false)) continue;
        if (dry || verbose) { sb_s(o, "add '"); grelpath(g, o, f.path, f.n, false); sb_s(o, "'\n"); }
        if (dry) continue;
        uint8_t ws[20];
        if (!gwrite_obj(g, GOBJ_BLOB, sbx_vfs_data(g->V, f.ino), g->V->ino[f.ino].size, ws)) return 128;
        if (!gidx_add(g, f.path, f.n, gmode_of(g, f.ino), ws, f.ino)) return 128;
        changed = true;
    }
    if (changed && !gidx_write(g)) return 128;
    if (ign_n) {
        sb_s(g->err, "The following paths are ignored by one of your .gitignore files:\n");
        for (int k = 0; k < ign_n; k++) { grelpath(g, g->err, ign_list[k].p, ign_list[k].n, false); sb_c(g->err, '\n'); }
        sb_s(g->err, "hint: Use -f if you really want to add them.\nhint: Disable this message with \"git config set advice.addIgnoredFile false\"\n");
        return 1;
    }
    return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_rm(G *g, int argc, SbxArg *av) {
    bool cached = false, force = false, rec = false, quiet = false, dry = false, ignore_unmatch = false;
    int nspec = 0; SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1));
    if (!spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            bool ok = true;
            if (gis(a, "--cached")) cached = true;
            else if (gis(a, "--force")) force = true;
            else if (gis(a, "--quiet")) quiet = true;
            else if (gis(a, "--dry-run")) dry = true;
            else if (gis(a, "--ignore-unmatch")) ignore_unmatch = true;
            else if (a.p[1] != '-') { for (uint32_t k = 1; k < a.n; k++) { char c = (char)a.p[k]; if (c == 'r') rec = true; else if (c == 'f') force = true; else if (c == 'q') quiet = true; else if (c == 'n') dry = true; else ok = false; } }
            else ok = false;
            if (!ok) return gunavail(g, "rm", &a);
            continue;
        }
        spec[nspec++] = a;
    }
    if (!nspec) { sb_s(g->err, "usage: git rm [-f | --force] [-n] [-r] [--cached] [--ignore-unmatch]\n              [--quiet] [--pathspec-from-file=<file> [--pathspec-file-nul]]\n              [--] [<pathspec>...]\n\n"); return 129; }
    GSpecs ps{0, 0};
    if (!gspecs_build(g, nspec, spec, &ps)) return 128;
    if (!gidx_load(g)) return 128;
    // matches
    uint8_t *sel = (uint8_t *)gal(g, g->nie + 1); if (!sel) return 128;
    for (int k = 0; k < g->nie; k++) sel[k] = 0;
    for (int s = 0; s < ps.n; s++) {
        bool any = false;
        for (int k = 0; k < g->nie; k++) {
            GSpecs one{&ps.s[s], 1};
            if (gspec_match(g, &one, g->ie[k].path, g->ie[k].n)) {
                bool exact = ps.s[s].glob || (g->ie[k].n == ps.s[s].n);
                if (!exact && !rec) {
                    sb_s(g->err, "fatal: not removing '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' recursively without -r\n");
                    return 128;
                }
                sel[k] = 1; any = true;
            }
        }
        if (!any && !ignore_unmatch) {
            sb_s(g->err, "fatal: pathspec '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' did not match any files\n");
            return 128;
        }
    }
    // local modification checks (git's check_local_mod)
    if (!force) {
        uint8_t hsha[20], htree[20]; GStr br; bool det;
        bool born = ghead(g, hsha, &br, &det) && gcommit_tree_of(g, hsha, htree);
        int nboth = 0, nstaged = 0, nlocal = 0;
        GStr *lb = (GStr *)gal(g, sizeof(GStr) * (g->nie + 1)), *ls = (GStr *)gal(g, sizeof(GStr) * (g->nie + 1)), *ll = (GStr *)gal(g, sizeof(GStr) * (g->nie + 1));
        if (!lb || !ls || !ll) return 128;
        for (int k = 0; k < g->nie; k++) {
            if (!sel[k]) continue;
            GitIE &e = g->ie[k];
            int ino = gwt_ino(g, e.path, e.n);
            bool local = false;
            if (ino >= 0 && !gidx_stat_clean(g, e, ino)) { uint8_t s[20]; ghash_file(g, ino, s); local = !gsheq(s, e.sha) || gmode_of(g, ino) != e.mode; }
            uint8_t hs[20]; uint32_t hm = 0;
            bool inhead = born && glookup_path_in_tree(g, htree, e.path, e.n, hs, &hm);
            bool staged = !inhead || !gsheq(hs, e.sha) || hm != e.mode;
            if (ino < 0) local = false;
            if (local && staged) lb[nboth++] = GStr{e.path, e.n};
            else if (!cached) { if (staged) ls[nstaged++] = GStr{e.path, e.n}; else if (local) ll[nlocal++] = GStr{e.path, e.n}; }
        }
        int bad = 0;
        auto lst = [&](GStr *l, int n, const char *one, const char *many, const char *hint) {
            if (!n) return;
            sb_s(g->err, "error: "); sb_s(g->err, n == 1 ? one : many);
            for (int k = 0; k < n; k++) { sb_s(g->err, "    "); gquote_c(g->err, l[k].p, l[k].n); sb_c(g->err, '\n'); }
            sb_s(g->err, hint); bad = 1;
        };
        lst(lb, nboth, "the following file has staged content different from both the\nfile and the HEAD:\n", "the following files have staged content different from both the\nfile and the HEAD:\n", "(use -f to force removal)\n");
        lst(ls, nstaged, "the following file has changes staged in the index:\n", "the following files have changes staged in the index:\n", "(use --cached to keep the file, or -f to force removal)\n");
        lst(ll, nlocal, "the following file has local modifications:\n", "the following files have local modifications:\n", "(use --cached to keep the file, or -f to force removal)\n");
        if (bad) return 1;
    }
    for (int k = 0; k < g->nie; k++) if (sel[k] && !quiet) { sb_s(g->out, "rm '"); sb_put(g->out, g->ie[k].path, g->ie[k].n); sb_s(g->out, "'\n"); }
    if (dry) return 0;
    for (int k = g->nie - 1; k >= 0; k--) {
        if (!sel[k]) continue;
        GStr p{g->ie[k].path, g->ie[k].n};
        if (!cached) { GStr w = gwpath(g, p.p, p.n); gv_unlink(g, w); gv_prune_dirs(g, w); }
        gidx_remove_at(g, k);
    }
    return gidx_write(g) ? 0 : 128;
}
SBX_HD static SBX_NOINLINE int gcmd_mv(G *g, int argc, SbxArg *av) {
    bool force = false, skip = false, dry = false, verbose = false;
    int n = 0; SbxArg *arg = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1));
    if (!arg) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "-f") || gis(a, "--force")) force = true;
            else if (gis(a, "-k")) skip = true;
            else if (gis(a, "-n") || gis(a, "--dry-run")) dry = true;
            else if (gis(a, "-v") || gis(a, "--verbose")) verbose = true;
            else return gunavail(g, "mv", &a);
            continue;
        }
        arg[n++] = a;
    }
    if (n < 2) { sb_s(g->err, "usage: git mv [-v] [-f] [-n] [-k] <source> <destination>\n   or: git mv [-v] [-f] [-n] [-k] <source>... <destination-directory>\n\n    -v, --[no-]verbose    be verbose\n    -n, --[no-]dry-run    dry run\n    -f, --[no-]force      force move/rename even if target exists\n    -k                    skip move/rename errors\n    --[no-]sparse         allow updating entries outside of the sparse-checkout cone\n\n"); return 129; }
    if (!gidx_load(g)) return 128;
    GStr dst;
    if (!grepo_path(g, arg[n - 1].p, arg[n - 1].n, &dst)) { sb_s(g->err, "fatal: "); sb_put(g->err, arg[n - 1].p, arg[n - 1].n); sb_s(g->err, ": '"); sb_put(g->err, arg[n - 1].p, arg[n - 1].n); sb_s(g->err, "' is outside repository\n"); return 128; }
    while (dst.n && dst.p[dst.n - 1] == '/') dst.n--;
    bool dst_dir = gv_isdir(g, gwpath(g, dst.p, dst.n)) && (dst.n == 0 || gv_lookup(g, gwpath(g, dst.p, dst.n)) >= 0);
    if (n > 2 && !dst_dir) {
        sb_s(g->err, "fatal: destination '"); sb_put(g->err, arg[n - 1].p, arg[n - 1].n); sb_s(g->err, "' is not a directory\n"); return 128;
    }
    // plan: (src entry index list) -> new path
    struct Mv { GStr src, dst; bool isdir; };
    Mv *mv = (Mv *)gal(g, sizeof(Mv) * n);
    if (!mv) return 128;
    int nm = 0;
    for (int i = 0; i < n - 1; i++) {
        GStr src;
        if (!grepo_path(g, arg[i].p, arg[i].n, &src)) { sb_s(g->err, "fatal: bad source, source="); sb_put(g->err, arg[i].p, arg[i].n); sb_s(g->err, ", destination="); sb_put(g->err, arg[n - 1].p, arg[n - 1].n); sb_c(g->err, '\n'); return 128; }
        while (src.n && src.p[src.n - 1] == '/') src.n--;
        GStr to = dst;
        if (dst_dir) {
            uint32_t b = src.n; while (b > 0 && src.p[b - 1] != '/') b--;
            uint8_t *t = (uint8_t *)gal(g, dst.n + 1 + src.n - b + 1); if (!t) return 128;
            uint32_t o = 0; gcpy(t, dst.p, dst.n); o = dst.n; if (o) t[o++] = '/'; gcpy(t + o, src.p + b, src.n - b); o += src.n - b;
            to = GStr{t, o};
        }
        GStr sw = gwpath(g, src.p, src.n);
        int si = gv_lookup(g, sw);
        bool sdir = si >= 0 && (g->V->ino[si].flags & SBX_I_DIR);
        const char *err = 0;
        GStr esrc = src, edst = to;       // the element named in the message (an entry of a directory source)
        if (si < 0 && src.n) err = "bad source";
        else if (to.n >= src.n && sbx_eq(to.p, src.n, src.p, src.n) && (to.n == src.n || to.p[src.n] == '/')) err = "can not move directory into itself";
        else if (sdir && gv_lookup(g, gwpath(g, to.p, to.n)) >= 0) err = "destination already exists";
        else if (sdir) {
            if (!gidx_has_under(g, src.p, src.n)) err = "source directory is empty";
            else for (int e = 0; e < g->nie && !err; e++) {
                const GitIE &x = g->ie[e];
                if (!(x.n > src.n && x.path[src.n] == '/' && sbx_eq(x.path, src.n, src.p, src.n))) continue;
                if (gwt_ino(g, x.path, x.n) < 0) {
                    uint32_t rest = x.n - src.n;
                    uint8_t *dp = (uint8_t *)gal(g, to.n + rest + 1); if (!dp) return 128;
                    gcpy(dp, to.p, to.n); gcpy(dp + to.n, x.path + src.n, rest);
                    esrc = GStr{x.path, x.n}; edst = GStr{dp, to.n + rest}; err = "bad source";
                }
            }
        }
        else if (gidx_pos(g, src.p, src.n) < 0) err = "not under version control";
        if (!err && !sdir) {
            int ti = gv_lookup(g, gwpath(g, to.p, to.n));
            if (ti >= 0 && !force) err = "destination exists";
            else if (ti >= 0 && (g->V->ino[ti].flags & SBX_I_DIR)) err = "destination exists";
            else {
                uint32_t pb = to.n; while (pb > 0 && to.p[pb - 1] != '/') pb--;
                if (pb > 0 && !gv_isdir(g, gwpath(g, to.p, pb - 1))) {
                    // rename(2) fails: git reports it after the checks
                    if (skip) continue;
                    sb_s(g->err, "fatal: renaming '"); sb_gs(g->err, src); sb_s(g->err, "' failed: No such file or directory\n");
                    return 128;
                }
            }
        }
        if (err) {
            if (skip) continue;
            sb_s(g->err, "fatal: "); sb_s(g->err, err); sb_s(g->err, ", source="); sb_gs(g->err, esrc); sb_s(g->err, ", destination="); sb_gs(g->err, edst); sb_c(g->err, '\n');
            return 128;
        }
        mv[nm++] = Mv{src, to, sdir};
    }
    for (int k = 0; k < nm; k++) {
        if (verbose || dry) { sb_s(g->out, "Renaming "); sb_gs(g->out, mv[k].src); sb_s(g->out, " to "); sb_gs(g->out, mv[k].dst); sb_c(g->out, '\n'); }
        if (dry) continue;
        // move index entries (a file, or everything under a directory) and the work-tree files
        int cnt = 0; for (int e = 0; e < g->nie; e++) { const GitIE &x = g->ie[e]; if ((mv[k].isdir && x.n > mv[k].src.n && x.path[mv[k].src.n] == '/' && sbx_eq(x.path, mv[k].src.n, mv[k].src.p, mv[k].src.n)) || (!mv[k].isdir && sbx_eq(x.path, x.n, mv[k].src.p, mv[k].src.n))) cnt++; }
        GitIE *moved = (GitIE *)gal(g, sizeof(GitIE) * (cnt + 1)); if (!moved) return 128;
        uint8_t *moved_clean = (uint8_t *)gal(g, cnt + 1); if (!moved_clean) return 128;
        int m = 0;
        for (int e = 0; e < g->nie;) {
            const GitIE &x = g->ie[e];
            bool hit = (mv[k].isdir && x.n > mv[k].src.n && x.path[mv[k].src.n] == '/' && sbx_eq(x.path, mv[k].src.n, mv[k].src.p, mv[k].src.n)) || (!mv[k].isdir && sbx_eq(x.path, x.n, mv[k].src.p, mv[k].src.n));
            if (hit) { moved_clean[m] = gidx_stat_clean(g, x, gwt_ino(g, x.path, x.n)) ? 1 : 0; moved[m++] = x; gidx_remove_at(g, e); } else e++;
        }
        // work tree: move every file under the source (tracked or not), like rename(2)
        GStr sw = gwpath(g, mv[k].src.p, mv[k].src.n);
        if (mv[k].isdir) {
            for (uint32_t ii = 0; ii < g->V->n_ino; ii++) {
                if (!sbx_vfs_under(g->V, (int)ii, sw.p, sw.n, false)) continue;
                const SbxInode &I = g->V->ino[ii];
                if (I.flags & SBX_I_DIR) continue;
                uint32_t rel = I.path_len - sw.n;
                GStr tw = gwpath(g, mv[k].dst.p, mv[k].dst.n);
                uint8_t *np = (uint8_t *)gal(g, tw.n + rel + 1); if (!np) return 128;
                gcpy(np, tw.p, tw.n); gcpy(np + tw.n, g->V->paths + I.path_off + sw.n, rel);
                uint32_t mode = I.mode;
                int ni = sbx_vfs_write(g->V, np, tw.n + rel, sbx_vfs_data(g->V, (int)ii), I.size);
                if (ni < 0) { gfatal(g, "renaming failed: No space left on device"); return 128; }
                g->V->ino[ni].mode = mode;
                sbx_vfs_unlink(g->V, (int)ii);
            }
            for (uint32_t ii = 0; ii < g->V->n_ino; ii++) if (sbx_vfs_under(g->V, (int)ii, sw.p, sw.n, false)) sbx_vfs_unlink(g->V, (int)ii);
            int di = gv_lookup(g, sw); if (di >= 0) sbx_vfs_unlink(g->V, di);
        } else {
            int si = gv_lookup(g, sw);
            GStr tw = gwpath(g, mv[k].dst.p, mv[k].dst.n);
            uint32_t mode = g->V->ino[si].mode;
            int ni = sbx_vfs_write(g->V, tw.p, tw.n, sbx_vfs_data(g->V, si), g->V->ino[si].size);
            if (ni < 0) { gfatal(g, "renaming failed: No space left on device"); return 128; }
            g->V->ino[ni].mode = mode;
            sbx_vfs_unlink(g->V, gv_lookup(g, sw));
        }
        for (int e = 0; e < m; e++) {
            const GitIE &x = moved[e];
            uint32_t rest = x.n - mv[k].src.n;
            uint8_t *np = (uint8_t *)gal(g, mv[k].dst.n + rest + 1); if (!np) return 128;
            gcpy(np, mv[k].dst.p, mv[k].dst.n); gcpy(np + mv[k].dst.n, x.path + mv[k].src.n, rest);
            int ino = moved_clean[e] ? gwt_ino(g, np, mv[k].dst.n + rest) : -1;
            if (!gidx_add(g, np, mv[k].dst.n + rest, x.mode, x.sha, ino)) return 128;
        }
    }
    return gidx_write(g) ? 0 : 128;
}

// ------------------------------------------------------------------ commit
// git's strbuf_stripspace (comments kept when cc == 0)
SBX_HD static SBX_NOINLINE GStr gstripspace(G *g, const uint8_t *d, uint32_t n, uint8_t cc) {
    uint8_t *o = (uint8_t *)gal(g, n + 2);
    if (!o) return GStr{(const uint8_t *)"", 0};
    uint32_t on = 0; int empties = 0;
    uint32_t i = 0;
    while (i < n) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        uint32_t le = e; while (le > i && (d[le - 1] == ' ' || d[le - 1] == '\t' || d[le - 1] == '\r' || d[le - 1] == '\v' || d[le - 1] == '\f')) le--;
        bool comment = cc && le > i && d[i] == cc;
        if (!comment) {
            if (le == i) empties++;
            else {
                if (empties > 0 && on > 0) o[on++] = '\n';
                empties = 0;
                gcpy(o + on, d + i, le - i); on += le - i; o[on++] = '\n';
            }
        }
        i = e + 1;
    }
    return GStr{o, on};
}
SBX_HD static SBX_NOINLINE int gcommit_summary(G *g, const uint8_t *csha, const GitCommit *c, GStr branch, bool detached, bool amend, GStr author, GStr committer, bool initial) {
    SbxBuf *o = g->out;
    sb_c(o, '[');
    if (detached) sb_s(o, "detached HEAD"); else sb_gs(o, gshort_ref(branch));
    if (initial) sb_s(o, " (root-commit)");
    sb_c(o, ' '); gabbrev(g, o, csha); sb_s(o, "] ");
    gsubject(o, c->msg); sb_c(o, '\n');
    GStr an, ae, cn, ce; int64_t at; int atz;
    gident_split(author, &an, &ae, &at, &atz); gident_split(committer, &cn, &ce, 0, 0);
    if (!sbx_eq(an.p, an.n, cn.p, cn.n) || !sbx_eq(ae.p, ae.n, ce.p, ce.n)) { sb_s(o, " Author: "); sb_gs(o, an); sb_s(o, " <"); sb_gs(o, ae); sb_s(o, ">\n"); }
    if (amend) { sb_s(o, " Date: "); gfmt_date(o, at, atz, 0); sb_c(o, '\n'); }
    // shortstat + summary against the first parent
    GitEnt *a = 0, *b = 0; int na = 0, nb = 0;
    if (c->npar) { uint8_t pt[20]; if (!gcommit_tree_of(g, c->par[0], pt) || !gflatten_tree(g, pt, &a, &na)) return 128; }
    if (!gflatten_tree(g, c->tree, &b, &nb)) return 128;
    GQ q{0, 0, 0};
    if (!gdiff_lists(g, a, na, b, nb, &q, 0) || !gdetect_renames(g, &q)) return 128;
    GDiffOpt opt; gdiffopt_init(&opt);
    if (!gshow_stats(g, &q, &opt, o, false, true, false)) return 128;
    gshow_summary(g, &q, o);
    return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_commit(G *g, int argc, SbxArg *av) {
    bool all = false, quiet = false, allow_empty = false, amend = false, no_edit = false, signoff = false, allow_empty_msg = false;
    GB msg; gb_init(&msg, g, 256);
    int nm = 0; bool have_msg = false;
    GStr author_ovr{0, 0}, date_ovr{0, 0}; bool has_date = false;
    int nspec = 0; SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1));
    if (!spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            auto add_msg = [&](const uint8_t *p, uint32_t n) { if (nm++) gb_s(&msg, "\n\n"); gb_put(&msg, p, n); have_msg = true; };
            if (gis(a, "-m") || gis(a, "--message")) { if (i + 1 >= argc) { sb_s(g->err, "error: switch `m' requires a value\n"); return 129; } add_msg(av[i + 1].p, av[i + 1].n); i++; continue; }
            if (gargpre(a, "--message=")) { add_msg(a.p + 10, a.n - 10); continue; }
            if (gis(a, "-F") || gis(a, "--file") || gargpre(a, "--file=")) {
                SbxArg f; if (gargpre(a, "--file=")) f = SbxArg{a.p + 7, a.n - 7}; else { if (i + 1 >= argc) { sb_s(g->err, "error: switch `F' requires a value\n"); return 129; } f = av[++i]; }
                if (gis(f, "-")) { add_msg(g->io->in, g->io->nin); g->io->took = 1; continue; }
                uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX); int r = rel ? sbx_path_norm(g->S->cwd, g->S->ncwd, f.p, f.n, rel) : -1;
                const uint8_t *d; uint32_t n;
                if (r < 0 || !gv_read(g, GStr{rel, (uint32_t)r}, &d, &n)) { sb_s(g->err, "fatal: could not read log file '"); sb_put(g->err, f.p, f.n); sb_s(g->err, "': No such file or directory\n"); return 128; }
                add_msg(d, n); continue;
            }
            if (gargpre(a, "--author=")) { author_ovr = GStr{a.p + 9, a.n - 9}; continue; }
            if (gis(a, "--author") && i + 1 < argc) { author_ovr = GStr{av[i + 1].p, av[i + 1].n}; i++; continue; }
            if (gargpre(a, "--date=")) { date_ovr = GStr{a.p + 7, a.n - 7}; has_date = true; continue; }
            if (gis(a, "--all")) { all = true; continue; }
            if (gis(a, "--quiet")) { quiet = true; continue; }
            if (gis(a, "--allow-empty")) { allow_empty = true; continue; }
            if (gis(a, "--allow-empty-message")) { allow_empty_msg = true; continue; }
            if (gis(a, "--amend")) { amend = true; continue; }
            if (gis(a, "--no-edit")) { no_edit = true; continue; }
            if (gis(a, "--signoff")) { signoff = true; continue; }
            if (gis(a, "--no-verify") || gis(a, "--verbose") || gis(a, "--no-gpg-sign") || gis(a, "--cleanup=default") || gis(a, "--cleanup=whitespace") || gis(a, "--untracked-files=no")) continue;
            if (a.p[1] != '-') {
                // bundled short flags: -a -q -s -n -v -m<msg> -am "msg"
                bool ok = true;
                for (uint32_t k = 1; k < a.n; k++) {
                    char c = (char)a.p[k];
                    if (c == 'a') all = true; else if (c == 'q') quiet = true; else if (c == 's') signoff = true;
                    else if (c == 'n' || c == 'v') {}
                    else if (c == 'm') {
                        if (k + 1 < a.n) { add_msg(a.p + k + 1, a.n - k - 1); }
                        else { if (i + 1 >= argc) { sb_s(g->err, "error: switch `m' requires a value\n"); return 129; } add_msg(av[i + 1].p, av[i + 1].n); i++; }
                        break;
                    } else { ok = false; break; }
                }
                if (ok) continue;
            }
            return gunavail(g, "commit", &a);
        }
        spec[nspec++] = a;
    }
    if (!gidx_load(g)) return 128;
    uint8_t head[20]; GStr branch; bool detached;
    bool born = ghead(g, head, &branch, &detached);
    if (amend && !born) { gfatal(g, "You have nothing to amend."); return 128; }
    GitCommit old; old.npar = 0;
    if (amend && !gread_commit(g, head, &old)) { gfatal(g, "bad HEAD"); return 128; }
    if (amend && !have_msg) { gb_put(&msg, old.msg.p, old.msg.n); have_msg = true; no_edit = true; }
    if (!have_msg) {
        sb_s(g->err, "error: unable to start editor 'vi'\nPlease supply the message using either -m or -F option.\n");
        return 1;
    }
    (void)no_edit;
    // -a: stage tracked modifications and deletions
    if (all) {
        for (int k = 0; k < g->nie;) {
            GitIE &e = g->ie[k];
            int ino = gwt_ino(g, e.path, e.n);
            if (ino < 0) { gidx_remove_at(g, k); continue; }
            uint32_t mode = gmode_of(g, ino);
            if (!(gidx_stat_clean(g, e, ino) && e.mode == mode)) {
                uint8_t s[20];
                if (!gwrite_obj(g, GOBJ_BLOB, sbx_vfs_data(g->V, ino), g->V->ino[ino].size, s)) return 128;
                GStr p{e.path, e.n};
                if (!gidx_add(g, p.p, p.n, mode, s, ino)) return 128;
            }
            k++;
        }
    }
    GitEnt *ie; int ni;
    if (nspec) {
        // git commit <paths> (--only): stage those tracked paths from the work tree; the commit is HEAD + them
        if (all) { sb_s(g->err, "fatal: paths '"); for (int k = 0; k < nspec; k++) { if (k) sb_c(g->err, ' '); sb_put(g->err, spec[k].p, spec[k].n); } sb_s(g->err, " ...' with -a does not make sense\n"); return 128; }
        GSpecs ps{0, 0};
        if (!gspecs_build(g, nspec, spec, &ps)) return 128;
        for (int k = 0; k < g->nie; k++) gspec_match(g, &ps, g->ie[k].path, g->ie[k].n);
        for (int k = 0; k < ps.n; k++) if (!ps.s[k].used) { sb_s(g->err, "error: pathspec '"); sb_put(g->err, spec[k].p, spec[k].n); sb_s(g->err, "' did not match any file(s) known to git\n"); return 1; }
        GitEnt *he = 0; int nhe = 0;
        if (born) { uint8_t ht[20]; if (!gcommit_tree_of(g, head, ht) || !gflatten_tree(g, ht, &he, &nhe)) return 128; }
        ie = (GitEnt *)gal(g, sizeof(GitEnt) * (nhe + g->nie + 1)); ni = 0;
        if (!ie) return 128;
        // update the index for the named paths
        for (int k = 0; k < g->nie;) {
            GitIE &e = g->ie[k];
            if (!gspec_match(g, &ps, e.path, e.n)) { k++; continue; }
            int ino = gwt_ino(g, e.path, e.n);
            if (ino < 0) { gidx_remove_at(g, k); continue; }
            uint32_t mode = gmode_of(g, ino);
            if (!(gidx_stat_clean(g, e, ino) && e.mode == mode)) {
                uint8_t sh[20];
                if (!gwrite_obj(g, GOBJ_BLOB, sbx_vfs_data(g->V, ino), g->V->ino[ino].size, sh)) return 128;
                GStr pp{e.path, e.n};
                if (!gidx_add(g, pp.p, pp.n, mode, sh, ino)) return 128;
            }
            k++;
        }
        // HEAD entries outside the paths, plus the index entries inside them
        int a = 0, b = 0;
        while (a < nhe || b < g->nie) {
            int c = a >= nhe ? 1 : b >= g->nie ? -1 : sbx_cmp(he[a].path, he[a].n, g->ie[b].path, g->ie[b].n);
            if (c <= 0) { if (!gspec_match(g, &ps, he[a].path, he[a].n)) ie[ni++] = he[a]; a++; if (c == 0) { const GitIE &x = g->ie[b]; if (gspec_match(g, &ps, x.path, x.n)) { ie[ni] = he[a - 1]; gcpy(ie[ni].sha, x.sha, 20); ie[ni].mode = x.mode; ni++; } b++; } continue; }
            const GitIE &x = g->ie[b];
            if (gspec_match(g, &ps, x.path, x.n)) { GitEnt &y = ie[ni++]; y.path = x.path; y.n = x.n; y.mode = x.mode; gcpy(y.sha, x.sha, 20); y.ino = -1; y.has_sha = 1; }
            b++;
        }
    } else if (!gidx_ents(g, &ie, &ni)) return 128;
    uint8_t tree[20];
    if (!gbuild_tree(g, ie, ni, tree)) return 128;
    uint8_t ptree[20]; bool same = false;
    if (amend) {
        if (old.npar) { if (!gcommit_tree_of(g, old.par[0], ptree)) return 128; same = gsheq(ptree, tree); }
        else same = ni == 0;
    } else if (born) { if (!gcommit_tree_of(g, head, ptree)) return 128; same = gsheq(ptree, tree); }
    else same = ni == 0;
    if (same && !allow_empty && amend) {
        sb_s(g->out, "You asked to amend the most recent commit, but doing so would make\nit empty. You can repeat your command with --allow-empty, or you can\nremove the commit entirely with \"git reset HEAD^\".\n");
        GStatus st;
        if (!gstatus_collect(g, &st, 0, 1)) return 128;
        // against the amended commit's parent
        gstatus_long(g, &st, g->out, true, false, true);
        if (all) gidx_write(g);
        return 1;
    }
    if (same && !allow_empty && !amend) {
        // nothing to commit: the long status on stdout, exit 1
        GStatus st;
        if (!gstatus_collect(g, &st, 0, 1)) return 128;
        gstatus_long(g, &st, g->out, true);
        if (all) gidx_write(g);
        return 1;
    }
    GStr m = gstripspace(g, msg.p, msg.n, 0);
    if (signoff) {
        GStr id; if (!gident(g, 1, true, &id)) return 128;
        GStr cn, ce; gident_split(id, &cn, &ce, 0, 0);
        GB b2; gb_init(&b2, g, m.n + cn.n + ce.n + 40);
        gb_put(&b2, m.p, m.n);
        bool trailer = false;
        // a final paragraph made of "Key: value" lines counts as a trailer block
        { int64_t e = (int64_t)m.n - 1; while (e >= 0 && m.p[e] == '\n') e--; int64_t s = e; while (s > 0 && !(m.p[s - 1] == '\n' && s >= 2 && m.p[s - 2] == '\n')) s--;
          if (s > 0 && e > s) { trailer = true; for (int64_t k = s; k <= e;) { int64_t le = k; while (le <= e && m.p[le] != '\n') le++; bool colon = false; for (int64_t j = k; j < le; j++) { if (m.p[j] == ':') { colon = true; break; } if (m.p[j] == ' ') break; } if (!colon) trailer = false; k = le + 1; } } }
        if (!trailer && m.n) gb_c(&b2, '\n');
        gb_s(&b2, "Signed-off-by: "); gb_put(&b2, cn.p, cn.n); gb_s(&b2, " <"); gb_put(&b2, ce.p, ce.n); gb_s(&b2, ">\n");
        m = GStr{b2.p, b2.n};
    }
    if (m.n == 0 && !allow_empty_msg) { sb_s(g->err, "Aborting commit due to empty commit message.\n"); return 1; }
    GStr author, committer;
    if (author_ovr.p) {
        // "Name <email>"
        uint32_t lt = 0; while (lt < author_ovr.n && author_ovr.p[lt] != '<') lt++;
        if (lt >= author_ovr.n) { sb_s(g->err, "fatal: --author '"); sb_gs(g->err, author_ovr); sb_s(g->err, "' is not 'Name <email>' and matches no existing author\n"); return 128; }
        GStr base; if (!gident(g, 0, false, &base, has_date ? &date_ovr : 0)) return 128;
        GStr bn, be; int64_t t; int tz; gident_split(base, &bn, &be, &t, &tz);
        GB b2; gb_init(&b2, g, author_ovr.n + 40);
        gb_put(&b2, author_ovr.p, author_ovr.n); gb_c(&b2, ' ');
        if (t < 0) { gb_c(&b2, '-'); gb_u(&b2, (uint64_t)-t); } else gb_u(&b2, (uint64_t)t);
        gb_c(&b2, ' '); gb_c(&b2, tz < 0 ? '-' : '+'); int za = tz < 0 ? -tz : tz;
        gb_c(&b2, (uint8_t)('0' + za / 1000 % 10)); gb_c(&b2, (uint8_t)('0' + za / 100 % 10)); gb_c(&b2, (uint8_t)('0' + za / 10 % 10)); gb_c(&b2, (uint8_t)('0' + za % 10));
        author = GStr{b2.p, b2.n};
    } else if (amend && !genv(g, "GIT_AUTHOR_DATE") && !has_date) {
        author = old.author;
    } else if (!gident(g, 0, true, &author, has_date ? &date_ovr : 0)) return 128;
    if (!gident(g, 1, true, &committer)) return 128;
    GB c; gb_init(&c, g, m.n + 400);
    gb_s(&c, "tree "); gb_hex(&c, tree); gb_c(&c, '\n');
    int npar = 0; uint8_t (*par)[20] = (uint8_t (*)[20])gal(g, 20ull * 8);
    if (!par) return 128;
    if (amend) { for (int k = 0; k < old.npar && k < 8; k++) { gcpy(par[k], old.par[k], 20); npar++; } }
    else if (born) { gcpy(par[0], head, 20); npar = 1; }
    for (int k = 0; k < npar; k++) { gb_s(&c, "parent "); gb_hex(&c, par[k]); gb_c(&c, '\n'); }
    gb_s(&c, "author "); gb_put(&c, author.p, author.n); gb_c(&c, '\n');
    gb_s(&c, "committer "); gb_put(&c, committer.p, committer.n); gb_c(&c, '\n');
    gb_c(&c, '\n'); gb_put(&c, m.p, m.n);
    if (g->oom) return 128;
    uint8_t csha[20];
    if (!gwrite_obj(g, GOBJ_COMMIT, c.p, c.n, csha)) return 128;
    gv_write(g, gpath(g, "COMMIT_EDITMSG"), m.p, m.n);
    // reflog message
    SbxBuf rb; rb.p = (uint8_t *)gal(g, m.n + 32); rb.n = 0; rb.cap = m.n + 32; rb.trunc = 0;
    if (!rb.p) return 128;
    sb_s(&rb, amend ? "commit (amend): " : born ? "commit: " : "commit (initial): ");
    gsubject(&rb, m);
    if (!gupdate_head(g, csha, GStr{rb.p, rb.n})) return 128;
    if (!gidx_write(g)) return 128;
    if (quiet) return 0;
    GitCommit nc; nc.npar = npar; nc.par = par; gcpy(nc.tree, tree, 20); nc.msg = m;
    return gcommit_summary(g, csha, &nc, branch, detached, amend, author, committer, !born);
}
