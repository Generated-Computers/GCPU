// sbx_git_cmd2.h - GPU git, part 4: diff, log / show, plumbing, branches and checkout, reset, stash, tag, config,
// merge (fast-forward), init, and the `git` program of the GPU shell (bi_git).
#pragma once
#include "sbx_git_cmd.h"

// ------------------------------------------------------------------ diff
SBX_HD static SBX_NOINLINE int gcmd_diff(G *g, int argc, SbxArg *av) {
    GDiffOpt opt; gdiffopt_init(&opt);
    bool cached = false, no_index = false;
    for (int i = 0; i < argc; i++) { if (gis(av[i], "--")) break; if (gis(av[i], "--no-index")) no_index = true; }
    SbxArg *revs = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 2)); int nrev = 0;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!revs || !spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "--cached") || gis(a, "--staged")) { cached = true; continue; }
            if (gis(a, "--no-index")) { no_index = true; continue; }
            int r = gdiffopt_arg(&opt, a);
            if (r == 1) continue;
            if (gis(a, "--color") || gis(a, "--color=always")) return gunavail(g, "diff --color");
            return gunavail(g, "diff", &a);
        }
        if (dd) { spec[nspec++] = a; continue; }
        if (no_index) { revs[nrev++] = a; continue; }
        // a revision, or (if it does not resolve) a path
        uint8_t t[20];
        bool range = false; for (uint32_t k = 0; k + 1 < a.n; k++) if (a.p[k] == '.' && a.p[k + 1] == '.') range = true;
        if (range || grev(g, a.p, a.n, t)) { revs[nrev++] = a; continue; }
        // not a revision: the rest are paths (they must exist in the work tree, as git checks)
        GStr rp;
        if (!grepo_path(g, a.p, a.n, &rp) || (gv_lookup(g, gwpath(g, rp.p, rp.n)) < 0 && rp.n)) {
            gidx_load(g);
            if (!(rp.n && (gidx_pos(g, rp.p, rp.n) >= 0 || gidx_has_under(g, rp.p, rp.n)))) { gbad_rev(g, a); return 128; }
        }
        for (int k = i; k < argc; k++) { if (gis(av[k], "--")) continue; spec[nspec++] = av[k]; }
        break;
    }
    if (no_index) {
        // two files (or /dev/null), compared with git's diff machinery; directories are not available here
        SbxArg *pa = (SbxArg *)gal(g, sizeof(SbxArg) * 2); int np = 0;
        if (!pa) return 128;
        for (int k = 0; k < nrev && np < 2; k++) pa[np++] = revs[k];
        for (int k = 0; k < nspec && np < 2; k++) pa[np++] = spec[k];
        if (np != 2 || nrev + nspec != 2) return gunavail(g, "diff --no-index (not two paths)");
        GFile f[2];
        for (int k = 0; k < 2; k++) {
            f[k] = gf_none();
            if (sbx_eqs(pa[k].p, pa[k].n, "/dev/null")) continue;
            uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX);
            int r = rel ? sbx_path_norm(g->S->cwd, g->S->ncwd, pa[k].p, pa[k].n, rel) : -1;
            int ino = r < 0 ? -1 : r == 0 ? -2 : sbx_vfs_lookup(g->V, rel, (uint32_t)r);
            if (r < 0 || ino == -1) { sb_s(g->err, "error: Could not access '"); sb_put(g->err, pa[k].p, pa[k].n); sb_s(g->err, "'\n"); return 1; }
            if (ino == -2 || (g->V->ino[ino].flags & SBX_I_DIR)) return gunavail(g, "diff --no-index of directories");
            f[k] = gf_wt(g, pa[k].p, pa[k].n, ino);
        }
        if (!f[0].valid && !f[1].valid) return 0;
        GPair x; x.a = f[0]; x.b = f[1]; x.score = 0;
        x.st = !x.a.valid ? 'A' : !x.b.valid ? 'D' : 'M';
        gf_sha(g, &x.a); gf_sha(g, &x.b);
        bool same = x.a.valid && x.b.valid && gsheq(x.a.sha, x.b.sha) && x.a.mode == x.b.mode;
        GQ q{0, 0, 0};
        if (!same && !gq_push(g, &q, x)) return 128;
        if (!opt.stat && !opt.numstat && !opt.shortstat && !opt.name_only && !opt.name_status && !opt.summary && !opt.quiet) opt.patch = true;
        if (opt.quiet) { opt.patch = false; opt.stat = opt.numstat = opt.shortstat = opt.name_only = opt.name_status = opt.summary = false; }
        if (!gemit_queue(g, &q, &opt, g->out, true)) return 128;
        return q.n ? 1 : 0;
    }
    if (!opt.stat && !opt.numstat && !opt.shortstat && !opt.name_only && !opt.name_status && !opt.summary && !opt.quiet) opt.patch = true;
    if (opt.quiet) { opt.patch = false; opt.stat = opt.numstat = opt.shortstat = opt.name_only = opt.name_status = opt.summary = false; }
    GSpecs ps{0, 0};
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    GSpecs *pp = nspec ? &ps : 0;
    if (!gidx_load(g)) return 128;
    GQ q{0, 0, 0};
    // expand A..B / A...B
    uint8_t ra[20], rb[20]; int nr = 0; bool have_b = false;
    for (int k = 0; k < nrev; k++) {
        const SbxArg &a = revs[k];
        uint32_t dots = 0; uint32_t at = 0;
        for (uint32_t j = 0; j + 1 < a.n; j++) if (a.p[j] == '.' && a.p[j + 1] == '.') { at = j; dots = (j + 2 < a.n && a.p[j + 2] == '.') ? 3 : 2; break; }
        if (dots) {
            SbxArg l{a.p, at}, r{a.p + at + dots, a.n - at - dots};
            if (!l.n) l = SbxArg{(const uint8_t *)"HEAD", 4};
            if (!r.n) r = SbxArg{(const uint8_t *)"HEAD", 4};
            if (!grev(g, l.p, l.n, ra)) { gbad_rev(g, a); return 128; }
            if (!grev(g, r.p, r.n, rb)) { gbad_rev(g, a); return 128; }
            if (dots == 3) return gunavail(g, "diff A...B");
            nr = 2; have_b = true;
        } else {
            uint8_t *dst = nr == 0 ? ra : rb;
            if (nr >= 2) return gunavail(g, "diff (more than two revisions)");
            if (!grev(g, a.p, a.n, dst)) { gbad_rev(g, a); return 128; }
            nr++; if (nr == 2) have_b = true;
        }
    }
    bool refreshed = false;
    if (nr == 0 && !cached) { if (!gdiff_files(g, &q, pp, &refreshed)) return 128; }
    else {
        uint8_t ta[20];
        if (nr == 0) { // --cached against HEAD (or the empty tree)
            uint8_t h[20]; GStr br; bool det;
            if (ghead(g, h, &br, &det)) { if (!gcommit_tree_of(g, h, ta)) return 128; } else for (int k = 0; k < 20; k++) ta[k] = 0;
        } else { gcpy(ta, ra, 20); if (!gpeel(g, ta, GOBJ_TREE)) { gfatal(g, "bad revision"); return 128; } }
        GitEnt *a; int na;
        if (!gflatten_tree(g, ta, &a, &na)) return 128;
        if (have_b) {
            uint8_t tb[20]; gcpy(tb, rb, 20);
            if (!gpeel(g, tb, GOBJ_TREE)) { gfatal(g, "bad revision"); return 128; }
            GitEnt *b; int nb;
            if (!gflatten_tree(g, tb, &b, &nb) || !gdiff_lists(g, a, na, b, nb, &q, pp)) return 128;
        } else if (cached) {
            GitEnt *b; int nb;
            if (!gidx_ents(g, &b, &nb) || !gdiff_lists(g, a, na, b, nb, &q, pp)) return 128;
        } else if (!gdiff_tree_wt(g, a, na, &q, pp)) return 128;
        if (opt.renames && !gdetect_renames(g, &q)) return 128;
    }
    if (refreshed) gidx_write(g);
    // drop pairs whose content did not really change (stat-dirty only)
    if (!gemit_queue(g, &q, &opt, g->out, true)) return 128;
    if (opt.exit_code) return q.n ? 1 : 0;
    return 0;
}

// ------------------------------------------------------------------ log / show
struct GLogOpt {
    int fmt;                 // 0 medium, 1 oneline, 2 short, 3 full, 4 fuller, 5 user (tformat), 6 user (format: separator), 7 raw
    GStr ufmt; bool abbrev_commit, decorate, reverse, first_parent, all;
    int64_t max; GDiffOpt d; bool show_diff; int datefmt; int64_t skip;
    bool graph; GStr author, committer, grep; bool icase;
};
SBX_HD static SBX_NOINLINE bool gdecorations(G *g, const uint8_t *sha, SbxBuf *o, bool parens, bool with_head) {
    // " (HEAD -> master, tag: v1, other)"
    GitRef *h; int nh = glist_refs(g, "refs/heads/", &h);
    GitRef *t; int nt = glist_refs(g, "refs/tags/", &t);
    uint8_t hs[20]; GStr br; bool det; bool born = ghead(g, hs, &br, &det);
    int cnt = 0;
    auto sep = [&]() { if (cnt++ == 0) sb_s(o, parens ? " (" : ""); else sb_s(o, ", "); };
    bool head_here = born && gsheq(hs, sha) && with_head;
    if (head_here && det) { sep(); sb_s(o, "HEAD"); }
    if (head_here && !det) { sep(); sb_s(o, "HEAD -> "); sb_gs(o, gshort_ref(br)); }
    for (int k = 0; k < nh; k++) {
        if (!gsheq(h[k].sha, sha)) continue;
        if (head_here && !det && sbx_eq(h[k].name.p, h[k].name.n, br.p, br.n)) continue;
        sep(); sb_gs(o, gshort_ref(h[k].name));
    }
    for (int k = 0; k < nt; k++) {
        uint8_t p[20]; gcpy(p, t[k].sha, 20);
        if (!gpeel(g, p, GOBJ_COMMIT) || !gsheq(p, sha)) continue;
        sep(); sb_s(o, "tag: "); sb_gs(o, gshort_ref(t[k].name));
    }
    if (cnt && parens) sb_c(o, ')');
    return cnt > 0;
}
SBX_HD static SBX_NOINLINE void gfmt_user(G *g, const uint8_t *sha, GitCommit *c, GStr f, SbxBuf *o, int datefmt = 0) {
    GStr an, ae, cn, ce; int64_t at, ct; int atz, ctz;
    gident_split(c->author, &an, &ae, &at, &atz); gident_split(c->committer, &cn, &ce, &ct, &ctz);
    for (uint32_t i = 0; i < f.n; i++) {
        uint8_t ch = f.p[i];
        if (ch != '%' || i + 1 >= f.n) { sb_c(o, (char)ch); continue; }
        uint8_t x = f.p[++i];
        uint8_t y = i + 1 < f.n ? f.p[i + 1] : 0;
        switch (x) {
        case '%': sb_c(o, '%'); break;
        case 'n': sb_c(o, '\n'); break;
        case 'H': ghex(o, sha); break;
        case 'h': gabbrev(g, o, sha); break;
        case 'T': ghex(o, c->tree); break;
        case 't': gabbrev(g, o, c->tree); break;
        case 'P': for (int k = 0; k < c->npar; k++) { if (k) sb_c(o, ' '); ghex(o, c->par[k]); } break;
        case 'p': for (int k = 0; k < c->npar; k++) { if (k) sb_c(o, ' '); gabbrev(g, o, c->par[k]); } break;
        case 's': gsubject(o, c->msg); break;
        case 'b': { GStr b = gbody(c->msg); sb_gs(o, b); break; }
        case 'B': sb_gs(o, c->msg); break;
        case 'd': gdecorations(g, sha, o, true, true); break;
        case 'D': gdecorations(g, sha, o, false, true); break;
        case 'x': { if (i + 2 < f.n) { int a = ghexv(f.p[i + 1]), b = ghexv(f.p[i + 2]); if (a >= 0 && b >= 0) { sb_c(o, (char)(a << 4 | b)); i += 2; } } break; }
        case 'a': case 'c': {
            bool au = x == 'a'; GStr nm = au ? an : cn, em = au ? ae : ce; int64_t t = au ? at : ct; int tz = au ? atz : ctz;
            i++;
            if (y == 'n' || y == 'N') sb_gs(o, nm);
            else if (y == 'e' || y == 'E') sb_gs(o, em);
            else if (y == 'l') { uint32_t k = 0; while (k < em.n && em.p[k] != '@') k++; sb_put(o, em.p, k); }
            else if (y == 'd' || y == 'D') gfmt_date(o, t, tz, y == 'D' ? 1 : datefmt);
            else if (y == 't') sb_i(o, t);
            else if (y == 'i') gfmt_date(o, t, tz, 2);
            else if (y == 'I') gfmt_date(o, t, tz, 4);
            else if (y == 's') gfmt_date(o, t, tz, 3);
            else if (y == 'r') { int64_t d = gnow(g) - t; if (d < 0) d = 0;
                if (d < 90) { sb_i(o, d); sb_s(o, d == 1 ? " second ago" : " seconds ago"); }
                else if (d < 90 * 60) { int64_t m = (d + 30) / 60; sb_i(o, m); sb_s(o, m == 1 ? " minute ago" : " minutes ago"); }
                else if (d < 36 * 3600) { int64_t h = (d + 1800) / 3600; sb_i(o, h); sb_s(o, h == 1 ? " hour ago" : " hours ago"); }
                else if (d < 14 * 86400) { int64_t dd = (d + 43200) / 86400; sb_i(o, dd); sb_s(o, dd == 1 ? " day ago" : " days ago"); }
                else if (d < 70 * 86400) { int64_t w = (d + 3 * 86400) / (7 * 86400); sb_i(o, w); sb_s(o, w == 1 ? " week ago" : " weeks ago"); }
                else if (d < 365 * 86400) { int64_t m = (d + 15 * 86400) / (30 * 86400); sb_i(o, m); sb_s(o, m == 1 ? " month ago" : " months ago"); }
                else { int64_t yy = (d + 183 * 86400) / (365 * 86400); sb_i(o, yy); sb_s(o, yy == 1 ? " year ago" : " years ago"); } }
            else { sb_c(o, '%'); sb_c(o, (char)x); i--; }
            break;
        }
        case 'C': {
            // colors: not a terminal; %C(auto) and %Creset produce nothing when color is off... git emits them for %Cred
            if (y == '(') { while (i < f.n && f.p[i] != ')') i++; }
            else if (i + 3 < f.n && gpre(f.p + i + 1, f.n - i - 1, "red")) { sb_s(o, "\033[31m"); i += 3; }
            else if (gpre(f.p + i + 1, f.n - i - 1, "green")) { sb_s(o, "\033[32m"); i += 5; }
            else if (gpre(f.p + i + 1, f.n - i - 1, "blue")) { sb_s(o, "\033[34m"); i += 4; }
            else if (gpre(f.p + i + 1, f.n - i - 1, "reset")) { sb_s(o, "\033[m"); i += 5; }
            break;
        }
        case 'e': break;
        default: sb_c(o, '%'); sb_c(o, (char)x); break;
        }
    }
}
SBX_HD static SBX_NOINLINE void gshow_msg_indented(SbxBuf *o, GStr msg, bool subject_only) {
    uint32_t i = 0;
    while (i < msg.n && msg.p[i] == '\n') i++;
    while (i < msg.n) {
        uint32_t e = i; while (e < msg.n && msg.p[e] != '\n') e++;
        uint32_t t = i; while (t < e && (msg.p[t] == ' ' || msg.p[t] == '\t')) t++;
        if (subject_only && t == e) break;
        sb_s(o, "    "); sb_put(o, msg.p + i, e - i); sb_c(o, '\n');
        i = e + 1;
    }
}
// the diff of a commit against its first parent (empty for merges: git shows only conflicted hunks there)
SBX_HD static SBX_NOINLINE bool gcommit_queue(G *g, GitCommit *c, const GDiffOpt *d, GQ *q) {
    q->p = 0; q->n = 0; q->cap = 0;
    if (c->npar > 1) return true;
    GitEnt *a = 0, *b = 0; int na = 0, nb = 0;
    if (c->npar) { uint8_t pt[20]; if (!gcommit_tree_of(g, c->par[0], pt) || !gflatten_tree(g, pt, &a, &na)) return false; }
    if (!gflatten_tree(g, c->tree, &b, &nb)) return false;
    if (!gdiff_lists(g, a, na, b, nb, q, 0)) return false;
    if (d->renames && !gdetect_renames(g, q)) return false;
    return true;
}
SBX_HD static SBX_NOINLINE bool gshow_commit(G *g, const uint8_t *sha, GitCommit *c, GLogOpt *L, SbxBuf *o, bool first) {
    bool want_diff = L->show_diff && (L->d.patch || L->d.stat || L->d.numstat || L->d.shortstat || L->d.name_only || L->d.name_status || L->d.summary);
    GQ q{0, 0, 0};
    if (want_diff && !gcommit_queue(g, c, &L->d, &q)) return false;
    bool has_diff = want_diff && q.n > 0;
    if (L->fmt == 1) {
        gabbrev(g, o, sha);
        if (L->decorate) gdecorations(g, sha, o, true, true);
        sb_c(o, ' '); gsubject(o, c->msg); sb_c(o, '\n');
    } else if (L->fmt == 5 || L->fmt == 6) {
        if (L->fmt == 6 && !first) sb_c(o, '\n');
        gfmt_user(g, sha, c, L->ufmt, o, L->datefmt);
        if (L->fmt == 5) sb_c(o, '\n');
        if (has_diff) sb_c(o, '\n');
    } else {
        if (!first) sb_c(o, '\n');
        sb_s(o, "commit "); if (L->abbrev_commit) gabbrev(g, o, sha); else ghex(o, sha);
        if (L->decorate) gdecorations(g, sha, o, true, true);
        sb_c(o, '\n');
        if (c->npar > 1 && L->fmt != 7) { sb_s(o, "Merge:"); for (int k = 0; k < c->npar; k++) { sb_c(o, ' '); gabbrev(g, o, c->par[k]); } sb_c(o, '\n'); }
        GStr an, ae, cn, ce; int64_t at, ct; int atz, ctz;
        gident_split(c->author, &an, &ae, &at, &atz); gident_split(c->committer, &cn, &ce, &ct, &ctz);
        if (L->fmt == 4) {
            sb_s(o, "Author:     "); sb_gs(o, an); sb_s(o, " <"); sb_gs(o, ae); sb_s(o, ">\nAuthorDate: "); gfmt_date(o, at, atz, L->datefmt); sb_c(o, '\n');
            sb_s(o, "Commit:     "); sb_gs(o, cn); sb_s(o, " <"); sb_gs(o, ce); sb_s(o, ">\nCommitDate: "); gfmt_date(o, ct, ctz, L->datefmt); sb_c(o, '\n');
        } else {
            sb_s(o, "Author: "); sb_gs(o, an); sb_s(o, " <"); sb_gs(o, ae); sb_s(o, ">\n");
            if (L->fmt == 0) { sb_s(o, "Date:   "); gfmt_date(o, at, atz, L->datefmt); sb_c(o, '\n'); }
            if (L->fmt == 3) { sb_s(o, "Commit: "); sb_gs(o, cn); sb_s(o, " <"); sb_gs(o, ce); sb_s(o, ">\n"); }
        }
        sb_c(o, '\n');
        gshow_msg_indented(o, c->msg, L->fmt == 2);
        if (has_diff) {
            bool pch = L->d.patch && (L->d.stat || L->d.numstat || L->d.shortstat);
            if (pch) sb_s(o, "---");
            sb_c(o, '\n');
        }
    }
    if (has_diff && !gemit_queue(g, &q, &L->d, o, true)) return false;
    (void)sha;
    return true;
}
// commit walk: newest first by committer date (insertion order on ties), with exclusions (^rev / A..B)
struct GWalkE { uint8_t sha[20]; int64_t date; uint32_t seq; };
SBX_HD static SBX_NOINLINE int gwalk(G *g, const uint8_t (*inc)[20], int ninc, const uint8_t (*exc)[20], int nexc, bool first_parent, int64_t max,
                                    uint8_t (**out)[20], GSpecs *ps) {
    // seen set: open addressing over sha
    uint32_t hcap = 1024;
    uint8_t (*seen)[20] = 0; uint8_t *used = 0; uint8_t *uninteresting = 0;
    auto alloc_seen = [&](uint32_t cap) -> bool {
        seen = (uint8_t (*)[20])gal(g, 20ull * cap); used = (uint8_t *)gal(g, cap); uninteresting = (uint8_t *)gal(g, cap);
        if (!seen || !used || !uninteresting) return false;
        for (uint32_t k = 0; k < cap; k++) { used[k] = 0; uninteresting[k] = 0; }
        return true;
    };
    // count objects to size the set: commits <= loose objects + packed objects
    uint32_t est = 64; GStr od = gpath(g, "objects");
    for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, od.p, od.n, false)) est++;
    gload_packs(g); for (int k = 0; k < g->npack; k++) est += g->packs[k].nobj;
    while (hcap < 2 * est) hcap <<= 1;
    if (!alloc_seen(hcap)) return -1;
    auto slot = [&](const uint8_t *s, bool *fresh) -> uint32_t {
        uint32_t h = ((uint32_t)s[0] << 24 | (uint32_t)s[1] << 16 | (uint32_t)s[2] << 8 | s[3]) & (hcap - 1);
        while (used[h] && !gsheq(seen[h], s)) h = (h + 1) & (hcap - 1);
        *fresh = !used[h];
        if (!used[h]) { used[h] = 1; gcpy(seen[h], s, 20); }
        return h;
    };
    // mark everything reachable from exclusions as uninteresting
    if (nexc) {
        GWalkE *st = (GWalkE *)gal(g, sizeof(GWalkE) * (est + 8)); int sp = 0;
        if (!st) return -1;
        for (int k = 0; k < nexc; k++) { bool f; uint32_t s = slot(exc[k], &f); if (f) { uninteresting[s] = 1; gcpy(st[sp++].sha, exc[k], 20); } }
        while (sp > 0) {
            GWalkE e = st[--sp];
            GitCommit c; uint64_t mk = g->A->n;
            if (!gread_commit(g, e.sha, &c)) { g->A->n = mk; continue; }
            for (int p = 0; p < c.npar; p++) { bool f; uint32_t s = slot(c.par[p], &f); if (f) { uninteresting[s] = 1; if (sp < (int)est + 8) gcpy(st[sp++].sha, c.par[p], 20); } }
            g->A->n = mk;
        }
    }
    GWalkE *q = (GWalkE *)gal(g, sizeof(GWalkE) * (est + 8)); int nq = 0; uint32_t seq = 0;
    uint8_t (*res)[20] = (uint8_t (*)[20])gal(g, 20ull * (est + 8)); int nres = 0;
    if (!q || !res) return -1;
    auto push = [&](const uint8_t *s) {
        bool f; uint32_t sl = slot(s, &f);
        if (!f || uninteresting[sl]) return;
        GitCommit c; uint64_t mk = g->A->n;
        int64_t d = 0; if (gread_commit(g, s, &c)) d = c.ctime;
        g->A->n = mk;
        // insert keeping q sorted by (date desc, seq asc) as a max-heap substitute: linear insertion
        int pos = nq;
        while (pos > 0 && q[pos - 1].date < d) { q[pos] = q[pos - 1]; pos--; }
        gcpy(q[pos].sha, s, 20); q[pos].date = d; q[pos].seq = seq++; nq++;
    };
    // q is kept with the next commit at index 0 (descending date, earlier insertion first): pop from the front
    for (int k = 0; k < ninc; k++) push(inc[k]);
    while (nq > 0 && (max < 0 || nres < max)) {
        GWalkE e = q[0];
        for (int k = 1; k < nq; k++) q[k - 1] = q[k];
        nq--;
        GitCommit c; uint64_t mk = g->A->n;
        if (!gread_commit(g, e.sha, &c)) { g->A->n = mk; continue; }
        bool show = true;
        if (ps && ps->n) {
            // path limiting: show commits that change the paths (relative to the first parent), follow all parents
            GitEnt *a = 0, *b = 0; int na = 0, nb = 0; GQ dq{0, 0, 0};
            uint8_t pt[20];
            if (c.npar && gcommit_tree_of(g, c.par[0], pt)) gflatten_tree(g, pt, &a, &na);
            gflatten_tree(g, c.tree, &b, &nb);
            gdiff_lists(g, a, na, b, nb, &dq, ps);
            show = dq.n > 0;
            if (c.npar > 1) {
                // a merge that is TREESAME to a parent is not shown, and only that parent is followed
                bool same_any = false; int same_p = -1;
                for (int p = 0; p < c.npar && !same_any; p++) {
                    GitEnt *pa; int npa; GQ q2{0, 0, 0};
                    if (gcommit_tree_of(g, c.par[p], pt) && gflatten_tree(g, pt, &pa, &npa) && gdiff_lists(g, pa, npa, b, nb, &q2, ps) && q2.n == 0) { same_any = true; same_p = p; }
                }
                if (same_any) { show = false; uint8_t keep[20]; gcpy(keep, c.par[same_p], 20); c.npar = 1; gcpy(c.par[0], keep, 20); }
            }
        }
        uint8_t pars[8][20]; int np = c.npar < 8 ? c.npar : 8;
        for (int p = 0; p < np; p++) gcpy(pars[p], c.par[p], 20);
        g->A->n = mk;
        if (show) gcpy(res[nres++], e.sha, 20);
        for (int p = 0; p < np; p++) { if (first_parent && p > 0) break; push(pars[p]); }
    }
    *out = res;
    return nres;
}
SBX_HD static SBX_NOINLINE int glog_parse_fmt(G *g, GLogOpt *L, GStr v) {
    (void)g;
    if (geq(v, "oneline")) L->fmt = 1;
    else if (geq(v, "short")) L->fmt = 2;
    else if (geq(v, "medium")) L->fmt = 0;
    else if (geq(v, "full")) L->fmt = 3;
    else if (geq(v, "fuller")) L->fmt = 4;
    else if (gpre(v.p, v.n, "format:")) { L->fmt = 6; L->ufmt = GStr{v.p + 7, v.n - 7}; }
    else if (gpre(v.p, v.n, "tformat:")) { L->fmt = 5; L->ufmt = GStr{v.p + 8, v.n - 8}; }
    else if (geq(v, "raw") || geq(v, "email") || geq(v, "reference") || geq(v, "mboxrd")) return -1;
    else { bool pct = false; for (uint32_t k = 0; k < v.n; k++) if (v.p[k] == '%') pct = true; if (!pct) return -1; L->fmt = 5; L->ufmt = v; }
    return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_log(G *g, int argc, SbxArg *av, bool show) {
    GLogOpt L; L.fmt = 0; L.ufmt = GStr{0, 0}; L.abbrev_commit = false; L.decorate = false; L.reverse = false; L.first_parent = false; L.all = false;
    L.max = -1; gdiffopt_init(&L.d); L.show_diff = false; L.datefmt = 0; L.skip = 0;
    L.graph = false; L.author = L.committer = L.grep = GStr{0, 0}; L.icase = false;
    bool no_patch = false;
    SbxArg *revs = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nrev = 0;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!revs || !spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (dd) { spec[nspec++] = a; continue; }
        if (a.n > 1 && a.p[0] == '-') {
            if (gis(a, "--oneline")) { L.fmt = 1; L.abbrev_commit = true; continue; }
            if (gargpre(a, "--pretty=") || gargpre(a, "--format=")) { uint32_t s = a.p[2] == 'p' ? 9 : 9; if (glog_parse_fmt(g, &L, GStr{a.p + s, a.n - s}) < 0) return gunavail(g, show ? "show" : "log", &a); continue; }
            if (gis(a, "--pretty")) { L.fmt = 0; continue; }
            if ((gis(a, "--format") || gis(a, "--pretty")) && i + 1 < argc) { if (glog_parse_fmt(g, &L, GStr{av[i + 1].p, av[i + 1].n}) < 0) return gunavail(g, show ? "show" : "log", &av[i + 1]); i++; continue; }
            if (gis(a, "-n") || gis(a, "--max-count")) { if (i + 1 >= argc) return 129; long v = 0; if (!sh_num(av[i + 1], &v)) { sb_s(g->err, "fatal: '"); sb_put(g->err, av[i + 1].p, av[i + 1].n); sb_s(g->err, "': not an integer\n"); return 128; } L.max = v; i++; continue; }
            if (gargpre(a, "--max-count=")) { long v = 0; SbxArg x{a.p + 12, a.n - 12}; if (!sh_num(x, &v)) return 128; L.max = v; continue; }
            if (gargpre(a, "-n") && a.n > 2) { long v = 0; SbxArg x{a.p + 2, a.n - 2}; if (!sh_num(x, &v)) return gunavail(g, "log", &a); L.max = v; continue; }
            if (gargpre(a, "--skip=")) { long v = 0; SbxArg x{a.p + 7, a.n - 7}; if (!sh_num(x, &v)) return 128; L.skip = v; continue; }
            { long v = 0; SbxArg x{a.p + 1, a.n - 1}; if (sh_num(x, &v) && v >= 0) { L.max = v; continue; } }
            if (gis(a, "--abbrev-commit")) { L.abbrev_commit = true; continue; }
            if (gis(a, "--no-abbrev-commit")) { L.abbrev_commit = false; continue; }
            if (gis(a, "--decorate") || gis(a, "--decorate=short")) { L.decorate = true; continue; }
            if (gis(a, "--no-decorate") || gis(a, "--decorate=no")) { L.decorate = false; continue; }
            if (gis(a, "--reverse")) { L.reverse = true; continue; }
            if (gis(a, "--graph")) { L.graph = true; continue; }
            if (gargpre(a, "--author=")) { L.author = GStr{a.p + 9, a.n - 9}; continue; }
            if (gargpre(a, "--committer=")) { L.committer = GStr{a.p + 12, a.n - 12}; continue; }
            if (gargpre(a, "--grep=")) { L.grep = GStr{a.p + 7, a.n - 7}; continue; }
            if ((gis(a, "--author") || gis(a, "--committer") || gis(a, "--grep")) && i + 1 < argc) { GStr v{av[i + 1].p, av[i + 1].n}; if (a.p[2] == 'a') L.author = v; else if (a.p[2] == 'c') L.committer = v; else L.grep = v; i++; continue; }
            if (gis(a, "-i") || gis(a, "--regexp-ignore-case")) { L.icase = true; continue; }
            if (gis(a, "--first-parent")) { L.first_parent = true; continue; }
            if (gis(a, "--all")) { L.all = true; continue; }
            if (gis(a, "-s") || gis(a, "--no-patch")) { no_patch = true; continue; }
            if (gis(a, "--no-merges") || gis(a, "--no-walk") || gis(a, "--no-color") || gis(a, "--color=never") || gis(a, "--no-expand-tabs")) { if (gis(a, "--no-merges")) return gunavail(g, "log --no-merges"); continue; }
            if (gis(a, "--date=iso") || gis(a, "--date=iso8601")) { L.datefmt = 2; continue; }
            if (gis(a, "--date=iso-strict")) { L.datefmt = 4; continue; }
            if (gis(a, "--date=short")) { L.datefmt = 3; continue; }
            if (gis(a, "--date=rfc") || gis(a, "--date=rfc2822")) { L.datefmt = 1; continue; }
            if (gis(a, "--date=default")) { L.datefmt = 0; continue; }
            int r = gdiffopt_arg(&L.d, a);
            if (r == 1) { L.show_diff = true; continue; }
            return gunavail(g, show ? "show" : "log", &a);
        }
        revs[nrev++] = a;
    }
    if (show) {
        if (!L.show_diff && !no_patch) { L.show_diff = true; L.d.patch = true; }
        if (L.max < 0) L.max = -1;
    }
    if (no_patch) L.show_diff = false;
    if (L.show_diff && !L.d.patch && !L.d.stat && !L.d.numstat && !L.d.shortstat && !L.d.name_only && !L.d.name_status && !L.d.summary) L.d.patch = true;
    GSpecs ps{0, 0};
    if (!gidx_load(g)) return 128;
    // separate revisions from paths (an argument that is not a revision starts the paths)
    int nr2 = 0;
    for (int k = 0; k < nrev; k++) {
        const SbxArg &a = revs[k];
        uint8_t t[20];
        bool range = false; for (uint32_t j = 0; j + 1 < a.n; j++) if (a.p[j] == '.' && a.p[j + 1] == '.') range = true;
        if (range || (a.n && a.p[0] == '^') || grev(g, a.p, a.n, t)) { revs[nr2++] = a; continue; }
        GStr rp;
        bool exists = grepo_path(g, a.p, a.n, &rp) && (gv_lookup(g, gwpath(g, rp.p, rp.n)) >= 0 || gidx_pos(g, rp.p, rp.n) >= 0);
        if (!exists) { gbad_rev(g, a); return 128; }
        for (int j = k; j < nrev; j++) spec[nspec++] = revs[j];
        break;
    }
    nrev = nr2;
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    uint8_t (*inc)[20] = (uint8_t (*)[20])gal(g, 20ull * (nrev + 64));
    uint8_t (*exc)[20] = (uint8_t (*)[20])gal(g, 20ull * (nrev + 8));
    if (!inc || !exc) return 128;
    int ninc = 0, nexc = 0;
    SbxBuf *o = g->out;
    for (int k = 0; k < nrev; k++) {
        const SbxArg &a = revs[k];
        uint32_t at = 0, dots = 0;
        for (uint32_t j = 0; j + 1 < a.n; j++) if (a.p[j] == '.' && a.p[j + 1] == '.') { at = j; dots = (j + 2 < a.n && a.p[j + 2] == '.') ? 3 : 2; break; }
        if (dots == 3) return gunavail(g, "log A...B");
        if (dots) {
            const uint8_t *l = a.p; uint32_t ln = at; const uint8_t *r = a.p + at + 2; uint32_t rn = a.n - at - 2;
            if (!ln) { l = (const uint8_t *)"HEAD"; ln = 4; }
            if (!rn) { r = (const uint8_t *)"HEAD"; rn = 4; }
            if (!grev(g, l, ln, exc[nexc]) || !gpeel(g, exc[nexc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; }
            nexc++;
            if (!grev(g, r, rn, inc[ninc]) || !gpeel(g, inc[ninc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; }
            ninc++;
            continue;
        }
        if (a.p[0] == '^') { if (!grev(g, a.p + 1, a.n - 1, exc[nexc]) || !gpeel(g, exc[nexc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; } nexc++; continue; }
        if (!grev(g, a.p, a.n, inc[ninc])) { gbad_rev(g, a); return 128; }
        if (show) {
            // show: tags, trees and blobs are shown as themselves
            GitObj ob;
            if (!gread_obj(g, inc[ninc], &ob)) { gbad_rev(g, a); return 128; }
            if (ob.type == GOBJ_BLOB) { sb_put(o, ob.d, ob.n); continue; }
            if (ob.type == GOBJ_TREE) {
                sb_s(o, "tree "); sb_put(o, a.p, a.n); sb_s(o, "\n\n");
                uint32_t i = 0;
                while (i < ob.n) {
                    uint32_t md = 0; while (i < ob.n && ob.d[i] != ' ') { md = md * 8 + (ob.d[i] - '0'); i++; }
                    uint32_t ns = ++i; while (i < ob.n && ob.d[i]) i++;
                    gquote_c(o, ob.d + ns, i - ns); if (md == 040000) sb_c(o, '/'); sb_c(o, '\n');
                    i += 21;
                }
                continue;
            }
            if (ob.type == GOBJ_TAG) {
                // "tag v1\nTagger: ...\nDate:   ...\n\nmsg\n\n"
                GStr tn{0, 0}, tagger{0, 0}; uint32_t i = 0; GStr tmsg{0, 0};
                while (i < ob.n) {
                    uint32_t e = i; while (e < ob.n && ob.d[e] != '\n') e++;
                    if (e == i) { tmsg = GStr{ob.d + e + 1, e + 1 <= ob.n ? ob.n - e - 1 : 0}; break; }
                    if (gpre(ob.d + i, e - i, "tag ")) tn = GStr{ob.d + i + 4, e - i - 4};
                    if (gpre(ob.d + i, e - i, "tagger ")) tagger = GStr{ob.d + i + 7, e - i - 7};
                    i = e + 1;
                }
                sb_s(o, "tag "); sb_gs(o, tn); sb_c(o, '\n');
                if (tagger.n) { GStr tnm, tem; int64_t t; int tz; gident_split(tagger, &tnm, &tem, &t, &tz); sb_s(o, "Tagger: "); sb_gs(o, tnm); sb_s(o, " <"); sb_gs(o, tem); sb_s(o, ">\nDate:   "); gfmt_date(o, t, tz, 0); sb_c(o, '\n'); }
                sb_c(o, '\n'); sb_gs(o, tmsg); sb_c(o, '\n');
                if (!gpeel(g, inc[ninc], GOBJ_COMMIT)) continue;
            }
        } else if (!gpeel(g, inc[ninc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; }
        ninc++;
    }
    if (L.all) {
        GitRef *r; int n = glist_refs(g, "refs/", &r);
        for (int k = 0; k < n && ninc < nrev + 63; k++) { if (gpre(r[k].name.p, r[k].name.n, "refs/stash")) continue; gcpy(inc[ninc], r[k].sha, 20); if (gpeel(g, inc[ninc], GOBJ_COMMIT)) ninc++; }
        uint8_t h[20]; if (gresolve_ref(g, gs("HEAD"), h) && ninc < nrev + 64) { gcpy(inc[ninc++], h, 20); }
    }
    if (ninc == 0 && nrev == 0 && !L.all) {
        uint8_t h[20]; GStr br; bool det;
        if (!ghead(g, h, &br, &det)) {
            if (show) { gbad_rev(g, SbxArg{(const uint8_t *)"HEAD", 4}); return 128; }
            sb_s(g->err, "fatal: your current branch '"); sb_gs(g->err, gshort_ref(br)); sb_s(g->err, "' does not have any commits yet\n");
            return 128;
        }
        gcpy(inc[ninc++], h, 20);
    }
    if (show) {
        // each named commit, no walk
        for (int k = 0; k < ninc; k++) {
            GitCommit c;
            if (!gread_commit(g, inc[k], &c)) return 128;
            if (!gshow_commit(g, inc[k], &c, &L, o, k == 0)) return 128;
        }
        return 0;
    }
    uint8_t (*list)[20];
    bool filt = L.author.p || L.committer.p || L.grep.p;
    int64_t lim = L.max < 0 || filt ? -1 : L.max + L.skip;
    int n = gwalk(g, inc, ninc, exc, nexc, L.first_parent, L.reverse ? -1 : lim, &list, nspec ? &ps : 0);
    if (n < 0) return 128;
    // pattern filters (git: regex; '.' matches any byte, everything else is literal; other metacharacters are not available)
    auto pat_ok = [&](GStr p) { for (uint32_t k = 0; k < p.n; k++) { uint8_t c = p.p[k]; if (c == '*' || c == '^' || c == '$' || c == '[' || c == '\\' || c == '+' || c == '?' || c == '(' || c == '|' || c == '{') return false; } return true; };
    if ((L.author.p && !pat_ok(L.author)) || (L.committer.p && !pat_ok(L.committer)) || (L.grep.p && !pat_ok(L.grep))) return gunavail(g, "log (regex pattern)");
    auto contains = [&](GStr hay, GStr p, bool ic) {
        if (!p.n) return true;
        for (uint32_t i = 0; i + p.n <= hay.n; i++) {
            uint32_t k = 0;
            for (; k < p.n; k++) { uint8_t x = hay.p[i + k], y = p.p[k]; if (y == '.') continue; if (ic ? glower(x) != glower(y) : x != y) break; }
            if (k == p.n) return true;
        }
        return false;
    };
    if (filt) {
        int m = 0;
        for (int k = 0; k < n; k++) {
            GitCommit c; uint64_t mk = g->A->n;
            if (!gread_commit(g, list[k], &c)) return 128;
            GStr au = c.author; { uint32_t e2 = 0; while (e2 < au.n && au.p[e2] != '>') e2++; au.n = e2 < au.n ? e2 + 1 : au.n; }
            GStr co = c.committer; { uint32_t e2 = 0; while (e2 < co.n && co.p[e2] != '>') e2++; co.n = e2 < co.n ? e2 + 1 : co.n; }
            bool keep = (!L.author.p || contains(au, L.author, L.icase)) && (!L.committer.p || contains(co, L.committer, L.icase)) && (!L.grep.p || contains(c.msg, L.grep, L.icase));
            g->A->n = mk;
            if (keep) { if (m != k) gcpy(list[m], list[k], 20); m++; }
        }
        n = m;
    }
    int s = (int)(L.skip < n ? L.skip : n);
    int e = n;
    if (L.max >= 0 && s + L.max < e) e = (int)(s + L.max);
    if (L.graph) {
        // linear history only: "* " on a commit's first line, "| " below it ("  " under the last one)
        for (int k = s; k < e; k++) { GitCommit c; uint64_t mk = g->A->n; if (!gread_commit(g, list[k], &c)) return 128; bool merge = c.npar > 1; g->A->n = mk; if (merge) return gunavail(g, "log --graph (merges)"); }
        if (L.d.stat_width == 80) L.d.stat_width = 78;
    }
    bool first = true;
    for (int k = 0; k < e - s; k++) {
        int idx = L.reverse ? e - 1 - k : s + k;
        GitCommit c;
        uint64_t mk = g->A->n;
        if (!gread_commit(g, list[idx], &c)) return 128;
        if (!L.graph) {
            if (!gshow_commit(g, list[idx], &c, &L, o, first)) return 128;
        } else {
            SbxBuf t; t.cap = o->cap > o->n ? o->cap - o->n : 0; t.p = (uint8_t *)gal(g, t.cap + 1); t.n = 0; t.trunc = 0;
            if (!t.p) return 128;
            if (!gshow_commit(g, list[idx], &c, &L, &t, true)) return 128;
            bool last = k == e - s - 1, root = c.npar == 0;
            bool sep = L.fmt == 0 || L.fmt == 2 || L.fmt == 3 || L.fmt == 4 || L.fmt == 6;
            if (!last && sep) sb_c(&t, '\n');
            uint32_t i = 0; bool firstline = true;
            while (i < t.n) {
                uint32_t en = i; while (en < t.n && t.p[en] != '\n') en++;
                sb_s(o, firstline ? "* " : root ? "  " : "| ");
                sb_put(o, t.p + i, en - i);
                if (en < t.n) sb_c(o, '\n');
                i = en + 1; firstline = false;
            }
        }
        first = false;
        g->A->n = mk;
        if (o->trunc) break;
    }
    return 0;
}

// ------------------------------------------------------------------ plumbing: rev-parse, rev-list, ls-files, ls-tree, cat-file, hash-object
SBX_HD static SBX_NOINLINE int gcmd_rev_parse(G *g, int argc, SbxArg *av) {
    SbxBuf *o = g->out;
    bool verify = false, quiet = false, abbrev_ref = false, symbolic_full = false; int shortn = 0;
    int st = 0;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "--is-inside-work-tree")) { sb_s(o, "true\n"); continue; }
        if (gis(a, "--is-inside-git-dir")) { sb_s(o, "false\n"); continue; }
        if (gis(a, "--is-bare-repository")) { sb_s(o, "false\n"); continue; }
        if (gis(a, "--is-shallow-repository")) { sb_s(o, gv_lookup(g, gpath(g, "shallow")) >= 0 ? "true\n" : "false\n"); continue; }
        if (gis(a, "--show-toplevel")) { sb_relpath(o, g->wt, g->nwt); sb_c(o, '\n'); continue; }
        if (gis(a, "--git-dir")) {
            // relative ".git" at the top level, absolute elsewhere
            if (g->npfx == 0 && g->S->ncwd == g->nwt) sb_s(o, ".git\n"); else { sb_relpath(o, g->gd, g->ngd); sb_c(o, '\n'); }
            continue;
        }
        if (gis(a, "--absolute-git-dir") || gis(a, "--git-common-dir")) { if (gis(a, "--git-common-dir") && g->npfx == 0) sb_s(o, ".git\n"); else { sb_relpath(o, g->gd, g->ngd); sb_c(o, '\n'); } continue; }
        if (gis(a, "--show-prefix")) { sb_put(o, g->pfx, g->npfx); sb_c(o, '\n'); continue; }
        if (gis(a, "--show-cdup")) { for (uint32_t k = 0; k < g->npfx; k++) if (g->pfx[k] == '/') sb_s(o, "../"); sb_c(o, '\n'); continue; }
        if (gis(a, "--verify")) { verify = true; continue; }
        if (gis(a, "-q") || gis(a, "--quiet")) { quiet = true; continue; }
        if (gis(a, "--abbrev-ref") || gis(a, "--abbrev-ref=strict") || gis(a, "--abbrev-ref=loose")) { abbrev_ref = true; continue; }
        if (gis(a, "--symbolic-full-name")) { symbolic_full = true; continue; }
        if (gis(a, "--short")) { shortn = 7; continue; }
        if (gargpre(a, "--short=")) { long v = 0; SbxArg x{a.p + 8, a.n - 8}; sh_num(x, &v); shortn = v < 4 ? 4 : (int)v; continue; }
        if (gis(a, "--")) continue;
        if (a.n > 1 && a.p[0] == '-' && a.p[1] == '-') return gunavail(g, "rev-parse", &a);
        uint8_t sha[20];
        bool neg = a.n > 1 && a.p[0] == '^';
        const uint8_t *rp = neg ? a.p + 1 : a.p; uint32_t rn = neg ? a.n - 1 : a.n;
        if (!grev(g, rp, rn, sha)) {
            if (verify) { if (!quiet) sb_s(g->err, "fatal: Needed a single revision\n"); return quiet ? 1 : 128; }
            sb_put(o, a.p, a.n); sb_c(o, '\n');
            gbad_rev(g, a); return 128;
        }
        if (abbrev_ref || symbolic_full) {
            GStr full;
            uint8_t t[20];
            if (sbx_eqs(rp, rn, "HEAD") || sbx_eqs(rp, rn, "@")) {
                GStr br; bool det; ghead(g, t, &br, &det);
                if (det) { sb_s(o, "HEAD\n"); continue; }
                full = br;
            } else if (!gdwim_ref(g, rp, rn, t, &full)) { if (!symbolic_full) sb_put(o, a.p, a.n); sb_c(o, '\n'); continue; }
            sb_gs(o, abbrev_ref ? gshort_ref(full) : full); sb_c(o, '\n');
            continue;
        }
        if (neg) sb_c(o, '^');
        if (shortn) { int n = gabbrev_len(g, sha); ghex(o, sha, n > shortn ? n : shortn); } else ghex(o, sha);
        sb_c(o, '\n');
    }
    return st;
}
SBX_HD static SBX_NOINLINE int gcmd_rev_list(G *g, int argc, SbxArg *av) {
    bool count = false, all = false, reverse = false, first_parent = false; int64_t max = -1;
    uint8_t (*inc)[20] = (uint8_t (*)[20])gal(g, 20ull * (argc + 64)); uint8_t (*exc)[20] = (uint8_t (*)[20])gal(g, 20ull * (argc + 1));
    if (!inc || !exc) return 128;
    int ninc = 0, nexc = 0;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "--count")) { count = true; continue; }
        if (gis(a, "--all")) { all = true; continue; }
        if (gis(a, "--reverse")) { reverse = true; continue; }
        if (gis(a, "--first-parent")) { first_parent = true; continue; }
        if (gis(a, "-n") || gis(a, "--max-count")) { long v = 0; if (i + 1 < argc && sh_num(av[i + 1], &v)) { max = v; i++; continue; } return 129; }
        if (gargpre(a, "--max-count=")) { long v = 0; SbxArg x{a.p + 12, a.n - 12}; sh_num(x, &v); max = v; continue; }
        if (a.n > 1 && a.p[0] == '-' && a.p[1] >= '0' && a.p[1] <= '9') { long v = 0; SbxArg x{a.p + 1, a.n - 1}; sh_num(x, &v); max = v; continue; }
        if (gis(a, "--")) break;
        if (a.n > 1 && a.p[0] == '-') return gunavail(g, "rev-list", &a);
        uint32_t at = 0; bool dots = false;
        for (uint32_t j = 0; j + 1 < a.n; j++) if (a.p[j] == '.' && a.p[j + 1] == '.') { at = j; dots = true; break; }
        if (dots) {
            const uint8_t *l = at ? a.p : (const uint8_t *)"HEAD"; uint32_t ln = at ? at : 4;
            const uint8_t *r = a.p + at + 2; uint32_t rn = a.n - at - 2; if (!rn) { r = (const uint8_t *)"HEAD"; rn = 4; }
            if (!grev(g, l, ln, exc[nexc]) || !gpeel(g, exc[nexc], GOBJ_COMMIT) || !grev(g, r, rn, inc[ninc]) || !gpeel(g, inc[ninc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; }
            nexc++; ninc++; continue;
        }
        if (a.p[0] == '^') { if (!grev(g, a.p + 1, a.n - 1, exc[nexc]) || !gpeel(g, exc[nexc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; } nexc++; continue; }
        if (!grev(g, a.p, a.n, inc[ninc]) || !gpeel(g, inc[ninc], GOBJ_COMMIT)) { gbad_rev(g, a); return 128; }
        ninc++;
    }
    if (all) { GitRef *r; int n = glist_refs(g, "refs/", &r); for (int k = 0; k < n && ninc < argc + 63; k++) { if (gpre(r[k].name.p, r[k].name.n, "refs/stash")) continue; gcpy(inc[ninc], r[k].sha, 20); if (gpeel(g, inc[ninc], GOBJ_COMMIT)) ninc++; } }
    if (!ninc) { sb_s(g->err, "usage: git rev-list [<options>] <commit>... [--] [<path>...]\n"); return 129; }
    uint8_t (*list)[20];
    int n = gwalk(g, inc, ninc, exc, nexc, first_parent, reverse ? -1 : max, &list, 0);
    if (n < 0) return 128;
    if (count) { sb_u(g->out, (uint64_t)(max >= 0 && n > max ? max : n)); sb_c(g->out, '\n'); return 0; }
    int e = max >= 0 && n > max ? (int)max : n;
    for (int k = 0; k < e; k++) { ghex(g->out, list[reverse ? e - 1 - k : k]); sb_c(g->out, '\n'); }
    return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_ls_files(G *g, int argc, SbxArg *av) {
    bool cached = false, modified = false, deleted = false, others = false, stage = false, z = false, exclude_std = false, err_unmatch = false, ignored = false, dir = false;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "-c") || gis(a, "--cached")) cached = true;
            else if (gis(a, "-m") || gis(a, "--modified")) modified = true;
            else if (gis(a, "-d") || gis(a, "--deleted")) deleted = true;
            else if (gis(a, "-o") || gis(a, "--others")) others = true;
            else if (gis(a, "-s") || gis(a, "--stage")) stage = true;
            else if (gis(a, "-z")) z = true;
            else if (gis(a, "--exclude-standard")) exclude_std = true;
            else if (gis(a, "--error-unmatch")) err_unmatch = true;
            else if (gis(a, "-i") || gis(a, "--ignored")) ignored = true;
            else if (gis(a, "--directory")) dir = true;
            else if (gis(a, "--full-name")) {}
            else return gunavail(g, "ls-files", &a);
            continue;
        }
        spec[nspec++] = a;
    }
    if (ignored) return gunavail(g, "ls-files --ignored");
    if (!modified && !deleted && !others && !stage) cached = true;
    GSpecs ps{0, 0};
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    GSpecs *pp = nspec ? &ps : 0;
    if (!gidx_load(g)) return 128;
    SbxBuf *o = g->out;
    char term = z ? '\0' : '\n';
    auto name = [&](const uint8_t *p, uint32_t n) { if (z) { uint32_t c = 0; uint32_t i = 0; while (i < g->npfx && i < n && g->pfx[i] == p[i]) { if (p[i] == '/') c = i + 1; i++; } sb_put(o, p + c, n - c); } else grelpath(g, o, p, n, true); sb_c(o, term); };
    if (cached || stage || modified || deleted) {
        for (int k = 0; k < g->nie; k++) {
            GitIE &e = g->ie[k];
            if (!gspec_match(g, pp, e.path, e.n)) continue;
            if (cached || stage) {
                if (stage) { gmode_out(o, e.mode); sb_c(o, ' '); ghex(o, e.sha); sb_c(o, ' '); sb_u(o, (e.flags >> 12) & 3); sb_c(o, '\t'); }
                name(e.path, e.n);
            }
            if (modified || deleted) {
                int ino = gwt_ino(g, e.path, e.n);
                bool del = ino < 0, mod = del;
                if (!del && !gidx_stat_clean(g, e, ino)) { uint8_t s[20]; ghash_file(g, ino, s); mod = !gsheq(s, e.sha) || gmode_of(g, ino) != e.mode; }
                if (deleted && del) name(e.path, e.n);
                if (modified && mod) name(e.path, e.n);
            }
        }
    }
    if (others) {
        GIgnSet ign{0, 0, 0, false};
        GUnt *u; int nu;
        GIgnSet empty{0, 0, 0, true};
        if (!guntracked(g, exclude_std ? &ign : &empty, pp, dir ? 1 : 2, &u, &nu)) return 128;
        for (int k = 0; k < nu; k++) name(u[k].p, u[k].n);
    }
    if (err_unmatch && nspec) for (int s = 0; s < ps.n; s++) if (!ps.s[s].used) {
        sb_s(g->err, "error: pathspec '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' did not match any file(s) known to git\nDid you forget to 'git add'?\n");
        return 1;
    }
    return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_ls_tree(G *g, int argc, SbxArg *av) {
    bool rec = false, name_only = false, dirs_only = false, show_trees = false, z = false, longf = false;
    SbxArg *rest = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nrest = 0;
    if (!rest) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "-r")) rec = true;
        else if (gis(a, "--name-only") || gis(a, "--name-status")) name_only = true;
        else if (gis(a, "-d")) dirs_only = true;
        else if (gis(a, "-t")) show_trees = true;
        else if (gis(a, "-z")) z = true;
        else if (gis(a, "-l") || gis(a, "--long")) longf = true;
        else if (gis(a, "--full-tree") || gis(a, "--full-name") || gis(a, "--")) {}
        else if (a.n > 1 && a.p[0] == '-') {
            bool ok = true; for (uint32_t k = 1; k < a.n; k++) { if (a.p[k] == 'r') rec = true; else if (a.p[k] == 't') show_trees = true; else if (a.p[k] == 'd') dirs_only = true; else if (a.p[k] == 'z') z = true; else if (a.p[k] == 'l') longf = true; else ok = false; }
            if (!ok) return gunavail(g, "ls-tree", &a);
        } else rest[nrest++] = a;
    }
    if (!nrest) { sb_s(g->err, "usage: git ls-tree [<options>] <tree-ish> [<path>...]\n"); return 129; }
    uint8_t t[20];
    if (!grev(g, rest[0].p, rest[0].n, t) || !gpeel(g, t, GOBJ_TREE)) { sb_s(g->err, "fatal: Not a valid object name "); sb_put(g->err, rest[0].p, rest[0].n); sb_c(g->err, '\n'); return 128; }
    GitEnt *e; int n;
    if (!gflatten_tree(g, t, &e, &n, true)) return 128;
    GSpecs ps{0, 0};
    if (nrest > 1 && !gspecs_build(g, nrest - 1, rest + 1, &ps)) return 128;
    SbxBuf *o = g->out;
    for (int k = 0; k < n; k++) {
        const GitEnt &x = e[k];
        bool isdir = x.mode == 040000;
        int depth = 0; for (uint32_t j = 0; j < x.n; j++) if (x.path[j] == '/') depth++;
        // relative to the cwd prefix: only entries under it
        if (g->npfx && !(x.n >= g->npfx && sbx_eq(x.path, g->npfx, g->pfx, g->npfx))) {
            if (!(isdir && x.n + 1 <= g->npfx && sbx_eq(x.path, x.n, g->pfx, x.n) && g->pfx[x.n] == '/')) continue;
        }
        int pdepth = 0; for (uint32_t j = 0; j < g->npfx; j++) if (g->pfx[j] == '/') pdepth++;
        bool show;
        if (ps.n) {
            bool m = gspec_match(g, &ps, x.path, x.n), into = gspec_match(g, &ps, x.path, x.n, true) && !m;
            if (rec) show = m && !isdir;
            else {
                // non-recursive: entries matched exactly, and the children of a matched directory
                bool parent_match = false;
                for (int s = 0; s < ps.n; s++) { const GSpec &sp = ps.s[s]; if (x.n > sp.n && x.path[sp.n] == '/' && sbx_eq(x.path, sp.n, sp.p, sp.n)) { bool direct = true; for (uint32_t j = sp.n + 1; j < x.n; j++) if (x.path[j] == '/') direct = false; if (direct && gv_isdir(g, GStr{0, 0})) {} if (direct) parent_match = true; } }
                show = (m && !(x.n > 0 && false)) || into;
                bool exact = false; for (int s = 0; s < ps.n; s++) if (sbx_eq(x.path, x.n, ps.s[s].p, ps.s[s].n)) exact = true;
                show = exact || parent_match || (into && show_trees);
                if (into && !show_trees) show = false;
            }
        } else if (rec) show = !isdir || show_trees;
        else show = depth == pdepth;
        if (rec && isdir && show_trees && ps.n) show = gspec_match(g, &ps, x.path, x.n, true);
        if (dirs_only && !isdir) show = false;
        if (!show) continue;
        if (!name_only) {
            gmode_out(o, x.mode); sb_s(o, isdir ? " tree " : (x.mode & 0170000) == 0160000 ? " commit " : " blob "); ghex(o, x.sha);
            if (longf) { if (isdir) sb_s(o, "       -"); else { GitObj ob; uint64_t mk = g->A->n; uint32_t sz = gread_obj(g, x.sha, &ob) ? ob.n : 0; g->A->n = mk; int w = gdecw(sz); gspaces(o, 8 - w); sb_u(o, sz); } }
            sb_c(o, '\t');
        }
        if (z) { sb_put(o, x.path + g->npfx, x.n - g->npfx); sb_c(o, '\0'); }
        else { grelpath(g, o, x.path, x.n, true); sb_c(o, '\n'); }
    }
    return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_cat_file(G *g, int argc, SbxArg *av) {
    if (argc < 2) { sb_s(g->err, "usage: git cat-file <type> <object>\n   or: git cat-file (-e | -p) <object>\n   or: git cat-file (-t | -s) [--allow-unknown-type] <object>\n"); return 129; }
    const SbxArg &f = av[0], &r = av[1];
    uint8_t sha[20];
    if (!grev(g, r.p, r.n, sha)) {
        if (gis(f, "-e")) return 1;
        sb_s(g->err, "fatal: Not a valid object name "); sb_put(g->err, r.p, r.n); sb_c(g->err, '\n'); return 128;
    }
    GitObj o;
    if (!gread_obj(g, sha, &o)) { if (gis(f, "-e")) return 1; sb_s(g->err, "fatal: Not a valid object name "); sb_put(g->err, r.p, r.n); sb_c(g->err, '\n'); return 128; }
    if (gis(f, "-e")) return 0;
    if (gis(f, "-t")) { sb_s(g->out, gtype_name(o.type)); sb_c(g->out, '\n'); return 0; }
    if (gis(f, "-s")) { sb_u(g->out, o.n); sb_c(g->out, '\n'); return 0; }
    if (gis(f, "-p") && o.type == GOBJ_TREE) {
        uint32_t i = 0;
        while (i < o.n) {
            uint32_t md = 0; while (i < o.n && o.d[i] != ' ') { md = md * 8 + (o.d[i] - '0'); i++; }
            uint32_t ns = ++i; while (i < o.n && o.d[i]) i++;
            gmode_out(g->out, md); sb_s(g->out, md == 040000 ? " tree " : (md & 0170000) == 0160000 ? " commit " : " blob "); ghex(g->out, o.d + i + 1); sb_c(g->out, '\t');
            gquote_c(g->out, o.d + ns, i - ns); sb_c(g->out, '\n');
            i += 21;
        }
        return 0;
    }
    if (gis(f, "-p") || sbx_eqs(f.p, f.n, gtype_name(o.type))) { sb_put(g->out, o.d, o.n); return 0; }
    return gunavail(g, "cat-file", &f);
}
SBX_HD static SBX_NOINLINE int gcmd_hash_object(G *g, int argc, SbxArg *av) {
    bool w = false, in = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "-w")) { w = true; continue; }
        if (gis(a, "--stdin")) { in = true; continue; }
        if (gis(a, "-t") && i + 1 < argc && gis(av[i + 1], "blob")) { i++; continue; }
        if (gis(a, "--")) continue;
        if (a.n > 1 && a.p[0] == '-') return gunavail(g, "hash-object", &a);
        uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX); int r = rel ? sbx_path_norm(g->S->cwd, g->S->ncwd, a.p, a.n, rel) : -1;
        const uint8_t *d; uint32_t n;
        if (r < 0 || !gv_read(g, GStr{rel, (uint32_t)r}, &d, &n)) { sb_s(g->err, "fatal: could not open '"); sb_put(g->err, a.p, a.n); sb_s(g->err, "' for reading: No such file or directory\n"); return 128; }
        uint8_t sha[20];
        if (w) { if (!g->found) { gfatal(g, "not a git repository"); return 128; } if (!gwrite_obj(g, GOBJ_BLOB, d, n, sha)) return 128; }
        else ghash_obj(GOBJ_BLOB, d, n, sha);
        ghex(g->out, sha); sb_c(g->out, '\n');
    }
    if (in) {
        uint8_t sha[20];
        if (w) { if (!gwrite_obj(g, GOBJ_BLOB, g->io->in, g->io->nin, sha)) return 128; }
        else ghash_obj(GOBJ_BLOB, g->io->in, g->io->nin, sha);
        g->io->took = 1;
        ghex(g->out, sha); sb_c(g->out, '\n');
    }
    return 0;
}

// ------------------------------------------------------------------ work-tree updates (checkout of trees and paths)
// write blob to a work-tree path (creating parents; replacing a directory in the way is refused)
SBX_HD static SBX_NOINLINE bool gcheckout_blob(G *g, const uint8_t *p, uint32_t n, const uint8_t *sha, uint32_t mode, int *ino_out) {
    GitObj o;
    if (!gread_obj(g, sha, &o)) { sb_s(g->err, "error: unable to read sha1 file of "); sb_put(g->err, p, n); sb_s(g->err, " ("); ghex(g->err, sha); sb_s(g->err, ")\n"); return false; }
    GStr w = gwpath(g, p, n);
    int i = sbx_vfs_write(g->V, w.p, w.n, o.d, o.n);
    if (i < 0) { sb_s(g->err, "error: unable to create file "); sb_put(g->err, p, n); sb_s(g->err, ": No space left on device\n"); return false; }
    g->V->ino[i].mode = (mode & 0111) ? 0755 : 0644;
    if (ino_out) *ino_out = i;
    return true;
}
// switch the index and work tree from tree A (current HEAD; null = empty) to tree B, keeping local changes that do
// not conflict (git's two-way merge, "checkout"). Returns false (with git's error) if local changes would be lost.
SBX_HD static SBX_NOINLINE bool gswitch_trees(G *g, const uint8_t *ta, const uint8_t *tb, bool force, const char *what) {
    GitEnt *a = 0, *b = 0; int na = 0, nb = 0;
    if (!gnull(ta) && !gflatten_tree(g, ta, &a, &na)) return false;
    if (!gflatten_tree(g, tb, &b, &nb)) return false;
    if (!gidx_load(g)) return false;
    GQ d{0, 0, 0};
    if (!gdiff_lists(g, a, na, b, nb, &d, 0)) return false;
    // conflicts: paths that change between A and B and whose index or work tree differ from A
    if (!force) {
        GStr *bad = (GStr *)gal(g, sizeof(GStr) * (d.n + 1)); int nbad = 0;
        GStr *badu = (GStr *)gal(g, sizeof(GStr) * (d.n + 1)); int nbadu = 0;
        if (!bad || !badu) return false;
        for (int k = 0; k < d.n; k++) {
            GPair &x = d.p[k];
            const GFile &f = x.a.valid ? x.a : x.b;
            int pos = gidx_pos(g, f.path, f.n);
            int ino = gwt_ino(g, f.path, f.n);
            bool idx_dirty, wt_dirty = false;
            if (x.a.valid) idx_dirty = pos < 0 || !gsheq(g->ie[pos].sha, x.a.sha) || g->ie[pos].mode != x.a.mode;
            else idx_dirty = pos >= 0;
            // the index already matching B is fine
            if (idx_dirty && pos >= 0 && x.b.valid && gsheq(g->ie[pos].sha, x.b.sha) && g->ie[pos].mode == x.b.mode) idx_dirty = false;
            if (idx_dirty && pos < 0 && !x.b.valid) idx_dirty = false;
            if (pos >= 0 && ino >= 0 && !gidx_stat_clean(g, g->ie[pos], ino)) { uint8_t s[20]; ghash_file(g, ino, s); wt_dirty = !gsheq(s, g->ie[pos].sha); }
            // a missing work-tree file is not a local change that checkout could lose (git's verify_uptodate: ENOENT is fine)
            if (pos < 0 && ino >= 0 && x.b.valid) {
                // an untracked file would be overwritten
                uint8_t s[20]; ghash_file(g, ino, s);
                if (!gsheq(s, x.b.sha)) { badu[nbadu++] = GStr{f.path, f.n}; continue; }
            }
            if (idx_dirty || wt_dirty) bad[nbad++] = GStr{f.path, f.n};
        }
        if (nbad || nbadu) {
            if (nbad) {
                sb_s(g->err, "error: Your local changes to the following files would be overwritten by "); sb_s(g->err, what); sb_s(g->err, ":\n");
                for (int k = 0; k < nbad; k++) { sb_c(g->err, '\t'); sb_gs(g->err, bad[k]); sb_c(g->err, '\n'); }
                sb_s(g->err, "Please commit your changes or stash them before you "); sb_s(g->err, sbx_eqs((const uint8_t *)what, sbx_strlen(what), "checkout") ? "switch branches" : what); sb_s(g->err, ".\n");
            }
            if (nbadu) {
                sb_s(g->err, "error: The following untracked working tree files would be overwritten by "); sb_s(g->err, what); sb_s(g->err, ":\n");
                for (int k = 0; k < nbadu; k++) { sb_c(g->err, '\t'); sb_gs(g->err, badu[k]); sb_c(g->err, '\n'); }
                sb_s(g->err, "Please move or remove them before you "); sb_s(g->err, sbx_eqs((const uint8_t *)what, sbx_strlen(what), "checkout") ? "switch branches" : what); sb_s(g->err, ".\n");
            }
            sb_s(g->err, "Aborting\n");
            return false;
        }
    }
    for (int k = 0; k < d.n; k++) {
        GPair &x = d.p[k];
        if (x.b.valid) {
            int ino;
            if (!gcheckout_blob(g, x.b.path, x.b.n, x.b.sha, x.b.mode, &ino)) return false;
            if (!gidx_add(g, x.b.path, x.b.n, x.b.mode, x.b.sha, ino)) return false;
        } else {
            int pos = gidx_pos(g, x.a.path, x.a.n);
            if (pos >= 0) gidx_remove_at(g, pos);
            GStr w = gwpath(g, x.a.path, x.a.n);
            gv_unlink(g, w); gv_prune_dirs(g, w);
        }
    }
    if (force) {
        // reset the index and the work tree to B everywhere
        for (int k = 0; k < g->nie;) {
            GitIE &e = g->ie[k];
            bool inb = false; int lo = 0, hi = nb;
            while (lo < hi) { int mid = (lo + hi) / 2; int c = sbx_cmp(b[mid].path, b[mid].n, e.path, e.n); if (c == 0) { inb = true; break; } if (c < 0) lo = mid + 1; else hi = mid; }
            if (!inb) { GStr w = gwpath(g, e.path, e.n); gv_unlink(g, w); gv_prune_dirs(g, w); gidx_remove_at(g, k); continue; }
            k++;
        }
        for (int k = 0; k < nb; k++) {
            int pos = gidx_pos(g, b[k].path, b[k].n);
            int ino = gwt_ino(g, b[k].path, b[k].n);
            bool ok = pos >= 0 && gsheq(g->ie[pos].sha, b[k].sha) && g->ie[pos].mode == b[k].mode && ino >= 0;
            if (ok && !gidx_stat_clean(g, g->ie[pos], ino)) { uint8_t s[20]; ghash_file(g, ino, s); ok = gsheq(s, b[k].sha) && gmode_of(g, ino) == b[k].mode; }
            if (ok) { if (!gidx_stat_clean(g, g->ie[pos], ino)) gidx_add(g, b[k].path, b[k].n, b[k].mode, b[k].sha, ino); continue; }
            int ni;
            if (!gcheckout_blob(g, b[k].path, b[k].n, b[k].sha, b[k].mode, &ni)) return false;
            if (!gidx_add(g, b[k].path, b[k].n, b[k].mode, b[k].sha, ni)) return false;
        }
    }
    return true;
}
// "M\tpath" lines for local changes after a switch (show_local_changes)
SBX_HD static SBX_NOINLINE void gshow_local_changes(G *g, const uint8_t *tree) {
    GitEnt *a; int na;
    if (!gflatten_tree(g, tree, &a, &na)) return;
    GQ q{0, 0, 0};
    if (!gdiff_tree_wt(g, a, na, &q, 0)) return;
    for (int k = 0; k < q.n; k++) { const GFile &f = q.p[k].b.valid ? q.p[k].b : q.p[k].a; sb_c(g->out, q.p[k].st); sb_c(g->out, '\t'); gquote_c(g->out, f.path, f.n); sb_c(g->out, '\n'); }
}
SBX_HD static SBX_NOINLINE bool gbranch_exists(G *g, GStr name, uint8_t *sha) {
    GB b; gb_init(&b, g, name.n + 12); gb_s(&b, "refs/heads/"); gb_put(&b, name.p, name.n);
    return gresolve_ref(g, GStr{b.p, b.n}, sha);
}
SBX_HD static SBX_NOINLINE GStr gbranch_ref(G *g, GStr name) {
    GB b; gb_init(&b, g, name.n + 12); gb_s(&b, "refs/heads/"); gb_put(&b, name.p, name.n);
    return GStr{b.p, b.n};
}
SBX_HD static inline bool gvalid_branch_name(GStr n) {
    if (!n.n || n.p[0] == '-' || n.p[n.n - 1] == '/' || n.p[n.n - 1] == '.' || geq(n, "HEAD") || geq(n, "@")) return false;
    for (uint32_t k = 0; k < n.n; k++) {
        uint8_t c = n.p[k];
        if (c <= 32 || c == 127 || c == '~' || c == '^' || c == ':' || c == '?' || c == '*' || c == '[' || c == '\\') return false;
        if (c == '.' && k + 1 < n.n && n.p[k + 1] == '.') return false;
        if (c == '@' && k + 1 < n.n && n.p[k + 1] == '{') return false;
        if (c == '/' && k + 1 < n.n && (n.p[k + 1] == '/' || n.p[k + 1] == '.')) return false;
        if (k == 0 && c == '.') return false;
    }
    if (n.n >= 5 && sbx_eq(n.p + n.n - 5, 5, (const uint8_t *)".lock", 5)) return false;
    return true;
}
// switch to a branch / detached commit. mode: 0 checkout, 1 switch
SBX_HD static SBX_NOINLINE int gdo_switch(G *g, GStr target_ref, const uint8_t *target, bool detach, bool force, bool quiet, GStr label, bool created, bool is_switch, bool no_listing = false) {
    uint8_t head[20]; GStr br; bool det;
    bool born = ghead(g, head, &br, &det);
    uint8_t ta[20], tb[20];
    for (int k = 0; k < 20; k++) ta[k] = 0;
    if (born && !gcommit_tree_of(g, head, ta)) return 128;
    if (!gcommit_tree_of(g, target, tb)) return 128;
    // same branch: nothing to do
    if (!detach && !det && sbx_eq(br.p, br.n, target_ref.p, target_ref.n) && !created) {
        if (!force) {
            GB m0; gb_init(&m0, g, 64 + 2 * br.n); GStr s0 = gshort_ref(br);
            gb_s(&m0, "checkout: moving from "); gb_put(&m0, s0.p, s0.n); gb_s(&m0, " to "); gb_put(&m0, label.p, label.n);
            if (born) greflog_append(g, gs("HEAD"), head, head, GStr{m0.p, m0.n});
            if (!quiet) { sb_s(g->err, "Already on '"); sb_gs(g->err, gshort_ref(target_ref)); sb_s(g->err, "'\n"); gshow_local_changes(g, tb); }
            return 0;
        }
    }
    if (!gswitch_trees(g, ta, tb, force, "checkout")) return 1;
    if (!gidx_write(g)) return 128;
    // reflog message: "checkout: moving from <old> to <new>"
    GB m; gb_init(&m, g, 128);
    gb_s(&m, "checkout: moving from ");
    if (det || !born) { if (det) gb_hex(&m, head); else { GStr s = gshort_ref(br); gb_put(&m, s.p, s.n); } } else { GStr s = gshort_ref(br); gb_put(&m, s.p, s.n); }
    gb_s(&m, " to ");
    gb_put(&m, label.p, label.n);
    GStr msg{m.p, m.n};
    if (detach) {
        uint8_t line[41]; ghex_to(line, target); line[40] = '\n';
        if (!gv_write(g, gpath(g, "HEAD"), line, 41)) return 128;
        greflog_append(g, gs("HEAD"), born ? head : 0, target, msg);
    } else {
        if (!gset_head_sym(g, target_ref)) return 128;
        greflog_append(g, gs("HEAD"), born ? head : 0, target, msg);
    }
    if (quiet) return 0;
    if (!force && !no_listing) gshow_local_changes(g, tb);
    if (det && born && !(detach && gsheq(head, target))) {
        sb_s(g->err, "Previous HEAD position was "); gabbrev(g, g->err, head); sb_c(g->err, ' ');
        GitCommit c; if (gread_commit(g, head, &c)) gsubject(g->err, c.msg); sb_c(g->err, '\n');
    }
    if (detach) {
        if (!det) {
            sb_s(g->err, "Note: switching to '"); sb_gs(g->err, label); sb_s(g->err, "'.\n\n");
            sb_s(g->err, "You are in 'detached HEAD' state. You can look around, make experimental\nchanges and commit them, and you can discard any commits you make in this\n"
                         "state without impacting any branches by switching back to a branch.\n\nIf you want to create a new branch to retain commits you create, you may\n"
                         "do so (now or later) by using -c with the switch command. Example:\n\n  git switch -c <new-branch-name>\n\nOr undo this operation with:\n\n  git switch -\n\n"
                         "Turn off this advice by setting config variable advice.detachedHead to false\n\n");
        }
        sb_s(g->err, "HEAD is now at "); gabbrev(g, g->err, target); sb_c(g->err, ' ');
        GitCommit c; if (gread_commit(g, target, &c)) gsubject(g->err, c.msg); sb_c(g->err, '\n');
        return 0;
    }
    (void)is_switch;
    if (created) { sb_s(g->err, "Switched to a new branch '"); sb_gs(g->err, gshort_ref(target_ref)); sb_s(g->err, "'\n"); }
    else if (force && !det && sbx_eq(br.p, br.n, target_ref.p, target_ref.n)) { sb_s(g->err, "Already on '"); sb_gs(g->err, gshort_ref(target_ref)); sb_s(g->err, "'\n"); }
    else { sb_s(g->err, "Switched to branch '"); sb_gs(g->err, gshort_ref(target_ref)); sb_s(g->err, "'\n"); }
    return 0;
}
// restore paths: from the index (source null) or from a tree-ish into index and/or work tree
SBX_HD static SBX_NOINLINE int grestore_paths(G *g, GSpecs *ps, SbxArg *spec, const uint8_t *src_tree, bool to_index, bool to_wt, bool overlay_delete) {
    if (!gidx_load(g)) return 128;
    int n = 0;
    if (src_tree) {
        GitEnt *t; int nt;
        if (!gflatten_tree(g, src_tree, &t, &nt)) return 128;
        for (int k = 0; k < nt; k++) gspec_match(g, ps, t[k].path, t[k].n);
        if (to_index && overlay_delete) for (int k = 0; k < g->nie; k++) gspec_match(g, ps, g->ie[k].path, g->ie[k].n);
        for (int s = 0; s < ps->n; s++) if (!ps->s[s].used) { sb_s(g->err, "error: pathspec '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' did not match any file(s) known to git\n"); return 1; }
        // entries of the tree
        for (int k = 0; k < nt; k++) {
            if (!gspec_match(g, ps, t[k].path, t[k].n)) continue;
            int ino = -1;
            if (to_wt && !gcheckout_blob(g, t[k].path, t[k].n, t[k].sha, t[k].mode, &ino)) return 128;
            if (to_index) {
                if (ino < 0) { int pos = gidx_pos(g, t[k].path, t[k].n); ino = -1; if (pos >= 0) { /* keep the work tree: stat data no longer matches */ } }
                if (!gidx_add(g, t[k].path, t[k].n, t[k].mode, t[k].sha, to_wt ? ino : -1)) return 128;
            }
            n++;
        }
        // index entries absent from the tree (restore --staged of a new file: unstage it)
        if (to_index && overlay_delete) {
            for (int k = 0; k < g->nie;) {
                GitIE &e = g->ie[k];
                if (!gspec_match(g, ps, e.path, e.n)) { k++; continue; }
                bool in = false; int lo = 0, hi = nt;
                while (lo < hi) { int mid = (lo + hi) / 2; int c = sbx_cmp(t[mid].path, t[mid].n, e.path, e.n); if (c == 0) { in = true; break; } if (c < 0) lo = mid + 1; else hi = mid; }
                if (in) { k++; continue; }
                if (to_wt) { GStr w = gwpath(g, e.path, e.n); gv_unlink(g, w); gv_prune_dirs(g, w); }
                gidx_remove_at(g, k);
            }
        }
    } else {
        for (int k = 0; k < g->nie; k++) gspec_match(g, ps, g->ie[k].path, g->ie[k].n);
        for (int s = 0; s < ps->n; s++) if (!ps->s[s].used) { sb_s(g->err, "error: pathspec '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' did not match any file(s) known to git\n"); return 1; }
        for (int k = 0; k < g->nie; k++) {
            GitIE &e = g->ie[k];
            if (!gspec_match(g, ps, e.path, e.n)) continue;
            int ino = gwt_ino(g, e.path, e.n);
            if (ino >= 0 && gidx_stat_clean(g, e, ino) && gmode_of(g, ino) == e.mode) continue;
            if (ino >= 0) { uint8_t s[20]; ghash_file(g, ino, s); if (gsheq(s, e.sha) && gmode_of(g, ino) == e.mode) continue; }
            GStr p{e.path, e.n}; uint8_t sha[20]; gcpy(sha, e.sha, 20); uint32_t mode = e.mode;
            int ni;
            if (!gcheckout_blob(g, p.p, p.n, sha, mode, &ni)) return 128;
            gidx_add(g, p.p, p.n, mode, sha, ni);
            n++;
        }
    }
    return gidx_write(g) ? 0 : 128;
}
SBX_HD static SBX_NOINLINE int gcmd_checkout(G *g, int argc, SbxArg *av, bool is_switch) {
    bool quiet = false, force = false, detach = false, newb = false, forcenewb = false, dd = false;
    GStr nb{0, 0};
    SbxArg *pos = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int np = 0;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!pos || !spec) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (dd) { spec[nspec++] = a; continue; }
        if (a.n > 1 && a.p[0] == '-' && !gis(a, "-")) {
            if (gis(a, "-q") || gis(a, "--quiet")) quiet = true;
            else if (gis(a, "-f") || gis(a, "--force") || gis(a, "--discard-changes")) force = true;
            else if (gis(a, "--detach") || gis(a, "-d")) detach = true;
            else if ((gis(a, "-b") && !is_switch) || (gis(a, "-c") && is_switch) || gis(a, "--create")) { if (i + 1 >= argc) return 129; newb = true; nb = GStr{av[i + 1].p, av[i + 1].n}; i++; }
            else if ((gis(a, "-B") && !is_switch) || (gis(a, "-C") && is_switch) || gis(a, "--force-create")) { if (i + 1 >= argc) return 129; newb = true; forcenewb = true; nb = GStr{av[i + 1].p, av[i + 1].n}; i++; }
            else if (gis(a, "--no-track") || gis(a, "--progress") || gis(a, "--no-progress") || gis(a, "--no-guess")) {}
            else return gunavail(g, is_switch ? "switch" : "checkout", &a);
            continue;
        }
        pos[np++] = a;
    }
    if (!gidx_load(g)) return 128;
    // checkout [<tree-ish>] -- <paths>  /  checkout <paths> (not revisions)
    if (!is_switch && (nspec || (np >= 1 && !newb))) {
        uint8_t t[20];
        bool first_rev = np >= 1 && (grev(g, pos[0].p, pos[0].n, t) || gis(pos[0], "-"));
        if (nspec || (np >= 1 && !first_rev) || (np > 1)) {
            const uint8_t *tree = 0; uint8_t tt[20];
            int s0 = 0;
            if (np >= 1 && first_rev && (nspec || np > 1)) {
                gcpy(tt, t, 20);
                if (!gpeel(g, tt, GOBJ_TREE)) { gbad_rev(g, pos[0]); return 128; }
                tree = tt; s0 = 1;
            }
            int ns = 0; SbxArg *all = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); if (!all) return 128;
            for (int k = s0; k < np; k++) all[ns++] = pos[k];
            for (int k = 0; k < nspec; k++) all[ns++] = spec[k];
            if (!ns) { sb_s(g->err, "fatal: you must specify path(s) to restore\n"); return 128; }
            if (np >= 1 && !first_rev && !nspec) {
                // `git checkout nope`: neither a revision nor a known path
                gidx_load(g);
                bool known = false;
                for (int k = 0; k < ns; k++) { GStr rp; if (grepo_path(g, all[k].p, all[k].n, &rp) && (gidx_pos(g, rp.p, rp.n) >= 0 || gidx_has_under(g, rp.p, rp.n) || rp.n == 0)) known = true; }
                if (!known) { sb_s(g->err, "error: pathspec '"); sb_put(g->err, all[0].p, all[0].n); sb_s(g->err, "' did not match any file(s) known to git\n"); return 1; }
            }
            GSpecs ps{0, 0};
            if (!gspecs_build(g, ns, all, &ps)) return 128;
            return grestore_paths(g, &ps, all, tree, tree != 0, true, false);
        }
    }
    // branch switching
    uint8_t target[20]; GStr tref{0, 0}; GStr label{0, 0};
    uint8_t head[20]; GStr br; bool det; bool born = ghead(g, head, &br, &det);
    if (newb) {
        if (!gvalid_branch_name(nb)) { sb_s(g->err, "fatal: '"); sb_gs(g->err, nb); sb_s(g->err, "' is not a valid branch name\n"); return 128; }
        uint8_t ex[20];
        if (gbranch_exists(g, nb, ex) && !forcenewb) { sb_s(g->err, "fatal: a branch named '"); sb_gs(g->err, nb); sb_s(g->err, "' already exists\n"); return 128; }
        if (np >= 1) { if (!grev(g, pos[0].p, pos[0].n, target) || !gpeel(g, target, GOBJ_COMMIT)) { sb_s(g->err, "fatal: '"); sb_put(g->err, pos[0].p, pos[0].n); sb_s(g->err, "' is not a commit and a branch '"); sb_gs(g->err, nb); sb_s(g->err, "' cannot be created from it\n"); return 128; } }
        else if (born) gcpy(target, head, 20);
        else {
            // unborn branch: just point HEAD at the new name
            GStr r = gbranch_ref(g, nb);
            if (!gset_head_sym(g, r)) return 128;
            if (!quiet) { sb_s(g->err, "Switched to a new branch '"); sb_gs(g->err, nb); sb_s(g->err, "'\n"); }
            return 0;
        }
        tref = gbranch_ref(g, nb); label = nb;
        // create the ref first (git creates it, then switches)
        uint8_t ta[20], tb[20];
        for (int k = 0; k < 20; k++) ta[k] = 0;
        if (born && !gcommit_tree_of(g, head, ta)) return 128;
        if (!gcommit_tree_of(g, target, tb)) return 128;
        if (!gswitch_trees(g, ta, tb, force, "checkout")) return 1;
        GB m; gb_init(&m, g, 64 + label.n + br.n);
        gb_s(&m, "branch: Created from ");
        if (np >= 1) gb_put(&m, pos[0].p, pos[0].n); else gb_s(&m, "HEAD");
        if (!gwrite_ref(g, tref, target, GStr{m.p, m.n})) return 128;
        return gdo_switch(g, tref, target, false, force, quiet || gsheq(head, target) ? quiet : quiet, label, true, is_switch, gsheq(head, target));
    }
    if (np == 0) {
        if (is_switch && !detach) { sb_s(g->err, "fatal: missing branch or commit argument\n"); return 128; }
        if (!born) return 0;
        // `git checkout` alone: show local changes
        if (!quiet && !detach) { uint8_t t[20]; if (gcommit_tree_of(g, head, t)) gshow_local_changes(g, t); }
        if (!detach) return 0;
        gcpy(target, head, 20); label = gs("HEAD");
        return gdo_switch(g, tref, target, true, force, quiet, label, false, is_switch);
    }
    const SbxArg &t = pos[0];
    if (gis(t, "-")) {
        uint8_t s[20];
        // @{-1}
        if (!grev(g, (const uint8_t *)"@{-1}", 5, s)) {
            if (is_switch) { gfatal(g, "invalid reference: @{-1}"); return 128; }
            sb_s(g->err, "error: pathspec '-' did not match any file(s) known to git\n"); return 1;
        }
        // find the name
        const uint8_t *d; uint32_t len; GStr name{0, 0};
        if (gv_read(g, gpath(g, "logs/HEAD"), &d, &len)) {
            int64_t i = (int64_t)len - 1;
            while (i >= 0) {
                int64_t st0 = i; while (st0 > 0 && d[st0 - 1] != '\n') st0--;
                const uint8_t *L = d + st0; uint32_t ln = (uint32_t)(i - st0 + (d[i] == '\n' ? 0 : 1));
                uint32_t tt = 0; while (tt < ln && L[tt] != '\t') tt++;
                if (tt < ln && gpre(L + tt + 1, ln - tt - 1, "checkout: moving from ")) {
                    const uint8_t *m = L + tt + 1 + 22; uint32_t mn = ln - tt - 1 - 22;
                    uint32_t to = 0; while (to + 4 <= mn && !sbx_eq(m + to, 4, (const uint8_t *)" to ", 4)) to++;
                    name = GStr{m, to}; break;
                }
                i = st0 - 2;
            }
        }
        uint8_t bs[20];
        if (name.n && gbranch_exists(g, name, bs) && !detach) return gdo_switch(g, gbranch_ref(g, name), bs, false, force, quiet, name, false, is_switch);
        return gdo_switch(g, tref, s, true, force, quiet, name.n ? name : gs("@{-1}"), false, is_switch);
    }
    uint8_t bs[20];
    GStr tn{t.p, t.n};
    if (!detach && gbranch_exists(g, tn, bs)) return gdo_switch(g, gbranch_ref(g, tn), bs, false, force, quiet, tn, false, is_switch);
    if (!grev(g, t.p, t.n, target)) {
        if (is_switch) { sb_s(g->err, "fatal: invalid reference: "); sb_put(g->err, t.p, t.n); sb_c(g->err, '\n'); return 128; }
        sb_s(g->err, "error: pathspec '"); sb_put(g->err, t.p, t.n); sb_s(g->err, "' did not match any file(s) known to git\n"); return 1;
    }
    if (!gpeel(g, target, GOBJ_COMMIT)) { sb_s(g->err, "fatal: reference is not a tree: "); sb_put(g->err, t.p, t.n); sb_c(g->err, '\n'); return 128; }
    if (is_switch && !detach) {
        sb_s(g->err, "fatal: a branch is expected, got ");
        GStr full; uint8_t x[20];
        if (gdwim_ref(g, t.p, t.n, x, &full) && gpre(full.p, full.n, "refs/tags/")) { sb_s(g->err, "tag '"); sb_put(g->err, t.p, t.n); sb_s(g->err, "'\n"); }
        else if (gdwim_ref(g, t.p, t.n, x, &full) && gpre(full.p, full.n, "refs/remotes/")) { sb_s(g->err, "remote branch '"); sb_put(g->err, t.p, t.n); sb_s(g->err, "'\n"); }
        else { sb_s(g->err, "commit '"); sb_put(g->err, t.p, t.n); sb_s(g->err, "'\n"); }
        sb_s(g->err, "hint: If you want to detach HEAD at the commit, try again with the --detach option.\nhint: Disable this message with \"git config set advice.suggestDetachingHead false\"\n");
        return 128;
    }
    return gdo_switch(g, tref, target, true, force, quiet, tn, false, is_switch);
}
SBX_HD static SBX_NOINLINE int gcmd_restore(G *g, int argc, SbxArg *av) {
    bool staged = false, worktree = false, dd = false; GStr src{0, 0};
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!spec) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "-S") || gis(a, "--staged")) staged = true;
            else if (gis(a, "-W") || gis(a, "--worktree")) worktree = true;
            else if (gis(a, "-SW") || gis(a, "-WS")) { staged = worktree = true; }
            else if (gis(a, "-s") || gis(a, "--source")) { if (i + 1 >= argc) return 129; src = GStr{av[i + 1].p, av[i + 1].n}; i++; }
            else if (gargpre(a, "--source=")) src = GStr{a.p + 9, a.n - 9};
            else if (gargpre(a, "-s")) src = GStr{a.p + 2, a.n - 2};
            else if (gis(a, "-q") || gis(a, "--quiet") || gis(a, "--progress") || gis(a, "--no-progress")) {}
            else return gunavail(g, "restore", &a);
            continue;
        }
        spec[nspec++] = a;
    }
    if (!nspec) { sb_s(g->err, "fatal: you must specify path(s) to restore\n"); return 128; }
    if (!staged) worktree = true;
    GSpecs ps{0, 0};
    if (!gspecs_build(g, nspec, spec, &ps)) return 128;
    uint8_t t[20]; const uint8_t *tree = 0;
    if (src.p) {
        if (!grev(g, src.p, src.n, t) || !gpeel(g, t, GOBJ_TREE)) { sb_s(g->err, "fatal: could not resolve "); sb_gs(g->err, src); sb_c(g->err, '\n'); return 128; }
        tree = t;
    } else if (staged) {
        uint8_t h[20]; GStr br; bool det;
        if (ghead(g, h, &br, &det)) { if (!gcommit_tree_of(g, h, t)) return 128; tree = t; }
        else { // unborn: unstaging means removing from the index
            if (!gidx_load(g)) return 128;
            for (int k = 0; k < g->nie;) { if (gspec_match(g, &ps, g->ie[k].path, g->ie[k].n)) gidx_remove_at(g, k); else k++; }
            return gidx_write(g) ? 0 : 128;
        }
    }
    if (staged && !worktree) {
        if (!gidx_load(g)) return 128;
        GitEnt *te; int nt;
        if (!gflatten_tree(g, tree, &te, &nt)) return 128;
        for (int k = 0; k < nt; k++) gspec_match(g, &ps, te[k].path, te[k].n);
        for (int k = 0; k < g->nie; k++) gspec_match(g, &ps, g->ie[k].path, g->ie[k].n);
        for (int s = 0; s < ps.n; s++) if (!ps.s[s].used) { sb_s(g->err, "error: pathspec '"); sb_put(g->err, spec[s].p, spec[s].n); sb_s(g->err, "' did not match any file(s) known to git\n"); return 1; }
        for (int s = 0; s < ps.n; s++) ps.s[s].used = 0;
        for (int k = 0; k < nt; k++) {
            if (!gspec_match(g, &ps, te[k].path, te[k].n)) continue;
            int pos = gidx_pos(g, te[k].path, te[k].n);
            if (pos >= 0 && gsheq(g->ie[pos].sha, te[k].sha) && g->ie[pos].mode == te[k].mode) continue;
            int ino = gwt_ino(g, te[k].path, te[k].n);
            // keep stat data valid only if the work tree matches the restored blob
            int use = -1;
            if (ino >= 0) { uint8_t s[20]; ghash_file(g, ino, s); if (gsheq(s, te[k].sha)) use = ino; }
            if (!gidx_add(g, te[k].path, te[k].n, te[k].mode, te[k].sha, use)) return 128;
        }
        for (int k = 0; k < g->nie;) {
            GitIE &e = g->ie[k];
            if (!gspec_match(g, &ps, e.path, e.n)) { k++; continue; }
            bool in = false; int lo = 0, hi = nt;
            while (lo < hi) { int mid = (lo + hi) / 2; int c = sbx_cmp(te[mid].path, te[mid].n, e.path, e.n); if (c == 0) { in = true; break; } if (c < 0) lo = mid + 1; else hi = mid; }
            if (!in) { gidx_remove_at(g, k); continue; }
            k++;
        }
        return gidx_write(g) ? 0 : 128;
    }
    return grestore_paths(g, &ps, spec, tree, staged, true, true);
}

// ------------------------------------------------------------------ branch
SBX_HD static SBX_NOINLINE bool gis_ancestor(G *g, const uint8_t *anc, const uint8_t *of) {
    if (gsheq(anc, of)) return true;
    uint8_t (*l)[20]; uint8_t inc[1][20]; gcpy(inc[0], of, 20);
    int n = gwalk(g, inc, 1, 0, 0, false, -1, &l, 0);
    for (int k = 0; k < n; k++) if (gsheq(l[k], anc)) return true;
    return false;
}
SBX_HD static SBX_NOINLINE int gcmd_branch(G *g, int argc, SbxArg *av) {
    bool del = false, fdel = false, mv = false, fmv = false, all = false, remotes = false, verbose = false, show_current = false, list = false, force = false, copy = false;
    SbxArg *pos = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int np = 0;
    if (!pos) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "-d") || gis(a, "--delete")) del = true;
        else if (gis(a, "-D")) { del = true; fdel = true; }
        else if (gis(a, "-m") || gis(a, "--move")) mv = true;
        else if (gis(a, "-M")) { mv = true; fmv = true; }
        else if (gis(a, "-c") || gis(a, "--copy")) copy = true;
        else if (gis(a, "-a") || gis(a, "--all")) all = true;
        else if (gis(a, "-r") || gis(a, "--remotes")) remotes = true;
        else if (gis(a, "-v") || gis(a, "-vv") || gis(a, "--verbose")) verbose = true;
        else if (gis(a, "--show-current")) show_current = true;
        else if (gis(a, "-l") || gis(a, "--list")) list = true;
        else if (gis(a, "-f") || gis(a, "--force")) force = true;
        else if (gis(a, "--no-color") || gis(a, "--no-track") || gis(a, "-q") || gis(a, "--quiet")) {}
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "branch", &a);
        else pos[np++] = a;
    }
    if (copy) return gunavail(g, "branch --copy");
    SbxBuf *o = g->out;
    uint8_t head[20]; GStr br; bool det; bool born = ghead(g, head, &br, &det);
    if (show_current) { if (!det) { sb_gs(o, gshort_ref(br)); sb_c(o, '\n'); } return 0; }
    if (del) {
        if (!np) { gfatal(g, "branch name required"); return 128; }
        int st = 0;
        for (int k = 0; k < np; k++) {
            GStr nm{pos[k].p, pos[k].n};
            uint8_t s[20];
            if (!gbranch_exists(g, nm, s)) { sb_s(g->err, "error: branch '"); sb_gs(g->err, nm); sb_s(g->err, "' not found\n"); st = 1; continue; }
            GStr ref = gbranch_ref(g, nm);
            if (!det && sbx_eq(br.p, br.n, ref.p, ref.n)) { sb_s(g->err, "error: cannot delete branch '"); sb_gs(g->err, nm); sb_s(g->err, "' used by worktree at '"); sb_relpath(g->err, g->wt, g->nwt); sb_s(g->err, "'\n"); st = 1; continue; }
            if (!fdel && !force && !(born && gis_ancestor(g, s, head))) {
                sb_s(g->err, "error: the branch '"); sb_gs(g->err, nm); sb_s(g->err, "' is not fully merged\nhint: If you are sure you want to delete it, run 'git branch -D ");
                sb_gs(g->err, nm); sb_s(g->err, "'\nhint: Disable this message with \"git config set advice.forceDeleteBranch false\"\n"); st = 1; continue;
            }
            gdelete_ref(g, ref);
            sb_s(o, "Deleted branch "); sb_gs(o, nm); sb_s(o, " (was "); gabbrev(g, o, s); sb_s(o, ").\n");
        }
        return st;
    }
    if (mv) {
        GStr from, to;
        if (np == 1) { if (det) { gfatal(g, "cannot rename the current branch while not on any"); return 128; } from = gshort_ref(br); to = GStr{pos[0].p, pos[0].n}; }
        else if (np == 2) { from = GStr{pos[0].p, pos[0].n}; to = GStr{pos[1].p, pos[1].n}; }
        else { gfatal(g, "too many arguments for a rename operation"); return 128; }
        if (!gvalid_branch_name(to)) { sb_s(g->err, "fatal: '"); sb_gs(g->err, to); sb_s(g->err, "' is not a valid branch name\n"); return 128; }
        uint8_t s[20], x[20];
        GStr fref = gbranch_ref(g, from), tref = gbranch_ref(g, to);
        bool cur = !det && sbx_eq(br.p, br.n, fref.p, fref.n);
        if (!gbranch_exists(g, from, s)) {
            if (cur && !born) { if (!gset_head_sym(g, tref)) return 128; return 0; }
            sb_s(g->err, "error: refname refs/heads/"); sb_gs(g->err, from); sb_s(g->err, " not found\nfatal: branch rename failed\n"); return 128;
        }
        if (gbranch_exists(g, to, x) && !fmv && !sbx_eq(from.p, from.n, to.p, to.n)) { sb_s(g->err, "fatal: a branch named '"); sb_gs(g->err, to); sb_s(g->err, "' already exists\n"); return 128; }
        // move the reflog along
        const uint8_t *ld; uint32_t ln; bool hadlog = gv_read(g, gpath(g, "logs/", fref.p, fref.n), &ld, &ln);
        uint8_t *logcopy = hadlog ? gdup(g, ld, ln) : 0;
        gdelete_ref(g, fref);
        if (hadlog && logcopy) gv_write(g, gpath(g, "logs/", tref.p, tref.n), logcopy, ln);
        GB m; gb_init(&m, g, 64 + fref.n + tref.n); gb_s(&m, "Branch: renamed "); gb_put(&m, fref.p, fref.n); gb_s(&m, " to "); gb_put(&m, tref.p, tref.n);
        GStr msg{m.p, m.n};
        uint8_t line[41]; ghex_to(line, s); line[40] = '\n';
        if (!gv_write(g, gpath(g, "", tref.p, tref.n), line, 41)) return 128;
        greflog_append(g, tref, s, s, msg);
        if (cur) {
            if (!gset_head_sym(g, tref)) return 128;
            greflog_append(g, gs("HEAD"), s, 0, msg);
            greflog_append(g, gs("HEAD"), sbx_eq(fref.p, fref.n, tref.p, tref.n) ? s : 0, s, msg);   // renamed onto itself: old = new
        }
        return 0;
    }
    if (np && !list && !all && !remotes) {
        GStr nm{pos[0].p, pos[0].n};
        if (!gvalid_branch_name(nm)) { sb_s(g->err, "fatal: '"); sb_gs(g->err, nm); sb_s(g->err, "' is not a valid branch name\n"); return 128; }
        uint8_t s[20], x[20];
        if (np >= 2) { if (!grev(g, pos[1].p, pos[1].n, s) || !gpeel(g, s, GOBJ_COMMIT)) { sb_s(g->err, "fatal: not a valid object name: '"); sb_put(g->err, pos[1].p, pos[1].n); sb_s(g->err, "'\n"); return 128; } }
        else { if (!born) { sb_s(g->err, "fatal: not a valid object name: '"); sb_gs(g->err, gshort_ref(br)); sb_s(g->err, "'\n"); return 128; } gcpy(s, head, 20); }
        GStr ref = gbranch_ref(g, nm);
        if (gbranch_exists(g, nm, x) && !force) { sb_s(g->err, "fatal: a branch named '"); sb_gs(g->err, nm); sb_s(g->err, "' already exists\n"); return 128; }
        if (gbranch_exists(g, nm, x) && !det && sbx_eq(br.p, br.n, ref.p, ref.n)) { sb_s(g->err, "fatal: cannot force update the branch '"); sb_gs(g->err, nm); sb_s(g->err, "' used by worktree at '"); sb_relpath(g->err, g->wt, g->nwt); sb_s(g->err, "'\n"); return 128; }
        GB m; gb_init(&m, g, 64 + br.n); gb_s(&m, "branch: Created from ");
        if (np >= 2) gb_put(&m, pos[1].p, pos[1].n); else if (det) gb_s(&m, "HEAD"); else { GStr s0 = gshort_ref(br); gb_put(&m, s0.p, s0.n); }
        return gwrite_ref(g, ref, s, GStr{m.p, m.n}) ? 0 : 128;
    }
    // list
    GitRef *r; int n = glist_refs(g, "refs/heads/", &r);
    GitRef *rr = 0; int nr = 0;
    if (all || remotes) nr = glist_refs(g, "refs/remotes/", &rr);
    int maxw = 0;
    for (int k = 0; k < n; k++) { int w = (int)r[k].name.n - 11; if (w > maxw) maxw = w; }
    for (int k = 0; k < nr; k++) { int w = (int)rr[k].name.n - 5 + (all ? 0 : -8); if (w > maxw) maxw = w; }
    if (det) { int w = 0; SbxBuf t; t.p = (uint8_t *)gal(g, 128); t.n = 0; t.cap = 128; t.trunc = 0; if (t.p) { sb_s(&t, "(HEAD detached at "); gabbrev(g, &t, head); sb_c(&t, ')'); w = (int)t.n; if (w > maxw) maxw = w; } }
    auto pat_ok = [&](GStr nm) { if (!list || !np) return true; for (int k = 0; k < np; k++) if (gwildmatch(pos[k].p, pos[k].n, nm.p, nm.n, 0, &g->work)) return true; return false; };
    if (det && born && !remotes) {
        sb_s(o, "* "); SbxBuf t; t.p = (uint8_t *)gal(g, 128); t.n = 0; t.cap = 128; t.trunc = 0;
        if (t.p) {
            // "(HEAD detached at X)" / "(HEAD detached from X)" like status
            GStatus st0; st0.detached = true; gcpy(st0.head, head, 20);
            SbxBuf hb; hb.p = (uint8_t *)gal(g, 256); hb.n = 0; hb.cap = 256; hb.trunc = 0;
            if (hb.p) { gstatus_header(g, &st0, &hb); if (hb.n && hb.p[hb.n - 1] == '\n') hb.n--; }
            sb_c(&t, '('); sb_put(&t, hb.p, hb.n); sb_c(&t, ')');
            sb_put(o, t.p, t.n);
            if (verbose) { gspaces(o, maxw - (int)t.n); sb_c(o, ' '); gabbrev(g, o, head); sb_c(o, ' '); GitCommit c; if (gread_commit(g, head, &c)) gsubject(o, c.msg); }
            sb_c(o, '\n');
        }
    }
    if (!remotes) for (int k = 0; k < n; k++) {
        GStr nm = gshort_ref(r[k].name);
        if (!pat_ok(nm)) continue;
        bool cur = !det && sbx_eq(r[k].name.p, r[k].name.n, br.p, br.n);
        sb_s(o, cur ? "* " : "  "); sb_gs(o, nm);
        if (verbose) { gspaces(o, maxw - (int)nm.n); sb_c(o, ' '); gabbrev(g, o, r[k].sha); sb_c(o, ' '); GitCommit c; if (gread_commit(g, r[k].sha, &c)) gsubject(o, c.msg); }
        sb_c(o, '\n');
    }
    for (int k = 0; k < nr; k++) {
        GStr nm = all ? GStr{rr[k].name.p + 5, rr[k].name.n - 5} : gshort_ref(rr[k].name);
        if (!pat_ok(nm)) continue;
        sb_s(o, "  "); sb_gs(o, nm);
        if (verbose) { gspaces(o, maxw - (int)nm.n); sb_c(o, ' '); gabbrev(g, o, rr[k].sha); sb_c(o, ' '); GitCommit c; if (gread_commit(g, rr[k].sha, &c)) gsubject(o, c.msg); }
        sb_c(o, '\n');
    }
    return 0;
}

// ------------------------------------------------------------------ reset
SBX_HD static SBX_NOINLINE int gcmd_reset(G *g, int argc, SbxArg *av) {
    int mode = 1;   // 0 soft, 1 mixed, 2 hard
    bool quiet = false, dd = false;
    SbxArg *pos = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int np = 0;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!pos || !spec) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (dd) { spec[nspec++] = a; continue; }
        if (gis(a, "--soft")) mode = 0;
        else if (gis(a, "--mixed")) mode = 1;
        else if (gis(a, "--hard")) mode = 2;
        else if (gis(a, "-q") || gis(a, "--quiet")) quiet = true;
        else if (gis(a, "--merge") || gis(a, "--keep")) return gunavail(g, "reset", &a);
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "reset", &a);
        else pos[np++] = a;
    }
    if (!gidx_load(g)) return 128;
    uint8_t head[20]; GStr br; bool det; bool born = ghead(g, head, &br, &det);
    uint8_t target[20]; bool have_t = false; int s0 = 0;
    if (np >= 1) {
        if (grev(g, pos[0].p, pos[0].n, target)) { have_t = true; s0 = 1; }
        else if (!nspec) {
            GStr rp; bool path = grepo_path(g, pos[0].p, pos[0].n, &rp) && (gv_lookup(g, gwpath(g, rp.p, rp.n)) >= 0 || gidx_pos(g, rp.p, rp.n) >= 0);
            if (!path) { gbad_rev(g, pos[0]); return 128; }
        }
    }
    for (int k = s0; k < np; k++) spec[nspec++] = pos[k];
    if (!have_t) { if (!born && !nspec) { gcpy(target, head, 20); } else gcpy(target, head, 20); }
    if (have_t && !gpeel(g, target, GOBJ_COMMIT)) {
        if (nspec) { uint8_t tt[20]; gcpy(tt, target, 20); if (!gpeel(g, tt, GOBJ_TREE)) { gbad_rev(g, pos[0]); return 128; } }
        else { gbad_rev(g, pos[0]); return 128; }
    }
    if (nspec) {
        if (mode != 1) { sb_s(g->err, mode == 2 ? "fatal: Cannot do hard reset with paths.\n" : "fatal: Cannot do soft reset with paths.\n"); return 128; }
        GSpecs ps{0, 0};
        if (!gspecs_build(g, nspec, spec, &ps)) return 128;
        GitEnt *te = 0; int nt = 0;
        if (born || have_t) { uint8_t tt[20]; if (!gcommit_tree_of(g, target, tt) || !gflatten_tree(g, tt, &te, &nt)) return 128; }
        for (int k = 0; k < nt; k++) {
            if (!gspec_match(g, &ps, te[k].path, te[k].n)) continue;
            int pos2 = gidx_pos(g, te[k].path, te[k].n);
            if (pos2 >= 0 && gsheq(g->ie[pos2].sha, te[k].sha) && g->ie[pos2].mode == te[k].mode) continue;
            int ino = gwt_ino(g, te[k].path, te[k].n); int use = -1;
            if (ino >= 0) { uint8_t s[20]; ghash_file(g, ino, s); if (gsheq(s, te[k].sha)) use = ino; }
            if (!gidx_add(g, te[k].path, te[k].n, te[k].mode, te[k].sha, use)) return 128;
        }
        for (int k = 0; k < g->nie;) {
            GitIE &e = g->ie[k];
            if (!gspec_match(g, &ps, e.path, e.n)) { k++; continue; }
            bool in = false; int lo = 0, hi = nt;
            while (lo < hi) { int mid = (lo + hi) / 2; int c = sbx_cmp(te[mid].path, te[mid].n, e.path, e.n); if (c == 0) { in = true; break; } if (c < 0) lo = mid + 1; else hi = mid; }
            if (!in) { gidx_remove_at(g, k); continue; }
            k++;
        }
        if (!gidx_write(g)) return 128;
        if (!quiet) {
            GQ q{0, 0, 0}; bool rf = false;
            if (gdiff_files(g, &q, 0, &rf) && q.n) {
                sb_s(g->out, "Unstaged changes after reset:\n");
                for (int k = 0; k < q.n; k++) { sb_c(g->out, q.p[k].st); sb_c(g->out, '\t'); gquote_c(g->out, q.p[k].a.path, q.p[k].a.n); sb_c(g->out, '\n'); }
            }
        }
        return 0;
    }
    if (!born && !have_t) {
        // unborn branch: reset empties the index
        if (mode == 0) return 0;
        if (mode == 2) { for (int k = 0; k < g->nie; k++) { GStr w = gwpath(g, g->ie[k].path, g->ie[k].n); gv_unlink(g, w); gv_prune_dirs(g, w); } }
        g->nie = 0;
        return gidx_write(g) ? 0 : 128;
    }
    uint8_t tt[20];
    if (!gcommit_tree_of(g, target, tt)) return 128;
    if (mode == 2) {
        uint8_t ht[20]; for (int k = 0; k < 20; k++) ht[k] = 0;
        if (born && !gcommit_tree_of(g, head, ht)) return 128;
        if (!gswitch_trees(g, ht, tt, true, "reset")) return 128;
        if (!gidx_write(g)) return 128;
    } else if (mode == 1) {
        GitEnt *te; int nt;
        if (!gflatten_tree(g, tt, &te, &nt)) return 128;
        // new index = tree, keeping stat data where the entry is unchanged
        GitIE *ni = (GitIE *)gal(g, sizeof(GitIE) * (nt + 64));
        if (!ni) return 128;
        for (int k = 0; k < nt; k++) {
            int p = gidx_pos(g, te[k].path, te[k].n);
            if (p >= 0 && gsheq(g->ie[p].sha, te[k].sha) && g->ie[p].mode == te[k].mode) { ni[k] = g->ie[p]; continue; }
            GitIE &e = ni[k];
            gcpy(e.sha, te[k].sha, 20); e.mode = te[k].mode; e.flags = 0; e.path = te[k].path; e.n = te[k].n;
            for (int j = 0; j < 10; j++) e.st[j] = 0;
            e.st[6] = e.mode;
            int ino = gwt_ino(g, te[k].path, te[k].n);
            if (ino >= 0) { uint8_t s[20]; ghash_file(g, ino, s); if (gsheq(s, te[k].sha)) { const SbxInode &I = g->V->ino[ino]; e.st[0] = e.st[2] = I.mtime; e.st[3] = I.mtime; e.st[4] = GIT_DEV_MAGIC; e.st[5] = (uint32_t)ino; e.st[9] = I.size; } }
        }
        g->ie = ni; g->nie = nt; g->cap_ie = nt + 64;
        if (!gidx_write(g)) return 128;
    }
    // move HEAD
    if (born) gwrite_orig_head(g, head);
    GB m; gb_init(&m, g, 64); gb_s(&m, "reset: moving to "); if (np && have_t) gb_put(&m, pos[0].p, pos[0].n); else gb_s(&m, "HEAD");
    if (!gupdate_head(g, target, GStr{m.p, m.n})) return 128;
    if (quiet) return 0;
    if (mode == 2) {
        sb_s(g->out, "HEAD is now at "); gabbrev(g, g->out, target); sb_c(g->out, ' ');
        GitCommit c; if (gread_commit(g, target, &c)) gsubject(g->out, c.msg); sb_c(g->out, '\n');
    } else if (mode == 1) {
        GQ q{0, 0, 0}; bool rf = false;
        if (gdiff_files(g, &q, 0, &rf) && q.n) {
            sb_s(g->out, "Unstaged changes after reset:\n");
            for (int k = 0; k < q.n; k++) { sb_c(g->out, q.p[k].st); sb_c(g->out, '\t'); gquote_c(g->out, q.p[k].a.path, q.p[k].a.n); sb_c(g->out, '\n'); }
        }
    }
    return 0;
}

// ------------------------------------------------------------------ stash
SBX_HD static SBX_NOINLINE bool gmake_commit(G *g, const uint8_t *tree, const uint8_t (*par)[20], int npar, GStr msg, uint8_t *out) {
    GStr author, committer;
    if (!gident(g, 0, true, &author) || !gident(g, 1, true, &committer)) return false;
    GB c; gb_init(&c, g, msg.n + 400);
    gb_s(&c, "tree "); gb_hex(&c, tree); gb_c(&c, '\n');
    for (int k = 0; k < npar; k++) { gb_s(&c, "parent "); gb_hex(&c, par[k]); gb_c(&c, '\n'); }
    gb_s(&c, "author "); gb_put(&c, author.p, author.n); gb_c(&c, '\n');
    gb_s(&c, "committer "); gb_put(&c, committer.p, committer.n); gb_c(&c, '\n');
    gb_c(&c, '\n'); gb_put(&c, msg.p, msg.n);
    return !g->oom && gwrite_obj(g, GOBJ_COMMIT, c.p, c.n, out);
}
SBX_HD static SBX_NOINLINE int gstash_ref_index(G *g, const SbxArg *a) {
    // "stash@{N}" / "N" / absent -> N
    if (!a) return 0;
    long v = 0;
    if (sh_num(*a, &v)) return (int)v;
    if (a->n > 8 && gpre(a->p, a->n, "stash@{") && a->p[a->n - 1] == '}') { SbxArg x{a->p + 7, a->n - 8}; if (sh_num(x, &v)) return (int)v; }
    return -1;
}
SBX_HD static SBX_NOINLINE bool gstash_drop_entry(G *g, int idx) {
    const uint8_t *d; uint32_t len;
    GStr lp = gpath(g, "logs/refs/stash");
    if (!gv_read(g, lp, &d, &len)) return false;
    int cnt = 0; for (uint32_t k = 0; k < len; k++) if (d[k] == '\n') cnt++;
    int want = cnt - 1 - idx;
    GB b; gb_init(&b, g, len + 1);
    uint32_t i = 0; int line = 0; const uint8_t *last = 0;
    while (i < len) {
        uint32_t e = i; while (e < len && d[e] != '\n') e++;
        if (line != want) { gb_put(&b, d + i, e - i + 1); last = d + i; }
        line++; i = e + 1;
    }
    if (cnt - 1 == 0) { gv_unlink(g, lp); gv_unlink(g, gpath(g, "refs/stash")); gdelete_ref(g, gs("refs/stash")); return true; }
    gv_write(g, lp, b.p, b.n);
    // refs/stash = newest remaining
    uint32_t L = b.n; int64_t s = (int64_t)L - 2; while (s > 0 && b.p[s - 1] != '\n') s--;
    uint8_t ns[20];
    if (gunhex(b.p + s + 41, ns)) { uint8_t line2[41]; ghex_to(line2, ns); line2[40] = '\n'; gv_write(g, gpath(g, "refs/stash"), line2, 41); }
    (void)last;
    return true;
}
SBX_HD static SBX_NOINLINE int gstash_push(G *g, int argc, SbxArg *av, int a0, GStr sub) {
    SbxBuf *o = g->out; (void)o; (void)sub;

        GStr msg{0, 0}; bool quiet = false, untracked = false, keep_index = false;
        SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
        if (!spec) return 128;
        for (int i = a0; i < argc; i++) {
            const SbxArg &a = av[i];
            if (gis(a, "-m") || gis(a, "--message")) { if (i + 1 >= argc) return 129; msg = GStr{av[i + 1].p, av[i + 1].n}; i++; }
            else if (gargpre(a, "--message=")) msg = GStr{a.p + 10, a.n - 10};
            else if (gis(a, "-q") || gis(a, "--quiet")) quiet = true;
            else if (gis(a, "-u") || gis(a, "--include-untracked")) untracked = true;
            else if (gis(a, "-k") || gis(a, "--keep-index")) keep_index = true;
            else if (gis(a, "--")) { for (int k = i + 1; k < argc; k++) spec[nspec++] = av[k]; break; }
            else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "stash push", &a);
            else if (geq(sub, "save")) { msg = GStr{a.p, a.n}; }
            else spec[nspec++] = a;
        }
        if (nspec) return gunavail(g, "stash push <pathspec>");
        if (untracked || keep_index) return gunavail(g, untracked ? "stash -u" : "stash --keep-index");
        uint8_t head[20]; GStr br; bool det;
        if (!ghead(g, head, &br, &det)) { sb_s(g->err, "You do not have the initial commit yet\n"); return 1; }
        GStatus st;
        if (!gstatus_collect(g, &st, 0, 0, false)) return 128;
        if (!st.staged.n && !st.unstaged.n) { if (!quiet) sb_s(o, "No local changes to save\n"); return 0; }
        // I: the index as a commit; W: the work tree (tracked files) as a commit
        GitEnt *ie; int ni;
        if (!gidx_ents(g, &ie, &ni)) return 128;
        uint8_t itree[20];
        if (!gbuild_tree(g, ie, ni, itree)) return 128;
        // work-tree tree (git: diff-index HEAD + update-index from the work tree): every path of the index or of
        // HEAD, with its work-tree content when the file exists, dropped when it does not
        uint8_t htree0[20]; GitEnt *he = 0; int nhe = 0;
        if (!gcommit_tree_of(g, head, htree0) || !gflatten_tree(g, htree0, &he, &nhe)) return 128;
        GitEnt *we = (GitEnt *)gal(g, sizeof(GitEnt) * (ni + nhe + 1)); int nw = 0;
        if (!we) return 128;
        int wa_ = 0, wb_ = 0;
        while (wa_ < ni || wb_ < nhe) {
            int c = wa_ >= ni ? 1 : wb_ >= nhe ? -1 : sbx_cmp(ie[wa_].path, ie[wa_].n, he[wb_].path, he[wb_].n);
            GitEnt src = c <= 0 ? ie[wa_] : he[wb_];
            if (c <= 0) wa_++;
            if (c >= 0) wb_++;
            int ino = gwt_ino(g, src.path, src.n);
            if (ino < 0) { if (c < 0) we[nw++] = src; continue; }   // new in the index, gone from disk: diff-index HEAD does not list it
            we[nw] = src;
            int pos = gidx_pos(g, src.path, src.n);
            if (!(c <= 0 && pos >= 0 && gidx_stat_clean(g, g->ie[pos], ino))) {
                if (!gwrite_obj(g, GOBJ_BLOB, sbx_vfs_data(g->V, ino), g->V->ino[ino].size, we[nw].sha)) return 128;
                we[nw].mode = gmode_of(g, ino);
            }
            nw++;
        }
        uint8_t wtree[20];
        if (!gbuild_tree(g, we, nw, wtree)) return 128;
        GitCommit hc; if (!gread_commit(g, head, &hc)) return 128;
        // "WIP on <branch>: <abbrev> <subject>" / "On <branch>: <msg>"
        SbxBuf mb; mb.p = (uint8_t *)gal(g, 512 + msg.n); mb.n = 0; mb.cap = 512 + msg.n; mb.trunc = 0;
        SbxBuf ib; ib.p = (uint8_t *)gal(g, 512); ib.n = 0; ib.cap = 512; ib.trunc = 0;
        if (!mb.p || !ib.p) return 128;
        GStr bname = det ? gs("(no branch)") : gshort_ref(br);
        sb_s(&ib, "index on "); sb_gs(&ib, bname); sb_s(&ib, ": "); gabbrev(g, &ib, head); sb_c(&ib, ' '); gsubject(&ib, hc.msg); sb_c(&ib, '\n');
        if (msg.p) { sb_s(&mb, "On "); sb_gs(&mb, bname); sb_s(&mb, ": "); sb_gs(&mb, msg); }
        else { sb_s(&mb, "WIP on "); sb_gs(&mb, bname); sb_s(&mb, ": "); gabbrev(g, &mb, head); sb_c(&mb, ' '); gsubject(&mb, hc.msg); }
        uint8_t par[2][20]; gcpy(par[0], head, 20);
        uint8_t icommit[20];
        if (!gmake_commit(g, itree, par, 1, GStr{ib.p, ib.n}, icommit)) return 128;
        gcpy(par[1], icommit, 20);
        uint32_t mlen = mb.n;
        uint8_t wcommit[20];
        if (!gmake_commit(g, wtree, par, 2, GStr{mb.p, mb.n}, wcommit)) return 128;
        // refs/stash + its reflog
        uint8_t old[20]; bool had = gresolve_ref(g, gs("refs/stash"), old);
        uint8_t line[41]; ghex_to(line, wcommit); line[40] = '\n';
        if (!gv_write(g, gpath(g, "refs/stash"), line, 41)) return 128;
        greflog_append(g, gs("refs/stash"), had ? old : 0, wcommit, GStr{mb.p, mlen});
        // reset --hard
        uint8_t ht[20]; if (!gcommit_tree_of(g, head, ht)) return 128;
        uint8_t cur[20]; if (!gbuild_tree(g, ie, ni, cur)) return 128;
        if (!gswitch_trees(g, ht, ht, true, "reset")) return 128;
        if (!gidx_write(g)) return 128;
        gwrite_orig_head(g, head);
        greflog_append(g, gs("HEAD"), head, head, gs("reset: moving to HEAD"));
        if (!quiet) { sb_s(o, "Saved working directory and index state "); sb_put(o, mb.p, mlen); sb_c(o, '\n'); }
        return 0;
        return 0;
}
SBX_HD static SBX_NOINLINE int gstash_apply(G *g, int argc, SbxArg *av, int a0, GStr sub) {
    SbxBuf *o = g->out; (void)o; (void)sub;

        bool quiet = false, index = false, patch = false, stat_f = false, name_only = false;
        const SbxArg *which = 0;
        for (int i = a0; i < argc; i++) {
            const SbxArg &a = av[i];
            if (gis(a, "-q") || gis(a, "--quiet")) quiet = true;
            else if (gis(a, "--index")) index = true;
            else if (geq(sub, "show") && (gis(a, "-p") || gis(a, "--patch") || gis(a, "-u"))) patch = true;
            else if (geq(sub, "show") && gis(a, "--stat")) stat_f = true;
            else if (geq(sub, "show") && gis(a, "--name-only")) name_only = true;
            else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "stash", &a);
            else which = &a;
        }
        int idx = gstash_ref_index(g, which);
        uint8_t w[20]; GStr m; int total = 0;
        if (idx < 0 || !greflog_entry(g, gs("refs/stash"), idx, w, &m, &total)) {
            if (total == 0 && !which) { sb_s(g->err, "No stash entries found.\n"); return 1; }
            sb_s(g->err, "error: "); if (which) sb_put(g->err, which->p, which->n); sb_s(g->err, " is not a valid reference\n"); return 1;
        }
        if (geq(sub, "drop")) {
            if (!gstash_drop_entry(g, idx)) return 1;
            if (!quiet) { sb_s(o, "Dropped refs/stash@{"); sb_u(o, (uint64_t)idx); sb_s(o, "} ("); ghex(o, w); sb_s(o, ")\n"); }
            return 0;
        }
        GitCommit wc; if (!gread_commit(g, w, &wc) || wc.npar < 2) { gfatal(g, "not a stash"); return 128; }
        uint8_t btree[20]; if (!gcommit_tree_of(g, wc.par[0], btree)) return 128;
        if (geq(sub, "show")) {
            GDiffOpt d; gdiffopt_init(&d);
            if (patch) d.patch = true;
            if (stat_f || (!patch && !name_only)) d.stat = true;
            if (name_only) d.name_only = true;
            GitEnt *a, *b; int na, nb; GQ q{0, 0, 0};
            if (!gflatten_tree(g, btree, &a, &na) || !gflatten_tree(g, wc.tree, &b, &nb) || !gdiff_lists(g, a, na, b, nb, &q, 0) || !gdetect_renames(g, &q)) return 128;
            return gemit_queue(g, &q, &d, o, true) ? 0 : 128;
        }
        if (index) return gunavail(g, "stash apply --index");
        // apply: three-way at file granularity (base = stash base, theirs = stash work tree, ours = current)
        uint8_t ihead[20]; GStr br; bool det;
        if (!ghead(g, ihead, &br, &det)) return 128;
        uint8_t ours[20]; if (!gcommit_tree_of(g, ihead, ours)) return 128;
        if (!gidx_load(g)) return 128;
        GitEnt *be, *te, *oe; int nbe, nte, noe;
        if (!gflatten_tree(g, btree, &be, &nbe) || !gflatten_tree(g, wc.tree, &te, &nte) || !gflatten_tree(g, ours, &oe, &noe)) return 128;
        GQ ch{0, 0, 0};
        if (!gdiff_lists(g, be, nbe, te, nte, &ch, 0)) return 128;
        // the stash's index: files added in the index (new files) are staged again
        GitCommit ic; uint8_t itree[20]; GitEnt *ixe = 0; int nixe = 0;
        if (gread_commit(g, wc.par[1], &ic)) { gcpy(itree, ic.tree, 20); gflatten_tree(g, itree, &ixe, &nixe); }
        // conflicts: local changes to the files the stash touches
        GStr *bad = (GStr *)gal(g, sizeof(GStr) * (ch.n + 1)); int nbad = 0;
        if (!bad) return 128;
        auto find = [&](GitEnt *e, int n, const uint8_t *p, uint32_t pn) -> int { int lo = 0, hi = n; while (lo < hi) { int mid = (lo + hi) / 2; int c = sbx_cmp(e[mid].path, e[mid].n, p, pn); if (c == 0) return mid; if (c < 0) lo = mid + 1; else hi = mid; } return -1; };
        for (int k = 0; k < ch.n; k++) {
            GPair &x = ch.p[k]; const GFile &f = x.b.valid ? x.b : x.a;
            int bi = find(be, nbe, f.path, f.n), oi = find(oe, noe, f.path, f.n);
            bool ours_changed = (bi < 0) != (oi < 0) || (bi >= 0 && (!gsheq(be[bi].sha, oe[oi].sha) || be[bi].mode != oe[oi].mode));
            if (ours_changed) {
                // both changed: identical results are fine, anything else needs a content merge
                bool same = x.b.valid && oi >= 0 && gsheq(oe[oi].sha, x.b.sha);
                if (!same) return gunavail(g, "stash pop (needs a content merge)");
            }
            int pos = gidx_pos(g, f.path, f.n), ino = gwt_ino(g, f.path, f.n);
            bool dirty = false;
            if (pos >= 0 && oi >= 0 && !gsheq(g->ie[pos].sha, oe[oi].sha)) dirty = true;
            if (pos >= 0 && ino >= 0 && !gidx_stat_clean(g, g->ie[pos], ino)) { uint8_t s[20]; ghash_file(g, ino, s); if (!gsheq(s, g->ie[pos].sha)) dirty = true; }
            if (pos < 0 && ino >= 0 && x.b.valid) { uint8_t s[20]; ghash_file(g, ino, s); if (!gsheq(s, x.b.sha)) dirty = true; }
            if (dirty) bad[nbad++] = GStr{f.path, f.n};
        }
        if (nbad) {
            sb_s(g->err, "error: Your local changes to the following files would be overwritten by merge:\n");
            for (int k = 0; k < nbad; k++) { sb_c(g->err, '\t'); sb_gs(g->err, bad[k]); sb_c(g->err, '\n'); }
            sb_s(g->err, "Please commit your changes or stash them before you merge.\nAborting\n");
            if (geq(sub, "pop")) sb_s(g->err, "The stash entry is kept in case you need it again.\n");
            return 1;
        }
        for (int k = 0; k < ch.n; k++) {
            GPair &x = ch.p[k];
            if (x.b.valid) {
                int ino;
                if (!gcheckout_blob(g, x.b.path, x.b.n, x.b.sha, x.b.mode, &ino)) return 128;
                bool was_added = !x.a.valid && find(ixe, nixe, x.b.path, x.b.n) >= 0;
                int pos = gidx_pos(g, x.b.path, x.b.n);
                if (was_added) gidx_add(g, x.b.path, x.b.n, x.b.mode, x.b.sha, ino);
                else if (pos >= 0) { /* keep the index entry: the work tree now differs */ }
            } else {
                int pos = gidx_pos(g, x.a.path, x.a.n);
                if (pos >= 0) gidx_remove_at(g, pos);
                GStr wp = gwpath(g, x.a.path, x.a.n); gv_unlink(g, wp); gv_prune_dirs(g, wp);
            }
        }
        if (!gidx_write(g)) return 128;
        if (!quiet) {
            GStatus st;
            g->idx_loaded = false;
            if (gstatus_collect(g, &st, 0, 1)) gstatus_long(g, &st, o, false);
        }
        if (geq(sub, "pop")) {
            gstash_drop_entry(g, idx);
            if (!quiet) { sb_s(o, "Dropped refs/stash@{"); sb_u(o, (uint64_t)idx); sb_s(o, "} ("); ghex(o, w); sb_s(o, ")\n"); }
        }
        return 0;
        return 0;
}
SBX_HD static SBX_NOINLINE int gcmd_stash(G *g, int argc, SbxArg *av) {
    GStr sub = argc ? GStr{av[0].p, av[0].n} : gs("push");
    int a0 = argc ? 1 : 0;
    bool implicit = false;
    if (argc && av[0].n && av[0].p[0] == '-') { sub = gs("push"); a0 = 0; implicit = true; }
    (void)implicit;
    SbxBuf *o = g->out;
    if (geq(sub, "list")) {
        const uint8_t *d; uint32_t len;
        for (int i = a0; i < argc; i++) if (av[i].n && av[i].p[0] == '-' && !gis(av[i], "--no-color")) return gunavail(g, "stash list", &av[i]);
        if (!gv_read(g, gpath(g, "logs/refs/stash"), &d, &len)) return 0;
        int cnt = 0; for (uint32_t k = 0; k < len; k++) if (d[k] == '\n') cnt++;
        for (int n = 0; n < cnt; n++) {
            uint8_t s[20]; GStr m;
            if (!greflog_entry(g, gs("refs/stash"), n, s, &m, 0)) break;
            sb_s(o, "stash@{"); sb_u(o, (uint64_t)n); sb_s(o, "}: "); sb_gs(o, m); sb_c(o, '\n');
        }
        return 0;
    }
    if (geq(sub, "push") || geq(sub, "save")) return gstash_push(g, argc, av, a0, sub);
    if (geq(sub, "pop") || geq(sub, "apply") || geq(sub, "drop") || geq(sub, "show")) return gstash_apply(g, argc, av, a0, sub);
    if (geq(sub, "clear")) { gv_unlink(g, gpath(g, "logs/refs/stash")); gdelete_ref(g, gs("refs/stash")); return 0; }
    return gunavail(g, "stash", &av[0]);
}

// ------------------------------------------------------------------ tag
SBX_HD static SBX_NOINLINE int gcmd_tag(G *g, int argc, SbxArg *av) {
    bool annotate = false, del = false, list = false, force = false; GStr msg{0, 0}; int nlines = -1;
    SbxArg *pos = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int np = 0;
    if (!pos) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "-a") || gis(a, "--annotate")) annotate = true;
        else if (gis(a, "-d") || gis(a, "--delete")) del = true;
        else if (gis(a, "-l") || gis(a, "--list")) list = true;
        else if (gis(a, "-f") || gis(a, "--force")) force = true;
        else if (gis(a, "-m") || gis(a, "--message")) { if (i + 1 >= argc) return 129; msg = GStr{av[i + 1].p, av[i + 1].n}; annotate = true; i++; }
        else if (gargpre(a, "-m") && a.n > 2) { msg = GStr{a.p + 2, a.n - 2}; annotate = true; }
        else if (gargpre(a, "--message=")) { msg = GStr{a.p + 10, a.n - 10}; annotate = true; }
        else if (gis(a, "-n")) nlines = 1;
        else if (gis(a, "-am") || gis(a, "-ma")) { if (i + 1 >= argc) return 129; msg = GStr{av[i + 1].p, av[i + 1].n}; annotate = true; i++; }
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "tag", &a);
        else pos[np++] = a;
    }
    SbxBuf *o = g->out;
    if (del) {
        int st = 0;
        for (int k = 0; k < np; k++) {
            GB b; gb_init(&b, g, pos[k].n + 12); gb_s(&b, "refs/tags/"); gb_put(&b, pos[k].p, pos[k].n);
            uint8_t s[20];
            if (!gresolve_ref(g, GStr{b.p, b.n}, s)) { sb_s(g->err, "error: tag '"); sb_put(g->err, pos[k].p, pos[k].n); sb_s(g->err, "' not found.\n"); st = 1; continue; }
            gdelete_ref(g, GStr{b.p, b.n});
            sb_s(o, "Deleted tag '"); sb_put(o, pos[k].p, pos[k].n); sb_s(o, "' (was "); gabbrev(g, o, s); sb_s(o, ")\n");
        }
        return st;
    }
    if (list || np == 0) {
        GitRef *r; int n = glist_refs(g, "refs/tags/", &r);
        for (int k = 0; k < n; k++) {
            GStr nm = gshort_ref(r[k].name);
            bool ok = np == 0; for (int j = 0; j < np; j++) if (gwildmatch(pos[j].p, pos[j].n, nm.p, nm.n, 0, &g->work)) ok = true;
            if (!ok) continue;
            sb_gs(o, nm);
            if (nlines > 0) {
                gspaces(o, 16 - (int)nm.n > 0 ? 16 - (int)nm.n : 1); if (nm.n >= 16) {}
                GitObj ob; uint8_t s[20]; gcpy(s, r[k].sha, 20);
                if (gread_obj(g, s, &ob)) {
                    GStr m{0, 0};
                    if (ob.type == GOBJ_TAG) { for (uint32_t i = 0; i + 1 < ob.n; i++) if (ob.d[i] == '\n' && ob.d[i + 1] == '\n') { m = GStr{ob.d + i + 2, ob.n - i - 2}; break; } }
                    else if (ob.type == GOBJ_COMMIT) { GitCommit c; if (gparse_commit(g, ob, &c)) m = c.msg; }
                    gsubject(o, m);
                }
            }
            sb_c(o, '\n');
        }
        return 0;
    }
    GStr name{pos[0].p, pos[0].n};
    if (!gvalid_branch_name(name)) { sb_s(g->err, "fatal: '"); sb_gs(g->err, name); sb_s(g->err, "' is not a valid tag name.\n"); return 128; }
    uint8_t target[20];
    if (np >= 2) { if (!grev(g, pos[1].p, pos[1].n, target)) { sb_s(g->err, "fatal: Failed to resolve '"); sb_put(g->err, pos[1].p, pos[1].n); sb_s(g->err, "' as a valid ref.\n"); return 128; } }
    else if (!gresolve_ref(g, gs("HEAD"), target)) { gfatal(g, "Failed to resolve 'HEAD' as a valid ref."); return 128; }
    GB rb; gb_init(&rb, g, name.n + 12); gb_s(&rb, "refs/tags/"); gb_put(&rb, name.p, name.n);
    GStr ref{rb.p, rb.n};
    uint8_t ex[20];
    if (gresolve_ref(g, ref, ex) && !force) { sb_s(g->err, "fatal: tag '"); sb_gs(g->err, name); sb_s(g->err, "' already exists\n"); return 128; }
    uint8_t obj[20]; gcpy(obj, target, 20);
    if (annotate) {
        if (!msg.p) { sb_s(g->err, "error: unable to start editor 'vi'\nPlease supply the message using either -m or -F option.\n"); return 1; }
        GStr tagger; if (!gident(g, 1, true, &tagger)) return 128;
        GitObj to; if (!gread_obj(g, target, &to)) return 128;
        GStr m = gstripspace(g, msg.p, msg.n, 0);
        GB b; gb_init(&b, g, 256 + m.n);
        gb_s(&b, "object "); gb_hex(&b, target); gb_s(&b, "\ntype "); gb_s(&b, gtype_name(to.type)); gb_s(&b, "\ntag "); gb_put(&b, name.p, name.n);
        gb_s(&b, "\ntagger "); gb_put(&b, tagger.p, tagger.n); gb_s(&b, "\n\n"); gb_put(&b, m.p, m.n);
        if (g->oom || !gwrite_obj(g, GOBJ_TAG, b.p, b.n, obj)) return 128;
    }
    uint8_t line[41]; ghex_to(line, obj); line[40] = '\n';
    if (!gv_write(g, gpath(g, "", ref.p, ref.n), line, 41)) return 128;
    if (force && gnull(ex) == false && gresolve_ref(g, ref, ex)) {}
    return 0;
}

// ------------------------------------------------------------------ config
SBX_HD static SBX_NOINLINE bool gcfg_write(G *g, GStr file, GStr key, const GStr *val, bool add, bool unset_all) {
    GStr sec, sub, k;
    if (!gcfg_split(key, &sec, &sub, &k)) return false;
    const uint8_t *d = (const uint8_t *)""; uint32_t n = 0;
    gv_read(g, file, &d, &n);
    GB b; gb_init(&b, g, n + key.n + (val ? val->n : 0) + 64);
    // find the section and an existing key line
    uint32_t i = 0; bool in = false; int64_t sec_end = -1; bool done = false;
    auto val_out = [&](GB *bb) {
        bool q = val->n && (val->p[0] == ' ' || val->p[val->n - 1] == ' ');
        for (uint32_t j = 0; j < val->n; j++) if (val->p[j] == '#' || val->p[j] == ';') q = true;
        if (q) gb_c(bb, '"');
        for (uint32_t j = 0; j < val->n; j++) { uint8_t c = val->p[j]; if (c == '"' || c == '\\') { gb_c(bb, '\\'); gb_c(bb, c); } else if (c == '\n') gb_s(bb, "\\n"); else if (c == '\t') gb_s(bb, "\\t"); else gb_c(bb, c); }
        if (q) gb_c(bb, '"');
    };
    while (i < n) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        uint32_t s = i; while (s < e && (d[s] == ' ' || d[s] == '\t')) s++;
        bool keep = true;
        if (s < e && d[s] == '[') {
            if (in) sec_end = b.n;
            // parse header
            uint32_t h = s + 1, he = h; while (he < e && d[he] != ']' && d[he] != ' ' && d[he] != '"') he++;
            GStr hs{d + h, he - h}, hsub{(const uint8_t *)"", 0};
            for (uint32_t q = 0; q < hs.n; q++) if (hs.p[q] == '.') { hsub = GStr{hs.p + q + 1, hs.n - q - 1}; hs.n = q; break; }
            uint32_t qs = he; while (qs < e && d[qs] != '"') qs++;
            if (qs < e) { uint32_t qe = qs + 1; while (qe < e && d[qe] != '"') qe++; hsub = GStr{d + qs + 1, qe - qs - 1}; }
            in = gieq(hs.p, hs.n, sec.p, sec.n) && sbx_eq(hsub.p, hsub.n, sub.p, sub.n);
        } else if (in && s < e && d[s] != '#' && d[s] != ';') {
            uint32_t ke = s; while (ke < e && d[ke] != '=' && d[ke] != ' ' && d[ke] != '\t') ke++;
            if (gieq(d + s, ke - s, k.p, k.n)) {
                if (!val) { keep = false; if (!unset_all) done = true; }
                else if (!add && !done) { gb_c(&b, '\t'); gb_put(&b, k.p, k.n); gb_s(&b, " = "); val_out(&b); gb_c(&b, '\n'); keep = false; done = true; }
            }
        }
        if (keep) { gb_put(&b, d + i, e - i); gb_c(&b, '\n'); }
        i = e + 1;
    }
    if (in) sec_end = b.n;
    if (val && !done) {
        if (sec_end >= 0 && false) {}
        // append to the last matching section if it is the last section, else a new section
        if (in) { gb_c(&b, '\t'); gb_put(&b, k.p, k.n); gb_s(&b, " = "); val_out(&b); gb_c(&b, '\n'); }
        else {
            // insert into an earlier matching section: rebuild with insertion point
            int64_t ins = -1;
            { uint32_t i2 = 0; bool in2 = false; int64_t last_end = -1;
              const uint8_t *bd = b.p; uint32_t bn = b.n;
              while (i2 < bn) { uint32_t e2 = i2; while (e2 < bn && bd[e2] != '\n') e2++; uint32_t s2 = i2; while (s2 < e2 && (bd[s2] == ' ' || bd[s2] == '\t')) s2++;
                if (s2 < e2 && bd[s2] == '[') {
                    if (in2) last_end = i2;
                    uint32_t h = s2 + 1, he = h; while (he < e2 && bd[he] != ']' && bd[he] != ' ' && bd[he] != '"') he++;
                    GStr hs{bd + h, he - h}, hsub{(const uint8_t *)"", 0};
                    for (uint32_t q = 0; q < hs.n; q++) if (hs.p[q] == '.') { hsub = GStr{hs.p + q + 1, hs.n - q - 1}; hs.n = q; break; }
                    uint32_t qs = he; while (qs < e2 && bd[qs] != '"') qs++;
                    if (qs < e2) { uint32_t qe = qs + 1; while (qe < e2 && bd[qe] != '"') qe++; hsub = GStr{bd + qs + 1, qe - qs - 1}; }
                    in2 = gieq(hs.p, hs.n, sec.p, sec.n) && sbx_eq(hsub.p, hsub.n, sub.p, sub.n);
                }
                i2 = e2 + 1; }
              if (in2) last_end = bn;
              ins = last_end; }
            if (ins >= 0) {
                GB c; gb_init(&c, g, b.n + k.n + val->n + 16);
                gb_put(&c, b.p, (uint32_t)ins); gb_c(&c, '\t'); gb_put(&c, k.p, k.n); gb_s(&c, " = "); val_out(&c); gb_c(&c, '\n'); gb_put(&c, b.p + ins, b.n - (uint32_t)ins);
                b = c;
            } else {
                gb_c(&b, '['); gb_put(&b, sec.p, sec.n);
                if (sub.n) { gb_s(&b, " \""); for (uint32_t j = 0; j < sub.n; j++) { if (sub.p[j] == '"' || sub.p[j] == '\\') gb_c(&b, '\\'); gb_c(&b, sub.p[j]); } gb_c(&b, '"'); }
                gb_s(&b, "]\n\t"); gb_put(&b, k.p, k.n); gb_s(&b, " = "); val_out(&b); gb_c(&b, '\n');
            }
        }
    }
    if (!val && !done && !unset_all) return false;
    return !g->oom && gv_write(g, file, b.p, b.n);
}
SBX_HD static SBX_NOINLINE int gcmd_config(G *g, int argc, SbxArg *av) {
    int scope = 0;   // 0 default (local for writes; all for reads), 1 global, 2 local
    bool get = false, list = false, unset = false, unset_all = false, add = false, get_all = false, show_origin = false, name_only = false;
    int typ = 0;     // 1 bool, 2 int
    SbxArg *pos = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int np = 0;
    if (!pos) return 128;
    int i = 0;
    // new-style subcommands (git 2.46+)
    if (argc && gis(av[0], "get")) { get = true; i = 1; }
    else if (argc && gis(av[0], "set")) { i = 1; }
    else if (argc && gis(av[0], "unset")) { unset = true; i = 1; }
    else if (argc && gis(av[0], "list")) { list = true; i = 1; }
    for (; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "--global")) scope = 1;
        else if (gis(a, "--local")) scope = 2;
        else if (gis(a, "--get")) get = true;
        else if (gis(a, "--get-all") || gis(a, "--all")) { get = true; get_all = true; }
        else if (gis(a, "-l") || gis(a, "--list")) list = true;
        else if (gis(a, "--unset")) unset = true;
        else if (gis(a, "--unset-all")) { unset = true; unset_all = true; }
        else if (gis(a, "--add")) add = true;
        else if (gis(a, "--bool") || gis(a, "--type=bool")) typ = 1;
        else if (gis(a, "--int") || gis(a, "--type=int")) typ = 2;
        else if (gis(a, "--show-origin")) show_origin = true;
        else if (gis(a, "--name-only")) name_only = true;
        else if (gis(a, "--system")) return gunavail(g, "config --system");
        else if (gis(a, "--replace-all")) {}
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "config", &a);
        else pos[np++] = a;
    }
    (void)typ; (void)show_origin;
    if (scope == 2 && !g->found) { sb_s(g->err, "fatal: --local can only be used inside a git repository\n"); return 128; }
    gcfg_load(g);
    SbxBuf *o = g->out;
    if (list) {
        for (int k = 0; k < g->ncfg; k++) {
            const GitCfgE &e = g->cfg[k];
            if (scope == 1 && e.scope != 1) continue;
            if (scope == 2 && e.scope != 2) continue;
            for (uint32_t j = 0; j < e.sec.n; j++) sb_c(o, (char)glower(e.sec.p[j]));
            if (e.sub.n) { sb_c(o, '.'); sb_gs(o, e.sub); }
            sb_c(o, '.'); for (uint32_t j = 0; j < e.key.n; j++) sb_c(o, (char)glower(e.key.p[j]));
            if (!name_only) { if (!e.noval) { sb_c(o, '='); sb_gs(o, e.val); } else sb_s(o, "=true"); }
            sb_c(o, '\n');
        }
        return 0;
    }
    if (!np) { sb_s(g->err, "error: no action specified\n"); return 129; }
    GStr key{pos[0].p, pos[0].n};
    GStr sec, sub, k;
    if (!gcfg_split(key, &sec, &sub, &k)) {
        sb_s(g->err, "error: key does not contain a section: "); sb_gs(g->err, key); sb_c(g->err, '\n'); return gis(av[0], "get") || get || np == 1 ? 1 : 2;
    }
    if (get || (np == 1 && !unset)) {
        int found = 0;
        for (int j = 0; j < g->ncfg; j++) {
            const GitCfgE &e = g->cfg[j];
            if (scope && e.scope != (scope == 1 ? 1 : 2)) continue;
            if (!(gieq(e.sec.p, e.sec.n, sec.p, sec.n) && sbx_eq(e.sub.p, e.sub.n, sub.p, sub.n) && gieq(e.key.p, e.key.n, k.p, k.n))) continue;
            found++;
        }
        if (!found) return 1;
        int seen = 0;
        for (int j = 0; j < g->ncfg; j++) {
            const GitCfgE &e = g->cfg[j];
            if (scope && e.scope != (scope == 1 ? 1 : 2)) continue;
            if (!(gieq(e.sec.p, e.sec.n, sec.p, sec.n) && sbx_eq(e.sub.p, e.sub.n, sub.p, sub.n) && gieq(e.key.p, e.key.n, k.p, k.n))) continue;
            seen++;
            if (!get_all && seen != found) continue;
            if (typ == 1) { bool t = !(gieq(e.val.p, e.val.n, (const uint8_t *)"false", 5) || gieq(e.val.p, e.val.n, (const uint8_t *)"no", 2) || gieq(e.val.p, e.val.n, (const uint8_t *)"off", 3) || sbx_eqs(e.val.p, e.val.n, "0") || (!e.noval && e.val.n == 0)); sb_s(o, t ? "true" : "false"); }
            else sb_gs(o, e.val);
            sb_c(o, '\n');
        }
        return 0;
    }
    GStr file;
    if (scope == 1) file = ghome_path(g, ".gitconfig");
    else { if (!g->found) { sb_s(g->err, "fatal: not in a git directory\n"); return 128; } file = gpath(g, "config"); }
    if (unset) {
        if (!gcfg_write(g, file, key, 0, false, unset_all)) return 5;
        return 0;
    }
    GStr val{pos[1].p, pos[1].n};
    if (np > 2) return gunavail(g, "config <key> <value> <value-pattern>");
    return gcfg_write(g, file, key, &val, add, false) ? 0 : 128;
}

// ------------------------------------------------------------------ grep (the GPU shell's GNU grep over the tracked files) and clean
SBX_HD SBX_EXT int bi_grep(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool rg);
SBX_HD static SBX_NOINLINE int gcmd_grep(G *g, int argc, SbxArg *av) {
    SbxArg *gv = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + g->nie + 8)); int ng = 0;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!gv || !spec) return 128;
    gv[ng++] = SbxArg{(const uint8_t *)"grep", 4};
    gv[ng++] = SbxArg{(const uint8_t *)"-H", 2};
    bool have_pat = false, dd = false, count = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "-e")) { if (i + 1 >= argc) return 129; gv[ng++] = a; gv[ng++] = av[++i]; have_pat = true; continue; }
            if (gis(a, "-c") || gis(a, "--count")) { count = true; gv[ng++] = a; continue; }
            static const char *ok[] = {"-n", "--line-number", "-i", "--ignore-case", "-l", "--files-with-matches", "-L", "--files-without-match",
                                       "-w", "--word-regexp", "-v", "--invert-match", "-E", "--extended-regexp", "-F", "--fixed-strings", "-G",
                                       "--basic-regexp", "-q", "--quiet", "-o", "--only-matching", "-h", "-x", "--line-regexp", "-I", "-in", "-ni", "-il", "-li", "-nw", "-wn"};
            bool k = false;
            for (unsigned j = 0; j < sizeof(ok) / sizeof(ok[0]); j++) if (gis(a, ok[j])) k = true;
            if (!k) return gunavail(g, "grep", &a);
            if (gis(a, "-G") || gis(a, "--basic-regexp")) continue;
            gv[ng++] = a; continue;
        }
        if (!have_pat) { gv[ng++] = SbxArg{(const uint8_t *)"-e", 2}; gv[ng++] = a; have_pat = true; continue; }
        // a revision (git grep PAT REV) is not available; the rest are paths
        uint8_t t[20];
        if (!dd && !nspec && grev(g, a.p, a.n, t)) return gunavail(g, "grep <revision>");
        spec[nspec++] = a;
    }
    if (!have_pat) { gfatal(g, "no pattern given"); return 128; }
    GSpecs ps{0, 0};
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    if (!gidx_load(g)) return 128;
    gv[ng++] = SbxArg{(const uint8_t *)"--", 2};
    int nfiles = 0;
    for (int k = 0; k < g->nie; k++) {
        GitIE &e = g->ie[k];
        if (e.flags & 0x3000) continue;
        if (g->npfx && !(e.n > g->npfx && sbx_eq(e.path, g->npfx, g->pfx, g->npfx))) continue;
        if (nspec && !gspec_match(g, &ps, e.path, e.n)) continue;
        if (gwt_ino(g, e.path, e.n) < 0 || (e.mode & 0170000) != 0100000) continue;
        gv[ng++] = SbxArg{e.path + g->npfx, e.n - g->npfx};
        nfiles++;
    }
    if (!nfiles) return 1;
    // run grep with the work tree as cwd paths (git grep reads the work-tree files)
    SbxBuf ob; ob.cap = g->out->cap > g->out->n ? g->out->cap - g->out->n : 0; ob.p = (uint8_t *)gal(g, ob.cap + 1); ob.n = 0; ob.trunc = 0;
    if (!ob.p) return 128;
    SbxIO gio{(const uint8_t *)"", 0, &ob, g->err, 0};
    int st = bi_grep(g->S, ng, gv, &gio, false);
    if (st == SBX_UNSUPPORTED) return gunavail(g, "grep (pattern form)");
    if (count) {
        // git grep -c lists only files with matches
        uint32_t i = 0;
        while (i < ob.n) {
            uint32_t e = i; while (e < ob.n && ob.p[e] != '\n') e++;
            if (!(e - i >= 2 && ob.p[e - 1] == '0' && ob.p[e - 2] == ':')) { sb_put(g->out, ob.p + i, e - i); sb_c(g->out, '\n'); }
            i = e + 1;
        }
    } else sb_put(g->out, ob.p, ob.n);
    if (ob.trunc) g->out->trunc = 1;
    return st > 1 ? 2 : st;
}
SBX_HD static SBX_NOINLINE int gcmd_clean(G *g, int argc, SbxArg *av) {
    bool dry = false, force = false, dirs = false, quiet = false, nox = false, onlyx = false;
    SbxArg *spec = (SbxArg *)gal(g, sizeof(SbxArg) * (argc + 1)); int nspec = 0;
    if (!spec) return 128;
    bool dd = false;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!dd && gis(a, "--")) { dd = true; continue; }
        if (!dd && a.n > 1 && a.p[0] == '-') {
            if (gis(a, "--dry-run")) { dry = true; continue; }
            if (gis(a, "--force")) { force = true; continue; }
            if (gis(a, "--quiet")) { quiet = true; continue; }
            bool ok = a.p[1] != '-';
            for (uint32_t k = 1; ok && k < a.n; k++) {
                char c = (char)a.p[k];
                if (c == 'n') dry = true; else if (c == 'f') force = true; else if (c == 'd') dirs = true; else if (c == 'q') quiet = true;
                else if (c == 'x') nox = true; else if (c == 'X') onlyx = true; else ok = false;
            }
            if (!ok) return gunavail(g, "clean", &a);
            continue;
        }
        spec[nspec++] = a;
    }
    if (!force && !dry) { gfatal(g, "clean.requireForce is true and -f not given: refusing to clean"); return 128; }
    GSpecs ps{0, 0};
    if (nspec && !gspecs_build(g, nspec, spec, &ps)) return 128;
    if (!gidx_load(g)) return 128;
    GIgnSet ign{0, 0, 0, false}, none{0, 0, 0, true};
    GUnt *u; int nu;
    if (!guntracked(g, nox || onlyx ? &none : &ign, nspec ? &ps : 0, 1, &u, &nu)) return 128;
    if (dirs) {
        // -d: untracked directories holding no files at all (empty, or only empty directories) go too
        uint32_t skip = g->nwt ? g->nwt + 1 : 0;
        int cap = nu + 16; for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, g->wt, g->nwt, false)) cap++;
        GUnt *u2 = (GUnt *)gal(g, sizeof(GUnt) * cap); int n2 = 0;
        if (!u2) return 128;
        for (int k = 0; k < nu; k++) u2[n2++] = u[k];
        for (uint32_t k = 0; k < g->V->n_ino; k++) {
            if (!sbx_vfs_under(g->V, (int)k, g->wt, g->nwt, false)) continue;
            const SbxInode &I = g->V->ino[k];
            if (!(I.flags & SBX_I_DIR)) continue;
            const uint8_t *p = g->V->paths + I.path_off; uint32_t pn = I.path_len;
            const uint8_t *rp = p + skip; uint32_t rn = pn - skip;
            if ((rn >= 4 && sbx_eq(rp, 4, (const uint8_t *)".git", 4) && (rn == 4 || rp[4] == '/'))) continue;
            bool hasfile = false;
            for (uint32_t j = 0; j < g->V->n_ino && !hasfile; j++) if (sbx_vfs_under(g->V, (int)j, p, pn, false) && !(g->V->ino[j].flags & SBX_I_DIR)) hasfile = true;
            if (hasfile || gidx_has_under(g, rp, rn)) continue;
            // only the outermost such directory (its parent has files or tracked entries, or is the top)
            uint32_t pb = rn; while (pb > 0 && rp[pb - 1] != '/') pb--;
            bool outer = true;
            if (pb > 0) {
                const uint8_t *pp = p; uint32_t ppn = skip + pb - 1; bool pfile = false;
                for (uint32_t j = 0; j < g->V->n_ino && !pfile; j++) if (sbx_vfs_under(g->V, (int)j, pp, ppn, false) && !(g->V->ino[j].flags & SBX_I_DIR)) pfile = true;
                outer = pfile || gidx_has_under(g, rp, pb - 1);
            }
            if (!outer || (nspec && !gspec_match(g, &ps, rp, rn))) continue;
            uint8_t *q = (uint8_t *)gal(g, rn + 1); if (!q) return 128;
            gcpy(q, rp, rn); q[rn] = '/';
            u2[n2++] = GUnt{q, rn + 1};
        }
        // keep the listing sorted
        for (int x = 1; x < n2; x++) { GUnt t = u2[x]; int y = x - 1; while (y >= 0 && sbx_cmp(u2[y].p, u2[y].n, t.p, t.n) > 0) { u2[y + 1] = u2[y]; y--; } u2[y + 1] = t; }
        u = u2; nu = n2;
    }
    for (int k = 0; k < nu; k++) {
        GStr p{u[k].p, u[k].n};
        bool isdir = p.n && p.p[p.n - 1] == '/';
        if (isdir && !dirs) continue;
        if (g->npfx && !(p.n > g->npfx && sbx_eq(p.p, g->npfx, g->pfx, g->npfx))) continue;
        if (onlyx && !gignored(g, &ign, p.p, isdir ? p.n - 1 : p.n, isdir)) continue;
        if (!quiet || dry) { sb_s(g->out, dry ? "Would remove " : "Removing "); grelpath(g, g->out, p.p, p.n, true); sb_c(g->out, '\n'); }
        if (dry) continue;
        GStr w = gwpath(g, p.p, isdir ? p.n - 1 : p.n);
        if (isdir) {
            for (uint32_t ii = 0; ii < g->V->n_ino; ii++) if (sbx_vfs_under(g->V, (int)ii, w.p, w.n, false)) sbx_vfs_unlink(g->V, (int)ii);
            int di = gv_lookup(g, w); if (di >= 0) sbx_vfs_unlink(g->V, di);
        } else gv_unlink(g, w);
    }
    return 0;
}

// ------------------------------------------------------------------ merge (fast-forward only), check-ignore, describe, remote, init
SBX_HD static SBX_NOINLINE int gcmd_merge(G *g, int argc, SbxArg *av) {
    bool ff_only = false, no_ff = false, quiet = false, no_stat = false; SbxArg *rev = 0;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "--ff-only")) ff_only = true;
        else if (gis(a, "--no-ff")) no_ff = true;
        else if (gis(a, "--ff")) {}
        else if (gis(a, "-q") || gis(a, "--quiet")) quiet = true;
        else if (gis(a, "-n") || gis(a, "--no-stat")) no_stat = true;
        else if (gis(a, "--stat") || gis(a, "--no-edit") || gis(a, "--progress")) {}
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "merge", &a);
        else { if (rev) return gunavail(g, "merge (octopus)"); rev = &av[i]; }
    }
    if (!rev) { sb_s(g->err, "fatal: No remote for the current branch.\n"); return 128; }
    uint8_t target[20];
    if (!grev(g, rev->p, rev->n, target) || !gpeel(g, target, GOBJ_COMMIT)) { sb_s(g->err, "merge: "); sb_put(g->err, rev->p, rev->n); sb_s(g->err, " - not something we can merge\n"); return 1; }
    uint8_t head[20]; GStr br; bool det;
    if (!ghead(g, head, &br, &det)) return gunavail(g, "merge into an unborn branch");
    gwrite_orig_head(g, head);
    if (gis_ancestor(g, target, head)) { if (!quiet) sb_s(g->out, "Already up to date.\n"); return 0; }
    if (!gis_ancestor(g, head, target) || no_ff) {
        if (ff_only) { sb_s(g->err, "fatal: Not possible to fast-forward, aborting.\n"); return 128; }
        return gunavail(g, "merge (non-fast-forward)");
    }
    uint8_t ta[20], tb[20];
    if (!gcommit_tree_of(g, head, ta) || !gcommit_tree_of(g, target, tb)) return 128;
    if (!quiet) { sb_s(g->out, "Updating "); gabbrev(g, g->out, head); sb_s(g->out, ".."); gabbrev(g, g->out, target); sb_c(g->out, '\n'); }
    if (!gswitch_trees(g, ta, tb, false, "merge")) return 1;
    if (!gidx_write(g)) return 128;
    GB m; gb_init(&m, g, 64 + rev->n); gb_s(&m, "merge "); gb_put(&m, rev->p, rev->n); gb_s(&m, ": Fast-forward");
    if (!gupdate_head(g, target, GStr{m.p, m.n})) return 128;
    if (quiet) return 0;
    sb_s(g->out, "Fast-forward\n");
    if (no_stat) return 0;
    GitEnt *a, *b; int na, nb; GQ q{0, 0, 0};
    if (!gflatten_tree(g, ta, &a, &na) || !gflatten_tree(g, tb, &b, &nb) || !gdiff_lists(g, a, na, b, nb, &q, 0) || !gdetect_renames(g, &q)) return 128;
    GDiffOpt d; gdiffopt_init(&d); d.stat = true; d.summary = true;
    return gemit_queue(g, &q, &d, g->out) ? 0 : 128;
}
SBX_HD static SBX_NOINLINE int gcmd_check_ignore(G *g, int argc, SbxArg *av) {
    bool verbose = false, quiet = false, nonmatch = false, no_index = false;
    GIgnSet ign{0, 0, 0, false};
    int found = 0, n = 0;
    if (!gidx_load(g)) return 128;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "-v") || gis(a, "--verbose")) { verbose = true; continue; }
        if (gis(a, "-q") || gis(a, "--quiet")) { quiet = true; continue; }
        if (gis(a, "-n") || gis(a, "--non-matching")) { nonmatch = true; continue; }
        if (gis(a, "--no-index")) { no_index = true; continue; }
        if (gis(a, "--")) continue;
        if (a.n > 1 && a.p[0] == '-') return gunavail(g, "check-ignore", &a);
        n++;
        GStr rp;
        if (!grepo_path(g, a.p, a.n, &rp)) { sb_s(g->err, "fatal: "); sb_put(g->err, a.p, a.n); sb_s(g->err, ": '"); sb_put(g->err, a.p, a.n); sb_s(g->err, "' is outside repository\n"); return 128; }
        if (!no_index && gidx_pos(g, rp.p, rp.n) >= 0) { if (nonmatch && verbose) { sb_s(g->out, "::\t"); sb_put(g->out, a.p, a.n); sb_c(g->out, '\n'); } continue; }
        bool isdir = (a.n && a.p[a.n - 1] == '/') || gv_isdir(g, gwpath(g, rp.p, rp.n));
        gign_load(g, &ign);
        // find the deciding rule
        int rule = -1; bool excl = false;
        for (uint32_t k = 0; k <= rp.n && rule < 0; k++) {
            if (k < rp.n && rp.p[k] != '/') continue;
            bool last = k == rp.n;
            uint32_t pn = k;
            uint32_t bs = pn; while (bs > 0 && rp.p[bs - 1] != '/') bs--;
            for (int j = ign.n - 1; j >= 0; j--) {
                const GIgn &r = ign.r[j];
                if (r.dironly && !(last ? isdir : true)) continue;
                if (r.nbase) { if (pn <= r.nbase || !sbx_eq(rp.p, r.nbase, r.base, r.nbase)) continue; }
                bool m = r.noslash ? gwildmatch(r.pat, r.n, rp.p + bs, pn - bs, 0, &g->work) : gwildmatch(r.pat, r.n, rp.p + r.nbase, pn - r.nbase, GWM_PATHNAME, &g->work);
                if (m) { if (!last && r.neg) break; if (!last && !r.neg) { rule = j; excl = true; } if (last) { rule = j; excl = !r.neg; } break; }
            }
        }
        if (rule >= 0 && (excl || verbose)) {
            if (excl) found++;
            if (quiet) continue;
            if (verbose) {
                const GIgn &r = ign.r[rule];
                if (r.src.n) grelpath(g, g->out, r.src.p, r.src.n, true); sb_c(g->out, ':'); sb_u(g->out, r.line); sb_c(g->out, ':');
                sb_put(g->out, r.raw, r.nraw); sb_c(g->out, '\t');
            }
            if (excl || verbose) { sb_put(g->out, a.p, a.n); sb_c(g->out, '\n'); }
        } else if (nonmatch && verbose && !quiet) { sb_s(g->out, "::\t"); sb_put(g->out, a.p, a.n); sb_c(g->out, '\n'); }
    }
    if (!n) { gfatal(g, "no path specified"); return 128; }
    return found ? 0 : 1;
}
SBX_HD static SBX_NOINLINE int gcmd_describe(G *g, int argc, SbxArg *av) {
    bool tags = false, always = false, longf = false; int abbrev = -1; const SbxArg *rev = 0;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "--tags")) tags = true;
        else if (gis(a, "--always")) always = true;
        else if (gis(a, "--long")) longf = true;
        else if (gargpre(a, "--abbrev=")) { long v = 0; SbxArg x{a.p + 9, a.n - 9}; sh_num(x, &v); abbrev = (int)v; }
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "describe", &a);
        else rev = &av[i];
    }
    uint8_t start[20];
    if (rev) { if (!grev(g, rev->p, rev->n, start) || !gpeel(g, start, GOBJ_COMMIT)) { sb_s(g->err, "fatal: Not a valid object name "); sb_put(g->err, rev->p, rev->n); sb_c(g->err, '\n'); return 128; } }
    else if (!gresolve_ref(g, gs("HEAD"), start)) { gfatal(g, "No names found, cannot describe anything."); return 128; }
    GitRef *t; int nt = glist_refs(g, "refs/tags/", &t);
    // candidate tags: annotated always, lightweight with --tags
    uint8_t (*tc)[20] = (uint8_t (*)[20])gal(g, 20ull * (nt + 1)); uint8_t *ann = (uint8_t *)gal(g, nt + 1);
    if (!tc || !ann) return 128;
    for (int k = 0; k < nt; k++) { GitObj o; gcpy(tc[k], t[k].sha, 20); ann[k] = gread_obj(g, t[k].sha, &o) && o.type == GOBJ_TAG; if (!gpeel(g, tc[k], GOBJ_COMMIT)) ann[k] = 2; }
    uint8_t (*l)[20]; uint8_t inc[1][20]; gcpy(inc[0], start, 20);
    int n = gwalk(g, inc, 1, 0, 0, false, -1, &l, 0);
    for (int d = 0; d < n; d++) {
        int best = -1;
        for (int k = 0; k < nt; k++) {
            if (ann[k] == 2 || (!ann[k] && !tags) || !gsheq(tc[k], l[d])) continue;
            if (best < 0 || (ann[k] && !ann[best])) best = k;
        }
        if (best < 0) continue;
        GStr nm = gshort_ref(t[best].name);
        sb_gs(g->out, nm);
        if (d || longf) { sb_c(g->out, '-'); sb_u(g->out, (uint64_t)d); sb_s(g->out, "-g"); int al = gabbrev_len(g, start); if (abbrev > al) al = abbrev; ghex(g->out, start, al); }
        sb_c(g->out, '\n');
        return 0;
    }
    if (always) { gabbrev(g, g->out, start); sb_c(g->out, '\n'); return 0; }
    if (nt == 0 || !tags) { sb_s(g->err, nt ? "fatal: No annotated tags can describe '" : "fatal: No names found, cannot describe anything.\n"); if (nt) { ghex(g->err, start); sb_s(g->err, "'.\nHowever, there were unannotated tags: try --tags.\n"); } return 128; }
    sb_s(g->err, "fatal: No tags can describe '"); ghex(g->err, start); sb_s(g->err, "'.\nTry --always, or create some tags.\n");
    return 128;
}
SBX_HD static SBX_NOINLINE int gcmd_remote(G *g, int argc, SbxArg *av) {
    gcfg_load(g);
    SbxBuf *o = g->out;
    bool verbose = false; int i = 0;
    while (i < argc && (gis(av[i], "-v") || gis(av[i], "--verbose"))) { verbose = true; i++; }
    if (i >= argc) {
        // names of remotes in order of appearance, unique
        for (int k = 0; k < g->ncfg; k++) {
            const GitCfgE &e = g->cfg[k];
            if (!gieq(e.sec.p, e.sec.n, (const uint8_t *)"remote", 6) || !e.sub.n || !gieq(e.key.p, e.key.n, (const uint8_t *)"url", 3)) continue;
            bool dup = false; for (int j = 0; j < k; j++) { const GitCfgE &x = g->cfg[j]; if (gieq(x.sec.p, x.sec.n, (const uint8_t *)"remote", 6) && sbx_eq(x.sub.p, x.sub.n, e.sub.p, e.sub.n) && gieq(x.key.p, x.key.n, (const uint8_t *)"url", 3)) dup = true; }
            if (dup && !verbose) continue;
            if (verbose) { sb_gs(o, e.sub); sb_c(o, '\t'); sb_gs(o, e.val); sb_s(o, " (fetch)\n"); sb_gs(o, e.sub); sb_c(o, '\t'); sb_gs(o, e.val); sb_s(o, " (push)\n"); }
            else { sb_gs(o, e.sub); sb_c(o, '\n'); }
        }
        return 0;
    }
    const SbxArg &s = av[i];
    if (gis(s, "add") && i + 2 < argc) {
        GStr name{av[i + 1].p, av[i + 1].n}, url{av[i + 2].p, av[i + 2].n};
        GB k; gb_init(&k, g, name.n + 16);
        gb_s(&k, "remote."); gb_put(&k, name.p, name.n); gb_s(&k, ".url");
        for (int j = 0; j < g->ncfg; j++) { const GitCfgE &e = g->cfg[j]; if (gieq(e.sec.p, e.sec.n, (const uint8_t *)"remote", 6) && sbx_eq(e.sub.p, e.sub.n, name.p, name.n)) { sb_s(g->err, "error: remote "); sb_gs(g->err, name); sb_s(g->err, " already exists.\n"); return 3; } }
        GStr file = gpath(g, "config");
        if (!gcfg_write(g, file, GStr{k.p, k.n}, &url, false, false)) return 128;
        GB f; gb_init(&f, g, 2 * name.n + 40); gb_s(&f, "+refs/heads/*:refs/remotes/"); gb_put(&f, name.p, name.n); gb_s(&f, "/*");
        GB k2; gb_init(&k2, g, name.n + 16); gb_s(&k2, "remote."); gb_put(&k2, name.p, name.n); gb_s(&k2, ".fetch");
        GStr fv{f.p, f.n};
        return gcfg_write(g, file, GStr{k2.p, k2.n}, &fv, false, false) ? 0 : 128;
    }
    if (gis(s, "get-url") && i + 1 < argc) {
        GB k; gb_init(&k, g, av[i + 1].n + 16); gb_s(&k, "remote."); gb_put(&k, av[i + 1].p, av[i + 1].n); gb_s(&k, ".url"); gb_c(&k, 0);
        const GitCfgE *e = gcfg_get(g, (const char *)k.p);
        if (!e) { sb_s(g->err, "error: No such remote '"); sb_put(g->err, av[i + 1].p, av[i + 1].n); sb_s(g->err, "'\n"); return 2; }
        sb_gs(o, e->val); sb_c(o, '\n'); return 0;
    }
    if ((gis(s, "remove") || gis(s, "rm")) && i + 1 < argc) return gunavail(g, "remote remove");
    return gunavail(g, "remote", &s);
}
SBX_HD static SBX_NOINLINE int gcmd_init(G *g, int argc, SbxArg *av) {
    bool quiet = false; GStr branch{0, 0}; const SbxArg *dir = 0;
    for (int i = 0; i < argc; i++) {
        const SbxArg &a = av[i];
        if (gis(a, "-q") || gis(a, "--quiet")) quiet = true;
        else if (gis(a, "-b") || gis(a, "--initial-branch")) { if (i + 1 >= argc) return 129; branch = GStr{av[i + 1].p, av[i + 1].n}; i++; }
        else if (gargpre(a, "--initial-branch=")) branch = GStr{a.p + 17, a.n - 17};
        else if (gargpre(a, "-b") && a.n > 2) branch = GStr{a.p + 2, a.n - 2};
        else if (gis(a, "--bare") || gargpre(a, "--template") || gargpre(a, "--separate-git-dir") || gargpre(a, "--shared") || gargpre(a, "--object-format")) return gunavail(g, "init", &a);
        else if (a.n > 1 && a.p[0] == '-') return gunavail(g, "init", &a);
        else dir = &av[i];
    }
    uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX); if (!rel) return 128;
    int r;
    if (dir) r = sbx_path_norm(g->S->cwd, g->S->ncwd, dir->p, dir->n, rel);
    else { r = (int)g->S->ncwd; gcpy(rel, g->S->cwd, g->S->ncwd); if (r && rel[0] == SBX_ROOTDIR_MARK) r = -1; }
    if (r < 0) return gunavail(g, "init outside the workspace");
    g->wt = rel; g->nwt = (uint32_t)r;
    uint8_t *gd = (uint8_t *)gal(g, (uint32_t)r + 6); if (!gd) return 128;
    gcpy(gd, rel, (uint32_t)r); uint32_t o = (uint32_t)r; if (o) gd[o++] = '/'; gcpy(gd + o, (const uint8_t *)".git", 4); o += 4;
    g->gd = gd; g->ngd = o;
    if (g->nwt) gv_ensure_dir(g, GStr{g->wt, g->nwt});
    bool exists = gv_lookup(g, gpath(g, "HEAD")) >= 0;
    gcfg_load(g);
    if (!exists) {
        const GitCfgE *db = gcfg_get(g, "init.defaultBranch");
        GStr b = branch.p ? branch : db ? db->val : gs("master");
        if (!gvalid_branch_name(b)) { sb_s(g->err, "fatal: invalid initial branch name: '"); sb_gs(g->err, b); sb_s(g->err, "'\n"); return 128; }
        GB h; gb_init(&h, g, b.n + 20); gb_s(&h, "ref: refs/heads/"); gb_put(&h, b.p, b.n); gb_c(&h, '\n');
        static const char *cfgtxt = "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tlogallrefupdates = true\n";
        static const char *desc = "Unnamed repository; edit this file 'description' to name the repository.\n";
        static const char *excl = "# git ls-files --others --exclude-from=.git/info/exclude\n# Lines that start with '#' are comments.\n# For a project mostly in C, the following would be a good set of\n# exclude patterns (uncomment them if you want to use them):\n# *.[oa]\n# *~\n";
        if (!gv_write(g, gpath(g, "HEAD"), h.p, h.n) || !gv_write(g, gpath(g, "config"), (const uint8_t *)cfgtxt, sbx_strlen(cfgtxt)) ||
            !gv_write(g, gpath(g, "description"), (const uint8_t *)desc, sbx_strlen(desc)) || !gv_write(g, gpath(g, "info/exclude"), (const uint8_t *)excl, sbx_strlen(excl))) return 128;
        gv_ensure_dir(g, gpath(g, "objects/info")); gv_ensure_dir(g, gpath(g, "objects/pack"));
        gv_ensure_dir(g, gpath(g, "refs/heads")); gv_ensure_dir(g, gpath(g, "refs/tags")); gv_ensure_dir(g, gpath(g, "hooks")); gv_ensure_dir(g, gpath(g, "branches"));
        if (!branch.p && !db && !quiet) {
            sb_s(g->err, "hint: Using 'master' as the name for the initial branch. This default branch name\nhint: is subject to change. To configure the initial branch name to use in all\n"
                         "hint: of your new repositories, which will suppress this warning, call:\nhint:\nhint: \tgit config --global init.defaultBranch <name>\nhint:\n"
                         "hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and\nhint: 'development'. The just-created branch can be renamed via this command:\n"
                         "hint:\nhint: \tgit branch -m <name>\nhint:\nhint: Disable this message with \"git config set advice.defaultBranchName false\"\n");
        }
    } else if (branch.p) {
        sb_s(g->err, "warning: re-init: ignored --initial-branch="); sb_gs(g->err, branch); sb_c(g->err, '\n');
    }
    if (!quiet) {
        sb_s(g->out, exists ? "Reinitialized existing Git repository in " : "Initialized empty Git repository in ");
        sb_relpath(g->out, g->gd, g->ngd); sb_s(g->out, "/\n");
    }
    return 0;
}

// ------------------------------------------------------------------ the git program
// "git diff" outside a repository: git's --no-index usage
SBX_HD static inline const char *g_diff_noindex_usage() { return
"usage: git diff --no-index [<options>] <path> <path>\n\nDiff output format options\n    -p, --patch           generate patch\n    -s, --no-patch        suppress diff output\n"
"    -u                    generate patch\n    -U, --unified[=<n>]   generate diffs with <n> lines context\n    -W, --[no-]function-context\n                          generate diffs with <n> lines context\n"
"    --raw                 generate the diff in raw format\n    --patch-with-raw      synonym for '-p --raw'\n    --patch-with-stat     synonym for '-p --stat'\n"
"    --numstat             machine friendly --stat\n    --shortstat           output only the last line of --stat\n    -X, --dirstat[=<param1>,<param2>...]\n"
"                          output the distribution of relative amount of changes for each sub-directory\n    --cumulative          synonym for --dirstat=cumulative\n"
"    --dirstat-by-file[=<param1>,<param2>...]\n                          synonym for --dirstat=files,<param1>,<param2>...\n"
"    --check               warn if changes introduce conflict markers or whitespace errors\n    --summary             condensed summary such as creations, renames and mode changes\n"
"    --name-only           show only names of changed files\n    --name-status         show only names and status of changed files\n"
"    --stat[=<width>[,<name-width>[,<count>]]]\n                          generate diffstat\n    --stat-width <width>  generate diffstat with a given width\n"
"    --stat-name-width <width>\n                          generate diffstat with a given name width\n    --stat-graph-width <width>\n                          generate diffstat with a given graph width\n"
"    --stat-count <count>  generate diffstat with limited lines\n    --[no-]compact-summary\n                          generate compact summary in diffstat\n"
"    --binary              output a binary diff that can be applied\n    --[no-]full-index     show full pre- and post-image object names on the \"index\" lines\n"
"    --[no-]color[=<when>] show colored diff\n    --ws-error-highlight <kind>\n                          highlight whitespace errors in the 'context', 'old' or 'new' lines in the diff\n"
"    -z                    do not munge pathnames and use NULs as output field terminators in --raw or --numstat\n    --[no-]abbrev[=<n>]   use <n> digits to display object names\n"
"    --src-prefix <prefix> show the given source prefix instead of \"a/\"\n    --dst-prefix <prefix> show the given destination prefix instead of \"b/\"\n"
"    --line-prefix <prefix>\n                          prepend an additional prefix to every line of output\n    --no-prefix           do not show any source or destination prefix\n"
"    --default-prefix      use default prefixes a/ and b/\n    --inter-hunk-context <n>\n                          show context between diff hunks up to the specified number of lines\n"
"    --output-indicator-new <char>\n                          specify the character to indicate a new line instead of '+'\n"
"    --output-indicator-old <char>\n                          specify the character to indicate an old line instead of '-'\n"
"    --output-indicator-context <char>\n                          specify the character to indicate a context instead of ' '\n\n"
"Diff rename options\n    -B, --break-rewrites[=<n>[/<m>]]\n                          break complete rewrite changes into pairs of delete and create\n"
"    -M, --find-renames[=<n>]\n                          detect renames\n    -D, --irreversible-delete\n                          omit the preimage for deletes\n"
"    -C, --find-copies[=<n>]\n                          detect copies\n    --[no-]find-copies-harder\n                          use unmodified files as source to find copies\n"
"    --no-renames          disable rename detection\n    --[no-]rename-empty   use empty blobs as rename source\n    --[no-]follow         continue listing the history of a file beyond renames\n"
"    -l <n>                prevent rename/copy detection if the number of rename/copy targets exceeds given limit\n\n"
"Diff algorithm options\n    --minimal             produce the smallest possible diff\n    -w, --ignore-all-space\n                          ignore whitespace when comparing lines\n"
"    -b, --ignore-space-change\n                          ignore changes in amount of whitespace\n    --ignore-space-at-eol ignore changes in whitespace at EOL\n"
"    --ignore-cr-at-eol    ignore carrier-return at the end of line\n    --ignore-blank-lines  ignore changes whose lines are all blank\n"
"    -I, --[no-]ignore-matching-lines <regex>\n                          ignore changes whose all lines match <regex>\n"
"    --[no-]indent-heuristic\n                          heuristic to shift diff hunk boundaries for easy reading\n    --patience            generate diff using the \"patience diff\" algorithm\n"
"    --histogram           generate diff using the \"histogram diff\" algorithm\n    --diff-algorithm <algorithm>\n                          choose a diff algorithm\n"
"    --anchored <text>     generate diff using the \"anchored diff\" algorithm\n    --word-diff[=<mode>]  show word diff, using <mode> to delimit changed words\n"
"    --word-diff-regex <regex>\n                          use <regex> to decide what a word is\n    --color-words[=<regex>]\n                          equivalent to --word-diff=color --word-diff-regex=<regex>\n"
"    --[no-]color-moved[=<mode>]\n                          moved lines of code are colored differently\n    --[no-]color-moved-ws <mode>\n                          how white spaces are ignored in --color-moved\n\n"
"Other diff options\n    --[no-]relative[=<prefix>]\n                          when run from subdir, exclude changes outside and show relative paths\n"
"    -a, --[no-]text       treat all files as text\n    -R                    swap two inputs, reverse the diff\n    --[no-]exit-code      exit with 1 if there were differences, 0 otherwise\n"
"    --[no-]quiet          disable all output of the program\n    --[no-]ext-diff       allow an external diff helper to be executed\n"
"    --[no-]textconv       run external text conversion filters when comparing binary files\n    --ignore-submodules[=<when>]\n                          ignore changes to submodules in the diff generation\n"
"    --submodule[=<format>]\n                          specify how differences in submodules are shown\n    --ita-invisible-in-index\n                          hide 'git add -N' entries from the index\n"
"    --ita-visible-in-index\n                          treat 'git add -N' entries as real in the index\n    -S <string>           look for differences that change the number of occurrences of the specified string\n"
"    -G <regex>            look for differences that change the number of occurrences of the specified regex\n    --pickaxe-all         show all changes in the changeset with -S or -G\n"
"    --pickaxe-regex       treat <string> in -S as extended POSIX regular expression\n    -O <file>             control the order in which files appear in the output\n"
"    --rotate-to <path>    show the change in the specified path first\n    --skip-to <path>      skip the output to the specified path\n"
"    --find-object <object-id>\n                          look for differences that change the number of occurrences of the specified object\n"
"    --diff-filter [(A|C|D|M|R|T|U|X|B)...[*]]\n                          select files by diff type\n    --output <file>       output to a specific file\n\n"; }

// "git: 'x' is not a git command" + git's similar-command suggestion (help.c help_unknown_cmd): the command list is the
// jail's git 2.50 exec-path (executables) plus git-lfs from PATH; common commands get the prefix bonus.
SBX_HD static inline const char *g_cmd_names() { return "add am annotate apply archive backfill bisect blame branch bugreport bundle cat-file check-attr check-ignore check-mailmap check-ref-format checkout checkout--worker checkout-index cherry cherry-pick clean clone column commit commit-graph commit-tree config count-objects credential credential-cache credential-cache--daemon credential-store daemon describe diagnose diff diff-files diff-index diff-pairs diff-tree difftool difftool--helper fast-export fast-import fetch fetch-pack filter-branch fmt-merge-msg for-each-ref for-each-repo format-patch fsck fsck-objects fsmonitor--daemon gc get-tar-commit-id grep hash-object help hook http-backend http-fetch http-push imap-send index-pack init init-db instaweb interpret-trailers lfs log ls-files ls-remote ls-tree mailinfo mailsplit maintenance merge merge-base merge-file merge-index merge-octopus merge-one-file merge-ours merge-recursive merge-resolve merge-subtree merge-tree mergetool mktag mktree multi-pack-index mv name-rev notes pack-objects pack-redundant pack-refs patch-id prune prune-packed pull push quiltimport range-diff read-tree rebase receive-pack reflog refs remote remote-ext remote-fd remote-ftp remote-ftps remote-http remote-https repack replace replay request-pull rerere reset restore rev-list rev-parse revert rm send-pack sh-i18n--envsubst shell shortlog show show-branch show-index show-ref sparse-checkout stage stash status stripspace submodule submodule--helper subtree switch symbolic-ref tag unpack-file unpack-objects update-index update-ref update-server-info upload-archive upload-pack var verify-commit verify-pack verify-tag version web--browse whatchanged worktree write-tree"; }
SBX_HD static SBX_NOINLINE int glevenshtein(G *g, const uint8_t *s1, int l1, const uint8_t *s2, int l2, int w, int s, int a, int d) {
    int *r0 = (int *)gal(g, 4ull * (l2 + 1)), *r1 = (int *)gal(g, 4ull * (l2 + 1)), *r2 = (int *)gal(g, 4ull * (l2 + 1));
    if (!r0 || !r1 || !r2) return 1 << 20;
    for (int j = 0; j <= l2; j++) r1[j] = j * a;
    for (int i = 0; i < l1; i++) {
        r2[0] = (i + 1) * d;
        for (int j = 0; j < l2; j++) {
            r2[j + 1] = r1[j] + s * (s1[i] != s2[j]);
            if (i > 0 && j > 0 && s1[i - 1] == s2[j] && s1[i] == s2[j - 1] && r2[j + 1] > r0[j - 1] + w) r2[j + 1] = r0[j - 1] + w;
            if (r2[j + 1] > r1[j + 1] + d) r2[j + 1] = r1[j + 1] + d;
            if (r2[j + 1] > r2[j] + a) r2[j + 1] = r2[j] + a;
        }
        int *t = r0; r0 = r1; r1 = r2; r2 = t;
    }
    return r1[l2];
}
SBX_HD static SBX_NOINLINE void gunknown_cmd(G *g, const SbxArg &cmd) {
    static const char *common[] = {"add", "bisect", "branch", "clone", "commit", "diff", "fetch", "grep", "init", "log", "merge", "mv", "pull",
                                   "push", "rebase", "reset", "restore", "rm", "show", "status", "switch", "tag"};
    const char *all = g_cmd_names();
    struct C { const char *p; int n, len; };
    C *c = (C *)gal(g, sizeof(C) * 256); int nc = 0;
    if (!c) return;
    for (int i = 0; all[i];) { int e = i; while (all[e] && all[e] != ' ') e++; if (nc < 256) c[nc++] = C{all + i, e - i, 0}; i = all[e] ? e + 1 : e; }
    for (int k = 0; k < nc; k++) {
        bool com = false;
        for (unsigned j = 0; j < sizeof(common) / sizeof(common[0]); j++) if (sbx_eqs((const uint8_t *)c[k].p, (uint32_t)c[k].n, common[j])) com = true;
        if (com && (uint32_t)c[k].n >= cmd.n && sbx_eq((const uint8_t *)c[k].p, cmd.n, cmd.p, cmd.n)) { c[k].len = 0; continue; }
        c[k].len = glevenshtein(g, cmd.p, (int)cmd.n, (const uint8_t *)c[k].p, c[k].n, 0, 2, 1, 3) + 1;
    }
    // sort by (len, name)
    for (int a = 1; a < nc; a++) { C t = c[a]; int b = a - 1; while (b >= 0 && (c[b].len > t.len || (c[b].len == t.len && sbx_cmp((const uint8_t *)c[b].p, (uint32_t)c[b].n, (const uint8_t *)t.p, (uint32_t)t.n) > 0))) { c[b + 1] = c[b]; b--; } c[b + 1] = t; }
    int n = 0; while (n < nc && !c[n].len) n++;
    int best;
    if (nc <= n) best = 8;
    else { best = c[n++].len; while (n < nc && best == c[n].len) n++; }
    sb_s(g->err, "git: '"); sb_put(g->err, cmd.p, cmd.n); sb_s(g->err, "' is not a git command. See 'git --help'.\n");
    if (best < 7) {
        sb_s(g->err, n == 1 ? "\nThe most similar command is\n" : "\nThe most similar commands are\n");
        for (int i = 0; i < n; i++) { sb_c(g->err, '\t'); sb_put(g->err, (const uint8_t *)c[i].p, (uint32_t)c[i].n); sb_c(g->err, '\n'); }
    }
}

// locate the repository: the nearest ancestor of the cwd with a .git directory (inside /workspace or /tmp)
SBX_HD static SBX_NOINLINE bool gdiscover(G *g, const uint8_t *cwd, uint32_t ncwd) {
    if (ncwd && cwd[0] == SBX_ROOTDIR_MARK) return false;
    uint32_t floor = 0;
    if (ncwd >= 4 && cwd[0] == SBX_TMP_MARK) floor = 4;
    if (ncwd >= 7 && cwd[0] == SBX_SKILL_MARK) floor = 7;
    uint8_t *buf = (uint8_t *)gal(g, ncwd + 8); if (!buf) return false;
    int32_t n = (int32_t)ncwd;
    for (;;) {
        gcpy(buf, cwd, (uint32_t)n); uint32_t o = (uint32_t)n; if (o) buf[o++] = '/'; gcpy(buf + o, (const uint8_t *)".git", 4); o += 4;
        int d = sbx_vfs_lookup(g->V, buf, o);
        if (d >= 0 && (g->V->ino[d].flags & SBX_I_DIR)) {
            // a git dir needs HEAD
            uint8_t *h = (uint8_t *)gal(g, o + 6); if (!h) return false;
            gcpy(h, buf, o); gcpy(h + o, (const uint8_t *)"/HEAD", 5);
            // git's is_git_directory: HEAD, objects/ and refs/
            uint8_t *ob = (uint8_t *)gal(g, o + 9); uint8_t *rf = (uint8_t *)gal(g, o + 6); if (!ob || !rf) return false;
            gcpy(ob, buf, o); gcpy(ob + o, (const uint8_t *)"/objects", 8); gcpy(rf, buf, o); gcpy(rf + o, (const uint8_t *)"/refs", 5);
            int io = sbx_vfs_lookup(g->V, ob, o + 8), ir = sbx_vfs_lookup(g->V, rf, o + 5);
            bool valid = io >= 0 && (g->V->ino[io].flags & SBX_I_DIR) && ir >= 0 && (g->V->ino[ir].flags & SBX_I_DIR);
            if (valid && sbx_vfs_lookup(g->V, h, o + 5) >= 0) {
                g->gd = gdup(g, buf, o); g->ngd = o;
                g->wt = gdup(g, cwd, (uint32_t)n); g->nwt = (uint32_t)n;
                uint32_t ps = (uint32_t)n == ncwd ? ncwd : (n ? (uint32_t)n + 1 : 0);
                uint32_t pl = ncwd - ps;
                g->pfx = (uint8_t *)gal(g, pl + 2); if (!g->pfx) return false;
                gcpy(g->pfx, cwd + ps, pl); g->npfx = pl; if (pl) g->pfx[g->npfx++] = '/';
                // inside the git dir itself: not a work tree
                if (pl >= 4 && sbx_eq(g->pfx, 4, (const uint8_t *)".git", 4) && (pl == 4 || g->pfx[4] == '/')) return false;
                return true;
            }
        }
        if (n <= (int32_t)floor) return false;
        while (n > (int32_t)floor && cwd[n - 1] != '/') n--;
        if (n > (int32_t)floor) n--;
        if (n < (int32_t)floor) n = (int32_t)floor;
        if (n == (int32_t)floor && floor == 0 && ncwd == 0) return false;
    }
}
SBX_HD static SBX_NOINLINE int gnot_repo(G *g, bool tmp) {
    sb_s(g->err, tmp ? "fatal: not a git repository (or any parent up to mount point /tmp)\nStopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n"
                     : "fatal: not a git repository (or any parent up to mount point /)\nStopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n");
    return 128;
}
SBX_HD SBX_EXT SBX_NOINLINE int bi_git(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SbxArena *A = S->C->A;
    uint64_t mark = A->n;
    G *g = (G *)sbx_alloc(A, sizeof(G));
    if (!g) { sb_s(io->err, "fatal: Out of memory, malloc failed\n"); A->oom = 0; return 128; }
    for (uint32_t k = 0; k < sizeof(G); k++) ((uint8_t *)g)[k] = 0;
    g->S = S; g->io = io; g->V = S->C->V; g->A = A; g->out = io->out; g->err = io->err;
    // 2>&1 into one pipe: git's stdout reaches it when git exits, after everything written to stderr
    SbxBuf *real_out = io->out; SbxBuf *held = 0;
    if (io->out == io->err && io->out->cap > io->out->n) {
        held = (SbxBuf *)sbx_alloc(A, sizeof(SbxBuf));
        uint32_t cap = io->out->cap - io->out->n;
        uint8_t *hp = held ? (uint8_t *)sbx_alloc(A, cap) : 0;
        if (held && hp) { held->p = hp; held->n = 0; held->cap = cap; held->trunc = 0; g->out = held; } else held = 0;
    }
    // global options
    int i = 1;
    uint8_t *cwd = S->cwd; uint32_t ncwd = S->ncwd;
    int novr = 0; GitCfgE *ovr = (GitCfgE *)gal(g, sizeof(GitCfgE) * (argc + 1));
    if (!ovr) return 128;
    while (i < argc && av[i].n && av[i].p[0] == '-') {
        const SbxArg &a = av[i];
        if (gis(a, "--version") || gis(a, "-v")) { sb_s(io->out, GIT_VERSION_TEXT); return 0; }
        if (gis(a, "-C") && i + 1 < argc) {
            uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX); if (!rel) return 128;
            int r = sbx_path_norm(cwd, ncwd, av[i + 1].p, av[i + 1].n, rel);
            if (r < 0) return gunavail(g, "-C outside the workspace");
            int d = r ? sbx_vfs_lookup(g->V, rel, (uint32_t)r) : 0;
            if (d < 0 || (r && !(g->V->ino[d].flags & SBX_I_DIR))) { sb_s(io->err, "fatal: cannot change to '"); sb_put(io->err, av[i + 1].p, av[i + 1].n); sb_s(io->err, "': No such file or directory\n"); return 128; }
            cwd = rel; ncwd = (uint32_t)r; i += 2; continue;
        }
        if (gis(a, "-c") && i + 1 < argc) {
            const SbxArg &kv = av[i + 1];
            uint32_t e = 0; while (e < kv.n && kv.p[e] != '=') e++;
            GStr sec, sub, key;
            if (!gcfg_split(GStr{kv.p, e}, &sec, &sub, &key)) { sb_s(io->err, "error: key does not contain a section: "); sb_put(io->err, kv.p, e); sb_s(io->err, "\nfatal: unable to parse command-line config\n"); return 128; }
            GitCfgE &c = ovr[novr++];
            c.sec = sec; c.sub = sub; c.key = key; c.scope = 3; c.noval = e >= kv.n;
            c.val = e < kv.n ? GStr{kv.p + e + 1, kv.n - e - 1} : gs("true");
            i += 2; continue;
        }
        if (gis(a, "--no-pager") || gis(a, "-P") || gis(a, "--no-optional-locks") || gis(a, "--no-replace-objects") || gis(a, "--literal-pathspecs") || gis(a, "--paginate") || gis(a, "-p")) { i++; continue; }
        if (gis(a, "--help") || gis(a, "-h")) return gunavail(g, "help");
        if (gargpre(a, "--git-dir") || gargpre(a, "--work-tree") || gargpre(a, "--namespace") || gis(a, "--bare") || gargpre(a, "--exec-path")) return gunavail(g, "", &a);
        sb_s(io->err, "unknown option: "); sb_put(io->err, a.p, a.n);
        sb_s(io->err, "\nusage: git [-v | --version] [-h | --help] [-C <path>] [-c <name>=<value>]\n           [--exec-path[=<path>]] [--html-path] [--man-path] [--info-path]\n"
                      "           [-p | --paginate | -P | --no-pager] [--no-replace-objects] [--no-lazy-fetch]\n           [--no-optional-locks] [--no-advice] [--bare] [--git-dir=<path>]\n"
                      "           [--work-tree=<path>] [--namespace=<name>] [--config-env=<name>=<envvar>]\n           <command> [<args>]\n");
        return 129;
    }
    g->ovr = ovr; g->novr = novr;
    if (i >= argc) {
        sb_s(io->out, "usage: git [-v | --version] [-h | --help] [-C <path>] [-c <name>=<value>]\n           [--exec-path[=<path>]] [--html-path] [--man-path] [--info-path]\n"
                      "           [-p | --paginate | -P | --no-pager] [--no-replace-objects] [--no-lazy-fetch]\n           [--no-optional-locks] [--no-advice] [--bare] [--git-dir=<path>]\n"
                      "           [--work-tree=<path>] [--namespace=<name>] [--config-env=<name>=<envvar>]\n           <command> [<args>]\n");
        return 1;
    }
    const SbxArg &sub = av[i];
    g->sub = sub.p; g->nsub = sub.n;
    int sargc = argc - i - 1; SbxArg *sav = av + i + 1;
    auto is = [&](const char *s) { return sbx_eqs(sub.p, sub.n, s); };
    if (is("version")) { sb_s(io->out, GIT_VERSION_TEXT); return 0; }
    // the network, and git programs this system does not have
    static const char *net[] = {"clone", "fetch", "pull", "push", "ls-remote", "submodule", "remote-https", "remote-http", "send-email", "request-pull", "fetch-pack", "send-pack", "archive", "bundle", "lfs", "svn", "p4", "daemon", "http-backend", "credential"};
    for (unsigned k = 0; k < sizeof(net) / sizeof(net[0]); k++) if (is(net[k])) return gunavail(g, net[k]);
    static const char *other[] = {"rebase", "cherry-pick", "revert", "bisect", "am", "apply", "format-patch", "blame", "annotate", "gc", "fsck", "prune", "repack",
        "worktree", "notes", "reflog", "filter-branch", "replace", "mergetool", "difftool", "gui", "gitk", "instaweb", "range-diff", "shortlog", "whatchanged", "citool",
        "sparse-checkout", "maintenance", "pack-objects", "index-pack", "unpack-objects", "update-index", "update-ref", "write-tree", "read-tree", "commit-tree", "symbolic-ref",
        "for-each-ref", "show-ref", "merge-base", "name-rev", "cherry", "count-objects", "verify-pack", "var", "help", "diff-tree", "diff-index", "diff-files", "show-branch",
        "stage", "mktree", "mktag", "rerere", "scalar", "verify-commit", "verify-tag", "interpret-trailers", "column", "check-attr", "check-ref-format", "hook", "init-db"};
    for (unsigned k = 0; k < sizeof(other) / sizeof(other[0]); k++) if (is(other[k])) return gunavail(g, other[k]);
    static const char *known[] = {"init", "add", "rm", "mv", "commit", "status", "diff", "log", "show", "rev-parse", "rev-list", "ls-files", "ls-tree", "cat-file", "hash-object",
        "checkout", "switch", "restore", "branch", "reset", "stash", "tag", "config", "merge", "check-ignore", "describe", "remote", "grep", "clean"};
    bool kn = false;
    for (unsigned k = 0; k < sizeof(known) / sizeof(known[0]); k++) if (is(known[k])) kn = true;
    if (!kn) {
        gunknown_cmd(g, sub);
        return 1;
    }
    int st;
    if (is("init")) { st = gcmd_init(g, sargc, sav); goto done; }
    g->found = gdiscover(g, cwd, ncwd);
    if (!g->found) {
        bool tmp = ncwd && cwd[0] == SBX_TMP_MARK;
        if (is("config")) {
            // config outside a repository: global only
            bool writes_local = false;
            for (int k = 0; k < sargc; k++) if (gis(sav[k], "--local")) writes_local = true;
            if (!writes_local) { st = gcmd_config(g, sargc, sav); goto done; }
        }
        if (is("hash-object")) { st = gcmd_hash_object(g, sargc, sav); goto done; }
        if (is("diff")) {
            bool noidx = false; for (int k = 0; k < sargc; k++) if (gis(sav[k], "--no-index")) noidx = true;
            if (noidx) { if (!gz_ready(g)) { st = 128; goto done; } st = gcmd_diff(g, sargc, sav); goto done; }
            sb_s(io->err, "warning: Not a git repository. Use --no-index to compare two paths outside a working tree\n");
            sb_s(io->err, g_diff_noindex_usage());
            st = 129; goto done;
        }
        st = gnot_repo(g, tmp); goto done;
    }
    // state that lives for the whole command: allocated now, below every scoped arena mark taken later
    // (gwrite_obj, gpack_read, the walk and the diff helpers release their scratch by resetting the arena)
    if (!gz_ready(g)) { st = 128; goto done; }
    g->zhead = (int32_t *)gal(g, 4u << GZ_HBITS); g->zprev = (int32_t *)gal(g, 4u * GZ_WIN);
    gload_packs(g);
    gcfg_load(g);
    gidx_load(g);      // errors (a corrupt index) are reported here once; commands then fail on it
    // commands write files: flush the shell's pending redirections first (the caller already did)
    if (is("status")) st = gcmd_status(g, sargc, sav);
    else if (is("add")) st = gcmd_add(g, sargc, sav);
    else if (is("rm")) st = gcmd_rm(g, sargc, sav);
    else if (is("mv")) st = gcmd_mv(g, sargc, sav);
    else if (is("commit")) st = gcmd_commit(g, sargc, sav);
    else if (is("diff")) st = gcmd_diff(g, sargc, sav);
    else if (is("log")) st = gcmd_log(g, sargc, sav, false);
    else if (is("show")) st = gcmd_log(g, sargc, sav, true);
    else if (is("rev-parse")) st = gcmd_rev_parse(g, sargc, sav);
    else if (is("rev-list")) st = gcmd_rev_list(g, sargc, sav);
    else if (is("ls-files")) st = gcmd_ls_files(g, sargc, sav);
    else if (is("ls-tree")) st = gcmd_ls_tree(g, sargc, sav);
    else if (is("cat-file")) st = gcmd_cat_file(g, sargc, sav);
    else if (is("hash-object")) st = gcmd_hash_object(g, sargc, sav);
    else if (is("checkout")) st = gcmd_checkout(g, sargc, sav, false);
    else if (is("switch")) st = gcmd_checkout(g, sargc, sav, true);
    else if (is("restore")) st = gcmd_restore(g, sargc, sav);
    else if (is("branch")) st = gcmd_branch(g, sargc, sav);
    else if (is("reset")) st = gcmd_reset(g, sargc, sav);
    else if (is("stash")) st = gcmd_stash(g, sargc, sav);
    else if (is("tag")) st = gcmd_tag(g, sargc, sav);
    else if (is("config")) st = gcmd_config(g, sargc, sav);
    else if (is("merge")) st = gcmd_merge(g, sargc, sav);
    else if (is("check-ignore")) st = gcmd_check_ignore(g, sargc, sav);
    else if (is("describe")) st = gcmd_describe(g, sargc, sav);
    else if (is("remote")) st = gcmd_remote(g, sargc, sav);
    else if (is("grep")) st = gcmd_grep(g, sargc, sav);
    else if (is("clean")) st = gcmd_clean(g, sargc, sav);
    else st = gunavail(g, "", &sub);
done:
    if (g->oom || A->oom) {
        // out of arena: never escalate (the GPU is all there is); report like git does
        A->oom = 0;
        sb_s(io->err, "fatal: Out of memory, malloc failed\n");
        st = 128;
    }
    if (held) { sb_put(real_out, held->p, held->n); if (held->trunc) real_out->trunc = 1; }
    (void)mark;
    return st;
}
