// sbx_diff.h - GNU diff 3.7 (normal, -u / -U N, -c / -C N, -q, -s, -i, -b, -w, --label) on the GPU workspace.
// Included by sbx_tools2.h. A port of diff's analysis: find_identical_ends (byte prefix / suffix with the context
// "horizon"), equivalence classes, discard_confusing_lines, gnulib diffseq's compareseq / diag (Myers middle
// snake; the TOO_EXPENSIVE heuristic declines instead), shift_boundaries and build_script, then diff's printers.
// All tables live in the arena; compareseq runs on an explicit stack (no recursion on the GPU).
// Declined: directories, -r, -N, -B, -p, --strip-trailing-cr, side-by-side, ed / RCS formats, and -u / -c headers that
// need a host file time (unless --label is given or the system is GPU-only).
#pragma once

struct DfLine { const uint8_t *p; uint32_t n; bool nl; };
struct DfFile { DfLine *ln; uint32_t nl; const uint8_t *d; uint32_t n; };
struct DfChange { int64_t line0, line1, deleted, inserted; };

SBX_HD static inline uint8_t df_low(uint8_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
SBX_HD static inline bool df_sp(uint8_t c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\r'; }
// The line as -i / -b / -w see it (mode bits 1, 2, 4): -w drops all white space, -b turns each run into one space and
// drops it at the end of the line, -i folds case. A cursor over the normalized bytes (-1 at the end).
struct DfCur { const DfLine *L; uint32_t i; int mode; };
SBX_HD static inline int df_next(DfCur *c) {
    const DfLine &L = *c->L;
    while (c->i < L.n) {
        uint8_t ch = L.p[c->i];
        if ((c->mode & 4) && df_sp(ch)) { c->i++; continue; }
        if ((c->mode & 2) && df_sp(ch)) {
            uint32_t j = c->i; while (j < L.n && df_sp(L.p[j])) j++;
            c->i = j;
            if (j >= L.n) return -1;            // trailing white space
            return ' ';
        }
        c->i++;
        return (c->mode & 1) ? df_low(ch) : ch;
    }
    return -1;
}
SBX_HD static SBX_NOINLINE bool df_eq(const DfLine &a, const DfLine &b, int mode) {
    if (a.nl != b.nl && !(mode & 6)) return false;      // -b / -w: the missing final newline is white space too
    if (!mode) return sbx_eq(a.p, a.n, b.p, b.n);
    DfCur x{&a, 0, mode}, y{&b, 0, mode};
    for (;;) { int u = df_next(&x), v = df_next(&y); if (u != v) return false; if (u < 0) return true; }
}
SBX_HD static SBX_NOINLINE uint32_t df_hash(const DfLine &a, int mode) {
    uint32_t h = 2166136261u ^ (a.nl && !(mode & 6) ? 1u : 0u);
    DfCur x{&a, 0, mode};
    if (!mode) { for (uint32_t i = 0; i < a.n; i++) { h ^= a.p[i]; h *= 16777619u; } return h; }
    for (int u; (u = df_next(&x)) >= 0;) { h ^= (uint32_t)u; h *= 16777619u; }
    return h;
}

SBX_HD static SBX_NOINLINE bool df_split(SbxSh *S, const uint8_t *d, uint32_t n, DfFile *F) {
    uint32_t c = 0; for (uint32_t k = 0; k < n; k++) if (d[k] == '\n') c++;
    if (n && d[n - 1] != '\n') c++;
    F->ln = (DfLine *)sbx_alloc(S->C->A, sizeof(DfLine) * (c + 1)); F->nl = 0; F->d = d; F->n = n;
    if (!F->ln) return false;
    for (uint32_t i = 0; i < n;) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        F->ln[F->nl++] = DfLine{d + i, e - i, e < n};
        i = e + 1;
    }
    return true;
}

// The analysis: changes in forward order. false: decline (S->why set).
SBX_HD static SBX_NOINLINE bool df_analyze(SbxSh *S, DfFile *F, int mode, int64_t horizon, DfChange **out, int *nout) {
    SbxArena *A = S->C->A;
    // ---- find_identical_ends (bytes; with -i / -b / -w the lines are compared, not the bytes: use line runs)
    uint32_t pl = 0, sl = 0;          // prefix lines, suffix lines kept out of the analysis
    {   // (byte-based for every mode, as diff's io.c)
        const uint8_t *b0 = F[0].d, *b1 = F[1].d; uint32_t n0 = F[0].n, n1 = F[1].n;
        uint32_t p = 0; while (p < n0 && p < n1 && b0[p] == b1[p]) p++;
        int64_t i = horizon;
        while (p != 0 && (b0[p - 1] != '\n' || i-- > 0)) p--;
        for (uint32_t k = 0; k < p; k++) if (b0[k] == '\n') pl++;
        uint32_t q0 = n0, q1 = n1;
        while (q0 > p && q1 > p && b0[q0 - 1] == b1[q1 - 1]) { q0--; q1--; }
        int64_t j = horizon + !((q0 == 0 || b0[q0 - 1] == '\n') && (q1 == 0 || b1[q1 - 1] == '\n'));
        while (j-- > 0 && q0 != n0) { uint32_t s0 = q0; while (q0 < n0 && b0[q0++] != '\n') {} q1 += q0 - s0; }
        // suffix lines: complete lines from q0 to the end of file 0
        for (uint32_t k = q0; k < n0; k++) if (b0[k] == '\n') sl++;
        if (n0 && b0[n0 - 1] != '\n' && q0 < n0) sl++;
        if (pl + sl > F[0].nl || pl + sl > F[1].nl) { S->why = "diff: prefix / suffix bookkeeping"; return false; }
    }
    const int64_t m0 = (int64_t)F[0].nl - pl - sl, m1 = (int64_t)F[1].nl - pl - sl;
    // ---- equivalence classes over the region (ids from 1)
    const uint32_t tot = (uint32_t)(m0 + m1);
    uint32_t hcap = 16; while (hcap < 2 * tot + 2) hcap *= 2;
    int32_t *htab = (int32_t *)sbx_alloc(A, 4ull * hcap);           // class id per slot (0 empty)
    const DfLine **rep = (const DfLine **)sbx_alloc(A, sizeof(DfLine *) * (tot + 2));
    int64_t *eq[2]; char *chg[2]; int64_t *und[2], *real[2]; int64_t nund[2];
    for (int f = 0; f < 2; f++) {
        int64_t m = f ? m1 : m0;
        eq[f] = (int64_t *)sbx_alloc(A, 8ull * (m + 1));
        chg[f] = (char *)sbx_alloc(A, (uint64_t)m + 2);   // chg[f][-1] and chg[f][m] are 0 (sentinels)
        und[f] = (int64_t *)sbx_alloc(A, 8ull * (m + 1)); real[f] = (int64_t *)sbx_alloc(A, 8ull * (m + 1));
        if (!eq[f] || !chg[f] || !und[f] || !real[f]) { S->why = "out of memory"; return false; }
        for (int64_t k = 0; k < m + 2; k++) chg[f][k] = 0;
        chg[f]++;
    }
    if (!htab || !rep) { S->why = "out of memory"; return false; }
    for (uint32_t k = 0; k < hcap; k++) htab[k] = 0;
    int32_t ncls = 0;
    for (int f = 0; f < 2; f++) {
        int64_t m = f ? m1 : m0;
        for (int64_t k = 0; k < m; k++) {
            const DfLine &L = F[f].ln[pl + k];
            uint32_t h = df_hash(L, mode) & (hcap - 1);
            for (;;) {
                if (!htab[h]) { htab[h] = ++ncls; rep[ncls] = &L; break; }
                if (df_eq(*rep[htab[h]], L, mode)) break;
                h = (h + 1) & (hcap - 1);
            }
            eq[f][k] = htab[h];
        }
    }
    // ---- discard_confusing_lines
    int64_t *cnt[2];
    for (int f = 0; f < 2; f++) {
        cnt[f] = (int64_t *)sbx_alloc(A, 8ull * (ncls + 2));
        if (!cnt[f]) { S->why = "out of memory"; return false; }
        for (int32_t k = 0; k <= ncls; k++) cnt[f][k] = 0;
        int64_t m = f ? m1 : m0;
        for (int64_t k = 0; k < m; k++) cnt[f][eq[f][k]]++;
    }
    char *disc[2];
    for (int f = 0; f < 2; f++) {
        int64_t end = f ? m1 : m0;
        disc[f] = (char *)sbx_alloc(A, (uint64_t)end + 1);
        if (!disc[f]) { S->why = "out of memory"; return false; }
        char *ds = disc[f]; const int64_t *counts = cnt[1 - f];
        int64_t many = 5, tem = end / 64;
        while ((tem = tem >> 2) > 0) many *= 2;
        for (int64_t i = 0; i < end; i++) {
            ds[i] = 0;
            int64_t nm = counts[eq[f][i]];
            if (nm == 0) ds[i] = 1; else if (nm > many) ds[i] = 2;
        }
    }
    for (int f = 0; f < 2; f++) {
        int64_t end = f ? m1 : m0; char *ds = disc[f];
        for (int64_t i = 0; i < end; i++) {
            if (ds[i] == 2) ds[i] = 0;
            else if (ds[i] != 0) {
                int64_t j, length, provisional = 0;
                for (j = i; j < end; j++) { if (ds[j] == 0) break; if (ds[j] == 2) ++provisional; }
                while (j > i && ds[j - 1] == 2) { ds[--j] = 0; --provisional; }
                length = j - i;
                if (provisional * 4 > length) { while (j > i) if (ds[--j] == 2) ds[j] = 0; }
                else {
                    int64_t consec, minimum = 1, tm = length >> 2;
                    while (0 < (tm >>= 2)) minimum <<= 1;
                    minimum++;
                    for (j = 0, consec = 0; j < length; j++) {
                        if (ds[i + j] != 2) consec = 0;
                        else if (minimum == ++consec) j -= consec;
                        else if (minimum < consec) ds[i + j] = 0;
                    }
                    for (j = 0, consec = 0; j < length; j++) {
                        if (j >= 8 && ds[i + j] == 1) break;
                        if (ds[i + j] == 2) { consec = 0; ds[i + j] = 0; }
                        else if (ds[i + j] == 0) consec = 0;
                        else consec++;
                        if (consec == 3) break;
                    }
                    i += length - 1;
                    for (j = 0, consec = 0; j < length; j++) {
                        if (j >= 8 && ds[i - j] == 1) break;
                        if (ds[i - j] == 2) { consec = 0; ds[i - j] = 0; }
                        else if (ds[i - j] == 0) consec = 0;
                        else consec++;
                        if (consec == 3) break;
                    }
                }
            }
        }
    }
    for (int f = 0; f < 2; f++) {
        int64_t end = f ? m1 : m0, j = 0;
        for (int64_t i = 0; i < end; i++) {
            if (disc[f][i] == 0) { und[f][j] = eq[f][i]; real[f][j++] = i; }
            else chg[f][i] = 1;
        }
        nund[f] = j;
    }
    // ---- compareseq over the undiscarded lines (explicit stack)
    const int64_t N0 = nund[0], N1 = nund[1];
    int64_t too = 1;
    for (int64_t dg = N0 + N1 + 3; dg != 0; dg >>= 2) too <<= 1;
    if (too < 4096) too = 4096;
    int64_t *fdv = (int64_t *)sbx_alloc(A, 8ull * (N0 + N1 + 3)), *bdv = (int64_t *)sbx_alloc(A, 8ull * (N0 + N1 + 3));
    int64_t *stk = (int64_t *)sbx_alloc(A, 8ull * 4 * (N0 + N1 + 8));
    if (!fdv || !bdv || !stk) { S->why = "out of memory"; return false; }
    int64_t *fd = fdv + N1 + 1, *bd = bdv + N1 + 1;
    const int64_t *xv = und[0], *yv = und[1];
    int sp = 0;
    stk[0] = 0; stk[1] = N0; stk[2] = 0; stk[3] = N1; sp = 1;
    while (sp) {
        sp--;
        int64_t xoff = stk[4 * sp], xlim = stk[4 * sp + 1], yoff = stk[4 * sp + 2], ylim = stk[4 * sp + 3];
        while (xoff < xlim && yoff < ylim && xv[xoff] == yv[yoff]) { xoff++; yoff++; }
        while (xoff < xlim && yoff < ylim && xv[xlim - 1] == yv[ylim - 1]) { xlim--; ylim--; }
        if (xoff == xlim) { while (yoff < ylim) { chg[1][real[1][yoff]] = 1; yoff++; } continue; }
        if (yoff == ylim) { while (xoff < xlim) { chg[0][real[0][xoff]] = 1; xoff++; } continue; }
        // diag: the middle snake
        const int64_t dmin = xoff - ylim, dmax = xlim - yoff, fmid = xoff - yoff, bmid = xlim - ylim;
        int64_t fmin = fmid, fmax = fmid, bmin = bmid, bmax = bmid;
        const bool odd = (fmid - bmid) & 1;
        fd[fmid] = xoff; bd[bmid] = xlim;
        int64_t xmid = -1, ymid = -1;
        for (int64_t c = 1;; ++c) {
            if (fmin > dmin) fd[--fmin - 1] = -1; else ++fmin;
            if (fmax < dmax) fd[++fmax + 1] = -1; else --fmax;
            for (int64_t d = fmax; d >= fmin; d -= 2) {
                int64_t tlo = fd[d - 1], thi = fd[d + 1];
                int64_t x0 = tlo < thi ? thi : tlo + 1, x, y;
                for (x = x0, y = x0 - d; x < xlim && y < ylim && xv[x] == yv[y]; x++, y++) {}
                fd[d] = x;
                if (odd && bmin <= d && d <= bmax && bd[d] <= x) { xmid = x; ymid = y; break; }
            }
            if (xmid >= 0) break;
            if (bmin > dmin) bd[--bmin - 1] = INT64_MAX; else ++bmin;
            if (bmax < dmax) bd[++bmax + 1] = INT64_MAX; else --bmax;
            for (int64_t d = bmax; d >= bmin; d -= 2) {
                int64_t tlo = bd[d - 1], thi = bd[d + 1];
                int64_t x0 = tlo < thi ? tlo : thi - 1, x, y;
                for (x = x0, y = x0 - d; xoff < x && yoff < y && xv[x - 1] == yv[y - 1]; x--, y--) {}
                bd[d] = x;
                if (!odd && fmin <= d && d <= fmax && x <= fd[d]) { xmid = x; ymid = y; break; }
            }
            if (xmid >= 0) break;
            if (c >= too) { S->why = "diff: input past diff's TOO_EXPENSIVE heuristic"; return false; }
        }
        if (sp + 2 > N0 + N1 + 8) { S->why = "diff: stack"; return false; }
        // second half pushed first: the first half is processed first (order does not change the marks)
        stk[4 * sp] = xmid; stk[4 * sp + 1] = xlim; stk[4 * sp + 2] = ymid; stk[4 * sp + 3] = ylim; sp++;
        stk[4 * sp] = xoff; stk[4 * sp + 1] = xmid; stk[4 * sp + 2] = yoff; stk[4 * sp + 3] = ymid; sp++;
    }
    // ---- shift_boundaries
    for (int f = 0; f < 2; f++) {
        char *changed = chg[f], *other = chg[1 - f];
        const int64_t *equivs = eq[f];
        int64_t i = 0, j = 0, i_end = f ? m1 : m0;
        for (;;) {
            int64_t runlength, start, corresponding;
            while (i < i_end && !changed[i]) { while (other[j++]) {} i++; }
            if (i == i_end) break;
            start = i;
            while (changed[++i]) {}
            while (other[j]) j++;
            do {
                runlength = i - start;
                while (start && equivs[start - 1] == equivs[i - 1]) {
                    changed[--start] = 1; changed[--i] = 0;
                    while (changed[start - 1]) start--;
                    while (other[--j]) {}
                }
                corresponding = other[j - 1] ? i : i_end;
                while (i != i_end && equivs[start] == equivs[i]) {
                    changed[start++] = 0; changed[i++] = 1;
                    while (changed[i]) i++;
                    while (other[++j]) corresponding = i;
                }
            } while (runlength != i - start);
            while (corresponding < i) {
                changed[--start] = 1; changed[--i] = 0;
                while (other[--j]) {}
            }
        }
    }
    // ---- build_script (forward order)
    int nc = 0;
    {
        int64_t i0 = m0, i1 = m1;
        while (i0 >= 0 || i1 >= 0) { if (chg[0][i0 - 1] | chg[1][i1 - 1]) { while (chg[0][i0 - 1]) --i0; while (chg[1][i1 - 1]) --i1; nc++; } i0--; i1--; }
    }
    DfChange *cs = (DfChange *)sbx_alloc(A, sizeof(DfChange) * (nc + 1));
    if (!cs) { S->why = "out of memory"; return false; }
    {
        int64_t i0 = m0, i1 = m1; int k = nc;
        while (i0 >= 0 || i1 >= 0) {
            if (chg[0][i0 - 1] | chg[1][i1 - 1]) {
                int64_t l0 = i0, l1 = i1;
                while (chg[0][i0 - 1]) --i0;
                while (chg[1][i1 - 1]) --i1;
                cs[--k] = DfChange{i0 + pl, i1 + pl, l0 - i0, l1 - i1};
            }
            i0--; i1--;
        }
    }
    *out = cs; *nout = nc;
    return true;
}

SBX_HD static void df_line(SbxBuf *o, const char *flag, const DfLine &L) {
    sb_s(o, flag); sb_put(o, L.p, L.n); sb_c(o, '\n');
    if (!L.nl) sb_s(o, "\\ No newline at end of file\n");
}
// "a,b" or "b" (GNU's print_number_range on 0-based [a, b])
SBX_HD static void df_range(SbxBuf *o, int64_t a, int64_t b, bool uni) {
    int64_t ta = a + 1, tb = b + 1;
    if (uni) {
        if (tb <= ta) { sb_i(o, tb); if (tb < ta) sb_s(o, ",0"); }
        else { sb_i(o, ta); sb_c(o, ','); sb_i(o, tb - ta + 1); }
        return;
    }
    if (tb <= ta) sb_i(o, tb); else { sb_i(o, ta); sb_c(o, ','); sb_i(o, tb); }
}

// GNU's header time: "YYYY-MM-DD HH:MM:SS.NNNNNNNNN +0000" (the VFS's logical clock, like stat's)
SBX_HD static void df_time(SbxBuf *o, uint64_t secs, uint32_t ns) { t2_date(o, secs, ns); }

SBX_HD static SBX_NOINLINE int bi_diff(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    int style = 0; int64_t context = 3; bool brief = false, same = false, text = false; int mode = 0;
    SbxArg lab[2]; int nlab = 0; SbxArg ops[2]; int no = 0;
    bool opts = true;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (opts && a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
            if (a.p[1] == '-') {
                uint32_t e = 2; while (e < a.n && a.p[e] != '=') e++;
                const uint8_t *nm = a.p + 2; uint32_t nn = e - 2; bool hv = e < a.n; SbxArg v{a.p + e + 1, hv ? a.n - e - 1 : 0};
                auto lo = [&](const char *s) { return sbx_eqs(nm, nn, s); };
                if (lo("unified")) { style = 'u'; if (hv && !sh_num(v, &context)) return SBX_UNSUPPORTED; }
                else if (lo("context")) { style = 'c'; if (hv && !sh_num(v, &context)) return SBX_UNSUPPORTED; }
                else if (lo("brief")) brief = true;
                else if (lo("report-identical-files")) same = true;
                else if (lo("ignore-case")) mode |= 1;
                else if (lo("ignore-space-change")) mode |= 2;
                else if (lo("ignore-all-space")) mode |= 4;
                else if (lo("text")) text = true;
                else if (lo("normal")) style = 0;
                else if (lo("color")) { if (hv && !sbx_eqs(v.p, v.n, "never") && !sbx_eqs(v.p, v.n, "auto")) { S->why = "diff --color"; return SBX_UNSUPPORTED; } }
                else if (lo("label")) {
                    if (!hv) { if (i + 1 >= argc) return SBX_UNSUPPORTED; v = av[++i]; }
                    if (nlab >= 2) { S->why = "diff: three labels"; return SBX_UNSUPPORTED; }
                    lab[nlab++] = v;
                } else { S->why = "diff option"; return SBX_UNSUPPORTED; }
                continue;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'u' || c == 'c') style = c;
                else if (c == 'U' || c == 'C') {
                    SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
                    if (!sh_num(v, &context) || context < 0) return SBX_UNSUPPORTED;
                    style = c == 'U' ? 'u' : 'c'; k = a.n;
                }
                else if (c == 'q') brief = true; else if (c == 's') same = true; else if (c == 'a') text = true;
                else if (c == 'i') mode |= 1; else if (c == 'b') mode |= 2; else if (c == 'w') mode |= 4;
                else if (c >= '0' && c <= '9') { S->why = "diff -NUM"; return SBX_UNSUPPORTED; }
                else { S->why = "diff option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (no >= 2) { sb_s(io->err, "diff: extra operand '"); sb_put(io->err, a.p, a.n); sb_s(io->err, "'\ndiff: Try 'diff --help' for more information.\n"); return 2; }
        ops[no++] = a;
    }
    if (no < 2) { S->why = "diff: missing operand"; return SBX_UNSUPPORTED; }
    if ((mode & 4) && (mode & 2)) mode &= ~2;
    DfFile *F = (DfFile *)sbx_alloc(S->C->A, sizeof(DfFile) * 2);
    if (!F) return SBX_UNSUPPORTED;
    uint32_t mt[2] = {0, 0}; bool isin[2] = {false, false};
    int nstdin = 0; bool miss = false;
    for (int f = 0; f < 2; f++) {
        const SbxArg &a = ops[f];
        const uint8_t *d; uint32_t n;
        if (sbx_eqs(a.p, a.n, "-")) { d = io->in; n = io->nin; io->took = 1; isin[f] = true; nstdin++; }
        else if (a.n == 10 && sbx_eq(a.p, 8, (const uint8_t *)"/dev/fd/", 8)) {
            int k = 63 - ((a.p[8] - '0') * 10 + (a.p[9] - '0'));
            if (k < 0 || k >= S->nfd) return SBX_UNSUPPORTED;
            d = S->fdfile[k].p; n = S->fdfile[k].n; isin[f] = true;
        } else {
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = S->gpu_only ? sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel) : sh_path(S, a, rel);
            if (r < 0 && !S->gpu_only) return SBX_UNSUPPORTED;
            int idx = r < 0 ? -1 : r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
            if (idx == -1) { sb_s(io->err, "diff: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": No such file or directory\n"); miss = true; continue; }   // GNU diff stats both
            if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { S->why = "diff of a directory"; return SBX_UNSUPPORTED; }
            d = sbx_vfs_data(S->C->V, idx); n = S->C->V->ino[idx].size; mt[f] = S->C->V->ino[idx].mtime;
        }
        F[f].d = d; F[f].n = n;
    }
    if (miss) return 2;
    if (nstdin > 1) { S->why = "diff - -"; return SBX_UNSUPPORTED; }
    const bool samebytes = sbx_eq(F[0].d, F[0].n, F[1].d, F[1].n);
    bool binary = false;
    if (!text) for (int f = 0; f < 2; f++) for (uint32_t k = 0; k < F[f].n && k < 32768; k++) if (F[f].d[k] == 0) binary = true;
    if (samebytes) {
        if (same) { sb_s(io->out, "Files "); sb_put(io->out, ops[0].p, ops[0].n); sb_s(io->out, " and "); sb_put(io->out, ops[1].p, ops[1].n); sb_s(io->out, " are identical\n"); }
        return 0;
    }
    if (binary || (brief && !mode)) {
        sb_s(io->out, binary && !brief ? "Binary files " : "Files "); sb_put(io->out, ops[0].p, ops[0].n); sb_s(io->out, " and ");
        sb_put(io->out, ops[1].p, ops[1].n); sb_s(io->out, " differ\n");
        return 1;
    }
    for (int f = 0; f < 2; f++) if (!df_split(S, F[f].d, F[f].n, &F[f])) return SBX_UNSUPPORTED;
    DfChange *cs; int nc;
    const int64_t horizon = style ? context : 0;
    if (!df_analyze(S, F, mode, horizon, &cs, &nc)) return SBX_UNSUPPORTED;
    if (!nc) { if (same) { sb_s(io->out, "Files "); sb_put(io->out, ops[0].p, ops[0].n); sb_s(io->out, " and "); sb_put(io->out, ops[1].p, ops[1].n); sb_s(io->out, " are identical\n"); } return 0; }
    if (brief) { sb_s(io->out, "Files "); sb_put(io->out, ops[0].p, ops[0].n); sb_s(io->out, " and "); sb_put(io->out, ops[1].p, ops[1].n); sb_s(io->out, " differ\n"); return 1; }
    SbxBuf *o = io->out;
    if (!style) {
        for (int k = 0; k < nc; k++) {
            const DfChange &C = cs[k];
            int64_t f0 = C.line0, l0 = C.line0 + C.deleted - 1, f1 = C.line1, l1 = C.line1 + C.inserted - 1;
            df_range(o, f0, l0, false);
            sb_c(o, C.deleted && C.inserted ? 'c' : C.deleted ? 'd' : 'a');
            df_range(o, f1, l1, false); sb_c(o, '\n');
            for (int64_t i = f0; i <= l0; i++) df_line(o, "< ", F[0].ln[i]);
            if (C.deleted && C.inserted) sb_s(o, "---\n");
            for (int64_t i = f1; i <= l1; i++) df_line(o, "> ", F[1].ln[i]);
        }
        return 1;
    }
    // headers
    for (int f = 0; f < 2; f++) {
        sb_s(o, style == 'u' ? (f ? "+++ " : "--- ") : (f ? "--- " : "*** "));
        if (nlab > f) { sb_put(o, lab[f].p, lab[f].n); sb_c(o, '\n'); continue; }
        if (!S->gpu_only) { S->why = "diff -u / -c header times (host file times)"; return SBX_UNSUPPORTED; }
        sb_put(o, ops[f].p, ops[f].n); sb_c(o, '\t');
        if (isin[f]) { S->why = "diff -u / -c of stdin (current time)"; return SBX_UNSUPPORTED; }
        df_time(o, 1767225600ull + mt[f] / 1000000000u, mt[f] % 1000000000u);
        sb_c(o, '\n');
    }
    const int64_t n0 = F[0].nl, n1 = F[1].nl, thresh = 2 * context + 1;
    for (int h = 0; h < nc;) {
        int e = h;          // find_hunk
        while (e + 1 < nc && cs[e + 1].line0 - (cs[e].line0 + cs[e].deleted) < thresh) e++;
        int64_t first0 = cs[h].line0, first1 = cs[h].line1;
        int64_t last0 = cs[e].line0 + cs[e].deleted - 1, last1 = cs[e].line1 + cs[e].inserted - 1;
        bool old = false, nw = false;
        for (int k = h; k <= e; k++) { if (cs[k].deleted) old = true; if (cs[k].inserted) nw = true; }
        first0 = first0 - context < 0 ? 0 : first0 - context;
        first1 = first1 - context < 0 ? 0 : first1 - context;
        last0 = last0 < n0 - context ? last0 + context : n0 - 1;
        last1 = last1 < n1 - context ? last1 + context : n1 - 1;
        if (style == 'u') {
            sb_s(o, "@@ -"); df_range(o, first0, last0, true); sb_s(o, " +"); df_range(o, first1, last1, true); sb_s(o, " @@\n");
            int nx = h; int64_t i = first0, j = first1;
            while (i <= last0 || j <= last1) {
                if (nx > e || i < cs[nx].line0) { df_line(o, " ", F[0].ln[i]); i++; j++; }
                else {
                    for (int64_t k = 0; k < cs[nx].deleted; k++) df_line(o, "-", F[0].ln[i++]);
                    for (int64_t k = 0; k < cs[nx].inserted; k++) df_line(o, "+", F[1].ln[j++]);
                    nx++;
                }
            }
        } else {
            sb_s(o, "***************\n*** "); df_range(o, first0, last0, false); sb_s(o, " ****\n");
            if (old) {
                int nx = h;
                for (int64_t i = first0; i <= last0; i++) {
                    while (nx <= e && cs[nx].line0 + cs[nx].deleted <= i) nx++;
                    const char *pf = "  ";
                    if (nx <= e && cs[nx].line0 <= i) pf = cs[nx].inserted > 0 ? "! " : "- ";
                    df_line(o, pf, F[0].ln[i]);
                }
            }
            sb_s(o, "--- "); df_range(o, first1, last1, false); sb_s(o, " ----\n");
            if (nw) {
                int nx = h;
                for (int64_t i = first1; i <= last1; i++) {
                    while (nx <= e && cs[nx].line1 + cs[nx].inserted <= i) nx++;
                    const char *pf = "  ";
                    if (nx <= e && cs[nx].line1 <= i) pf = cs[nx].deleted > 0 ? "! " : "+ ";
                    df_line(o, pf, F[1].ln[i]);
                }
            }
        }
        h = e + 1;
    }
    return 1;
}
