// sbx_git_xdiff.h - git's xdiff (Myers with git's heuristics) for the GPU git, host- and device-compilable.
//
// A port of git 2.50 xdiff/xprepare.c (record classification, common-end trimming, the multimatch cleanup),
// xdiffi.c (xdl_split / xdl_recs_cmp, xdl_change_compact with the indent heuristic, xdl_build_script) and
// xemit.c (hunk grouping, default function-name hunk headers), so that hunks are byte-identical to git's.
// The recursion of xdl_recs_cmp is an explicit stack in the arena; all arrays are arena memory.
#pragma once
#include "sbx_git_z.h"

struct XdFile {
    const uint8_t *base; int32_t nrec;
    uint32_t *off, *len;        // record i: base[off[i] .. off[i]+len[i]) including its '\n'
    uint32_t *ha;               // class of record i
    char *rchg;                 // rchg[-1 .. nrec] valid
    int32_t *rindex; uint32_t *rha; int32_t nreff;
    int32_t dstart, dend;
};
struct XdChange { int32_t i1, i2, chg1, chg2; };
struct XdResult { XdFile f1, f2; XdChange *ch; int32_t nch; uint32_t nclass; };

#define XDL_MAX_EQLIMIT 1024
#define XDL_SIMSCAN_WINDOW 100
#define XDL_KPDIS_RUN 4
#define XDL_MAX_COST_MIN 256
#define XDL_HEUR_MIN_COST 256
#define XDL_SNAKE_CNT 20
#define XDL_K_HEUR 4
#define XDL_LINE_MAX 0x7fffffffffffffffll

SBX_HD static inline int64_t xd_bogosqrt(int64_t n) { int64_t i; for (i = 1; n > 0; n >>= 2) i <<= 1; return i; }

// split into records; returns false on arena exhaustion
SBX_HD static SBX_NOINLINE bool xd_records(SbxArena *A, const uint8_t *p, uint32_t n, XdFile *f) {
    int32_t nr = 0;
    for (uint32_t i = 0; i < n; i++) if (p[i] == '\n') nr++;
    if (n && p[n - 1] != '\n') nr++;
    f->base = p; f->nrec = nr;
    f->off = (uint32_t *)sbx_alloc(A, 4ull * (nr + 1)); f->len = (uint32_t *)sbx_alloc(A, 4ull * (nr + 1));
    f->ha = (uint32_t *)sbx_alloc(A, 4ull * (nr + 1));
    char *rc = (char *)sbx_alloc(A, nr + 2);
    f->rindex = (int32_t *)sbx_alloc(A, 4ull * (nr + 1)); f->rha = (uint32_t *)sbx_alloc(A, 4ull * (nr + 1));
    if (!f->off || !f->len || !f->ha || !rc || !f->rindex || !f->rha) return false;
    for (int32_t i = 0; i < nr + 2; i++) rc[i] = 0;
    f->rchg = rc + 1;
    uint32_t s = 0; int32_t k = 0;
    for (uint32_t i = 0; i < n; i++) if (p[i] == '\n') { f->off[k] = s; f->len[k] = i + 1 - s; k++; s = i + 1; }
    if (s < n) { f->off[k] = s; f->len[k] = n - s; k++; }
    return true;
}

// classify the records of both files (class = index of the first occurrence of the content); counts per class
struct XdClass { uint32_t file, rec; int32_t len1, len2; };
SBX_HD static SBX_NOINLINE bool xd_classify(SbxArena *A, XdFile *f1, XdFile *f2, XdClass **cls_out, uint32_t *ncls) {
    uint32_t tot = (uint32_t)(f1->nrec + f2->nrec);
    uint32_t hcap = 16; while (hcap < 2 * tot + 2) hcap <<= 1;
    uint32_t *ht = (uint32_t *)sbx_alloc(A, 4ull * hcap);
    XdClass *cls = (XdClass *)sbx_alloc(A, sizeof(XdClass) * (tot + 1));
    if (!ht || !cls) return false;
    for (uint32_t i = 0; i < hcap; i++) ht[i] = 0;
    uint32_t nc = 0;
    for (int pass = 0; pass < 2; pass++) {
        XdFile *f = pass ? f2 : f1;
        for (int32_t r = 0; r < f->nrec; r++) {
            const uint8_t *s = f->base + f->off[r]; uint32_t L = f->len[r];
            uint64_t h = sbx_fnv(s, L);
            uint32_t p = (uint32_t)(sbx_mix64(h) & (hcap - 1));
            for (;;) {
                uint32_t e = ht[p];
                if (!e) {
                    cls[nc].file = (uint32_t)pass; cls[nc].rec = (uint32_t)r; cls[nc].len1 = 0; cls[nc].len2 = 0;
                    ht[p] = ++nc; f->ha[r] = nc - 1; break;
                }
                XdClass &c = cls[e - 1];
                const XdFile *cf = c.file ? f2 : f1;
                if (cf->len[c.rec] == L && sbx_eq(cf->base + cf->off[c.rec], L, s, L)) { f->ha[r] = e - 1; break; }
                p = (p + 1) & (hcap - 1);
            }
            if (pass) cls[f->ha[r]].len2++; else cls[f->ha[r]].len1++;
        }
    }
    *cls_out = cls; *ncls = nc;
    return true;
}

SBX_HD static inline int xd_clean_mmatch(const char *dis, int64_t i, int64_t s, int64_t e) {
    int64_t r, rdis0, rpdis0, rdis1, rpdis1;
    if (i - s > XDL_SIMSCAN_WINDOW) s = i - XDL_SIMSCAN_WINDOW;
    if (e - i > XDL_SIMSCAN_WINDOW) e = i + XDL_SIMSCAN_WINDOW;
    for (r = 1, rdis0 = 0, rpdis0 = 1; (i - r) >= s; r++) {
        if (!dis[i - r]) rdis0++;
        else if (dis[i - r] == 2) rpdis0++;
        else break;
    }
    if (rdis0 == 0) return 0;
    for (r = 1, rdis1 = 0, rpdis1 = 1; (i + r) <= e; r++) {
        if (!dis[i + r]) rdis1++;
        else if (dis[i + r] == 2) rpdis1++;
        else break;
    }
    if (rdis1 == 0) return 0;
    rdis1 += rdis0; rpdis1 += rpdis0;
    return rpdis1 * XDL_KPDIS_RUN < (rpdis1 + rdis1);
}

SBX_HD static SBX_NOINLINE bool xd_optimize(SbxArena *A, XdFile *x1, XdFile *x2, const XdClass *cls) {
    // trim ends
    int32_t i, lim = x1->nrec < x2->nrec ? x1->nrec : x2->nrec;
    for (i = 0; i < lim; i++) if (x1->ha[i] != x2->ha[i]) break;
    x1->dstart = x2->dstart = i;
    int32_t j;
    for (lim -= i, j = 0; j < lim; j++) if (x1->ha[x1->nrec - 1 - j] != x2->ha[x2->nrec - 1 - j]) break;
    x1->dend = x1->nrec - j - 1; x2->dend = x2->nrec - j - 1;
    // cleanup records
    char *dis = (char *)sbx_alloc(A, (uint64_t)x1->nrec + x2->nrec + 2);
    if (!dis) return false;
    for (int64_t k = 0; k < (int64_t)x1->nrec + x2->nrec + 2; k++) dis[k] = 0;
    char *dis1 = dis, *dis2 = dis1 + x1->nrec + 1;
    int64_t mlim = xd_bogosqrt(x1->nrec); if (mlim > XDL_MAX_EQLIMIT) mlim = XDL_MAX_EQLIMIT;
    for (i = x1->dstart; i <= x1->dend; i++) { int64_t nm = cls[x1->ha[i]].len2; dis1[i] = nm == 0 ? 0 : nm >= mlim ? 2 : 1; }
    mlim = xd_bogosqrt(x2->nrec); if (mlim > XDL_MAX_EQLIMIT) mlim = XDL_MAX_EQLIMIT;
    for (i = x2->dstart; i <= x2->dend; i++) { int64_t nm = cls[x2->ha[i]].len1; dis2[i] = nm == 0 ? 0 : nm >= mlim ? 2 : 1; }
    int32_t nreff = 0;
    for (i = x1->dstart; i <= x1->dend; i++) {
        if (dis1[i] == 1 || (dis1[i] == 2 && !xd_clean_mmatch(dis1, i, x1->dstart, x1->dend))) { x1->rindex[nreff] = i; x1->rha[nreff] = x1->ha[i]; nreff++; }
        else x1->rchg[i] = 1;
    }
    x1->nreff = nreff;
    nreff = 0;
    for (i = x2->dstart; i <= x2->dend; i++) {
        if (dis2[i] == 1 || (dis2[i] == 2 && !xd_clean_mmatch(dis2, i, x2->dstart, x2->dend))) { x2->rindex[nreff] = i; x2->rha[nreff] = x2->ha[i]; nreff++; }
        else x2->rchg[i] = 1;
    }
    x2->nreff = nreff;
    return true;
}

struct XdSplit { int64_t i1, i2; int min_lo, min_hi; };
struct XdEnv { int64_t mxcost, snake_cnt, heur_min; };

SBX_HD static SBX_NOINLINE int64_t xd_split(const uint32_t *ha1, int64_t off1, int64_t lim1, const uint32_t *ha2, int64_t off2, int64_t lim2,
                                            int64_t *kvdf, int64_t *kvdb, int need_min, XdSplit *spl, const XdEnv *xenv) {
    int64_t dmin = off1 - lim2, dmax = lim1 - off2;
    int64_t fmid = off1 - off2, bmid = lim1 - lim2;
    int64_t odd = (fmid - bmid) & 1;
    int64_t fmin = fmid, fmax = fmid;
    int64_t bmin = bmid, bmax = bmid;
    int64_t ec, d, i1, i2, prev1, best, dd, v, k;
    kvdf[fmid] = off1;
    kvdb[bmid] = lim1;
    for (ec = 1;; ec++) {
        int got_snake = 0;
        if (fmin > dmin) kvdf[--fmin - 1] = -1; else ++fmin;
        if (fmax < dmax) kvdf[++fmax + 1] = -1; else --fmax;
        for (d = fmax; d >= fmin; d -= 2) {
            if (kvdf[d - 1] >= kvdf[d + 1]) i1 = kvdf[d - 1] + 1; else i1 = kvdf[d + 1];
            prev1 = i1;
            i2 = i1 - d;
            for (; i1 < lim1 && i2 < lim2 && ha1[i1] == ha2[i2]; i1++, i2++);
            if (i1 - prev1 > xenv->snake_cnt) got_snake = 1;
            kvdf[d] = i1;
            if (odd && bmin <= d && d <= bmax && kvdb[d] <= i1) { spl->i1 = i1; spl->i2 = i2; spl->min_lo = spl->min_hi = 1; return ec; }
        }
        if (bmin > dmin) kvdb[--bmin - 1] = XDL_LINE_MAX; else ++bmin;
        if (bmax < dmax) kvdb[++bmax + 1] = XDL_LINE_MAX; else --bmax;
        for (d = bmax; d >= bmin; d -= 2) {
            if (kvdb[d - 1] < kvdb[d + 1]) i1 = kvdb[d - 1]; else i1 = kvdb[d + 1] - 1;
            prev1 = i1;
            i2 = i1 - d;
            for (; i1 > off1 && i2 > off2 && ha1[i1 - 1] == ha2[i2 - 1]; i1--, i2--);
            if (prev1 - i1 > xenv->snake_cnt) got_snake = 1;
            kvdb[d] = i1;
            if (!odd && fmin <= d && d <= fmax && i1 <= kvdf[d]) { spl->i1 = i1; spl->i2 = i2; spl->min_lo = spl->min_hi = 1; return ec; }
        }
        if (need_min) continue;
        if (got_snake && ec > xenv->heur_min) {
            for (best = 0, d = fmax; d >= fmin; d -= 2) {
                dd = d > fmid ? d - fmid : fmid - d;
                i1 = kvdf[d]; i2 = i1 - d;
                v = (i1 - off1) + (i2 - off2) - dd;
                if (v > XDL_K_HEUR * ec && v > best && off1 + xenv->snake_cnt <= i1 && i1 < lim1 && off2 + xenv->snake_cnt <= i2 && i2 < lim2) {
                    for (k = 1; ha1[i1 - k] == ha2[i2 - k]; k++)
                        if (k == xenv->snake_cnt) { best = v; spl->i1 = i1; spl->i2 = i2; break; }
                }
            }
            if (best > 0) { spl->min_lo = 1; spl->min_hi = 0; return ec; }
            for (best = 0, d = bmax; d >= bmin; d -= 2) {
                dd = d > bmid ? d - bmid : bmid - d;
                i1 = kvdb[d]; i2 = i1 - d;
                v = (lim1 - i1) + (lim2 - i2) - dd;
                if (v > XDL_K_HEUR * ec && v > best && off1 < i1 && i1 <= lim1 - xenv->snake_cnt && off2 < i2 && i2 <= lim2 - xenv->snake_cnt) {
                    for (k = 0; ha1[i1 + k] == ha2[i2 + k]; k++)
                        if (k == xenv->snake_cnt - 1) { best = v; spl->i1 = i1; spl->i2 = i2; break; }
                }
            }
            if (best > 0) { spl->min_lo = 0; spl->min_hi = 1; return ec; }
        }
        if (ec >= xenv->mxcost) {
            int64_t fbest, fbest1, bbest, bbest1;
            fbest = fbest1 = -1;
            for (d = fmax; d >= fmin; d -= 2) {
                i1 = kvdf[d] < lim1 ? kvdf[d] : lim1;
                i2 = i1 - d;
                if (lim2 < i2) { i1 = lim2 + d; i2 = lim2; }
                if (fbest < i1 + i2) { fbest = i1 + i2; fbest1 = i1; }
            }
            bbest = bbest1 = XDL_LINE_MAX;
            for (d = bmax; d >= bmin; d -= 2) {
                i1 = off1 > kvdb[d] ? off1 : kvdb[d];
                i2 = i1 - d;
                if (i2 < off2) { i1 = off2 + d; i2 = off2; }
                if (i1 + i2 < bbest) { bbest = i1 + i2; bbest1 = i1; }
            }
            if ((lim1 + lim2) - bbest < fbest - (off1 + off2)) { spl->i1 = fbest1; spl->i2 = fbest - fbest1; spl->min_lo = 1; spl->min_hi = 0; }
            else { spl->i1 = bbest1; spl->i2 = bbest - bbest1; spl->min_lo = 0; spl->min_hi = 1; }
            return ec;
        }
    }
}

struct XdBox { int64_t off1, lim1, off2, lim2; int need_min; };
SBX_HD static SBX_NOINLINE bool xd_recs_cmp(SbxArena *A, XdFile *x1, XdFile *x2, int64_t *kvdf, int64_t *kvdb, const XdEnv *xenv) {
    int64_t cap = (int64_t)x1->nreff + x2->nreff + 4;
    XdBox *st = (XdBox *)sbx_alloc(A, sizeof(XdBox) * cap);
    if (!st) return false;
    int64_t sp = 0;
    st[sp++] = XdBox{0, x1->nreff, 0, x2->nreff, 0};
    const uint32_t *ha1 = x1->rha, *ha2 = x2->rha;
    while (sp > 0) {
        XdBox b = st[--sp];
        int64_t off1 = b.off1, lim1 = b.lim1, off2 = b.off2, lim2 = b.lim2;
        for (; off1 < lim1 && off2 < lim2 && ha1[off1] == ha2[off2]; off1++, off2++);
        for (; off1 < lim1 && off2 < lim2 && ha1[lim1 - 1] == ha2[lim2 - 1]; lim1--, lim2--);
        if (off1 == lim1) { for (; off2 < lim2; off2++) x2->rchg[x2->rindex[off2]] = 1; }
        else if (off2 == lim2) { for (; off1 < lim1; off1++) x1->rchg[x1->rindex[off1]] = 1; }
        else {
            XdSplit spl; spl.i1 = spl.i2 = 0; spl.min_lo = spl.min_hi = 0;
            xd_split(ha1, off1, lim1, ha2, off2, lim2, kvdf, kvdb, b.need_min, &spl, xenv);
            if (sp + 2 > cap) return false;
            st[sp++] = XdBox{spl.i1, lim1, spl.i2, lim2, spl.min_hi};
            st[sp++] = XdBox{off1, spl.i1, off2, spl.i2, spl.min_lo};
        }
    }
    return true;
}

// ---- change compaction (xdl_change_compact) with the indent heuristic
#define XD_MAX_INDENT 200
#define XD_MAX_BLANKS 20
#define XD_INDENT_HEURISTIC_MAX_SLIDING 100
struct XdGroup { int64_t start, end; };
SBX_HD static inline void xd_group_init(XdFile *f, XdGroup *g) { g->start = g->end = 0; while (f->rchg[g->end]) g->end++; }
SBX_HD static inline int xd_group_next(XdFile *f, XdGroup *g) {
    if (g->end == f->nrec) return -1;
    g->start = g->end + 1;
    for (g->end = g->start; f->rchg[g->end]; g->end++) ;
    return 0;
}
SBX_HD static inline int xd_group_previous(XdFile *f, XdGroup *g) {
    if (g->start == 0) return -1;
    g->end = g->start - 1;
    for (g->start = g->end; f->rchg[g->start - 1]; g->start--) ;
    return 0;
}
SBX_HD static inline int xd_group_slide_down(XdFile *f, XdGroup *g) {
    if (g->end < f->nrec && f->ha[g->start] == f->ha[g->end]) {
        f->rchg[g->start++] = 0; f->rchg[g->end++] = 1;
        while (f->rchg[g->end]) g->end++;
        return 0;
    }
    return -1;
}
SBX_HD static inline int xd_group_slide_up(XdFile *f, XdGroup *g) {
    if (g->start > 0 && f->ha[g->start - 1] == f->ha[g->end - 1]) {
        f->rchg[--g->start] = 1; f->rchg[--g->end] = 0;
        while (f->rchg[g->start - 1]) g->start--;
        return 0;
    }
    return -1;
}
SBX_HD static inline int xd_get_indent(const XdFile *f, int64_t r) {
    const uint8_t *p = f->base + f->off[r]; uint32_t n = f->len[r];
    int ret = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = p[i];
        if (!(c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r')) return ret;
        else if (c == ' ') ret += 1;
        else if (c == '\t') ret += 8 - ret % 8;
        if (ret >= XD_MAX_INDENT) return XD_MAX_INDENT;
    }
    return -1;
}
struct XdSplitM { int end_of_file, indent, pre_blank, pre_indent, post_blank, post_indent; };
struct XdScore { int effective_indent, penalty; };
SBX_HD static inline void xd_measure_split(const XdFile *f, int64_t split, XdSplitM *m) {
    if (split >= f->nrec) { m->end_of_file = 1; m->indent = -1; }
    else { m->end_of_file = 0; m->indent = xd_get_indent(f, split); }
    m->pre_blank = 0; m->pre_indent = -1;
    for (int64_t i = split - 1; i >= 0; i--) {
        m->pre_indent = xd_get_indent(f, i);
        if (m->pre_indent != -1) break;
        m->pre_blank += 1;
        if (m->pre_blank == XD_MAX_BLANKS) { m->pre_indent = 0; break; }
    }
    m->post_blank = 0; m->post_indent = -1;
    for (int64_t i = split + 1; i < f->nrec; i++) {
        m->post_indent = xd_get_indent(f, i);
        if (m->post_indent != -1) break;
        m->post_blank += 1;
        if (m->post_blank == XD_MAX_BLANKS) { m->post_indent = 0; break; }
    }
}
SBX_HD static inline void xd_score_add_split(const XdSplitM *m, XdScore *s) {
    int post_blank, total_blank, indent, any_blanks;
    if (m->pre_indent == -1 && m->pre_blank == 0) s->penalty += 1;      // START_OF_FILE_PENALTY
    if (m->end_of_file) s->penalty += 21;                                // END_OF_FILE_PENALTY
    post_blank = (m->indent == -1) ? 1 + m->post_blank : 0;
    total_blank = m->pre_blank + post_blank;
    s->penalty += -30 * total_blank;                                     // TOTAL_BLANK_WEIGHT
    s->penalty += 6 * post_blank;                                        // POST_BLANK_WEIGHT
    indent = m->indent != -1 ? m->indent : m->post_indent;
    any_blanks = total_blank != 0;
    s->effective_indent += indent;
    if (indent == -1) {
    } else if (m->pre_indent == -1) {
    } else if (indent > m->pre_indent) {
        s->penalty += any_blanks ? 10 : -4;
    } else if (indent == m->pre_indent) {
    } else {
        if (m->post_indent != -1 && m->post_indent > indent) s->penalty += any_blanks ? 17 : 24;
        else s->penalty += any_blanks ? 17 : 23;
    }
}
SBX_HD static inline int xd_score_cmp(const XdScore *s1, const XdScore *s2) {
    int cmp = (s1->effective_indent > s2->effective_indent) - (s1->effective_indent < s2->effective_indent);
    return 60 * cmp + (s1->penalty - s2->penalty);
}
SBX_HD static SBX_NOINLINE void xd_change_compact(XdFile *xdf, XdFile *xdfo, bool indent_heur) {
    XdGroup g, go;
    int64_t earliest_end, end_matching_other, groupsize;
    xd_group_init(xdf, &g);
    xd_group_init(xdfo, &go);
    for (;;) {
        if (g.end != g.start) {
            do {
                groupsize = g.end - g.start;
                end_matching_other = -1;
                while (!xd_group_slide_up(xdf, &g)) xd_group_previous(xdfo, &go);
                earliest_end = g.end;
                if (go.end > go.start) end_matching_other = g.end;
                for (;;) {
                    if (xd_group_slide_down(xdf, &g)) break;
                    xd_group_next(xdfo, &go);
                    if (go.end > go.start) end_matching_other = g.end;
                }
            } while (groupsize != g.end - g.start);
            if (g.end == earliest_end) {
            } else if (end_matching_other != -1) {
                while (go.end == go.start) { xd_group_slide_up(xdf, &g); xd_group_previous(xdfo, &go); }
            } else if (indent_heur) {
                int64_t shift, best_shift = -1;
                XdScore best_score{0, 0};
                shift = earliest_end;
                if (g.end - groupsize - 1 > shift) shift = g.end - groupsize - 1;
                if (g.end - XD_INDENT_HEURISTIC_MAX_SLIDING > shift) shift = g.end - XD_INDENT_HEURISTIC_MAX_SLIDING;
                for (; shift <= g.end; shift++) {
                    XdSplitM m; XdScore score{0, 0};
                    xd_measure_split(xdf, shift, &m); xd_score_add_split(&m, &score);
                    xd_measure_split(xdf, shift - groupsize, &m); xd_score_add_split(&m, &score);
                    if (best_shift == -1 || xd_score_cmp(&score, &best_score) <= 0) { best_score = score; best_shift = shift; }
                }
                while (g.end > best_shift) { xd_group_slide_up(xdf, &g); xd_group_previous(xdfo, &go); }
            }
        }
        if (xd_group_next(xdf, &g)) break;
        xd_group_next(xdfo, &go);
    }
}

// Full xdl_diff up to the edit script. trim_tail: xdiff-interface's trim_common_tail (git does it for ctxlen 0).
SBX_HD static SBX_NOINLINE bool xd_diff(SbxArena *A, const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb, XdResult *R,
                                        bool indent_heur, bool trim_tail = false) {
    if (trim_tail) {
        const uint32_t blk = 1024; uint32_t trimmed = 0, recovered = 0;
        uint32_t smaller = na < nb ? na : nb;
        while (blk + trimmed <= smaller && sbx_eq(a + na - trimmed - blk, blk, b + nb - trimmed - blk, blk)) trimmed += blk;
        const uint8_t *ap = a + na - trimmed;
        while (recovered < trimmed) if (ap[recovered++] == '\n') break;
        na -= trimmed - recovered; nb -= trimmed - recovered;
    }
    XdFile *x1 = &R->f1, *x2 = &R->f2;
    if (!xd_records(A, a, na, x1) || !xd_records(A, b, nb, x2)) return false;
    XdClass *cls; uint32_t ncls;
    if (!xd_classify(A, x1, x2, &cls, &ncls)) return false;
    R->nclass = ncls;
    if (!xd_optimize(A, x1, x2, cls)) return false;
    int64_t ndiags = (int64_t)x1->nreff + x2->nreff + 3;
    int64_t *kvd = (int64_t *)sbx_alloc(A, 8ull * (2 * ndiags + 2));
    if (!kvd) return false;
    int64_t *kvdf = kvd + x2->nreff + 1, *kvdb = kvd + ndiags + x2->nreff + 1;
    XdEnv xenv;
    xenv.mxcost = xd_bogosqrt(ndiags); if (xenv.mxcost < XDL_MAX_COST_MIN) xenv.mxcost = XDL_MAX_COST_MIN;
    xenv.snake_cnt = XDL_SNAKE_CNT; xenv.heur_min = XDL_HEUR_MIN_COST;
    if (!xd_recs_cmp(A, x1, x2, kvdf, kvdb, &xenv)) return false;
    xd_change_compact(x1, x2, indent_heur);
    xd_change_compact(x2, x1, indent_heur);
    // build the script (forward order)
    int32_t n = 0;
    {
        int64_t i1 = x1->nrec, i2 = x2->nrec;
        auto rc1 = [&](int64_t i) -> char { return (i >= -1 && i <= x1->nrec) ? x1->rchg[i] : 0; };
        auto rc2 = [&](int64_t i) -> char { return (i >= -1 && i <= x2->nrec) ? x2->rchg[i] : 0; };
        for (; i1 >= 0 || i2 >= 0; i1--, i2--)
            if (rc1(i1 - 1) || rc2(i2 - 1)) { while (rc1(i1 - 1)) i1--; while (rc2(i2 - 1)) i2--; n++; }
        R->ch = (XdChange *)sbx_alloc(A, sizeof(XdChange) * (n + 1));
        if (!R->ch) return false;
        R->nch = n;
        i1 = x1->nrec; i2 = x2->nrec; int32_t k = n;
        for (; i1 >= 0 || i2 >= 0; i1--, i2--)
            if (rc1(i1 - 1) || rc2(i2 - 1)) {
                int64_t l1 = i1, l2 = i2;
                while (rc1(i1 - 1)) i1--;
                while (rc2(i2 - 1)) i2--;
                R->ch[--k] = XdChange{(int32_t)i1, (int32_t)i2, (int32_t)(l1 - i1), (int32_t)(l2 - i2)};
            }
    }
    return true;
}

// ---- emit (xemit.c): unified hunks with default function-name headers
SBX_HD static inline int64_t xd_def_ff(const XdFile *f, int64_t r, uint8_t *buf, int64_t sz) {
    const uint8_t *rec = f->base + f->off[r]; int64_t len = f->len[r];
    if (len > 0 && (((rec[0] | 32) >= 'a' && (rec[0] | 32) <= 'z') || rec[0] == '_' || rec[0] == '$')) {
        if (len > sz) len = sz;
        while (0 < len && (rec[len - 1] == ' ' || rec[len - 1] == '\t' || rec[len - 1] == '\n' || rec[len - 1] == '\v' || rec[len - 1] == '\f' || rec[len - 1] == '\r')) len--;
        for (int64_t k = 0; k < len; k++) buf[k] = rec[k];
        return len;
    }
    return -1;
}
SBX_HD static inline void xd_emit_rec(SbxBuf *o, const XdFile *f, int64_t r, char pre) {
    sb_c(o, pre);
    const uint8_t *p = f->base + f->off[r]; uint32_t n = f->len[r];
    sb_put(o, p, n);
    if (n == 0 || p[n - 1] != '\n') sb_s(o, "\n\\ No newline at end of file\n");
}
SBX_HD static SBX_NOINLINE void xd_emit(const XdResult *R, int64_t ctxlen, SbxBuf *o, uint8_t *funcbuf /* 80 */) {
    const XdFile *f1 = &R->f1, *f2 = &R->f2;
    int64_t funclineprev = -1, funclen = 0;
    int32_t i = 0;
    while (i < R->nch) {
        // hunk: changes i..j (xdl_get_hunk without ignorable changes)
        int32_t j = i;
        while (j + 1 < R->nch && R->ch[j + 1].i1 - (R->ch[j].i1 + R->ch[j].chg1) <= 2 * ctxlen) j++;
        const XdChange &xch = R->ch[i], &xche = R->ch[j];
        int64_t s1 = xch.i1 - ctxlen; if (s1 < 0) s1 = 0;
        int64_t s2 = xch.i2 - ctxlen; if (s2 < 0) s2 = 0;
        int64_t lctx = ctxlen;
        if (lctx > f1->nrec - (xche.i1 + xche.chg1)) lctx = f1->nrec - (xche.i1 + xche.chg1);
        if (lctx > f2->nrec - (xche.i2 + xche.chg2)) lctx = f2->nrec - (xche.i2 + xche.chg2);
        int64_t e1 = xche.i1 + xche.chg1 + lctx, e2 = xche.i2 + xche.chg2 + lctx;
        // function line: search backwards from s1 - 1 down to (excluding) funclineprev
        {
            int64_t start = s1 - 1, limit = funclineprev;
            int64_t step = start > limit ? -1 : 1;
            for (int64_t l = start; l != limit && 0 <= l && l < f1->nrec; l += step) {
                int64_t len = xd_def_ff(f1, l, funcbuf, 80);
                if (len >= 0) { funclen = len; break; }
            }
            funclineprev = s1 - 1;
        }
        // header (git's 128-byte buffer caps the function name)
        {
            uint32_t h0 = o->n;
            int64_t c1 = e1 - s1, c2 = e2 - s2;
            sb_s(o, "@@ -"); sb_u(o, (uint64_t)(c1 ? s1 + 1 : s1));
            if (c1 != 1) { sb_c(o, ','); sb_u(o, (uint64_t)c1); }
            sb_s(o, " +"); sb_u(o, (uint64_t)(c2 ? s2 + 1 : s2));
            if (c2 != 1) { sb_c(o, ','); sb_u(o, (uint64_t)c2); }
            sb_s(o, " @@");
            if (funclen) {
                int64_t nb = (int64_t)(o->n - h0);
                sb_c(o, ' '); nb++;
                int64_t fl = funclen; if (fl > 128 - nb - 1) fl = 128 - nb - 1;
                if (fl > 0) sb_put(o, funcbuf, (uint32_t)fl);
            }
            sb_c(o, '\n');
        }
        for (; s2 < xch.i2; s2++) xd_emit_rec(o, f2, s2, ' ');
        s1 = xch.i1; s2 = xch.i2;
        for (int32_t k = i;; k++) {
            const XdChange &c = R->ch[k];
            for (; s1 < c.i1 && s2 < c.i2; s1++, s2++) xd_emit_rec(o, f2, s2, ' ');
            for (s1 = c.i1; s1 < c.i1 + c.chg1; s1++) xd_emit_rec(o, f1, s1, '-');
            for (s2 = c.i2; s2 < c.i2 + c.chg2; s2++) xd_emit_rec(o, f2, s2, '+');
            if (k == j) break;
            s1 = c.i1 + c.chg1; s2 = c.i2 + c.chg2;
        }
        for (s2 = xche.i2 + xche.chg2; s2 < e2; s2++) xd_emit_rec(o, f2, s2, ' ');
        i = j + 1;
    }
}
