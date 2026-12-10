// sbx_git_core.h - GPU git, part 1 (see sbx_git.h): objects, packs, config, identities, refs, trees, index.
//
// The repository is real git format in the agent's VFS: loose objects (SHA-1, zlib), packfiles + idx v2 (read),
// index v2/v3 (read) and v2 (write), refs (loose + packed-refs), HEAD, reflogs, config. Host git reads what this
// writes and this reads what host git writes. Output follows git 2.50 (the jail's git): diff hunks come from a port
// of git's xdiff (sbx_git_xdiff.h), rename detection from a port of diffcore-rename / diffcore-delta.
//
// Nothing here falls back to the host: an unsupported subcommand or flag, and every network operation, answers
// "fatal: not available on this GPU system: git <sub>" (exit 128). All buffers live in the agent arena; functions
// are __noinline__ with small frames (GPU stack budget, sbx_tools.h).
//
// Commands: init add rm mv commit status diff log show rev-parse rev-list ls-files ls-tree cat-file hash-object
// checkout switch restore branch reset stash tag config merge (fast-forward) check-ignore describe remote (local)
// --version. See bi_git() at the end for the dispatch and the flag matrix.
#pragma once
#ifndef __CUDA_ARCH__
#include <time.h>
#endif
#include "sbx_git_xdiff.h"

#define GIT_VERSION_TEXT "git version 2.50.1\n"
#define GIT_DEV_MAGIC 0x67707531u     // index st_dev of entries written here: (ino, mtime_ns) are VFS inode / clock

struct GStr { const uint8_t *p; uint32_t n; };
struct GitPack { const uint8_t *idx; uint32_t nidx; const uint8_t *pack; uint32_t npack; uint32_t nobj; };
struct GitIE {                        // index entry
    uint8_t sha[20]; uint32_t mode; uint32_t flags;     // flags: stage << 12 | GIE_*
    const uint8_t *path; uint32_t n;
    uint32_t st[10];                  // ctime s/ns, mtime s/ns, dev, ino, mode, uid, gid, size
};
#define GIE_REMOVE 0x10000u
#define GIE_ITA 0x20000u              // intent-to-add (extended flag)
struct GitCfgE { GStr sec, sub, key, val; uint8_t scope; bool noval; };
struct GitObj { int type; const uint8_t *d; uint32_t n; };
enum { GOBJ_NONE = 0, GOBJ_COMMIT = 1, GOBJ_TREE = 2, GOBJ_BLOB = 3, GOBJ_TAG = 4 };
struct GitEnt {                       // a file of a tree / index / worktree listing
    const uint8_t *path; uint32_t n; uint32_t mode; uint8_t sha[20]; int32_t ino;   // ino >= 0: worktree content
    uint8_t has_sha; uint8_t pad[3];
};
struct GitCommit {
    uint8_t tree[20]; uint8_t (*par)[20]; int npar;
    GStr author, committer, msg;      // author / committer: "Name <email> time tz"
    int64_t ctime; int ctz;           // committer date, tz in minutes
};

struct G {
    SbxSh *S; SbxIO *io; SbxVfs *V; SbxArena *A; SbxBuf *out, *err;
    uint8_t *gd; uint32_t ngd;        // git dir (VFS rel path)
    uint8_t *wt; uint32_t nwt;        // work tree root (VFS rel path, "" = /workspace)
    uint8_t *pfx; uint32_t npfx;      // cwd relative to the work tree, "" or "a/b/"
    bool found, oom, quiet;
    GitPack *packs; int npack; bool packs_loaded;
    GitIE *ie; int nie, cap_ie; bool idx_loaded, idx_exists, idx_bad;
    GitCfgE *cfg; int ncfg, cap_cfg; bool cfg_loaded;
    GitCfgE *ovr; int novr;          // -c key=value
    GzIn *gz; int32_t *zhead, *zprev;
    int64_t now;
    const uint8_t *sub; uint32_t nsub;   // the subcommand (messages)
    uint64_t work;                    // match work counter
    const uint8_t *rp_rev; uint32_t rp_nrev; uint8_t rp_err; GStr rp_path, rp_tree;   // a failed rev:path lookup
};

// ------------------------------------------------------------------ small helpers
SBX_HD static inline void *gal(G *g, uint64_t n) { void *p = sbx_alloc(g->A, n ? n : 1); if (!p) g->oom = true; return p; }
SBX_HD static inline uint8_t *gdup(G *g, const uint8_t *p, uint32_t n) {
    uint8_t *d = (uint8_t *)gal(g, n + 1); if (!d) return 0;
    for (uint32_t k = 0; k < n; k++) d[k] = p[k];
    d[n] = 0; return d;
}
SBX_HD static inline GStr gs(const char *s) { return GStr{(const uint8_t *)s, sbx_strlen(s)}; }
SBX_HD static inline bool geq(GStr a, const char *s) { return sbx_eqs(a.p, a.n, s); }
SBX_HD static inline bool gpre(const uint8_t *p, uint32_t n, const char *s) { uint32_t m = sbx_strlen(s); return n >= m && sbx_eq(p, m, (const uint8_t *)s, m); }
SBX_HD static inline bool gargpre(const SbxArg &a, const char *s) { return gpre(a.p, a.n, s); }
SBX_HD static inline bool gis(const SbxArg &a, const char *s) { return sbx_eqs(a.p, a.n, s); }
SBX_HD static inline uint8_t glower(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c; }
SBX_HD static inline bool gieq(const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    if (na != nb) return false;
    for (uint32_t k = 0; k < na; k++) if (glower(a[k]) != glower(b[k])) return false;
    return true;
}
SBX_HD static inline void ghex(SbxBuf *b, const uint8_t *sha, int n = 40) {
    static const char *hx = "0123456789abcdef";
    for (int i = 0; i < n; i++) sb_c(b, hx[(sha[i / 2] >> (i & 1 ? 0 : 4)) & 15]);
}
SBX_HD static inline void ghex_to(uint8_t *o, const uint8_t *sha) {
    static const char *hx = "0123456789abcdef";
    for (int i = 0; i < 20; i++) { o[2 * i] = (uint8_t)hx[sha[i] >> 4]; o[2 * i + 1] = (uint8_t)hx[sha[i] & 15]; }
}
SBX_HD static inline int ghexv(uint8_t c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }
SBX_HD static inline bool gunhex(const uint8_t *h, uint8_t *sha) {
    for (int i = 0; i < 20; i++) { int a = ghexv(h[2 * i]), b = ghexv(h[2 * i + 1]); if (a < 0 || b < 0) return false; sha[i] = (uint8_t)(a << 4 | b); }
    return true;
}
SBX_HD static inline bool gnull(const uint8_t *sha) { for (int i = 0; i < 20; i++) if (sha[i]) return false; return true; }
SBX_HD static inline void gcpy(uint8_t *d, const uint8_t *s, uint32_t n) { for (uint32_t k = 0; k < n; k++) d[k] = s[k]; }
SBX_HD static inline bool gsheq(const uint8_t *a, const uint8_t *b) { for (int k = 0; k < 20; k++) if (a[k] != b[k]) return false; return true; }
SBX_HD static inline int gshcmp(const uint8_t *a, const uint8_t *b) { for (int k = 0; k < 20; k++) if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1; return 0; }
SBX_HD static inline uint32_t gbe32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
SBX_HD static inline void gput32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }

// a growable byte string in the arena (only the most recent allocation may grow in place)
struct GB { uint8_t *p; uint32_t n, cap; G *g; };
SBX_HD static inline void gb_init(GB *b, G *g, uint32_t cap) { b->g = g; b->n = 0; b->cap = cap; b->p = (uint8_t *)gal(g, cap); if (!b->p) b->cap = 0; }
SBX_HD static SBX_NOINLINE bool gb_grow(GB *b, uint32_t need) {
    if (b->n + need <= b->cap) return true;
    uint32_t nc = b->cap * 2 + need + 64;
    uint8_t *np = (uint8_t *)gal(b->g, nc);
    if (!np) return false;
    gcpy(np, b->p, b->n); b->p = np; b->cap = nc;
    return true;
}
SBX_HD static inline void gb_put(GB *b, const uint8_t *s, uint32_t n) { if (!gb_grow(b, n)) return; gcpy(b->p + b->n, s, n); b->n += n; }
SBX_HD static inline void gb_s(GB *b, const char *s) { gb_put(b, (const uint8_t *)s, sbx_strlen(s)); }
SBX_HD static inline void gb_c(GB *b, uint8_t c) { if (!gb_grow(b, 1)) return; b->p[b->n++] = c; }
SBX_HD static inline void gb_u(GB *b, uint64_t v) { char t[24]; int k = 0; do { t[k++] = (char)('0' + v % 10); v /= 10; } while (v); while (k) gb_c(b, (uint8_t)t[--k]); }
SBX_HD static inline void gb_hex(GB *b, const uint8_t *sha) { if (!gb_grow(b, 40)) return; ghex_to(b->p + b->n, sha); b->n += 40; }
// SbxBuf over a GB-built string
SBX_HD static inline void sb_gs(SbxBuf *o, GStr s) { sb_put(o, s.p, s.n); }

// path of a git-dir file: <gd>/<a><b>
SBX_HD static SBX_NOINLINE GStr gpath(G *g, const char *a, const uint8_t *b = 0, uint32_t nb = 0) {
    uint32_t na = sbx_strlen(a);
    uint8_t *p = (uint8_t *)gal(g, g->ngd + 1 + na + nb + 1);
    if (!p) return GStr{(const uint8_t *)"", 0};
    uint32_t o = 0;
    gcpy(p, g->gd, g->ngd); o = g->ngd;
    if (na || nb) p[o++] = '/';
    gcpy(p + o, (const uint8_t *)a, na); o += na;
    if (nb) { gcpy(p + o, b, nb); o += nb; }
    p[o] = 0;
    return GStr{p, o};
}
// work-tree file path (VFS rel) of a repo path
SBX_HD static SBX_NOINLINE GStr gwpath(G *g, const uint8_t *p, uint32_t n) {
    if (!g->nwt) return GStr{p, n};
    uint8_t *d = (uint8_t *)gal(g, g->nwt + 1 + n + 1);
    if (!d) return GStr{p, n};
    gcpy(d, g->wt, g->nwt); d[g->nwt] = '/'; gcpy(d + g->nwt + 1, p, n);
    return GStr{d, g->nwt + 1 + n};
}

// ------------------------------------------------------------------ VFS access
SBX_HD static inline int gv_lookup(G *g, GStr p) { return sbx_vfs_lookup(g->V, p.p, p.n); }
SBX_HD static inline bool gv_read(G *g, GStr p, const uint8_t **d, uint32_t *n) {
    int i = gv_lookup(g, p);
    if (i < 0 || (g->V->ino[i].flags & SBX_I_DIR)) return false;
    *d = sbx_vfs_data(g->V, i); *n = g->V->ino[i].size;
    return true;
}
SBX_HD static inline bool gv_isdir(G *g, GStr p) { int i = p.n ? gv_lookup(g, p) : 0; return p.n == 0 || (i >= 0 && (g->V->ino[i].flags & SBX_I_DIR)); }
SBX_HD static SBX_NOINLINE bool gv_write(G *g, GStr p, const uint8_t *d, uint32_t n, uint32_t mode = 0644) {
    int i = sbx_vfs_write(g->V, p.p, p.n, d, n);
    if (i < 0) {
        sb_s(g->err, "fatal: could not write '"); sb_relpath(g->err, p.p, p.n); sb_s(g->err, "': No space left on device\n");
        g->oom = true; return false;
    }
    g->V->ino[i].mode = mode;
    return true;
}
SBX_HD static inline void gv_unlink(G *g, GStr p) { int i = gv_lookup(g, p); if (i >= 0 && !(g->V->ino[i].flags & SBX_I_DIR)) sbx_vfs_unlink(g->V, i); }
// remove empty parent directories of a work-tree path (git removes the directories it empties)
SBX_HD static SBX_NOINLINE void gv_prune_dirs(G *g, GStr p) {
    uint32_t n = p.n;
    for (;;) {
        while (n > 0 && p.p[n - 1] != '/') n--;
        if (n == 0) return;
        n--;
        if (n <= g->nwt) return;
        int d = sbx_vfs_lookup(g->V, p.p, n);
        if (d < 0 || !(g->V->ino[d].flags & SBX_I_DIR)) return;
        for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, p.p, n, true)) return;
        sbx_vfs_unlink(g->V, d);
    }
}
SBX_HD static SBX_NOINLINE void gv_ensure_dir(G *g, GStr p) {
    if (!p.n) return;
    sbx_vfs_parents(g->V, p.p, p.n);
    int i = gv_lookup(g, p);
    if (i < 0) sbx_vfs_get(g->V, p.p, p.n, true);
}

SBX_HD static inline void gfatal(G *g, const char *m) { sb_s(g->err, "fatal: "); sb_s(g->err, m); sb_c(g->err, '\n'); }
SBX_HD static inline void gquote_c(SbxBuf *b, const uint8_t *p, uint32_t n);
SBX_HD static SBX_NOINLINE int gunavail(G *g, const char *what, const SbxArg *extra = 0) {
    sb_s(g->err, "fatal: not available on this GPU system: git ");
    sb_s(g->err, what);
    if (extra) { sb_c(g->err, ' '); sb_put(g->err, extra->p, extra->n < 80 ? extra->n : 80); }
    sb_c(g->err, '\n');
    return 128;
}

// ------------------------------------------------------------------ objects: hashing, loose, packs
SBX_HD static inline const char *gtype_name(int t) { return t == GOBJ_COMMIT ? "commit" : t == GOBJ_TREE ? "tree" : t == GOBJ_BLOB ? "blob" : t == GOBJ_TAG ? "tag" : "?"; }
SBX_HD static SBX_NOINLINE void ghash_obj(int type, const uint8_t *d, uint32_t n, uint8_t *sha) {
    GitSha1 c; git_sha1_init(&c);
    const char *t = gtype_name(type);
    git_sha1_update(&c, (const uint8_t *)t, sbx_strlen(t));
    uint8_t hb[16]; int k = 0; hb[k++] = ' ';
    char num[12]; int m = 0; uint32_t v = n; do { num[m++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (m) hb[k++] = (uint8_t)num[--m];
    hb[k++] = 0;
    git_sha1_update(&c, hb, (uint64_t)k);
    git_sha1_update(&c, d, n);
    git_sha1_final(&c, sha);
}
SBX_HD static SBX_NOINLINE GStr gloose_path(G *g, const uint8_t *sha) {
    uint8_t h[41]; ghex_to(h, sha); h[40] = 0;
    uint8_t rest[41]; rest[0] = h[0]; rest[1] = h[1]; rest[2] = '/'; gcpy(rest + 3, h + 2, 38);
    return gpath(g, "objects/", rest, 41);
}
SBX_HD static SBX_NOINLINE bool gz_ready(G *g) {
    if (g->gz) return true;
    g->gz = (GzIn *)gal(g, sizeof(GzIn));
    return g->gz != 0;
}
// inflate a zlib stream into a new arena buffer of exactly `size` bytes (+1, NUL-terminated); size < 0: unknown
SBX_HD static SBX_NOINLINE uint8_t *ginflate(G *g, const uint8_t *in, uint64_t nin, int64_t size, uint32_t *outn) {
    if (!gz_ready(g)) return 0;
    if (size >= 0) {
        uint8_t *o = (uint8_t *)gal(g, (uint64_t)size + 1);
        if (!o) return 0;
        int64_t r = gz_inflate(g->gz, in, nin, o, (uint64_t)size + 1, 0);
        if (r != size) return 0;
        o[size] = 0; *outn = (uint32_t)size;
        return o;
    }
    // unknown size: inflate into the rest of the arena, then keep what was used
    uint64_t o0 = (g->A->n + 15) & ~15ull;
    if (o0 + 64 > g->A->cap) { g->oom = true; return 0; }
    uint8_t *o = g->A->p + o0;
    int64_t r = gz_inflate(g->gz, in, nin, o, g->A->cap - o0 - 1, 0);
    if (r < 0) { if (r == -2) g->oom = true; return 0; }
    o[r] = 0; g->A->n = o0 + (uint64_t)r + 1;
    *outn = (uint32_t)r;
    return o;
}
SBX_HD static SBX_NOINLINE void gload_packs(G *g) {
    if (g->packs_loaded) return;
    g->packs_loaded = true;
    GStr dir = gpath(g, "objects/pack");
    int cnt = 0;
    for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, dir.p, dir.n, true)) cnt++;
    g->packs = (GitPack *)gal(g, sizeof(GitPack) * (cnt + 1));
    if (!g->packs) return;
    for (uint32_t k = 0; k < g->V->n_ino; k++) {
        if (!sbx_vfs_under(g->V, (int)k, dir.p, dir.n, true)) continue;
        const SbxInode &I = g->V->ino[k];
        const uint8_t *p = g->V->paths + I.path_off; uint32_t n = I.path_len;
        if (n < 4 || !sbx_eq(p + n - 4, 4, (const uint8_t *)".idx", 4) || (I.flags & SBX_I_DIR)) continue;
        const uint8_t *idx = sbx_vfs_data(g->V, (int)k); uint32_t ni = I.size;
        if (ni < 8 + 1024 + 40 || !(idx[0] == 0xff && idx[1] == 't' && idx[2] == 'O' && idx[3] == 'c') || gbe32(idx + 4) != 2) continue;
        uint8_t *pp = gdup(g, p, n); if (!pp) return;
        pp[n - 3] = 'p'; pp[n - 2] = 'a'; pp[n - 1] = 'c'; uint8_t *q = gdup(g, pp, n + 1); if (!q) return; q[n] = 'k'; q[n + 1] = 0;
        int pi = sbx_vfs_lookup(g->V, q, n + 1);
        if (pi < 0) continue;
        GitPack &P = g->packs[g->npack++];
        P.idx = idx; P.nidx = ni; P.pack = sbx_vfs_data(g->V, pi); P.npack = g->V->ino[pi].size; P.nobj = gbe32(idx + 8 + 255 * 4);
    }
}
// find sha in a pack: returns the entry offset or -1
SBX_HD static inline int64_t gpack_find(const GitPack &P, const uint8_t *sha) {
    const uint8_t *fan = P.idx + 8;
    uint32_t lo = sha[0] ? gbe32(fan + 4 * (sha[0] - 1)) : 0, hi = gbe32(fan + 4 * sha[0]);
    const uint8_t *shas = P.idx + 8 + 1024;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        int c = gshcmp(shas + 20ull * mid, sha);
        if (c == 0) {
            const uint8_t *off32 = shas + 20ull * P.nobj + 4ull * P.nobj;
            uint32_t o = gbe32(off32 + 4ull * mid);
            if (o & 0x80000000u) {
                const uint8_t *off64 = off32 + 4ull * P.nobj + 8ull * (o & 0x7fffffffu);
                return (int64_t)((uint64_t)gbe32(off64) << 32 | gbe32(off64 + 4));
            }
            return o;
        }
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    return -1;
}
SBX_HD static bool gread_obj(G *g, const uint8_t *sha, GitObj *o);
// apply a git delta to base -> new arena buffer
SBX_HD static SBX_NOINLINE uint8_t *gapply_delta(G *g, const uint8_t *base, uint32_t nbase, const uint8_t *dl, uint32_t ndl, uint32_t *outn) {
    uint32_t i = 0;
    auto varint = [&](uint64_t *v) { uint64_t r = 0; int sh = 0; uint8_t c; do { if (i >= ndl) return false; c = dl[i++]; r |= (uint64_t)(c & 127) << sh; sh += 7; } while (c & 128); *v = r; return true; };
    uint64_t sn, dn;
    if (!varint(&sn) || !varint(&dn) || sn != nbase) return 0;
    uint8_t *o = (uint8_t *)gal(g, dn + 1);
    if (!o) return 0;
    uint64_t on = 0;
    while (i < ndl) {
        uint8_t c = dl[i++];
        if (c & 0x80) {
            uint32_t off = 0, sz = 0;
            for (int b = 0; b < 4; b++) if (c & (1 << b)) { if (i >= ndl) return 0; off |= (uint32_t)dl[i++] << (8 * b); }
            for (int b = 0; b < 3; b++) if (c & (0x10 << b)) { if (i >= ndl) return 0; sz |= (uint32_t)dl[i++] << (8 * b); }
            if (sz == 0) sz = 0x10000;
            if ((uint64_t)off + sz > nbase || on + sz > dn) return 0;
            gcpy(o + on, base + off, sz); on += sz;
        } else if (c) {
            if (i + c > ndl || on + c > dn) return 0;
            gcpy(o + on, dl + i, c); on += c; i += c;
        } else return 0;
    }
    if (on != dn) return 0;
    o[dn] = 0; *outn = (uint32_t)dn;
    return o;
}
// read the object at pack offset `off` (deltas resolved iteratively; the chain's scratch is released)
SBX_HD static SBX_NOINLINE bool gpack_read(G *g, const GitPack &P, uint64_t off, GitObj *ob) {
    uint64_t mark = g->A->n;
    // walk the chain: record (offset, type) until a base object
    const int MAXD = 4096;
    uint64_t *chain = (uint64_t *)gal(g, 8ull * MAXD);
    if (!chain) return false;
    int nd = 0; int btype = 0;
    const uint8_t *refbase = 0;
    for (;;) {
        if (off >= P.npack || nd >= MAXD) return false;
        uint64_t p = off;
        uint8_t c = P.pack[p++]; int type = (c >> 4) & 7; uint64_t size = c & 15; int sh = 4;
        while (c & 0x80) { if (p >= P.npack) return false; c = P.pack[p++]; size |= (uint64_t)(c & 127) << sh; sh += 7; }
        (void)size;
        if (type == 6) {
            chain[nd++] = off;
            c = P.pack[p++]; uint64_t ofs = c & 127;
            while (c & 128) { ofs += 1; if (p >= P.npack) return false; c = P.pack[p++]; ofs = (ofs << 7) + (c & 127); }
            if (ofs > off) return false;
            off = off - ofs;
        } else if (type == 7) {
            chain[nd++] = off;
            if (p + 20 > P.npack) return false;
            int64_t bo = gpack_find(P, P.pack + p);
            if (bo < 0) { refbase = P.pack + p; break; }
            off = (uint64_t)bo;
        } else { btype = type; break; }
    }
    const uint8_t *cur; uint32_t ncur;
    if (refbase) {
        GitObj bo;
        if (!gread_obj(g, refbase, &bo)) return false;
        btype = bo.type; cur = bo.d; ncur = bo.n;
    } else {
        uint64_t p = off;
        uint8_t c = P.pack[p++]; uint64_t size = c & 15; int sh = 4;
        while (c & 0x80) { c = P.pack[p++]; size |= (uint64_t)(c & 127) << sh; sh += 7; }
        uint8_t *d = ginflate(g, P.pack + p, P.npack - p, (int64_t)size, &ncur);
        if (!d) return false;
        cur = d;
    }
    for (int k = nd - 1; k >= 0; k--) {
        uint64_t p = chain[k];
        uint8_t c = P.pack[p++]; int type = (c >> 4) & 7; uint64_t size = c & 15; int sh = 4;
        while (c & 0x80) { c = P.pack[p++]; size |= (uint64_t)(c & 127) << sh; sh += 7; }
        if (type == 6) { c = P.pack[p++]; while (c & 128) c = P.pack[p++]; }
        else p += 20;
        uint32_t ndl;
        uint8_t *dl = ginflate(g, P.pack + p, P.npack - p, (int64_t)size, &ndl);
        if (!dl) return false;
        uint32_t nn;
        uint8_t *nb = gapply_delta(g, cur, ncur, dl, ndl, &nn);
        if (!nb) return false;
        cur = nb; ncur = nn;
    }
    // move the result down over the scratch
    uint64_t o0 = (mark + 15) & ~15ull;
    uint8_t *dst = g->A->p + o0;
    if (dst != cur) { for (uint32_t k = 0; k < ncur; k++) dst[k] = cur[k]; }
    dst[ncur] = 0;
    g->A->n = o0 + ncur + 1;
    ob->type = btype; ob->d = dst; ob->n = ncur;
    return btype >= 1 && btype <= 4;
}
SBX_HD static SBX_NOINLINE bool gread_obj(G *g, const uint8_t *sha, GitObj *o) {
    GStr lp = gloose_path(g, sha);
    const uint8_t *d; uint32_t n;
    if (gv_read(g, lp, &d, &n)) {
        uint32_t on;
        uint8_t *u = ginflate(g, d, n, -1, &on);
        if (!u) return false;
        uint32_t sp = 0; while (sp < on && u[sp] != ' ') sp++;
        int t = sbx_eqs(u, sp, "blob") ? GOBJ_BLOB : sbx_eqs(u, sp, "tree") ? GOBJ_TREE : sbx_eqs(u, sp, "commit") ? GOBJ_COMMIT : sbx_eqs(u, sp, "tag") ? GOBJ_TAG : 0;
        uint32_t z = sp; while (z < on && u[z]) z++;
        if (!t || z >= on) return false;
        uint64_t sz = 0; for (uint32_t k = sp + 1; k < z; k++) sz = sz * 10 + (u[k] - '0');
        if (sz != on - z - 1) return false;
        o->type = t; o->d = u + z + 1; o->n = on - z - 1;
        return true;
    }
    gload_packs(g);
    for (int k = 0; k < g->npack; k++) {
        int64_t off = gpack_find(g->packs[k], sha);
        if (off >= 0) return gpack_read(g, g->packs[k], (uint64_t)off, o);
    }
    return false;
}
SBX_HD static SBX_NOINLINE bool ghas_obj(G *g, const uint8_t *sha) {
    if (gv_lookup(g, gloose_path(g, sha)) >= 0) return true;
    gload_packs(g);
    for (int k = 0; k < g->npack; k++) if (gpack_find(g->packs[k], sha) >= 0) return true;
    return false;
}
SBX_HD static SBX_NOINLINE bool gwrite_obj(G *g, int type, const uint8_t *d, uint32_t n, uint8_t *sha) {
    ghash_obj(type, d, n, sha);
    if (ghas_obj(g, sha)) return true;
    if (!g->zhead) { g->zhead = (int32_t *)gal(g, 4u << GZ_HBITS); g->zprev = (int32_t *)gal(g, 4u * GZ_WIN); }
    if (!g->zhead || !g->zprev) return false;
    uint64_t mark = g->A->n;
    const char *t = gtype_name(type);
    uint32_t nt = sbx_strlen(t);
    uint8_t *raw = (uint8_t *)gal(g, (uint64_t)n + 32);
    if (!raw) return false;
    uint32_t k = 0;
    gcpy(raw, (const uint8_t *)t, nt); k = nt; raw[k++] = ' ';
    char num[12]; int m = 0; uint32_t v = n; do { num[m++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (m) raw[k++] = (uint8_t)num[--m];
    raw[k++] = 0;
    gcpy(raw + k, d, n); k += n;
    uint64_t cap = (uint64_t)k + k / 8 + 64 + 5 * (k / 65535 + 1);
    uint8_t *z = (uint8_t *)gal(g, cap);
    if (!z) return false;
    int64_t zl = gz_deflate(raw, k, z, cap, g->zhead, g->zprev);
    if (zl < 0) return false;
    GStr lp = gloose_path(g, sha);
    bool ok = gv_write(g, lp, z, (uint32_t)zl, 0444);
    g->A->n = mark;
    return ok;
}
// unique abbreviation length (>= 7) of sha among the repository's objects
SBX_HD static SBX_NOINLINE int gabbrev_len(G *g, const uint8_t *sha) {
    int need = 7;
    uint8_t h[41]; ghex_to(h, sha);
    // loose: same fan-out directory
    GStr dir = gpath(g, "objects/", h, 2);
    for (uint32_t k = 0; k < g->V->n_ino; k++) {
        if (!sbx_vfs_under(g->V, (int)k, dir.p, dir.n, true)) continue;
        const SbxInode &I = g->V->ino[k];
        const uint8_t *p = g->V->paths + I.path_off + dir.n + 1; uint32_t n = I.path_len - dir.n - 1;
        if (n != 38 || sbx_eq(p, 38, h + 2, 38)) continue;
        int c = 0; while (c < 38 && p[c] == h[2 + c]) c++;
        if (c + 2 + 1 > need) need = c + 3;
    }
    gload_packs(g);
    for (int k = 0; k < g->npack; k++) {
        const GitPack &P = g->packs[k];
        const uint8_t *shas = P.idx + 8 + 1024;
        uint32_t lo = sha[0] ? gbe32(P.idx + 8 + 4 * (sha[0] - 1)) : 0, hi = gbe32(P.idx + 8 + 4 * sha[0]);
        for (uint32_t i = lo; i < hi; i++) {
            const uint8_t *o = shas + 20ull * i;
            if (gsheq(o, sha)) continue;
            uint8_t oh[41]; ghex_to(oh, o);
            int c = 0; while (c < 40 && oh[c] == h[c]) c++;
            if (c + 1 > need) need = c + 1;
        }
    }
    return need > 40 ? 40 : need;
}
SBX_HD static inline void gabbrev(G *g, SbxBuf *b, const uint8_t *sha) { ghex(b, sha, gnull(sha) ? 7 : gabbrev_len(g, sha)); }

// ------------------------------------------------------------------ config
SBX_HD static SBX_NOINLINE void gcfg_parse(G *g, const uint8_t *d, uint32_t n, uint8_t scope) {
    GStr sec{(const uint8_t *)"", 0}, sub{(const uint8_t *)"", 0};
    uint32_t i = 0;
    while (i < n) {
        while (i < n && (d[i] == ' ' || d[i] == '\t' || d[i] == '\r' || d[i] == '\n')) i++;
        if (i >= n) break;
        if (d[i] == '#' || d[i] == ';') { while (i < n && d[i] != '\n') i++; continue; }
        if (d[i] == '[') {
            uint32_t s = ++i;
            while (i < n && d[i] != ']' && d[i] != ' ' && d[i] != '\t' && d[i] != '\n') i++;
            sec = GStr{d + s, i - s}; sub = GStr{(const uint8_t *)"", 0};
            // [a.b] (deprecated subsection)
            for (uint32_t k = 0; k < sec.n; k++) if (sec.p[k] == '.') { sub = GStr{sec.p + k + 1, sec.n - k - 1}; sec.n = k; break; }
            while (i < n && (d[i] == ' ' || d[i] == '\t')) i++;
            if (i < n && d[i] == '"') {
                uint8_t *b = (uint8_t *)gal(g, n - i + 1); uint32_t bn = 0; if (!b) return;
                i++;
                while (i < n && d[i] != '"' && d[i] != '\n') { if (d[i] == '\\' && i + 1 < n) i++; b[bn++] = d[i++]; }
                sub = GStr{b, bn};
                if (i < n && d[i] == '"') i++;
            }
            while (i < n && d[i] != ']' && d[i] != '\n') i++;
            if (i < n && d[i] == ']') i++;
            continue;
        }
        uint32_t ks = i;
        while (i < n && ((d[i] >= 'a' && d[i] <= 'z') || (d[i] >= 'A' && d[i] <= 'Z') || (d[i] >= '0' && d[i] <= '9') || d[i] == '-')) i++;
        GStr key{d + ks, i - ks};
        while (i < n && (d[i] == ' ' || d[i] == '\t')) i++;
        GitCfgE e; e.sec = sec; e.sub = sub; e.key = key; e.scope = scope; e.noval = true; e.val = GStr{(const uint8_t *)"true", 4};
        if (i < n && d[i] == '=') {
            i++;
            uint8_t *b = (uint8_t *)gal(g, n - i + 1); uint32_t bn = 0; if (!b) return;
            bool q = false; uint32_t trail = 0;
            while (i < n && (d[i] == ' ' || d[i] == '\t')) i++;
            while (i < n) {
                uint8_t c = d[i];
                if (c == '\n' && !q) break;
                if (!q && (c == '#' || c == ';')) { while (i < n && d[i] != '\n') i++; break; }
                if (c == '"') { q = !q; i++; trail = bn; continue; }
                if (c == '\\' && i + 1 < n) {
                    uint8_t x = d[i + 1]; i += 2;
                    if (x == '\n') continue;
                    b[bn++] = x == 'n' ? '\n' : x == 't' ? '\t' : x == 'b' ? '\b' : x; trail = bn; continue;
                }
                b[bn++] = c; i++;
                if (q || !(c == ' ' || c == '\t' || c == '\r')) trail = bn;
            }
            e.val = GStr{b, trail}; e.noval = false;
        } else { while (i < n && d[i] != '\n') i++; }
        if (g->ncfg >= g->cap_cfg) {
            int nc = g->cap_cfg * 2 + 16;
            GitCfgE *ne = (GitCfgE *)gal(g, sizeof(GitCfgE) * nc); if (!ne) return;
            for (int k = 0; k < g->ncfg; k++) ne[k] = g->cfg[k];
            g->cfg = ne; g->cap_cfg = nc;
        }
        g->cfg[g->ncfg++] = e;
    }
}
SBX_HD static SBX_NOINLINE GStr ghome_path(G *g, const char *rest) {
    // $HOME (the jail's /workspace) as a VFS path
    const ShVar *h = sh_getvar(g->S, (const uint8_t *)"HOME", 4);
    uint8_t *rel = (uint8_t *)gal(g, SBX_PATH_MAX + 64);
    if (!rel || !h) return GStr{(const uint8_t *)"", 0};
    int r = sbx_path_norm(g->S->cwd, g->S->ncwd, h->val, h->vlen, rel);
    if (r < 0) return GStr{(const uint8_t *)"", 0};
    uint32_t o = (uint32_t)r; uint32_t nr = sbx_strlen(rest);
    if (o) rel[o++] = '/';
    gcpy(rel + o, (const uint8_t *)rest, nr); o += nr;
    return GStr{rel, o};
}
SBX_HD static SBX_NOINLINE void gcfg_load(G *g) {
    if (g->cfg_loaded) return;
    g->cfg_loaded = true;
    const uint8_t *d; uint32_t n;
    GStr x = ghome_path(g, ".config/git/config");
    if (x.n && gv_read(g, x, &d, &n)) gcfg_parse(g, d, n, 1);
    GStr h = ghome_path(g, ".gitconfig");
    if (h.n && gv_read(g, h, &d, &n)) gcfg_parse(g, d, n, 1);
    if (g->found && gv_read(g, gpath(g, "config"), &d, &n)) gcfg_parse(g, d, n, 2);
    for (int k = 0; k < g->novr; k++) {
        if (g->ncfg >= g->cap_cfg) {
            int nc = g->cap_cfg * 2 + 16;
            GitCfgE *ne = (GitCfgE *)gal(g, sizeof(GitCfgE) * nc); if (!ne) return;
            for (int j = 0; j < g->ncfg; j++) ne[j] = g->cfg[j];
            g->cfg = ne; g->cap_cfg = nc;
        }
        g->cfg[g->ncfg++] = g->ovr[k];
    }
}
// key: "section.key" or "section.sub.key" (subsection may contain dots)
SBX_HD static SBX_NOINLINE bool gcfg_split(GStr k, GStr *sec, GStr *sub, GStr *key) {
    int a = -1, b = -1;
    for (uint32_t i = 0; i < k.n; i++) if (k.p[i] == '.') { if (a < 0) a = (int)i; b = (int)i; }
    if (a < 0 || b == (int)k.n - 1 || a == 0) return false;
    *sec = GStr{k.p, (uint32_t)a};
    *key = GStr{k.p + b + 1, k.n - b - 1};
    *sub = a == b ? GStr{(const uint8_t *)"", 0} : GStr{k.p + a + 1, (uint32_t)(b - a - 1)};
    return true;
}
SBX_HD static SBX_NOINLINE const GitCfgE *gcfg_get(G *g, const char *name) {
    gcfg_load(g);
    GStr sec, sub, key;
    if (!gcfg_split(gs(name), &sec, &sub, &key)) return 0;
    for (int k = g->ncfg - 1; k >= 0; k--) {
        const GitCfgE &e = g->cfg[k];
        if (gieq(e.sec.p, e.sec.n, sec.p, sec.n) && sbx_eq(e.sub.p, e.sub.n, sub.p, sub.n) && gieq(e.key.p, e.key.n, key.p, key.n)) return &e;
    }
    return 0;
}
SBX_HD static inline bool gcfg_bool(G *g, const char *name, bool def) {
    const GitCfgE *e = gcfg_get(g, name);
    if (!e) return def;
    GStr v = e->val;
    if (gieq(v.p, v.n, (const uint8_t *)"false", 5) || gieq(v.p, v.n, (const uint8_t *)"no", 2) || gieq(v.p, v.n, (const uint8_t *)"off", 3) || sbx_eqs(v.p, v.n, "0") || v.n == 0) return false;
    return true;
}

// ------------------------------------------------------------------ dates and identities
SBX_HD static inline int64_t gdays_from_civil(int64_t y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (int64_t)doe - 719468;
}
SBX_HD static inline void gcivil(int64_t z, int64_t *y, unsigned *m, unsigned *d) {
    z += 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = (unsigned)(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t yy = (int64_t)yoe + era * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    *d = doy - (153 * mp + 2) / 5 + 1;
    *m = mp < 10 ? mp + 3 : mp - 9;
    *y = yy + (*m <= 2);
}
// git's default date format: "Wed Dec 9 23:11:13 2026 +0000" (fmt 0), rfc2822 (1), iso (2), short (3), iso-strict (4)
SBX_HD static SBX_NOINLINE void gfmt_date(SbxBuf *b, int64_t t, int tz, int fmt) {
    static const char *wd[] = {"Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"};
    static const char *mn[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    int tzm = (tz / 100) * 60 + tz % 100;
    int64_t lt = t + (int64_t)tzm * 60;
    int64_t days = lt >= 0 ? lt / 86400 : -((-lt + 86399) / 86400);
    int64_t secs = lt - days * 86400;
    int64_t y; unsigned m, d; gcivil(days, &y, &m, &d);
    int w = (int)(((days % 7) + 7) % 7);
    int hh = (int)(secs / 3600), mi = (int)(secs / 60 % 60), ss = (int)(secs % 60);
    auto tzs = [&](bool colon) { sb_c(b, tz < 0 ? '-' : '+'); int a = tz < 0 ? -tz : tz; sb_upad(b, (uint64_t)(a / 100), 2, '0'); if (colon) sb_c(b, ':'); sb_upad(b, (uint64_t)(a % 100), 2, '0'); };
    if (fmt == 0) {
        sb_s(b, wd[w]); sb_c(b, ' '); sb_s(b, mn[m - 1]); sb_c(b, ' '); sb_u(b, d); sb_c(b, ' ');
        sb_upad(b, (uint64_t)hh, 2, '0'); sb_c(b, ':'); sb_upad(b, (uint64_t)mi, 2, '0'); sb_c(b, ':'); sb_upad(b, (uint64_t)ss, 2, '0');
        sb_c(b, ' '); sb_i(b, y); sb_c(b, ' '); tzs(false);
    } else if (fmt == 1) {
        sb_s(b, wd[w]); sb_s(b, ", "); sb_u(b, d); sb_c(b, ' '); sb_s(b, mn[m - 1]); sb_c(b, ' '); sb_i(b, y); sb_c(b, ' ');
        sb_upad(b, (uint64_t)hh, 2, '0'); sb_c(b, ':'); sb_upad(b, (uint64_t)mi, 2, '0'); sb_c(b, ':'); sb_upad(b, (uint64_t)ss, 2, '0'); sb_c(b, ' '); tzs(false);
    } else if (fmt == 2 || fmt == 4) {
        sb_i(b, y); sb_c(b, '-'); sb_upad(b, m, 2, '0'); sb_c(b, '-'); sb_upad(b, d, 2, '0'); sb_c(b, fmt == 4 ? 'T' : ' ');
        sb_upad(b, (uint64_t)hh, 2, '0'); sb_c(b, ':'); sb_upad(b, (uint64_t)mi, 2, '0'); sb_c(b, ':'); sb_upad(b, (uint64_t)ss, 2, '0');
        if (fmt == 2) { sb_c(b, ' '); tzs(false); } else tzs(true);
    } else {
        sb_i(b, y); sb_c(b, '-'); sb_upad(b, m, 2, '0'); sb_c(b, '-'); sb_upad(b, d, 2, '0');
    }
}
// parse GIT_*_DATE forms: "@N [tz]", "N tz", "YYYY-MM-DD[T ]HH:MM[:SS][ ]{Z|+hhmm|+hh:mm}", RFC 2822
SBX_HD static SBX_NOINLINE bool gparse_date(const uint8_t *s, uint32_t n, int64_t *t, int *tz) {
    uint32_t i = 0;
    auto ws = [&]() { while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == ',')) i++; };
    auto num = [&](int64_t *v, int *digits) { int64_t r = 0; int c = 0; while (i < n && s[i] >= '0' && s[i] <= '9') { r = r * 10 + (s[i] - '0'); i++; c++; } *v = r; if (digits) *digits = c; return c > 0; };
    auto ptz = [&](int *z) -> bool {
        ws();
        if (i < n && (s[i] == 'Z' || s[i] == 'z')) { i++; *z = 0; return true; }
        if (i < n && (s[i] == '+' || s[i] == '-')) {
            bool neg = s[i] == '-'; i++;
            int64_t a; int dg;
            if (!num(&a, &dg)) return false;
            int v;
            if (dg <= 2) { v = (int)a * 100; if (i < n && s[i] == ':') { i++; int64_t mm; if (!num(&mm, 0)) return false; v += (int)mm; } }
            else v = (int)a;
            *z = neg ? -v : v; return true;
        }
        return false;
    };
    ws();
    *tz = 0;
    if (i < n && s[i] == '@') {
        i++; int64_t v; if (!num(&v, 0)) return false;
        *t = v; int z; if (ptz(&z)) *tz = z;
        return true;
    }
    static const char *mn[] = {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"};
    // RFC 2822: [Wkd,] DD Mon YYYY HH:MM:SS +zzzz
    if (i < n && ((s[i] | 32) >= 'a' && (s[i] | 32) <= 'z')) {
        while (i < n && s[i] != ' ' && s[i] != ',') i++;
        ws();
    }
    uint32_t save = i;
    int64_t a; int dg;
    if (!num(&a, &dg)) return false;
    if (dg >= 9 && (i >= n || s[i] == ' ')) {   // "N tz"
        *t = a; int z; if (ptz(&z)) *tz = z; return true;
    }
    int64_t y, mo, d, hh = 0, mi = 0, ss = 0;
    if (i < n && s[i] == '-' && dg == 4) {
        y = a; i++; if (!num(&mo, 0) || i >= n || s[i] != '-') return false; i++; if (!num(&d, 0)) return false;
        if (i < n && (s[i] == 'T' || s[i] == ' ')) {
            i++;
            if (num(&hh, 0)) { if (i < n && s[i] == ':') { i++; num(&mi, 0); } if (i < n && s[i] == ':') { i++; num(&ss, 0); } }
        }
    } else {
        i = save; num(&d, 0); ws();
        int mm = -1;
        for (int k = 0; k < 12; k++) if (i + 3 <= n && glower(s[i]) == mn[k][0] && glower(s[i + 1]) == mn[k][1] && glower(s[i + 2]) == mn[k][2]) mm = k;
        if (mm < 0) return false;
        mo = mm + 1;
        while (i < n && s[i] != ' ') i++;
        ws(); if (!num(&y, 0)) return false; ws();
        if (num(&hh, 0)) { if (i < n && s[i] == ':') { i++; num(&mi, 0); } if (i < n && s[i] == ':') { i++; num(&ss, 0); } }
    }
    if (mo < 1 || mo > 12 || d < 1 || d > 31) return false;
    int z = 0; ptz(&z);
    *tz = z;
    int zm = (z / 100) * 60 + z % 100;
    *t = gdays_from_civil(y, (unsigned)mo, (unsigned)d) * 86400 + hh * 3600 + mi * 60 + ss - (int64_t)zm * 60;
    return true;
}
SBX_HD static inline int64_t gnow(G *g) {
    if (g->now) return g->now;
#ifdef __CUDA_ARCH__
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    g->now = (int64_t)(t / 1000000000ull);
#else
    g->now = (int64_t)time(0);
#endif
    return g->now;
}
SBX_HD static inline const ShVar *genv(G *g, const char *name) {
    const ShVar *v = sh_getvar(g->S, (const uint8_t *)name, sbx_strlen(name));
    return v && (v->flags & SHV_EXPORT) ? v : 0;
}
// strip git's "crud" from both ends of an ident part
SBX_HD static inline GStr gcrud(GStr s) {
    auto crud = [](uint8_t c) { return c <= 32 || c == '.' || c == ',' || c == ':' || c == ';' || c == '<' || c == '>' || c == '"' || c == '\\' || c == '\''; };
    while (s.n && crud(s.p[0])) { s.p++; s.n--; }
    while (s.n && crud(s.p[s.n - 1])) s.n--;
    return s;
}
// "Name <email> time tz" of the author (who=0) or committer (who=1). strict: fail like git when unknown.
SBX_HD static SBX_NOINLINE bool gident(G *g, int who, bool strict, GStr *out, const GStr *date_override = 0) {
    const ShVar *vn = genv(g, who ? "GIT_COMMITTER_NAME" : "GIT_AUTHOR_NAME");
    const ShVar *ve = genv(g, who ? "GIT_COMMITTER_EMAIL" : "GIT_AUTHOR_EMAIL");
    const ShVar *vd = genv(g, who ? "GIT_COMMITTER_DATE" : "GIT_AUTHOR_DATE");
    GStr name, email;
    bool name_given = false, email_given = false;
    if (vn) { name = GStr{vn->val, vn->vlen}; name_given = true; }
    else { const GitCfgE *e = gcfg_get(g, who ? "committer.name" : "author.name"); if (!e) e = gcfg_get(g, "user.name"); if (e) { name = e->val; name_given = true; } else name = gs("agent"); }
    if (ve) { email = GStr{ve->val, ve->vlen}; email_given = true; }
    else {
        const GitCfgE *e = gcfg_get(g, who ? "committer.email" : "author.email"); if (!e) e = gcfg_get(g, "user.email");
        if (!e) { const ShVar *em = genv(g, "EMAIL"); if (em) { email = GStr{em->val, em->vlen}; email_given = true; } }
        if (e) { email = e->val; email_given = true; }
        if (!email_given) email = gs("agent@agent.(none)");
    }
    if (strict && !email_given) {
        sb_s(g->err, "Author identity unknown\n\n*** Please tell me who you are.\n\nRun\n\n  git config --global user.email \"you@example.com\"\n"
                     "  git config --global user.name \"Your Name\"\n\nto set your account's default identity.\n"
                     "Omit --global to set the identity only in this repository.\n\n");
        sb_s(g->err, "fatal: unable to auto-detect email address (got 'agent@agent.(none)')\n");
        return false;
    }
    (void)name_given;
    name = gcrud(name);
    if (strict && name.n == 0) {
        sb_s(g->err, "fatal: empty ident name (for <"); sb_gs(g->err, email); sb_s(g->err, ">) not allowed\n");
        return false;
    }
    email = gcrud(email);
    int64_t t; int tz = 0;
    if (date_override) { if (!gparse_date(date_override->p, date_override->n, &t, &tz)) { sb_s(g->err, "fatal: invalid date format: "); sb_gs(g->err, *date_override); sb_c(g->err, '\n'); return false; } }
    else if (vd) { if (!gparse_date(vd->val, vd->vlen, &t, &tz)) { sb_s(g->err, "fatal: invalid date format: "); sb_put(g->err, vd->val, vd->vlen); sb_c(g->err, '\n'); return false; } }
    else t = gnow(g);
    GB b; gb_init(&b, g, name.n + email.n + 40);
    gb_put(&b, name.p, name.n); gb_s(&b, " <"); gb_put(&b, email.p, email.n); gb_s(&b, "> ");
    if (t < 0) { gb_c(&b, '-'); gb_u(&b, (uint64_t)-t); } else gb_u(&b, (uint64_t)t);
    gb_c(&b, ' '); gb_c(&b, tz < 0 ? '-' : '+');
    int a = tz < 0 ? -tz : tz;
    gb_c(&b, (uint8_t)('0' + a / 1000 % 10)); gb_c(&b, (uint8_t)('0' + a / 100 % 10)); gb_c(&b, (uint8_t)('0' + a / 10 % 10)); gb_c(&b, (uint8_t)('0' + a % 10));
    *out = GStr{b.p, b.n};
    return !g->oom;
}
// split an ident line "Name <email> time tz"
SBX_HD static SBX_NOINLINE void gident_split(GStr id, GStr *name, GStr *email, int64_t *t, int *tz) {
    uint32_t lt = 0; while (lt < id.n && id.p[lt] != '<') lt++;
    uint32_t gt = lt; while (gt < id.n && id.p[gt] != '>') gt++;
    uint32_t ne = lt; while (ne > 0 && id.p[ne - 1] == ' ') ne--;
    if (name) *name = GStr{id.p, ne};
    if (email) *email = GStr{id.p + (lt < id.n ? lt + 1 : lt), gt > lt ? gt - lt - 1 : 0};
    uint32_t i = gt + 1; while (i < id.n && id.p[i] == ' ') i++;
    int64_t v = 0; bool neg = false; if (i < id.n && id.p[i] == '-') { neg = true; i++; }
    while (i < id.n && id.p[i] >= '0' && id.p[i] <= '9') v = v * 10 + (id.p[i++] - '0');
    if (t) *t = neg ? -v : v;
    while (i < id.n && id.p[i] == ' ') i++;
    int z = 0; bool zn = false;
    if (i < id.n && (id.p[i] == '+' || id.p[i] == '-')) { zn = id.p[i] == '-'; i++; while (i < id.n && id.p[i] >= '0' && id.p[i] <= '9') z = z * 10 + (id.p[i++] - '0'); }
    if (tz) *tz = zn ? -z : z;
}

// ------------------------------------------------------------------ refs
SBX_HD static SBX_NOINLINE bool gread_ref_raw(G *g, GStr name, GStr *val) {
    const uint8_t *d; uint32_t n;
    if (gv_read(g, gpath(g, "", name.p, name.n), &d, &n)) {
        while (n && (d[n - 1] == '\n' || d[n - 1] == ' ' || d[n - 1] == '\r')) n--;
        *val = GStr{d, n}; return true;
    }
    if (gv_read(g, gpath(g, "packed-refs"), &d, &n)) {
        uint32_t i = 0;
        while (i < n) {
            uint32_t e = i; while (e < n && d[e] != '\n') e++;
            if (e - i > 41 && d[i] != '#' && d[i] != '^' && d[i + 40] == ' ' && sbx_eq(d + i + 41, e - i - 41, name.p, name.n)) { *val = GStr{d + i, 40}; return true; }
            i = e + 1;
        }
    }
    return false;
}
// resolve a ref name to a sha (following symrefs). *target: final ref name (for HEAD -> refs/heads/x).
SBX_HD static SBX_NOINLINE bool gresolve_ref(G *g, GStr name, uint8_t *sha, GStr *target = 0) {
    for (int depth = 0; depth < 5; depth++) {
        if (target) *target = name;
        GStr v;
        if (!gread_ref_raw(g, name, &v)) return false;
        if (v.n >= 5 && sbx_eq(v.p, 5, (const uint8_t *)"ref: ", 5)) { name = GStr{v.p + 5, v.n - 5}; continue; }
        if (v.n < 40) return false;
        return gunhex(v.p, sha);
    }
    return false;
}
// HEAD: symbolic target (refs/heads/x) or detached; *born: the target exists
SBX_HD static SBX_NOINLINE bool ghead(G *g, uint8_t *sha, GStr *branch, bool *detached) {
    GStr v; *detached = false; *branch = GStr{(const uint8_t *)"", 0};
    if (!gread_ref_raw(g, gs("HEAD"), &v)) return false;
    if (v.n >= 5 && sbx_eq(v.p, 5, (const uint8_t *)"ref: ", 5)) {
        *branch = GStr{v.p + 5, v.n - 5};
        return gresolve_ref(g, *branch, sha);
    }
    *detached = true;
    return v.n >= 40 && gunhex(v.p, sha);
}
SBX_HD static inline GStr gshort_ref(GStr r) {
    if (gpre(r.p, r.n, "refs/heads/")) return GStr{r.p + 11, r.n - 11};
    if (gpre(r.p, r.n, "refs/tags/")) return GStr{r.p + 10, r.n - 10};
    if (gpre(r.p, r.n, "refs/remotes/")) return GStr{r.p + 13, r.n - 13};
    return r;
}
SBX_HD static SBX_NOINLINE void greflog_append(G *g, GStr ref, const uint8_t *old, const uint8_t *nw, GStr msg) {
    GStr id;
    // reflog identity: never fails (git uses the non-strict committer ident)
    SbxBuf *e0 = g->err; SbxBuf nul{0, 0, 0, 0}; g->err = &nul;
    bool ok = gident(g, 1, false, &id);
    g->err = e0;
    if (!ok) return;
    GStr lp = gpath(g, "logs/", ref.p, ref.n);
    const uint8_t *d = 0; uint32_t n = 0;
    gv_read(g, lp, &d, &n);
    GB b; gb_init(&b, g, n + 160 + msg.n);
    gb_put(&b, d, n);
    uint8_t z[20] = {0};
    gb_hex(&b, old ? old : z); gb_c(&b, ' '); gb_hex(&b, nw ? nw : z); gb_c(&b, ' ');
    gb_put(&b, id.p, id.n); gb_c(&b, '\t');
    for (uint32_t k = 0; k < msg.n; k++) gb_c(&b, msg.p[k] == '\n' ? ' ' : msg.p[k]);
    gb_c(&b, '\n');
    if (!g->oom) gv_write(g, lp, b.p, b.n);
}
SBX_HD static SBX_NOINLINE bool gwrite_ref(G *g, GStr ref, const uint8_t *sha, GStr msg, bool log = true) {
    uint8_t old[20]; bool had = gresolve_ref(g, ref, old);
    if (had && gsheq(old, sha) && log) return true;        // git skips a ref (and its reflog) whose value does not change
    uint8_t line[41]; ghex_to(line, sha); line[40] = '\n';
    if (!gv_write(g, gpath(g, "", ref.p, ref.n), line, 41)) return false;
    if (log && msg.n) greflog_append(g, ref, had ? old : 0, sha, msg);
    return true;
}
SBX_HD static SBX_NOINLINE void gwrite_orig_head(G *g, const uint8_t *sha) {
    uint8_t line[41]; ghex_to(line, sha); line[40] = '\n';
    gv_write(g, gpath(g, "ORIG_HEAD"), line, 41);
}
// update HEAD's branch (or detached HEAD) to sha, with reflogs for both
SBX_HD static SBX_NOINLINE bool gupdate_head(G *g, const uint8_t *sha, GStr msg) {
    GStr v;
    uint8_t old[20]; uint8_t *po = 0;
    if (gread_ref_raw(g, gs("HEAD"), &v) && v.n >= 5 && sbx_eq(v.p, 5, (const uint8_t *)"ref: ", 5)) {
        GStr br{v.p + 5, v.n - 5};
        br = GStr{gdup(g, br.p, br.n), br.n};
        if (gresolve_ref(g, br, old)) po = old;
        if (!gwrite_ref(g, br, sha, msg)) return false;
        greflog_append(g, gs("HEAD"), po, sha, msg);
        return true;
    }
    if (gresolve_ref(g, gs("HEAD"), old)) po = old;
    if (po && gsheq(old, sha)) return true;
    uint8_t line[41]; ghex_to(line, sha); line[40] = '\n';
    if (!gv_write(g, gpath(g, "HEAD"), line, 41)) return false;
    greflog_append(g, gs("HEAD"), po, sha, msg);
    return true;
}
SBX_HD static SBX_NOINLINE bool gset_head_sym(G *g, GStr ref) {
    GB b; gb_init(&b, g, ref.n + 8);
    gb_s(&b, "ref: "); gb_put(&b, ref.p, ref.n); gb_c(&b, '\n');
    return !g->oom && gv_write(g, gpath(g, "HEAD"), b.p, b.n);
}
SBX_HD static SBX_NOINLINE void gdelete_ref(G *g, GStr ref) {
    gv_unlink(g, gpath(g, "", ref.p, ref.n));
    gv_unlink(g, gpath(g, "logs/", ref.p, ref.n));
    const uint8_t *d; uint32_t n;
    GStr pr = gpath(g, "packed-refs");
    if (gv_read(g, pr, &d, &n)) {
        GB b; gb_init(&b, g, n + 1);
        uint32_t i = 0; bool drop_peel = false, changed = false;
        while (i < n) {
            uint32_t e = i; while (e < n && d[e] != '\n') e++;
            bool drop = false;
            if (d[i] == '^') drop = drop_peel;
            else { drop_peel = false; if (e - i > 41 && d[i] != '#' && sbx_eq(d + i + 41, e - i - 41, ref.p, ref.n)) { drop = true; drop_peel = true; } }
            if (drop) changed = true; else { gb_put(&b, d + i, e - i); gb_c(&b, '\n'); }
            i = e + 1;
        }
        if (changed) gv_write(g, pr, b.p, b.n);
    }
}
// all refs under prefix (e.g. "refs/heads/"), sorted, loose overriding packed
struct GitRef { GStr name; uint8_t sha[20]; };
SBX_HD static SBX_NOINLINE int glist_refs(G *g, const char *prefix, GitRef **out) {
    GStr dir = gpath(g, prefix);
    uint32_t nd = dir.n; while (nd && dir.p[nd - 1] == '/') nd--;
    int cap = 16, n = 0;
    for (uint32_t k = 0; k < g->V->n_ino; k++) if (sbx_vfs_under(g->V, (int)k, dir.p, nd, false)) cap++;
    const uint8_t *pd; uint32_t pn = 0;
    bool havep = gv_read(g, gpath(g, "packed-refs"), &pd, &pn);
    if (havep) for (uint32_t k = 0; k < pn; k++) if (pd[k] == '\n') cap++;
    GitRef *r = (GitRef *)gal(g, sizeof(GitRef) * cap);
    if (!r) return 0;
    uint32_t np = sbx_strlen(prefix);
    for (uint32_t k = 0; k < g->V->n_ino; k++) {
        if (!sbx_vfs_under(g->V, (int)k, dir.p, nd, false)) continue;
        const SbxInode &I = g->V->ino[k];
        if (I.flags & SBX_I_DIR) continue;
        const uint8_t *p = g->V->paths + I.path_off + g->ngd + 1; uint32_t pl = I.path_len - g->ngd - 1;
        const uint8_t *d = sbx_vfs_data(g->V, (int)k);
        if (I.size < 40 || !gunhex(d, r[n].sha)) continue;
        r[n].name = GStr{p, pl}; n++;
    }
    if (havep) {
        uint32_t i = 0;
        while (i < pn) {
            uint32_t e = i; while (e < pn && pd[e] != '\n') e++;
            if (e - i > 41 && pd[i] != '#' && pd[i] != '^' && gpre(pd + i + 41, e - i - 41, prefix)) {
                GStr nm{pd + i + 41, e - i - 41};
                bool dup = false;
                for (int j = 0; j < n; j++) if (sbx_eq(r[j].name.p, r[j].name.n, nm.p, nm.n)) dup = true;
                if (!dup && n < cap && gunhex(pd + i, r[n].sha)) { r[n].name = nm; n++; }
            }
            i = e + 1;
        }
    }
    (void)np;
    // insertion sort by name
    for (int a = 1; a < n; a++) { GitRef t = r[a]; int b = a - 1; while (b >= 0 && sbx_cmp(r[b].name.p, r[b].name.n, t.name.p, t.name.n) > 0) { r[b + 1] = r[b]; b--; } r[b + 1] = t; }
    *out = r;
    return n;
}

// ------------------------------------------------------------------ commits and trees
SBX_HD static SBX_NOINLINE bool gparse_commit(G *g, const GitObj &o, GitCommit *c) {
    c->npar = 0; c->par = 0; c->ctime = 0; c->ctz = 0;
    c->author = c->committer = c->msg = GStr{(const uint8_t *)"", 0};
    int maxp = 0; for (uint32_t k = 0; k + 7 < o.n; k++) if (o.d[k] == '\n' && sbx_eq(o.d + k + 1, 7, (const uint8_t *)"parent ", 7)) maxp++;
    c->par = (uint8_t (*)[20])gal(g, 20ull * (maxp + 1));
    if (!c->par) return false;
    uint32_t i = 0; bool tree = false;
    while (i < o.n) {
        uint32_t e = i; while (e < o.n && o.d[e] != '\n') e++;
        if (e == i) { c->msg = GStr{o.d + e + 1 <= o.d + o.n ? o.d + e + 1 : o.d + o.n, e + 1 <= o.n ? o.n - e - 1 : 0}; break; }
        const uint8_t *l = o.d + i; uint32_t ln = e - i;
        if (ln >= 45 && sbx_eq(l, 5, (const uint8_t *)"tree ", 5)) tree = gunhex(l + 5, c->tree);
        else if (ln >= 47 && sbx_eq(l, 7, (const uint8_t *)"parent ", 7) && c->npar < maxp) { if (gunhex(l + 7, c->par[c->npar])) c->npar++; }
        else if (ln > 7 && sbx_eq(l, 7, (const uint8_t *)"author ", 7)) c->author = GStr{l + 7, ln - 7};
        else if (ln > 10 && sbx_eq(l, 10, (const uint8_t *)"committer ", 10)) { c->committer = GStr{l + 10, ln - 10}; gident_split(c->committer, 0, 0, &c->ctime, &c->ctz); }
        i = e + 1;
    }
    return tree;
}
SBX_HD static SBX_NOINLINE bool gread_commit(G *g, const uint8_t *sha, GitCommit *c) {
    GitObj o;
    if (!gread_obj(g, sha, &o)) return false;
    // peel tags
    for (int d = 0; d < 8 && o.type == GOBJ_TAG; d++) {
        uint8_t t[20];
        if (o.n < 47 || !gunhex(o.d + 7, t) || !gread_obj(g, t, &o)) return false;
    }
    if (o.type != GOBJ_COMMIT) return false;
    return gparse_commit(g, o, c);
}
// flatten a tree into sorted file entries (paths relative to the root, optional prefix filter)
SBX_HD static SBX_NOINLINE bool gflatten_tree(G *g, const uint8_t *tree_sha, GitEnt **out, int *nout, bool with_dirs = false) {
    struct Fr { const uint8_t *d; uint32_t n, pos; const uint8_t *pre; uint32_t npre; };
    const int MAXD = 256;
    Fr *st = (Fr *)gal(g, sizeof(Fr) * MAXD);
    if (!st) return false;
    int cap = 64, n = 0;
    GitEnt *e = (GitEnt *)gal(g, sizeof(GitEnt) * cap);
    if (!e) return false;
    int sp = 0;
    GitObj o;
    if (gnull(tree_sha)) { *out = e; *nout = 0; return true; }
    if (!gread_obj(g, tree_sha, &o) || o.type != GOBJ_TREE) return false;
    st[sp++] = Fr{o.d, o.n, 0, (const uint8_t *)"", 0};
    while (sp > 0) {
        Fr &f = st[sp - 1];
        if (f.pos >= f.n) { sp--; continue; }
        uint32_t i = f.pos; uint32_t mode = 0;
        while (i < f.n && f.d[i] != ' ') { mode = mode * 8 + (f.d[i] - '0'); i++; }
        uint32_t ns = ++i; while (i < f.n && f.d[i]) i++;
        if (i + 21 > f.n) return false;
        const uint8_t *nm = f.d + ns; uint32_t nn = i - ns;
        const uint8_t *sha = f.d + i + 1;
        f.pos = i + 21;
        uint8_t *full = (uint8_t *)gal(g, f.npre + nn + 2);
        if (!full) return false;
        gcpy(full, f.pre, f.npre); gcpy(full + f.npre, nm, nn);
        uint32_t fl = f.npre + nn;
        if (mode == 040000) {
            if (with_dirs) {
                if (n >= cap) { int nc = cap * 2; GitEnt *ne = (GitEnt *)gal(g, sizeof(GitEnt) * nc); if (!ne) return false; for (int k = 0; k < n; k++) ne[k] = e[k]; e = ne; cap = nc; }
                e[n].path = full; e[n].n = fl; e[n].mode = mode; gcpy(e[n].sha, sha, 20); e[n].ino = -1; e[n].has_sha = 1; n++;
            }
            GitObj so;
            if (!gread_obj(g, sha, &so) || so.type != GOBJ_TREE || sp >= MAXD) return false;
            full[fl] = '/';
            st[sp++] = Fr{so.d, so.n, 0, full, fl + 1};
            continue;
        }
        if (n >= cap) { int nc = cap * 2; GitEnt *ne = (GitEnt *)gal(g, sizeof(GitEnt) * nc); if (!ne) return false; for (int k = 0; k < n; k++) ne[k] = e[k]; e = ne; cap = nc; }
        e[n].path = full; e[n].n = fl; e[n].mode = mode; gcpy(e[n].sha, sha, 20); e[n].ino = -1; e[n].has_sha = 1; n++;
    }
    *out = e; *nout = n;
    return true;
}
// tree entries -> tree objects (entries sorted in index order, paths with '/'). Returns the root tree sha.
struct GTKid { uint32_t mode; const uint8_t *name; uint32_t nn; uint8_t sha[20]; };
SBX_HD static SBX_NOINLINE bool gbuild_tree(G *g, const GitEnt *e, int n, uint8_t *root) {
    struct Lv { const uint8_t *path; uint32_t plen; int kid0; };
    const int MAXD = 256;
    Lv *lv = (Lv *)gal(g, sizeof(Lv) * MAXD);
    GTKid *kids = (GTKid *)gal(g, sizeof(GTKid) * (n + MAXD + 1));
    if (!lv || !kids) return false;
    int nl = 0, nk = 0;
    lv[nl++] = Lv{(const uint8_t *)"", 0, 0};
    auto close = [&]() -> bool {
        Lv L = lv[--nl];
        uint32_t sz = 0;
        for (int k = L.kid0; k < nk; k++) sz += 7 + kids[k].nn + 1 + 20;
        uint8_t *buf = (uint8_t *)gal(g, sz + 1);
        if (!buf) return false;
        uint32_t o = 0;
        for (int k = L.kid0; k < nk; k++) {
            uint32_t m = kids[k].mode; char t[8]; int tn = 0;
            do { t[tn++] = (char)('0' + (m & 7)); m >>= 3; } while (m);
            while (tn) buf[o++] = (uint8_t)t[--tn];
            buf[o++] = ' '; gcpy(buf + o, kids[k].name, kids[k].nn); o += kids[k].nn; buf[o++] = 0;
            gcpy(buf + o, kids[k].sha, 20); o += 20;
        }
        uint8_t sha[20];
        if (!gwrite_obj(g, GOBJ_TREE, buf, o, sha)) return false;
        nk = L.kid0;
        if (nl == 0) { gcpy(root, sha, 20); return true; }
        // the directory's name: last component of its prefix
        uint32_t s = L.plen - 1; while (s > 0 && L.path[s - 1] != '/') s--;
        GTKid &K = kids[nk++]; K.mode = 040000; K.name = L.path + s; K.nn = L.plen - 1 - s; gcpy(K.sha, sha, 20);
        return true;
    };
    for (int i = 0; i < n; i++) {
        const uint8_t *p = e[i].path; uint32_t pn = e[i].n;
        while (nl > 1 && !(pn > lv[nl - 1].plen && sbx_eq(p, lv[nl - 1].plen, lv[nl - 1].path, lv[nl - 1].plen))) if (!close()) return false;
        uint32_t at = lv[nl - 1].plen;
        for (uint32_t k = at; k < pn; k++) if (p[k] == '/') { if (nl >= MAXD) return false; lv[nl++] = Lv{p, k + 1, nk}; }
        uint32_t s = pn; while (s > 0 && p[s - 1] != '/') s--;
        GTKid &K = kids[nk++]; K.mode = e[i].mode; K.name = p + s; K.nn = pn - s; gcpy(K.sha, e[i].sha, 20);
    }
    while (nl > 0) if (!close()) return false;
    return true;
}

// ------------------------------------------------------------------ index
SBX_HD static SBX_NOINLINE bool gidx_load(G *g) {
    if (g->idx_loaded) return !g->idx_bad;
    g->idx_loaded = true; g->nie = 0; g->idx_bad = true;
    const uint8_t *d; uint32_t n;
    if (!gv_read(g, gpath(g, "index"), &d, &n)) {
        g->cap_ie = 64; g->ie = (GitIE *)gal(g, sizeof(GitIE) * g->cap_ie);
        g->idx_bad = g->ie == 0;
        return g->ie != 0;
    }
    g->idx_exists = true;
    if (n < 12 + 20 || !sbx_eq(d, 4, (const uint8_t *)"DIRC", 4)) { gfatal(g, "index file corrupt"); return false; }
    uint32_t ver = gbe32(d + 4), cnt = gbe32(d + 8);
    if (ver < 2 || ver > 3) { sb_s(g->err, "fatal: not available on this GPU system: git index version "); sb_u(g->err, ver); sb_c(g->err, '\n'); return false; }
    g->cap_ie = (int)cnt + 64; g->ie = (GitIE *)gal(g, sizeof(GitIE) * g->cap_ie);
    if (!g->ie) return false;
    uint32_t p = 12;
    for (uint32_t k = 0; k < cnt; k++) {
        if (p + 62 > n) { gfatal(g, "index file corrupt"); return false; }
        GitIE &e = g->ie[g->nie];
        for (int j = 0; j < 10; j++) e.st[j] = gbe32(d + p + 4 * j);
        e.mode = e.st[6];
        gcpy(e.sha, d + p + 40, 20);
        uint32_t fl = (uint32_t)d[p + 60] << 8 | d[p + 61];
        uint32_t hdr = 62;
        e.flags = (fl >> 12 & 3) << 12;
        if (fl & 0x4000) { uint32_t x = (uint32_t)d[p + 62] << 8 | d[p + 63]; hdr = 64; if (x & 0x2000) e.flags |= GIE_ITA; }
        uint32_t nl = fl & 0xfff;
        uint32_t s = p + hdr;
        if (nl == 0xfff) { nl = 0; while (s + nl < n && d[s + nl]) nl++; }
        if (s + nl > n) { gfatal(g, "index file corrupt"); return false; }
        e.path = d + s; e.n = nl;
        uint32_t len = hdr + nl;
        p += (len + 8) & ~7u;
        g->nie++;
    }
    g->idx_bad = false;
    return true;
}
SBX_HD static inline int gidx_cmp(const uint8_t *a, uint32_t na, int sa, const uint8_t *b, uint32_t nb, int sb) {
    int c = sbx_cmp(a, na, b, nb);
    return c ? c : (sa < sb ? -1 : sa > sb ? 1 : 0);
}
// position of path (stage 0) or the insertion point as -(pos+1)
SBX_HD static SBX_NOINLINE int gidx_pos(G *g, const uint8_t *p, uint32_t n) {
    int lo = 0, hi = g->nie;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        int c = gidx_cmp(g->ie[mid].path, g->ie[mid].n, (int)(g->ie[mid].flags >> 12 & 3), p, n, 0);
        if (c == 0) return mid;
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    return -(lo + 1);
}
SBX_HD static SBX_NOINLINE bool gidx_add(G *g, const uint8_t *p, uint32_t n, uint32_t mode, const uint8_t *sha, int ino) {
    int pos = gidx_pos(g, p, n);
    GitIE *e;
    if (pos < 0) {
        pos = -pos - 1;
        // drop higher stages of the same path
        while (pos < g->nie && sbx_eq(g->ie[pos].path, g->ie[pos].n, p, n)) { for (int k = pos; k + 1 < g->nie; k++) g->ie[k] = g->ie[k + 1]; g->nie--; }
        if (g->nie >= g->cap_ie) {
            int nc = g->cap_ie * 2 + 16;
            GitIE *ne = (GitIE *)gal(g, sizeof(GitIE) * nc); if (!ne) return false;
            for (int k = 0; k < g->nie; k++) ne[k] = g->ie[k];
            g->ie = ne; g->cap_ie = nc;
        }
        for (int k = g->nie; k > pos; k--) g->ie[k] = g->ie[k - 1];
        g->nie++;
        e = &g->ie[pos];
        uint8_t *pp = gdup(g, p, n); if (!pp) return false;
        e->path = pp; e->n = n;
    } else e = &g->ie[pos];
    e->mode = mode; gcpy(e->sha, sha, 20); e->flags = 0;
    for (int j = 0; j < 10; j++) e->st[j] = 0;
    e->st[6] = mode;
    if (ino >= 0) {
        const SbxInode &I = g->V->ino[ino];
        // stat times: the VFS logical clock (deterministic; host git rehashes entries with our st_dev anyway)
        e->st[0] = I.mtime; e->st[1] = 0; e->st[2] = I.mtime; e->st[3] = I.mtime;
        e->st[4] = GIT_DEV_MAGIC; e->st[5] = (uint32_t)ino; e->st[7] = 1000; e->st[8] = 1000; e->st[9] = I.size;
    }
    return true;
}
SBX_HD static SBX_NOINLINE void gidx_remove_at(G *g, int pos) { for (int k = pos; k + 1 < g->nie; k++) g->ie[k] = g->ie[k + 1]; g->nie--; }
SBX_HD static SBX_NOINLINE bool gidx_write(G *g) {
    uint64_t sz = 12 + 20;
    for (int k = 0; k < g->nie; k++) sz += (62 + g->ie[k].n + 8) & ~7u;
    uint8_t *b = (uint8_t *)gal(g, sz);
    if (!b) return false;
    gcpy(b, (const uint8_t *)"DIRC", 4); gput32(b + 4, 2); gput32(b + 8, (uint32_t)g->nie);
    uint32_t p = 12;
    for (int k = 0; k < g->nie; k++) {
        const GitIE &e = g->ie[k];
        for (int j = 0; j < 10; j++) gput32(b + p + 4 * j, j == 6 ? e.mode : e.st[j]);
        gcpy(b + p + 40, e.sha, 20);
        uint32_t nl = e.n < 0xfff ? e.n : 0xfff;
        uint32_t fl = ((e.flags >> 12) & 3) << 12 | nl;
        b[p + 60] = (uint8_t)(fl >> 8); b[p + 61] = (uint8_t)fl;
        gcpy(b + p + 62, e.path, e.n);
        uint32_t len = (62 + e.n + 8) & ~7u;
        for (uint32_t z = 62 + e.n; z < len; z++) b[p + z] = 0;
        p += len;
    }
    GitSha1 c; git_sha1_init(&c); git_sha1_update(&c, b, p); git_sha1_final(&c, b + p); p += 20;
    return gv_write(g, gpath(g, "index"), b, p);
}
// does the work-tree file still match the index entry without rehashing? (stat data written here)
SBX_HD static inline bool gidx_stat_clean(G *g, const GitIE &e, int ino) {
    if (ino < 0) return false;
    const SbxInode &I = g->V->ino[ino];
    return e.st[4] == GIT_DEV_MAGIC && e.st[5] == (uint32_t)ino && e.st[3] == I.mtime && e.st[9] == I.size;
}
SBX_HD static inline uint32_t gmode_of(G *g, int ino) { return (g->V->ino[ino].mode & 0100) ? 0100755u : 0100644u; }
SBX_HD static SBX_NOINLINE void ghash_file(G *g, int ino, uint8_t *sha) {
    ghash_obj(GOBJ_BLOB, sbx_vfs_data(g->V, ino), g->V->ino[ino].size, sha);
}
// work-tree inode of a repo path (-1: missing or a directory)
SBX_HD static SBX_NOINLINE int gwt_ino(G *g, const uint8_t *p, uint32_t n) {
    GStr w = gwpath(g, p, n);
    int i = gv_lookup(g, w);
    if (i < 0 || (g->V->ino[i].flags & SBX_I_DIR)) return -1;
    return i;
}
