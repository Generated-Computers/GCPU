// sbx_vfs.h - the agent workspace in GPU memory (host- and device-compilable).
//
// One SbxVfs per agent: its tool executor is only ever handed its own VFS, so agents cannot name each other's
// files, and nothing here can name a host file at all: paths are normalized lexically against the workspace
// root and anything that would leave it is refused (defense in depth behind the policy).
//
// Layout: an inode table, an open-addressing path hash (path -> inode), an append-only path arena and an
// append-only content arena (a write stores a new copy; sbx_vfs_compact reclaims dead bytes). Directories are
// inodes too (created implicitly for every parent of a file, like `mkdir -p`). The model sees the workspace
// as /workspace.
#pragma once
#include <stdint.h>
#include "sbx_tok.h"   // SBX_HD

#define SBX_ROOT "/workspace"
#define SBX_ROOT_LEN 10
#define SBX_PATH_MAX 1024
// The agent's private /tmp lives in the same VFS under a reserved first byte, so no workspace path can name it
// and '..' cannot leave it.
#define SBX_TMP_MARK 0x01
// Skills (opencode `skill` tool): /skills/<name>/SKILL.md, loaded with the task and then sealed read-only.
#define SBX_SKILL_MARK 0x02
// The shell's cwd after `cd /` (the host root): only absolute workspace / tmp paths resolve from it.
#define SBX_ROOTDIR_MARK 0x03
// The read-only system namespace (/usr, with /bin = /usr/bin): one entry per program the GPU provides (sbx_sysns.h),
// filled at task start and sealed with /skills, so `which`, `ls /usr/bin`, `test -x /usr/bin/make` answer like Linux.
#define SBX_SYS_MARK 0x04
#define SBX_SEALED(c) ((uint8_t)(c) == SBX_SKILL_MARK || (uint8_t)(c) == SBX_SYS_MARK)
#define SBX_RESERVED(c) ((uint8_t)(c) < 0x08)

enum { SBX_I_USED = 1, SBX_I_DIR = 2, SBX_I_DEAD = 4 };

struct SbxInode {
    uint64_t hash;
    uint64_t data_off;
    uint32_t path_off, path_len;
    uint32_t size, mode, mtime, flags;
    uint32_t child_head, next_sib;           // 1-based inode indices (0 = empty) for O(degree) directory listing
};

struct SbxVfs {
    SbxInode *ino; uint32_t ino_cap, n_ino;
    uint32_t *htab; uint32_t hcap;           // inode index + 1, 0 = empty (entries are never removed)
    uint8_t *paths; uint32_t paths_cap, paths_used;
    uint8_t *data; uint64_t data_cap, data_used, data_live;
    uint32_t clock;                          // logical mtime
    uint32_t err;                            // sticky: 1 = out of inodes/paths/data
    uint32_t sealed;                         // 1: the /skills namespace is read-only
    uint32_t root_head;                      // 1-based head of top-level workspace children (0 = empty)
    const uint8_t *base_data;                // optional shared read-only base file data (CoW fork)
    uint64_t base_data_len;                  // offsets < base_data_len read from base_data; >= read from data
    uint32_t ws_nonce;                       // agentd: python3's copy of these contents (agentd.cu); 0 once they are replaced
};                                           // (wholesale: rollback, clone, reset). WsVfs has it too; python3 does not read it

// ------------------------------------------------------------------ output buffer
struct SbxBuf {
    uint8_t *p; uint32_t n, cap; uint32_t trunc;
};
// Fast alignment-safe copy (8B/16B aligned reads & writes, critical for PCIe mapped memory and VFS bulk I/O).
SBX_HD static inline void sbx_cpy_fast(uint8_t *dst, const uint8_t *src, uint32_t n) {
    if (n < 16) {
        for (uint32_t i = 0; i < n; i++) dst[i] = src[i];
        return;
    }
    uint32_t lead = (uint32_t)((8u - ((uintptr_t)dst & 7u)) & 7u);
    for (uint32_t i = 0; i < lead; i++) dst[i] = src[i];
    dst += lead; src += lead; n -= lead;
    const uint32_t srem = (uint32_t)((uintptr_t)src & 7u);
    if (srem == 0) {
        if (((uintptr_t)dst & 15u) == 0 && ((uintptr_t)src & 15u) == 0) {
            struct u16 { uint64_t a, b; } __attribute__((aligned(16)));
            u16 *d16 = (u16 *)dst; const u16 *s16 = (const u16 *)src;
            uint32_t q = n >> 4;
            for (uint32_t i = 0; i < q; i++) d16[i] = s16[i];
            uint32_t done = q << 4; dst += done; src += done; n -= done;
        }
        uint64_t *d8 = (uint64_t *)dst; const uint64_t *s8 = (const uint64_t *)src;
        uint32_t q = n >> 3;
        for (uint32_t i = 0; i < q; i++) d8[i] = s8[i];
        uint32_t done = q << 3; dst += done; src += done; n -= done;
    } else if (n >= 16) {
        const uint64_t *s8 = (const uint64_t *)(src - srem);
        uint64_t *d8 = (uint64_t *)dst;
        const uint32_t shl = srem * 8u, shr = 64u - shl;
        uint64_t cur = s8[0];
        uint32_t q = (n - 8u) >> 3;
        for (uint32_t i = 0; i < q; i++) {
            uint64_t nxt = s8[i + 1];
            d8[i] = (cur >> shl) | (nxt << shr);
            cur = nxt;
        }
        uint32_t done = q << 3; dst += done; src += done; n -= done;
    }
    for (uint32_t i = 0; i < n; i++) dst[i] = src[i];
}
SBX_HD static inline void sb_put(SbxBuf *b, const uint8_t *s, uint32_t n) {
    if (!n) return;
    uint32_t avail = b->n < b->cap ? b->cap - b->n : 0;
    uint32_t take = n <= avail ? n : avail;
    if (take) { sbx_cpy_fast(b->p + b->n, s, take); b->n += take; }
    if (take < n) b->trunc = 1;
}
SBX_HD static inline void sb_c(SbxBuf *b, char c) { if (b->n < b->cap) b->p[b->n++] = (uint8_t)c; else b->trunc = 1; }
SBX_HD static inline void sb_s(SbxBuf *b, const char *s) { while (*s) sb_c(b, *s++); }
SBX_HD static inline void sb_u(SbxBuf *b, uint64_t v) {
    char t[24]; int k = 0;
    do { t[k++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (k) sb_c(b, t[--k]);
}
SBX_HD static inline void sb_i(SbxBuf *b, int64_t v) { if (v < 0) { sb_c(b, '-'); v = -v; } sb_u(b, (uint64_t)v); }
SBX_HD static inline void sb_upad(SbxBuf *b, uint64_t v, int w, char pad) {
    char t[24]; int k = 0;
    do { t[k++] = (char)('0' + v % 10); v /= 10; } while (v);
    for (int i = k; i < w; i++) sb_c(b, pad);
    while (k) sb_c(b, t[--k]);
}

// ------------------------------------------------------------------ strings
SBX_HD static inline void sb_put(SbxBuf *b, const uint8_t *s, uint32_t n);
SBX_HD static inline void sb_s(SbxBuf *b, const char *s);
SBX_HD static inline void sb_c(SbxBuf *b, char c);
SBX_HD static inline uint32_t sbx_strlen(const char *s) { uint32_t n = 0; while (s[n]) n++; return n; }
SBX_HD static inline bool sbx_eq(const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    if (na != nb) return false;
    for (uint32_t i = 0; i < na; i++) if (a[i] != b[i]) return false;
    return true;
}
SBX_HD static inline bool sbx_eqs(const uint8_t *a, uint32_t na, const char *s) {
    return sbx_eq(a, na, (const uint8_t *)s, sbx_strlen(s));
}
SBX_HD static inline uint64_t sbx_fnv(const uint8_t *s, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ull; }
    return h ? h : 1;
}

// Normalize `in` (absolute /workspace/..., or relative to cwd, a normalized workspace path without the root
// prefix) into `out` (relative, no leading/trailing '/', "" = root). Returns the length, or -1 if the path
// leaves the workspace or is not a workspace path at all (another absolute path, ~, $VAR).
// Kept out of line on the GPU: inlined into the shell's executor steps it costs them stack frames (register spills)
#ifdef __CUDA_ARCH__
#define SBX_VFS_NOINLINE __noinline__
#else
#define SBX_VFS_NOINLINE inline
#endif
SBX_HD static SBX_VFS_NOINLINE int sbx_path_norm(const uint8_t *cwd, uint32_t ncwd, const uint8_t *in, uint32_t nin,
                                       uint8_t *out) {
    uint32_t o = 0, floor = 0;            // floor: '..' may not pop below it (the /tmp namespace)
    const uint8_t *p = in; uint32_t n = nin;
    if (n && (p[0] == '~' || p[0] == '$')) return -1;
    if (n && p[0] == '/') {
        if (n >= 4 && p[1] == 't' && p[2] == 'm' && p[3] == 'p' && (n == 4 || p[4] == '/')) {
            out[o++] = SBX_TMP_MARK; out[o++] = 't'; out[o++] = 'm'; out[o++] = 'p'; floor = 4;
            p += 4; n -= 4;
        } else if (n >= 7 && sbx_eq(p + 1, 6, (const uint8_t *)"skills", 6) && (n == 7 || p[7] == '/')) {
            out[o++] = SBX_SKILL_MARK; for (int k = 0; k < 6; k++) out[o++] = "skills"[k]; floor = 7;
            p += 7; n -= 7;
        } else if ((n >= 4 && p[1] == 'u' && p[2] == 's' && p[3] == 'r' && (n == 4 || p[4] == '/')) ||
                   (n >= 4 && p[1] == 'b' && p[2] == 'i' && p[3] == 'n' && (n == 4 || p[4] == '/'))) {
            // /usr/... and /bin/... (= /usr/bin/...): the system namespace
            const bool bin = p[1] == 'b';
            out[o++] = SBX_SYS_MARK; out[o++] = 'u'; out[o++] = 's'; out[o++] = 'r'; floor = 4;
            if (bin) { out[o++] = '/'; out[o++] = 'b'; out[o++] = 'i'; out[o++] = 'n'; }
            p += 4; n -= 4;
        } else {
            if (n < SBX_ROOT_LEN || !sbx_eq(p, SBX_ROOT_LEN, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN) ||
                (n > SBX_ROOT_LEN && p[SBX_ROOT_LEN] != '/')) return -1;
            p += SBX_ROOT_LEN; n -= SBX_ROOT_LEN;
        }
    } else {
        if (ncwd && cwd[0] == SBX_ROOTDIR_MARK) return -1;     // cwd is the host's / : relative paths are not ours
        for (uint32_t i = 0; i < ncwd && o < SBX_PATH_MAX; i++) out[o++] = cwd[i];
        if (ncwd >= 4 && cwd[0] == SBX_TMP_MARK) floor = 4;
        if (ncwd >= 7 && cwd[0] == SBX_SKILL_MARK) floor = 7;
        if (ncwd >= 4 && cwd[0] == SBX_SYS_MARK) floor = 4;
    }
    uint32_t i = 0;
    while (i < n) {
        while (i < n && p[i] == '/') i++;
        uint32_t s = i;
        while (i < n && p[i] != '/') i++;
        uint32_t L = i - s;
        if (L == 0 || (L == 1 && p[s] == '.')) continue;
        if (L == 2 && p[s] == '.' && p[s + 1] == '.') {
            if (o <= floor) return -1;                     // above the root (or out of /tmp)
            while (o > floor && out[o - 1] != '/') o--;
            if (o > floor) o--;
            continue;
        }
        if (o + L + 1 >= SBX_PATH_MAX) return -1;
        if (o) out[o++] = '/';
        for (uint32_t k = 0; k < L; k++) {
            if (p[s + k] == 0 || SBX_RESERVED(p[s + k]) && p[s + k] != '\t') return -1;
            out[o++] = p[s + k];
        }
    }
    return (int)o;
}

// Absolute path of a normalized relative path: /workspace/<rel> or /tmp/...
SBX_HD static inline void sb_relpath(SbxBuf *b, const uint8_t *rel, uint32_t n) {
    if (n && SBX_RESERVED(rel[0])) { sb_c(b, '/'); sb_put(b, rel + 1, n - 1); return; }
    sb_s(b, SBX_ROOT);
    if (n) { sb_c(b, '/'); sb_put(b, rel, n); }
}

// ------------------------------------------------------------------ inodes
SBX_HD static inline int sbx_vfs_lookup(const SbxVfs *V, const uint8_t *path, uint32_t n) {
    uint64_t h = sbx_fnv(path, n);
    uint32_t p = (uint32_t)(sbx_mix64(h) & (V->hcap - 1));
    for (uint32_t probe = 0; probe < V->hcap; probe++) {
        uint32_t e = V->htab[p];
        if (!e) return -1;
        const SbxInode *I = &V->ino[e - 1];
        if (I->hash == h && sbx_eq(V->paths + I->path_off, I->path_len, path, n))
            return (I->flags & SBX_I_DEAD) ? -1 : (int)(e - 1);
        p = (p + 1) & (V->hcap - 1);
    }
    return -1;
}

// Find or create the inode of `path` (dead inodes are revived). Returns its index or -1.
SBX_HD static inline int sbx_vfs_get(SbxVfs *V, const uint8_t *path, uint32_t n, bool dir) {
    if (V->sealed && n && SBX_SEALED(path[0])) return -1;     // /skills and /usr are read-only once sealed
    uint64_t h = sbx_fnv(path, n);
    uint32_t p = (uint32_t)(sbx_mix64(h) & (V->hcap - 1));
    for (uint32_t probe = 0; probe < V->hcap; probe++) {
        uint32_t e = V->htab[p];
        if (!e) break;
        SbxInode *I = &V->ino[e - 1];
        if (I->hash == h && sbx_eq(V->paths + I->path_off, I->path_len, path, n)) {
            if (I->flags & SBX_I_DEAD) {
                I->flags = SBX_I_USED | (dir ? SBX_I_DIR : 0); I->size = 0; I->data_off = 0;
                I->mode = dir ? 0755 : 0644; I->mtime = ++V->clock;
            }
            return (int)(e - 1);
        }
        p = (p + 1) & (V->hcap - 1);
    }
    if (V->n_ino >= V->ino_cap || V->paths_used + n > V->paths_cap || 2 * (V->n_ino + 1) > V->hcap) {
        V->err = 1; return -1;
    }
    uint32_t idx = V->n_ino++;
    SbxInode *I = &V->ino[idx];
    I->hash = h; I->path_off = V->paths_used; I->path_len = n;
    for (uint32_t k = 0; k < n; k++) V->paths[V->paths_used++] = path[k];
    I->data_off = 0; I->size = 0; I->mode = dir ? 0755 : 0644; I->mtime = ++V->clock;
    I->flags = SBX_I_USED | (dir ? SBX_I_DIR : 0);
    I->child_head = 0; I->next_sib = 0;
    V->htab[p] = idx + 1;
    // Link into parent directory's 1-based child list for O(degree) listing (dead entries stay linked and are skipped).
    if (n > 0) {
        int slash = -1;
        for (uint32_t k = n; k-- > 0;) if (path[k] == '/') { slash = (int)k; break; }
        if (slash < 0) {
            if (!SBX_RESERVED(path[0])) { I->next_sib = V->root_head; V->root_head = idx + 1; }
        } else {
            int par = sbx_vfs_lookup(V, path, (uint32_t)slash);
            if (par >= 0) { I->next_sib = V->ino[par].child_head; V->ino[par].child_head = idx + 1; }
        }
    }
    return (int)idx;
}

SBX_HD static inline uint32_t sbx_vfs_child_head(const SbxVfs *V, const uint8_t *dir, uint32_t nd) {
    if (nd == 0) return V->root_head;
    int d = sbx_vfs_lookup(V, dir, nd);
    return d >= 0 ? V->ino[d].child_head : 0u;
}

SBX_HD static inline int sbx_vfs_get(SbxVfs *V, const uint8_t *path, uint32_t n, bool dir);
// A fresh workspace: the private /tmp directory exists from the start.
SBX_HD static inline void sbx_vfs_init(SbxVfs *V) {
    V->base_data = 0; V->base_data_len = 0; V->root_head = 0;
    const uint8_t tmp[4] = {SBX_TMP_MARK, 't', 'm', 'p'};
    sbx_vfs_get(V, tmp, 4, true);
}

// mkdir -p of every parent of `path` (not the path itself). Fails if a parent is a file.
SBX_HD static inline bool sbx_vfs_parents(SbxVfs *V, const uint8_t *path, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        if (path[i] != '/') continue;
        int d = sbx_vfs_lookup(V, path, i);
        if (d >= 0) { if (!(V->ino[d].flags & SBX_I_DIR)) return false; continue; }
        if (sbx_vfs_get(V, path, i, true) < 0) return false;
    }
    return true;
}

SBX_HD static inline const uint8_t *sbx_vfs_data(const SbxVfs *V, int idx) {
    const uint64_t off = V->ino[idx].data_off;
    return off < V->base_data_len ? V->base_data + off : V->data + (off - V->base_data_len);
}

// Write a whole file (creating parents). Returns the inode or -1 (-2: a directory is in the way).
SBX_HD static inline int sbx_vfs_write(SbxVfs *V, const uint8_t *path, uint32_t n, const uint8_t *d, uint32_t len) {
    if (n == 0) return -2;
    if (V->sealed && SBX_SEALED(path[0])) return -2;
    int e = sbx_vfs_lookup(V, path, n);
    if (e >= 0 && (V->ino[e].flags & SBX_I_DIR)) return -2;
    if (!sbx_vfs_parents(V, path, n)) return -2;
    if (V->data_used + len > V->data_cap) { V->err = 1; return -1; }
    int idx = e >= 0 ? e : sbx_vfs_get(V, path, n, false);
    if (idx < 0) return -1;
    SbxInode *I = &V->ino[idx];
    if (I->size && I->data_off >= V->base_data_len) V->data_live -= I->size;
    I->data_off = V->base_data_len + V->data_used;
    if (len) { sbx_cpy_fast(V->data + V->data_used, d, len); V->data_used += len; }
    I->size = len; I->mtime = ++V->clock;
    V->data_live += len;
    return idx;
}

SBX_HD static inline void sbx_vfs_unlink(SbxVfs *V, int idx) {
    SbxInode *I = &V->ino[idx];
    if (V->sealed && I->path_len && SBX_SEALED(V->paths[I->path_off])) return;
    if (!(I->flags & SBX_I_DIR) && I->size && I->data_off >= V->base_data_len) V->data_live -= I->size;
    I->flags |= SBX_I_DEAD; I->size = 0; ++V->clock;
}

// Is inode `idx` inside directory `dir` (relative path, "" = root)? depth1: direct child only.
SBX_HD static inline bool sbx_vfs_under(const SbxVfs *V, int idx, const uint8_t *dir, uint32_t nd, bool depth1) {
    const SbxInode *I = &V->ino[idx];
    if ((I->flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) return false;
    const uint8_t *p = V->paths + I->path_off;
    uint32_t n = I->path_len, s = 0;
    if (nd) {
        if (n <= nd || p[nd] != '/' || !sbx_eq(p, nd, dir, nd)) return false;
        s = nd + 1;
    } else if (n == 0 || SBX_RESERVED(p[0])) return false;     // the workspace root never lists /tmp or /skills
    if (depth1) for (uint32_t k = s; k < n; k++) if (p[k] == '/') return false;
    return true;
}

// ------------------------------------------------------------------ garbage collection of the data region
// File data is append-only (a write appends the new bytes and repoints the inode), so rewrites leave dead bytes.
// Compaction slides every live file's bytes down, in offset order, over the dead ones. Data offsets are unique
// per write (no two inodes share bytes), so a forward copy never overwrites bytes still to be moved.
// Only between tool calls: never while a sbx_vfs_mark is live (its saved inodes hold the old offsets).
// idx: scratch for n_ino entries. Returns the bytes reclaimed.
SBX_HD static inline uint64_t sbx_vfs_compact(SbxVfs *V, uint32_t *idx) {
    uint32_t n = 0;
    const uint64_t base = V->base_data_len;
    for (uint32_t i = 0; i < V->n_ino; i++) {
        const SbxInode &I = V->ino[i];
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD | SBX_I_DIR)) == SBX_I_USED && I.size && I.data_off >= base) idx[n++] = i;
    }
    // heapsort idx by data_off (no recursion, no extra memory)
    auto key = [&](uint32_t j) { return V->ino[idx[j]].data_off; };
    auto sift = [&](uint32_t s, uint32_t end) {
        for (;;) {
            uint32_t c = 2 * s + 1;
            if (c >= end) return;
            if (c + 1 < end && key(c + 1) > key(c)) c++;
            if (key(s) >= key(c)) return;
            uint32_t t = idx[s]; idx[s] = idx[c]; idx[c] = t; s = c;
        }
    };
    for (uint32_t s = n / 2; s-- > 0;) sift(s, n);
    for (uint32_t end = n; end > 1; end--) { uint32_t t = idx[0]; idx[0] = idx[end - 1]; idx[end - 1] = t; sift(0, end - 1); }
    uint64_t dst = 0;
    for (uint32_t k = 0; k < n; k++) {
        SbxInode &I = V->ino[idx[k]];
        const uint64_t rel = I.data_off - base;
        if (rel != dst) {
            if (rel - dst >= 16) sbx_cpy_fast(V->data + dst, V->data + rel, I.size);
            else for (uint32_t b = 0; b < I.size; b++) V->data[dst + b] = V->data[rel + b];
        }
        I.data_off = base + dst; dst += I.size;
    }
    const uint64_t freed = V->data_used - dst;
    V->data_used = dst; V->data_live = dst;
    return freed;
}

// ------------------------------------------------------------------ workspace fork / clone (VRAM-to-VRAM)
// Clone all live VFS state (inodes, hash table, path arena, data arena) into dst.
// Single-thread form (host or device) and block-parallel GPU form (call with all threads in a block).
SBX_HD static inline bool sbx_vfs_clone(SbxVfs *dst, const SbxVfs *src) {
    if (dst->ino_cap < src->n_ino || dst->hcap != src->hcap ||
        dst->paths_cap < src->paths_used || dst->data_cap < src->data_used) return false;
    for (uint32_t i = 0; i < src->n_ino; i++) dst->ino[i] = src->ino[i];
    for (uint32_t i = 0; i < src->hcap; i++) dst->htab[i] = src->htab[i];
    for (uint32_t i = 0; i < src->paths_used; i++) dst->paths[i] = src->paths[i];
    for (uint64_t i = 0; i < src->data_used; i++) dst->data[i] = src->data[i];
    dst->n_ino = src->n_ino; dst->paths_used = src->paths_used;
    dst->data_used = src->data_used; dst->data_live = src->data_live;
    dst->clock = src->clock; dst->err = src->err; dst->sealed = src->sealed; dst->root_head = src->root_head; dst->ws_nonce = 0;
    dst->base_data = src->base_data; dst->base_data_len = src->base_data_len;
    return true;
}
// Zero-copy Copy-on-Write fork: shares src's file data read-only (O(1) in repo data size) and copies only
// the small inode/hash/path metadata (plus any dirty overlay if src was itself a CoW fork).
SBX_HD static inline bool sbx_vfs_clone_cow(SbxVfs *dst, const SbxVfs *src) {
    const bool src_is_cow = src->base_data_len > 0;
    const uint64_t copy_data = src_is_cow ? src->data_used : 0;
    if (dst->ino_cap < src->n_ino || dst->hcap != src->hcap ||
        dst->paths_cap < src->paths_used || dst->data_cap < copy_data) return false;
    for (uint32_t i = 0; i < src->n_ino; i++) dst->ino[i] = src->ino[i];
    for (uint32_t i = 0; i < src->hcap; i++) dst->htab[i] = src->htab[i];
    for (uint32_t i = 0; i < src->paths_used; i++) dst->paths[i] = src->paths[i];
    for (uint64_t i = 0; i < copy_data; i++) dst->data[i] = src->data[i];
    dst->n_ino = src->n_ino; dst->paths_used = src->paths_used;
    dst->base_data = src_is_cow ? src->base_data : src->data;
    dst->base_data_len = src_is_cow ? src->base_data_len : src->data_used;
    dst->data_used = copy_data; dst->data_live = src_is_cow ? src->data_live : 0;
    dst->clock = src->clock; dst->err = src->err; dst->sealed = src->sealed; dst->root_head = src->root_head; dst->ws_nonce = 0;
    return true;
}
#ifdef __CUDACC__
__device__ static inline bool sbx_vfs_clone_block(SbxVfs *dst, const SbxVfs *src) {
    if (dst->ino_cap < src->n_ino || dst->hcap != src->hcap ||
        dst->paths_cap < src->paths_used || dst->data_cap < src->data_used) return false;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    for (uint32_t i = tid; i < src->n_ino; i += nt) dst->ino[i] = src->ino[i];
    for (uint32_t i = tid; i < src->hcap; i += nt) dst->htab[i] = src->htab[i];
    const uint32_t p4 = src->paths_used >> 2;
    for (uint32_t i = tid; i < p4; i += nt) ((uint32_t *)dst->paths)[i] = ((const uint32_t *)src->paths)[i];
    for (uint32_t i = (p4 << 2) + tid; i < src->paths_used; i += nt) dst->paths[i] = src->paths[i];
    const uint64_t d8 = src->data_used >> 3;
    for (uint64_t i = tid; i < d8; i += nt) ((uint64_t *)dst->data)[i] = ((const uint64_t *)src->data)[i];
    for (uint64_t i = (d8 << 3) + tid; i < src->data_used; i += nt) dst->data[i] = src->data[i];
    if (tid == 0) {
        dst->n_ino = src->n_ino; dst->paths_used = src->paths_used;
        dst->data_used = src->data_used; dst->data_live = src->data_live;
        dst->clock = src->clock; dst->err = src->err; dst->sealed = src->sealed; dst->root_head = src->root_head; dst->ws_nonce = 0;
        dst->base_data = src->base_data; dst->base_data_len = src->base_data_len;
    }
    __syncthreads();
    return true;
}
__device__ static inline bool sbx_vfs_clone_cow_block(SbxVfs *dst, const SbxVfs *src) {
    const bool src_is_cow = src->base_data_len > 0;
    const uint64_t copy_data = src_is_cow ? src->data_used : 0;
    if (dst->ino_cap < src->n_ino || dst->hcap != src->hcap ||
        dst->paths_cap < src->paths_used || dst->data_cap < copy_data) return false;
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    for (uint32_t i = tid; i < src->n_ino; i += nt) dst->ino[i] = src->ino[i];
    for (uint32_t i = tid; i < src->hcap; i += nt) dst->htab[i] = src->htab[i];
    const uint32_t p4 = src->paths_used >> 2;
    for (uint32_t i = tid; i < p4; i += nt) ((uint32_t *)dst->paths)[i] = ((const uint32_t *)src->paths)[i];
    for (uint32_t i = (p4 << 2) + tid; i < src->paths_used; i += nt) dst->paths[i] = src->paths[i];
    if (copy_data) {
        const uint64_t d8 = copy_data >> 3;
        for (uint64_t i = tid; i < d8; i += nt) ((uint64_t *)dst->data)[i] = ((const uint64_t *)src->data)[i];
        for (uint64_t i = (d8 << 3) + tid; i < copy_data; i += nt) dst->data[i] = src->data[i];
    }
    if (tid == 0) {
        dst->n_ino = src->n_ino; dst->paths_used = src->paths_used;
        dst->base_data = src_is_cow ? src->base_data : src->data;
        dst->base_data_len = src_is_cow ? src->base_data_len : src->data_used;
        dst->data_used = copy_data; dst->data_live = src_is_cow ? src->data_live : 0;
        dst->clock = src->clock; dst->err = src->err; dst->sealed = src->sealed; dst->root_head = src->root_head; dst->ws_nonce = 0;
    }
    __syncthreads();
    return true;
}
#endif
