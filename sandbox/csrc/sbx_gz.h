// sbx_gz.h - gzip decompression and tar reading on the GPU workspace (GNU gzip 1.10 / tar 1.30 behaviour).
// Included by sbx_tools2.h. The deflate decoder is sbx_git_z.h's (gz_bits / gz_codes / gz_dynamic); this file only
// adds the raw-deflate block loop, the gzip member framing (header, CRC-32, ISIZE) and the tar reader.
//   zcat [-f] [FILE...], gunzip [-c] [-k] [-f] FILE..., gzip -d / -dc / -t [FILE...]
//   tar -t / -x [-v] [-z] [-f ARCHIVE] [-C DIR] [MEMBER...]     (ustar / GNU long names; no creation)
// Declined: compression (GNU gzip's exact deflate bytes are not reproduced), tar -c, tar -tv, other options.
#pragma once
#include "sbx_git_z.h"

SBX_HD static inline uint32_t gzc_crc32(const uint8_t *p, uint64_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (uint64_t k = 0; k < n; k++) { c ^= p[k]; for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1))); }
    return ~c;
}

// Raw deflate (no zlib wrapper): returns output length, -1 bad data, -2 output too small. *used: input consumed.
SBX_HD static SBX_NOINLINE int64_t gzr_inflate(GzIn *s, const uint8_t *in, uint64_t nin, uint8_t *out, uint64_t cap, uint64_t *used) {
    s->in = in; s->nin = nin; s->pos = 0; s->out = out; s->cap = cap; s->n = 0; s->bitbuf = 0; s->bitcnt = 0; s->err = 0;
    int16_t *l = s->lens;
    int last;
    do {
        last = gz_bits(s, 1);
        int type = gz_bits(s, 2);
        if (s->err) return -1;
        if (type == 0) {
            s->bitbuf = 0; s->bitcnt = 0;
            if (s->pos + 4 > s->nin) return -1;
            uint32_t len = s->in[s->pos] | (uint32_t)s->in[s->pos + 1] << 8;
            uint32_t nl = s->in[s->pos + 2] | (uint32_t)s->in[s->pos + 3] << 8;
            s->pos += 4;
            if (len != (~nl & 0xffff) || s->pos + len > s->nin) return -1;
            if (s->n + len > s->cap) return -2;
            for (uint32_t k = 0; k < len; k++) s->out[s->n + k] = s->in[s->pos + k];
            s->n += len; s->pos += len;
        } else if (type == 1) {
            int sym = 0;
            for (; sym < 144; sym++) l[sym] = 8;
            for (; sym < 256; sym++) l[sym] = 9;
            for (; sym < 280; sym++) l[sym] = 7;
            for (; sym < 288; sym++) l[sym] = 8;
            gz_construct(&s->len, l, 288);
            for (sym = 0; sym < 30; sym++) l[sym] = 5;
            gz_construct(&s->dist, l, 30);
            if (gz_codes(s) < 0) return s->err == 1 ? -2 : -1;
        } else if (type == 2) {
            if (gz_dynamic(s, l) < 0) return s->err == 1 ? -2 : -1;
        } else return -1;
    } while (!last);
    *used = s->pos;
    return (int64_t)s->n;
}

// Decompress a whole .gz (concatenated members). 0 ok, 1 not gzip, 2 corrupt, 3 decline (too large).
SBX_HD static SBX_NOINLINE int gzc_gunzip(SbxSh *S, const uint8_t *d, uint32_t n, const uint8_t **out, uint32_t *on) {
    if (n < 2 || d[0] != 0x1f || d[1] != 0x8b) return 1;
    GzIn *s = (GzIn *)sbx_alloc(S->C->A, sizeof(GzIn));
    if (!s) return 3;
    uint64_t cap = (uint64_t)n * 8 + 4096; if (cap > (32u << 20)) cap = 32u << 20;
    uint8_t *o = 0; uint64_t on64 = 0;
    uint32_t pos = 0;
    for (int tries = 0; tries < 4; tries++) {
        o = (uint8_t *)sbx_alloc(S->C->A, cap);
        if (!o) return 3;
        on64 = 0; pos = 0;
        bool grow = false;
        while (pos < n) {
            if (n - pos < 18 || d[pos] != 0x1f || d[pos + 1] != 0x8b) {
                if (pos == 0) return 1;
                // trailing garbage: gzip warns ("decompression OK, trailing garbage ignored"), status 2
                bool zeros = true; for (uint32_t k = pos; k < n; k++) if (d[k]) zeros = false;
                if (zeros) break;
                return 2;
            }
            if (d[pos + 2] != 8) return 2;
            uint8_t fl = d[pos + 3];
            uint32_t p = pos + 10;
            if (fl & 4) { if (p + 2 > n) return 2; uint32_t xl = d[p] | (uint32_t)d[p + 1] << 8; p += 2 + xl; }
            if (fl & 8) { while (p < n && d[p]) p++; p++; }
            if (fl & 16) { while (p < n && d[p]) p++; p++; }
            if (fl & 2) p += 2;
            if (p >= n) return 2;
            uint64_t used = 0;
            int64_t r = gzr_inflate(s, d + p, n - p, o + on64, cap - on64, &used);
            if (r == -2) { grow = true; break; }
            if (r < 0) return 2;
            p += (uint32_t)used;
            if (p + 8 > n) return 2;
            uint32_t crc = d[p] | (uint32_t)d[p + 1] << 8 | (uint32_t)d[p + 2] << 16 | (uint32_t)d[p + 3] << 24;
            uint32_t isz = d[p + 4] | (uint32_t)d[p + 5] << 8 | (uint32_t)d[p + 6] << 16 | (uint32_t)d[p + 7] << 24;
            if (crc != gzc_crc32(o + on64, (uint64_t)r) || isz != (uint32_t)r) return 2;
            on64 += (uint64_t)r;
            pos = p + 8;
        }
        if (!grow) { *out = o; *on = (uint32_t)on64; return 0; }
        if (cap >= (32u << 20)) return 3;
        cap *= 4; if (cap > (32u << 20)) cap = 32u << 20;
    }
    return 3;
}

// gzip member of d[0..n): deflate (sbx_git_z.h's encoder: fixed-Huffman LZ77 or stored blocks) in gzip framing.
// GNU gzip's own deflate bytes differ (still a valid .gz that every gunzip reads); only used on a GPU-only system.
SBX_HD static SBX_NOINLINE bool gzc_compress(SbxSh *S, const uint8_t *d, uint32_t n, const uint8_t *name, uint32_t nn,
                                             uint32_t mtime, uint8_t xfl, SbxBuf *o) {
    uint64_t cap = (uint64_t)n + n / 8 + 1024;
    uint8_t *z = (uint8_t *)sbx_alloc(S->C->A, cap);
    int32_t *head = (int32_t *)sbx_alloc(S->C->A, sizeof(int32_t) * (1 << GZ_HBITS));
    int32_t *prev = (int32_t *)sbx_alloc(S->C->A, sizeof(int32_t) * GZ_WIN);
    if (!z || !head || !prev) return false;
    int64_t zn = gz_deflate(d, n, z, cap, head, prev);
    if (zn < 6) return false;
    const uint8_t hdr[10] = {0x1f, 0x8b, 8, (uint8_t)(name ? 8 : 0), (uint8_t)mtime, (uint8_t)(mtime >> 8), (uint8_t)(mtime >> 16), (uint8_t)(mtime >> 24), xfl, 3};
    sb_put(o, hdr, 10);
    if (name) { sb_put(o, name, nn); sb_c(o, 0); }
    sb_put(o, z + 2, (uint32_t)(zn - 6));
    uint32_t crc = gzc_crc32(d, n);
    uint8_t tr[8] = {(uint8_t)crc, (uint8_t)(crc >> 8), (uint8_t)(crc >> 16), (uint8_t)(crc >> 24), (uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16), (uint8_t)(n >> 24)};
    sb_put(o, tr, 8);
    return !o->trunc;
}

// gzip -d family. mode: 'z' zcat, 'u' gunzip, 'g' gzip
SBX_HD static SBX_NOINLINE int bi_gzip(SbxSh *S, int argc, SbxArg *av, SbxIO *io, char mode) {
    bool dec = mode != 'g', tocout = mode == 'z', keep = false, force = false, test = false, quiet = false, noname = false;
    int level = 6;
    int files[64], nf = 0; bool opts = true;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (opts && a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
            if (a.p[1] == '-') {
                if (sbx_eqs(a.p, a.n, "--decompress") || sbx_eqs(a.p, a.n, "--uncompress")) dec = true;
                else if (sbx_eqs(a.p, a.n, "--stdout") || sbx_eqs(a.p, a.n, "--to-stdout")) tocout = true;
                else if (sbx_eqs(a.p, a.n, "--keep")) keep = true;
                else if (sbx_eqs(a.p, a.n, "--force")) force = true;
                else if (sbx_eqs(a.p, a.n, "--test")) { test = true; dec = true; }
                else if (sbx_eqs(a.p, a.n, "--quiet")) quiet = true;
                else { S->why = "gzip option"; return SBX_UNSUPPORTED; }
                continue;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'd') dec = true; else if (c == 'c') tocout = true; else if (c == 'k') keep = true;
                else if (c == 'f') force = true; else if (c == 't') { test = true; dec = true; } else if (c == 'q') quiet = true;
                else if (c == 'n') noname = true; else if (c == 'N') {}
                else if (c >= '1' && c <= '9') level = c - '0';
                else { S->why = "gzip option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (nf >= 64) { S->why = "gzip: too many files"; return SBX_UNSUPPORTED; }
        files[nf++] = i;
    }
    (void)quiet;
    if (!dec) {
        if (!S->gpu_only) { S->why = "gzip compression (GNU gzip's exact output bytes)"; return SBX_UNSUPPORTED; }
        const uint8_t xfl = level == 9 ? 2 : level == 1 ? 4 : 0;
        if (!nf || (nf == 1 && sbx_eqs(av[files[0]].p, av[files[0]].n, "-"))) {
            io->took = 1;
            if (!gzc_compress(S, io->in, io->nin, 0, 0, 0, xfl, io->out)) { S->why = "gzip: output too large"; return SBX_UNSUPPORTED; }
            return 0;
        }
        int st = 0;
        for (int f = 0; f < nf; f++) {
            const SbxArg &a = av[files[f]];
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
            if (r < 0) { S->why = "path outside workspace"; return SBX_UNSUPPORTED; }
            int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
            if (idx == -1) { sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": No such file or directory\n"); st = 1; continue; }
            if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, " is a directory -- ignored\n"); if (st < 2) st = 2; continue; }
            if (a.n > 3 && sbx_eq(a.p + a.n - 3, 3, (const uint8_t *)".gz", 3) && !tocout) {
                sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, " already has .gz suffix -- unchanged\n"); if (st < 2) st = 2; continue;
            }
            const SbxInode I = S->C->V->ino[idx];
            const uint8_t *d = sbx_vfs_data(S->C->V, idx);
            uint32_t b = a.n; while (b > 0 && a.p[b - 1] != '/') b--;
            uint32_t mt = (uint32_t)(1767225600u + I.mtime / 1000000000u);   // T2_EPOCH (sbx_tools2.h)
            if (tocout) {
                if (!gzc_compress(S, d, I.size, noname ? 0 : a.p + b, a.n - b, noname ? 0 : mt, xfl, io->out)) { S->why = "gzip: output too large"; return SBX_UNSUPPORTED; }
                continue;
            }
            if ((uint32_t)r + 3 >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
            uint8_t *rz = sbx_tmp(S->C->A, SBX_PATH_MAX); for (int k = 0; k < r; k++) rz[k] = rel[k];
            rz[r] = '.'; rz[r + 1] = 'g'; rz[r + 2] = 'z';
            if (sbx_vfs_lookup(S->C->V, rz, (uint32_t)r + 3) >= 0 && !force) {
                sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ".gz already exists;\tnot overwritten\n"); if (st < 2) st = 2; continue;
            }
            SbxBuf zb; zb.cap = I.size + I.size / 8 + 2048; zb.p = (uint8_t *)sbx_alloc(S->C->A, zb.cap); zb.n = 0; zb.trunc = 0;
            if (!zb.p || !gzc_compress(S, d, I.size, noname ? 0 : a.p + b, a.n - b, noname ? 0 : mt, xfl, &zb)) { S->why = "gzip: output too large"; return SBX_UNSUPPORTED; }
            int w = sbx_vfs_write(S->C->V, rz, (uint32_t)r + 3, zb.p, (uint32_t)zb.n);
            if (w < 0) { S->why = "workspace full"; return SBX_UNSUPPORTED; }
            S->C->V->ino[w].mode = I.mode;
            if (!keep) { int i2 = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r); if (i2 >= 0) sbx_vfs_unlink(S->C->V, i2); }
        }
        return st;
    }
    if (!nf || (nf == 1 && sbx_eqs(av[files[0]].p, av[files[0]].n, "-"))) {
        // stdin -> stdout
        io->took = 1;
        const uint8_t *o; uint32_t on;
        int r = gzc_gunzip(S, io->in, io->nin, &o, &on);
        if (r == 1 && force && tocout) { if (!test) sb_put(io->out, io->in, io->nin); return 0; }
        if (r == 1) { sb_s(io->err, "\ngzip: stdin: not in gzip format\n"); return 1; }
        if (r == 2) { S->why = "gzip: corrupt input (message not modeled)"; return SBX_UNSUPPORTED; }
        if (r == 3) { S->why = "gzip: output too large"; return SBX_UNSUPPORTED; }
        if (!test) sb_put(io->out, o, on);
        return 0;
    }
    int st = 0;
    for (int f = 0; f < nf; f++) {
        SbxArg a = av[files[f]];
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
        if (r < 0) { S->why = "path outside workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        bool hassuf = a.n > 3 && sbx_eq(a.p + a.n - 3, 3, (const uint8_t *)".gz", 3);
        SbxArg shown = a;
        if (idx == -1 && !hassuf) {        // gzip also tries NAME.gz
            uint8_t *nm = sbx_tmp(S->C->A, SBX_PATH_MAX);
            if (a.n + 3 >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
            for (uint32_t k = 0; k < a.n; k++) nm[k] = a.p[k];
            nm[a.n] = '.'; nm[a.n + 1] = 'g'; nm[a.n + 2] = 'z';
            shown = SbxArg{nm, a.n + 3};
            r = sbx_path_norm(S->cwd, S->ncwd, shown.p, shown.n, rel);
            if (r < 0) return SBX_UNSUPPORTED;
            idx = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
            if (idx >= 0) { a = shown; hassuf = true; }
        }
        if (idx == -1) { sb_s(io->err, "gzip: "); sb_put(io->err, shown.p, shown.n); sb_s(io->err, ": No such file or directory\n"); st = 1; continue; }
        if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) {
            sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, " is a directory -- ignored\n"); if (st < 2) st = 2; continue;
        }
        const uint8_t *d = sbx_vfs_data(S->C->V, idx); uint32_t n = S->C->V->ino[idx].size;
        if (!tocout && !test && !hassuf) {
            if (!(a.n > 4 && (sbx_eq(a.p + a.n - 4, 4, (const uint8_t *)".tgz", 4) || sbx_eq(a.p + a.n - 2, 2, (const uint8_t *)".z", 2)))) {
                sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": unknown suffix -- ignored\n"); if (st < 2) st = 2; continue;
            }
            S->why = "gunzip of .tgz / .z"; return SBX_UNSUPPORTED;
        }
        const uint8_t *o; uint32_t on;
        int g = gzc_gunzip(S, d, n, &o, &on);
        if (g == 1 && force && tocout) { if (!test) sb_put(io->out, d, n); continue; }
        if (g == 1) {
            // gzip 1.10 starts this message with a newline (on stderr)
            sb_s(io->err, "\ngzip: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": not in gzip format\n"); st = 1; continue;
        }
        if (g == 2) { S->why = "gzip: corrupt input (message not modeled)"; return SBX_UNSUPPORTED; }
        if (g == 3) { S->why = "gzip: output too large"; return SBX_UNSUPPORTED; }
        if (test) continue;
        if (tocout) { sb_put(io->out, o, on); continue; }
        // FILE.gz -> FILE (the .gz removed unless -k)
        uint32_t dn = (uint32_t)r - 3;
        int ex = sbx_vfs_lookup(S->C->V, rel, dn);
        if (ex >= 0 && !force) {
            sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n - 3); sb_s(io->err, " already exists;\tnot overwritten\n"); if (st < 2) st = 2; continue;
        }
        if (ex >= 0 && (S->C->V->ino[ex].flags & SBX_I_DIR)) { S->why = "gunzip onto a directory"; return SBX_UNSUPPORTED; }
        uint32_t mode0 = S->C->V->ino[idx].mode;
        uint8_t *rel2 = sbx_tmp(S->C->A, SBX_PATH_MAX); for (uint32_t k = 0; k < dn; k++) rel2[k] = rel[k];
        int w = sbx_vfs_write(S->C->V, rel2, dn, o, on);
        if (w == -2) { sb_s(io->err, "gzip: "); sb_put(io->err, a.p, a.n - 3); sb_s(io->err, ": Permission denied\n"); st = 1; continue; }
        if (w < 0) { S->why = "workspace full"; return SBX_UNSUPPORTED; }
        S->C->V->ino[w].mode = mode0;
        if (!keep) { int i2 = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r); if (i2 >= 0) sbx_vfs_unlink(S->C->V, i2); }
    }
    return st;
}

// ------------------------------------------------------------------ tar (reading)
SBX_HD static inline uint64_t tar_oct(const uint8_t *p, int n) {
    uint64_t v = 0; int k = 0;
    while (k < n && (p[k] == ' ' || p[k] == 0)) k++;
    for (; k < n && p[k] >= '0' && p[k] <= '7'; k++) v = v * 8 + (p[k] - '0');
    return v;
}

// tar -tv's line: mode owner/group size (padded to 19 together) date name
SBX_HD static SBX_NOINLINE void tar_vline(SbxBuf *o, const uint8_t *h, const uint8_t *nm, uint32_t nn, uint64_t size, bool isdir) {
    uint32_t mode = (uint32_t)tar_oct(h + 100, 8);
    sb_c(o, isdir ? 'd' : '-');
    const char *rwx = "rwxrwxrwx";
    for (int k = 0; k < 9; k++) sb_c(o, (mode >> (8 - k)) & 1 ? rwx[k] : '-');
    sb_c(o, ' ');
    uint8_t ug[96]; SbxBuf u{ug, 0, sizeof(ug), 0};
    if (h[265]) { for (int k = 0; k < 32 && h[265 + k]; k++) sb_c(&u, (char)h[265 + k]); } else sb_u(&u, tar_oct(h + 108, 8));
    sb_c(&u, '/');
    if (h[297]) { for (int k = 0; k < 32 && h[297 + k]; k++) sb_c(&u, (char)h[297 + k]); } else sb_u(&u, tar_oct(h + 116, 8));
    uint8_t sz[24]; SbxBuf z{sz, 0, sizeof(sz), 0}; sb_u(&z, size);
    sb_put(o, u.p, (uint32_t)u.n);
    for (int k = (int)(u.n + z.n); k < 19; k++) sb_c(o, ' ');
    if (u.n + z.n >= 19) sb_c(o, ' ');
    sb_put(o, z.p, (uint32_t)z.n); sb_c(o, ' ');
    uint64_t t = tar_oct(h + 136, 12);
    int64_t zd = (int64_t)(t / 86400) + 719468; uint64_t sod = t % 86400;
    int64_t era = zd / 146097; uint64_t doe = (uint64_t)(zd - era * 146097);
    uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; int64_t y = (int64_t)yoe + era * 400;
    uint64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153, dd = doy - (153 * mp + 2) / 5 + 1, mm = mp < 10 ? mp + 3 : mp - 9;
    if (mm <= 2) y++;
    sb_u(o, (uint64_t)y); sb_c(o, '-'); sb_upad(o, mm, 2, '0'); sb_c(o, '-'); sb_upad(o, dd, 2, '0'); sb_c(o, ' ');
    sb_upad(o, sod / 3600, 2, '0'); sb_c(o, ':'); sb_upad(o, (sod / 60) % 60, 2, '0'); sb_c(o, ' ');
    sb_put(o, nm, nn); sb_c(o, '\n');
}

SBX_HD static SBX_NOINLINE int bi_tar(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    char op = 0; bool verbose = false, gz = false, toout = false, wild = false; SbxArg file{0, 0}; SbxArg cdir{0, 0};
    int mem[64], nm = 0;
    bool first = true;
    for (int i = 1; i < argc; i++) {
        SbxArg a = av[i];
        bool bundle = first && a.n && a.p[0] != '-';      // tar xzf ARCHIVE (old-style bundled options)
        first = false;
        if (bundle || (a.n > 1 && a.p[0] == '-' && a.p[1] != '-')) {
            for (uint32_t k = bundle ? 0 : 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 't' || c == 'x' || c == 'c' || c == 'r' || c == 'u' || c == 'A' || c == 'd') { if (op && op != c) { S->why = "tar: several modes"; return SBX_UNSUPPORTED; } op = (char)c; }
                else if (c == 'v') verbose = true;
                else if (c == 'O') toout = true;
                else if (c == 'z') gz = true;
                else if (c == 'f' || c == 'C') {
                    SbxArg v;
                    if (!bundle && k + 1 < a.n) { v = SbxArg{a.p + k + 1, a.n - k - 1}; k = a.n; }
                    else if (i + 1 < argc) v = av[++i];
                    else { S->why = "tar option argument"; return SBX_UNSUPPORTED; }
                    if (c == 'f') file = v; else cdir = v;
                }
                else { S->why = "tar option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (a.n > 2 && a.p[0] == '-' && a.p[1] == '-') {
            if (sbx_eqs(a.p, a.n, "--list")) op = 't';
            else if (sbx_eqs(a.p, a.n, "--extract") || sbx_eqs(a.p, a.n, "--get")) op = 'x';
            else if (sbx_eqs(a.p, a.n, "--gzip") || sbx_eqs(a.p, a.n, "--gunzip")) gz = true;
            else if (sbx_eqs(a.p, a.n, "--verbose")) verbose = true;
            else if (sbx_eqs(a.p, a.n, "--to-stdout")) toout = true;
            else if (sbx_eqs(a.p, a.n, "--wildcards")) wild = true;
            else if (sbx_eqs(a.p, a.n, "--no-wildcards")) wild = false;
            else if (a.n > 7 && sbx_eq(a.p, 7, (const uint8_t *)"--file=", 7)) file = SbxArg{a.p + 7, a.n - 7};
            else if (a.n > 12 && sbx_eq(a.p, 12, (const uint8_t *)"--directory=", 12)) cdir = SbxArg{a.p + 12, a.n - 12};
            else { S->why = "tar option"; return SBX_UNSUPPORTED; }
            continue;
        }
        if (nm >= 64) return SBX_UNSUPPORTED;
        mem[nm++] = i;
    }
    if (op != 't' && op != 'x') { S->why = op ? "tar: creating / updating archives" : "tar without a mode"; return SBX_UNSUPPORTED; }
    if (op == 'x' && verbose && toout) { S->why = "tar -xvO"; return SBX_UNSUPPORTED; }
    const uint8_t *d; uint32_t n;
    if (!file.p || sbx_eqs(file.p, file.n, "-")) { d = io->in; n = io->nin; io->took = 1; }
    else {
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, file.p, file.n, rel);
        if (r < 0) { S->why = "path outside workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx == -1) {
            sb_s(io->err, "tar: "); sb_put(io->err, file.p, file.n); sb_s(io->err, ": Cannot open: No such file or directory\n");
            sb_s(io->err, "tar: Error is not recoverable: exiting now\n");
            return 2;
        }
        if (idx < 0 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { S->why = "tar of a directory"; return SBX_UNSUPPORTED; }
        d = sbx_vfs_data(S->C->V, idx); n = S->C->V->ino[idx].size;
    }
    if (n >= 2 && d[0] == 0x1f && d[1] == 0x8b) {        // GNU tar detects compression when reading a file
        const uint8_t *o; uint32_t on;
        int g = gzc_gunzip(S, d, n, &o, &on);
        if (g) { S->why = "tar: bad gzip data"; return SBX_UNSUPPORTED; }
        d = o; n = on;
    } else if (gz) { S->why = "tar -z of a plain archive (message)"; return SBX_UNSUPPORTED; }
    // base directory for extraction
    uint8_t *base = sbx_tmp(S->C->A, SBX_PATH_MAX); int nb = 0;
    if (cdir.p) {
        nb = sbx_path_norm(S->cwd, S->ncwd, cdir.p, cdir.n, base);
        if (nb < 0) { S->why = "tar -C outside the workspace"; return SBX_UNSUPPORTED; }
        int ix = nb == 0 ? -2 : sbx_vfs_lookup(S->C->V, base, (uint32_t)nb);
        if (ix == -1 || (ix >= 0 && !(S->C->V->ino[ix].flags & SBX_I_DIR))) { S->why = "tar -C to a missing directory"; return SBX_UNSUPPORTED; }
    } else { for (uint32_t k = 0; k < S->ncwd; k++) base[k] = S->cwd[k]; nb = (int)S->ncwd; }
    bool *hit = (bool *)sbx_alloc(S->C->A, nm + 1);
    if (!hit) return SBX_UNSUPPORTED;
    for (int k = 0; k < nm; k++) hit[k] = false;
    uint8_t *lname = 0; uint32_t nlname = 0;
    uint32_t p = 0;
    SbxBuf *lo = op == 't' ? io->out : io->out;
    while (p + 512 <= n) {
        const uint8_t *h = d + p;
        bool zero = true; for (int k = 0; k < 512; k++) if (h[k]) { zero = false; break; }
        if (zero) break;
        uint64_t chk = 0; for (int k = 0; k < 512; k++) chk += (k >= 148 && k < 156) ? ' ' : h[k];
        if (chk != tar_oct(h + 148, 8)) { S->why = "tar: bad header"; return SBX_UNSUPPORTED; }
        uint64_t size = tar_oct(h + 124, 12);
        uint8_t type = h[156];
        uint32_t mode = (uint32_t)tar_oct(h + 100, 8) & 07777;
        uint32_t dp = p + 512;
        uint64_t next = dp + ((size + 511) / 512) * 512;
        if (next > n) { S->why = "tar: truncated archive"; return SBX_UNSUPPORTED; }
        if (type == 'L') {                                  // GNU long name for the next member
            lname = (uint8_t *)sbx_alloc(S->C->A, size + 1); if (!lname) return SBX_UNSUPPORTED;
            nlname = 0; for (uint64_t k = 0; k < size && d[dp + k]; k++) lname[nlname++] = d[dp + k];
            p = (uint32_t)next; continue;
        }
        if (type == 'g' || type == 'x') { S->why = "tar: pax headers"; return SBX_UNSUPPORTED; }
        // name: prefix (ustar) / name
        uint8_t *nmb = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t nn = 0;
        if (lname) { if (nlname >= SBX_PATH_MAX) return SBX_UNSUPPORTED; for (uint32_t k = 0; k < nlname; k++) nmb[nn++] = lname[k]; lname = 0; }
        else {
            if (sbx_eq(h + 257, 5, (const uint8_t *)"ustar", 5) && h[345]) { for (int k = 0; k < 155 && h[345 + k]; k++) nmb[nn++] = h[345 + k]; nmb[nn++] = '/'; }
            for (int k = 0; k < 100 && h[k]; k++) nmb[nn++] = h[k];
        }
        if (type != '0' && type != 0 && type != '5' && type != '7') { S->why = "tar: links / special members"; return SBX_UNSUPPORTED; }
        bool isdir = type == '5' || (nn && nmb[nn - 1] == '/');
        bool want = nm == 0;
        for (int k = 0; k < nm && !want; k++) {
            const SbxArg &m = av[mem[k]];
            uint32_t ml = m.n; while (ml > 1 && m.p[ml - 1] == '/') ml--;
            uint32_t nl = nn; while (nl > 1 && nmb[nl - 1] == '/') nl--;
            bool unsure = false;
            if (sbx_eq(m.p, ml, nmb, nl) || (nl > ml && sbx_eq(m.p, ml, nmb, ml) && nmb[ml] == '/') ||
                (wild && sh_pmatch(m.p, (int)m.n, nmb, (int)nl, &unsure))) { want = true; hit[k] = true; }
            if (unsure) { S->why = "tar --wildcards on multibyte names"; return SBX_UNSUPPORTED; }
        }
        if (want) {
            if (op == 't' && verbose) tar_vline(lo, h, nmb, nn, isdir ? 0 : size, isdir);
            else if (op == 't' || verbose) { sb_put(lo, nmb, nn); sb_c(lo, '\n'); }
            if (op == 'x' && toout) { if (!isdir) sb_put(io->out, d + dp, (uint32_t)size); }
            else if (op == 'x') {
                if (nn && nmb[0] == '/') { S->why = "tar: absolute member names"; return SBX_UNSUPPORTED; }
                for (uint32_t k = 0; k + 1 < nn; k++) if (nmb[k] == '.' && nmb[k + 1] == '.' && (k == 0 || nmb[k - 1] == '/')) { S->why = "tar: .. in member names"; return SBX_UNSUPPORTED; }
                uint8_t *full = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t fl = 0;
                if ((uint32_t)nb + nn + 2 >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
                for (int k = 0; k < nb; k++) full[fl++] = base[k];
                if (fl) full[fl++] = '/';
                for (uint32_t k = 0; k < nn; k++) full[fl++] = nmb[k];
                while (fl > 1 && full[fl - 1] == '/') fl--;
                if (!sbx_vfs_parents(S->C->V, full, fl)) { S->why = "tar: cannot create the parents"; return SBX_UNSUPPORTED; }
                int ix;
                if (isdir) ix = sbx_vfs_get(S->C->V, full, fl, true);
                else ix = sbx_vfs_write(S->C->V, full, fl, d + dp, (uint32_t)size);
                if (ix < 0) { S->why = "tar: write failed"; return SBX_UNSUPPORTED; }
                S->C->V->ino[ix].mode = mode ? (mode & ~022u) : (isdir ? 0755 : 0644);   // umask 022
            }
        }
        p = (uint32_t)next;
    }
    int st = 0;
    for (int k = 0; k < nm; k++) if (!hit[k]) {
        sb_s(io->err, "tar: "); sb_put(io->err, av[mem[k]].p, av[mem[k]].n); sb_s(io->err, ": Not found in archive\n"); st = 2;
    }
    if (st) sb_s(io->err, "tar: Exiting with failure status due to previous errors\n");
    return st;
}
