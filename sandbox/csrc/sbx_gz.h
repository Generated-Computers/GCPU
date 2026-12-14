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
                else if (sbx_eqs(a.p, a.n, "--help")) {
                    sb_s(io->out, "Usage: gzip [OPTION]... [FILE]...\n  -c, --stdout      write on standard output\n  -d, --decompress  decompress\n  -f, --force       force overwrite\n  -k, --keep        keep input files\n  -n, --no-name     do not save or restore original name and timestamp\n  -1..9             compression level (--fast / --best)\n");
                    return 0;
                }
                else if (sbx_eqs(a.p, a.n, "--no-name")) noname = true;
                else if (sbx_eqs(a.p, a.n, "--name")) {}
                else if (sbx_eqs(a.p, a.n, "--best")) level = 9;
                else if (sbx_eqs(a.p, a.n, "--fast")) level = 1;
                else { S->why = "gzip option"; return SBX_UNSUPPORTED; }
                continue;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'd') dec = true; else if (c == 'c') tocout = true; else if (c == 'k') keep = true;
                else if (c == 'f') force = true; else if (c == 't') { test = true; dec = true; } else if (c == 'q') quiet = true;
                else if (c == 'n') noname = true; else if (c == 'N') {}
                else if (c == 'h') {
                    sb_s(io->out, "Usage: gzip [OPTION]... [FILE]...\n  -c, --stdout      write on standard output\n  -d, --decompress  decompress\n  -f, --force       force overwrite\n  -k, --keep        keep input files\n  -n, --no-name     do not save or restore original name and timestamp\n  -1..9             compression level (--fast / --best)\n");
                    return 0;
                }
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
            if (sbx_eqs(a.p, a.n, "/dev/null") && tocout) {
                if (!gzc_compress(S, (const uint8_t *)"", 0, noname ? 0 : (const uint8_t *)"null", noname ? 0 : 4, 0, xfl, io->out)) {
                    S->why = "gzip: output too large"; return SBX_UNSUPPORTED;
                }
                continue;
            }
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
SBX_HD static SBX_NOINLINE void tar_vline(SbxBuf *o, const uint8_t *h, const uint8_t *nm, uint32_t nn, uint64_t size, bool isdir, bool numeric) {
    uint32_t mode = (uint32_t)tar_oct(h + 100, 8);
    sb_c(o, isdir ? 'd' : '-');
    const char *rwx = "rwxrwxrwx";
    for (int k = 0; k < 9; k++) sb_c(o, (mode >> (8 - k)) & 1 ? rwx[k] : '-');
    sb_c(o, ' ');
    uint8_t ug[96]; SbxBuf u{ug, 0, sizeof(ug), 0};
    if (h[265] && !numeric) { for (int k = 0; k < 32 && h[265 + k]; k++) sb_c(&u, (char)h[265 + k]); } else sb_u(&u, tar_oct(h + 108, 8));
    sb_c(&u, '/');
    if (h[297] && !numeric) { for (int k = 0; k < 32 && h[297 + k]; k++) sb_c(&u, (char)h[297 + k]); } else sb_u(&u, tar_oct(h + 116, 8));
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

// ------------------------------------------------------------------ tar -c (GPU-only: GNU tar 1.30's gnu format)
// Members in name order (GNU's --sort=name; without it the order is the host's readdir order, which a GPU-only
// system defines as name order). Owner agent (1000), modes and times from the VFS (times: stat's logical clock).
SBX_HD static SBX_NOINLINE void tar_oct_put(uint8_t *h, int w, uint64_t v) {     // w-1 octal digits, then NUL
    for (int k = w - 2; k >= 0; k--) { h[k] = (uint8_t)('0' + (v & 7)); v >>= 3; }
    h[w - 1] = 0;
}
SBX_HD static SBX_NOINLINE int tar_create(SbxSh *S, SbxIO *io, SbxArg file, SbxArg cdir, bool gz, bool verbose, const SbxArg *co, int nco,
                                          const SbxArg *mem, int nm) {
    if (!S->gpu_only) { S->why = "tar -c (file times and owners of the host)"; return SBX_UNSUPPORTED; }
    if (!nm) { sb_s(io->err, "tar: Cowardly refusing to create an empty archive\nTry 'tar --help' or 'tar --usage' for more information.\n"); return 2; }
    long uid = 1000, gid = 1000; bool numeric = false, norec = false, mtime_set = false, mode_set = false, xform_strip_dot = false;
    uint32_t mode_val = 0; uint64_t mtime = 0;
    const char *uname = "agent", *gname = "agent";
    SbxArg xform_pfx{0, 0};
    for (int k = 0; k < nco; k++) {
        const SbxArg &a = co[k];
        uint32_t e = 0; while (e < a.n && a.p[e] != '=') e++;
        SbxArg v{a.p + e + 1, e < a.n ? a.n - e - 1 : 0};
        if (sbx_eq(a.p, e, (const uint8_t *)"--owner", 7) || sbx_eq(a.p, e, (const uint8_t *)"--group", 7)) {
            bool own = a.p[2] == 'o'; long x;
            if (sh_num(v, &x) && x >= 0) { if (own) { uid = x; uname = x == 0 ? "root" : x == 1000 ? "agent" : ""; } else { gid = x; gname = x == 0 ? "root" : x == 1000 ? "agent" : ""; } }
            else if (sbx_eqs(v.p, v.n, "root")) { if (own) { uid = 0; uname = "root"; } else { gid = 0; gname = "root"; } }
            else if (sbx_eqs(v.p, v.n, "agent")) { if (own) { uid = 1000; uname = "agent"; } else { gid = 1000; gname = "agent"; } }
            else { S->why = "tar --owner / --group name"; return SBX_UNSUPPORTED; }
        } else if (sbx_eqs(a.p, a.n, "--numeric-owner")) numeric = true;
        else if (sbx_eqs(a.p, a.n, "--no-recursion")) norec = true;
        else if (sbx_eqs(a.p, a.n, "--verbatim-files-from")) {}
        else if (sbx_eq(a.p, e, (const uint8_t *)"--mode", 6)) {
            if (!v.n) { S->why = "tar --mode"; return SBX_UNSUPPORTED; }
            uint32_t mv = 0; bool ok = true;
            for (uint32_t q = 0; q < v.n; q++) {
                if (v.p[q] < '0' || v.p[q] > '7') { ok = false; break; }
                mv = (mv << 3) | (uint32_t)(v.p[q] - '0');
            }
            if (!ok) { S->why = "tar --mode non-octal"; return SBX_UNSUPPORTED; }
            mode_val = mv & 07777; mode_set = true;
        }
        else if (sbx_eq(a.p, e, (const uint8_t *)"--sort", 6)) { if (!sbx_eqs(v.p, v.n, "name") && !sbx_eqs(v.p, v.n, "none")) { S->why = "tar --sort"; return SBX_UNSUPPORTED; } }
        else if (sbx_eq(a.p, e, (const uint8_t *)"--format", 8)) { if (!sbx_eqs(v.p, v.n, "gnu")) { S->why = "tar --format other than gnu"; return SBX_UNSUPPORTED; } }
        else if (sbx_eq(a.p, e, (const uint8_t *)"--transform", 11) || sbx_eq(a.p, e, (const uint8_t *)"--xform", 7)) {
            // Support prefix transforms: s<d>^<d><prefix><d>[g] and s<d>^\.?/<d><prefix><d>[g]
            if (v.n >= 5 && v.p[0] == 's') {
                uint8_t d = v.p[1];
                uint32_t rep_start = 0;
                bool strip_dot = false;
                if (v.p[2] == '^' && v.p[3] == d) { rep_start = 4; }
                else if (v.n >= 7 && v.p[2] == '^' && v.p[3] == '.' && v.p[4] == '/' && v.p[5] == d) { rep_start = 6; strip_dot = true; }
                else if (v.n >= 8 && v.p[2] == '^' && v.p[3] == '\\' && v.p[4] == '.' && v.p[5] == '/' && v.p[6] == d) { rep_start = 7; strip_dot = true; }
                if (rep_start) {
                    uint32_t end = rep_start;
                    while (end < v.n && v.p[end] != d) { if (v.p[end] == '\\' && end + 1 < v.n) end++; end++; }
                    if (end < v.n && v.p[end] == d && (end + 1 == v.n || (end + 2 == v.n && v.p[end + 1] == 'g'))) {
                        uint8_t *pb = (uint8_t *)sbx_alloc(S->C->A, end - rep_start + 2);
                        if (!pb) return SBX_UNSUPPORTED;
                        uint32_t pn = 0;
                        for (uint32_t q = rep_start; q < end; q++) { if (v.p[q] == '\\' && q + 1 < end) q++; pb[pn++] = v.p[q]; }
                        xform_pfx = SbxArg{pb, pn};
                        xform_strip_dot = strip_dot;
                        continue;
                    }
                }
            }
            S->why = "tar --transform expression"; return SBX_UNSUPPORTED;
        }
        else if (sbx_eq(a.p, e, (const uint8_t *)"--mtime", 7)) {
            // 'YYYY-MM-DD[ HH:MM[:SS]][ UTC]' or '@EPOCH'
            uint32_t q = 0; long Y = 0, Mo = 0, D = 0, h = 0, mi = 0, se = 0;
            auto num = [&](uint32_t w, long *x) -> bool { if (q + w > v.n) return false; long r = 0; for (uint32_t z = 0; z < w; z++) { if (v.p[q + z] < '0' || v.p[q + z] > '9') return false; r = r * 10 + (v.p[q + z] - '0'); } *x = r; q += w; return true; };
            if (v.n > 1 && v.p[0] == '@') {
                long ep = 0; SbxArg ep_s{v.p + 1, v.n - 1};
                if (!sh_num(ep_s, &ep) || ep < 0) { S->why = "tar --mtime=@N"; return SBX_UNSUPPORTED; }
                mtime = (uint64_t)ep; mtime_set = true; continue;
            }
            bool ok = num(4, &Y) && q < v.n && v.p[q++] == '-' && num(2, &Mo) && q < v.n && v.p[q++] == '-' && num(2, &D);
            if (ok && q < v.n && v.p[q] == ' ' && q + 3 <= v.n && v.p[q + 3] == ':') { q++; ok = num(2, &h) && v.p[q++] == ':' && num(2, &mi); if (ok && q < v.n && v.p[q] == ':') { q++; ok = num(2, &se); } }
            if (ok && q < v.n) ok = sbx_eqs(v.p + q, v.n - q, " UTC") || sbx_eqs(v.p + q, v.n - q, " +0000") || sbx_eqs(v.p + q, v.n - q, "Z");
            if (!ok || Mo < 1 || Mo > 12 || D < 1 || D > 31 || Y < 1970) { S->why = "tar --mtime form"; return SBX_UNSUPPORTED; }
            int64_t yy = Y - (Mo <= 2), era = yy / 400, yoe = yy - era * 400;
            int64_t doy = (153 * (Mo + (Mo > 2 ? -3 : 9)) + 2) / 5 + D - 1, doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            mtime = (uint64_t)((era * 146097 + doe - 719468) * 86400 + h * 3600 + mi * 60 + se); mtime_set = true;
        }
    }
    SbxVfs *V = S->C->V;
    uint8_t *base = sbx_tmp(S->C->A, SBX_PATH_MAX); int nb;
    if (cdir.p) {
        nb = sbx_path_norm(S->cwd, S->ncwd, cdir.p, cdir.n, base);
        if (nb < 0) { S->why = "tar -C outside"; return SBX_UNSUPPORTED; }
    } else { for (uint32_t k = 0; k < S->ncwd; k++) base[k] = S->cwd[k]; nb = (int)S->ncwd; }
    SbxBuf ar; ar.cap = 1u << 20; ar.p = (uint8_t *)sbx_alloc(S->C->A, ar.cap); ar.n = 0; ar.trunc = 0;
    int *ix = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1));
    uint8_t *h = (uint8_t *)sbx_alloc(S->C->A, 512);
    if (!ar.p || !ix || !h) return SBX_UNSUPPORTED;
    auto grow = [&](uint64_t need) -> bool {
        if (ar.n + need <= ar.cap) return true;
        uint64_t c = ar.cap; while (c < ar.n + need) c *= 2;
        if (c > (48u << 20)) return false;
        uint8_t *p = (uint8_t *)sbx_alloc(S->C->A, c); if (!p) return false;
        for (uint64_t k = 0; k < ar.n; k++) p[k] = ar.p[k];
        ar.p = p; ar.cap = (uint32_t)c; return true;
    };
    int st = 0;
    SbxBuf *vo = (!file.p || sbx_eqs(file.p, file.n, "-")) ? io->err : io->out;
    auto member = [&](int idx, const uint8_t *nm, uint32_t nn) -> bool {
        if (xform_pfx.n || xform_strip_dot) {
            if (xform_strip_dot && nn >= 2 && nm[0] == '.' && nm[1] == '/') { nm += 2; nn -= 2; }
            if (xform_pfx.n) {
                uint8_t *xb = sbx_tmp(S->C->A, xform_pfx.n + nn + 4);
                if (!xb) return false;
                for (uint32_t k = 0; k < xform_pfx.n; k++) xb[k] = xform_pfx.p[k];
                for (uint32_t k = 0; k < nn; k++) xb[xform_pfx.n + k] = nm[k];
                nm = xb; nn = xform_pfx.n + nn;
            }
        }
        const SbxInode &I = V->ino[idx];
        bool dir = I.flags & SBX_I_DIR;
        if (nn + (dir ? 1 : 0) > 100) { S->why = "tar: long member names"; return false; }
        for (int k = 0; k < 512; k++) h[k] = 0;
        for (uint32_t k = 0; k < nn; k++) h[k] = nm[k];
        if (dir) h[nn] = '/';
        tar_oct_put(h + 100, 8, mode_set ? mode_val : (I.mode & 07777));
        tar_oct_put(h + 108, 8, (uint64_t)uid); tar_oct_put(h + 116, 8, (uint64_t)gid);
        tar_oct_put(h + 124, 12, dir ? 0 : I.size);
        tar_oct_put(h + 136, 12, mtime_set ? mtime : 1767225600ull + I.mtime / 1000000000u);
        h[156] = dir ? '5' : '0';
        const char *mg = "ustar  "; for (int k = 0; k < 7; k++) h[257 + k] = (uint8_t)mg[k]; h[264] = 0;
        if (!numeric) { for (int k = 0; uname[k] && k < 31; k++) h[265 + k] = (uint8_t)uname[k]; for (int k = 0; gname[k] && k < 31; k++) h[297 + k] = (uint8_t)gname[k]; }
        uint64_t sum = 0; for (int k = 0; k < 512; k++) sum += (k >= 148 && k < 156) ? ' ' : h[k];
        tar_oct_put(h + 148, 7, sum); h[155] = ' ';
        if (!grow(512 + (uint64_t)(I.size + 511) / 512 * 512)) { S->why = "tar: archive too large"; return false; }
        sb_put(&ar, h, 512);
        if (!dir && I.size) {
            sb_put(&ar, sbx_vfs_data(V, idx), I.size);
            for (uint32_t k = I.size; k % 512; k++) sb_c(&ar, 0);
        }
        if (verbose) { sb_put(vo, nm, nn); if (dir) sb_c(vo, '/'); sb_c(vo, '\n'); }
        return true;
    };
    for (int q = 0; q < nm; q++) {
        SbxArg a = mem[q];
        while (a.n > 1 && a.p[a.n - 1] == '/') a.n--;
        bool stripped = false;
        if (a.n && a.p[0] == '/') {
            if (!S->gpu_only) { S->why = "tar of an absolute path"; return SBX_UNSUPPORTED; }
            sb_s(io->err, "tar: Removing leading `/' from member names\n");
            stripped = true;
        }
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX); uint32_t nr = 0;
        if ((uint32_t)nb + a.n + 2 >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
        int r = sbx_path_norm(base, (uint32_t)nb, a.p, a.n, rel);
        if (r < 0) { S->why = "tar member outside"; return SBX_UNSUPPORTED; }
        nr = (uint32_t)r;
        int idx = nr == 0 ? -2 : sbx_vfs_lookup(V, rel, nr);
        if (idx == -1) {
            sb_s(io->err, "tar: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": Cannot stat: No such file or directory\n"); st = 2; continue;
        }
        if (idx == -2 || sbx_eqs(a.p, a.n, ".")) { S->why = "tar of the current directory"; return SBX_UNSUPPORTED; }
        SbxArg mn = stripped ? SbxArg{a.p + 1, a.n - 1} : a;
        // the operand as written (minus a trailing slash), then everything below it in name order
        if (!member(idx, mn.p, mn.n)) return SBX_UNSUPPORTED;
        if (!(V->ino[idx].flags & SBX_I_DIR) || norec) continue;
        int m = 0;
        for (uint32_t k = 0; k < V->n_ino; k++) if (sbx_vfs_under(V, (int)k, rel, nr, false)) ix[m++] = (int)k;
        sbx_sort(ix, m, [&](int x, int y) {          // component-wise name order: '/' sorts first
            const SbxInode &X = V->ino[x], &Y = V->ino[y];
            const uint8_t *px = V->paths + X.path_off, *py = V->paths + Y.path_off;
            uint32_t k = 0;
            while (k < X.path_len && k < Y.path_len && px[k] == py[k]) k++;
            int cx = k < X.path_len ? (px[k] == '/' ? 0 : px[k] + 1) : -1, cy = k < Y.path_len ? (py[k] == '/' ? 0 : py[k] + 1) : -1;
            return cx < cy;
        });
        for (int z = 0; z < m; z++) {
            const SbxInode &I = V->ino[ix[z]];
            uint8_t *nmb = sbx_tmp(S->C->A, SBX_PATH_MAX + 64); uint32_t nn = 0;
            for (uint32_t w = 0; w < mn.n; w++) nmb[nn++] = mn.p[w];
            for (uint32_t w = nr; w < I.path_len && nn < SBX_PATH_MAX + 60; w++) nmb[nn++] = V->paths[I.path_off + w];
            if (!member(ix[z], nmb, nn)) return SBX_UNSUPPORTED;
        }
    }
    if (!grow(10240 * 2)) return SBX_UNSUPPORTED;
    for (int k = 0; k < 1024; k++) sb_c(&ar, 0);
    while (ar.n % 10240) sb_c(&ar, 0);
    const uint8_t *outp = ar.p; uint32_t outn = (uint32_t)ar.n;
    SbxBuf zb;
    if (gz) {
        zb.cap = outn + outn / 8 + 4096; zb.p = (uint8_t *)sbx_alloc(S->C->A, zb.cap); zb.n = 0; zb.trunc = 0;
        if (!zb.p || !gzc_compress(S, outp, outn, 0, 0, 0, 0, &zb)) { S->why = "tar -z: output too large"; return SBX_UNSUPPORTED; }
        outp = zb.p; outn = (uint32_t)zb.n;
    }
    if (!file.p || sbx_eqs(file.p, file.n, "-")) { sb_put(io->out, outp, outn); return st ? 2 : 0; }
    uint8_t *fr = sbx_tmp(S->C->A, SBX_PATH_MAX);
    int fr_n = sbx_path_norm(S->cwd, S->ncwd, file.p, file.n, fr);
    if (fr_n <= 0) { S->why = "tar -f outside"; return SBX_UNSUPPORTED; }
    if (sbx_vfs_write(V, fr, (uint32_t)fr_n, outp, outn) < 0) { S->why = "workspace full"; return SBX_UNSUPPORTED; }
    if (st) sb_s(io->err, "tar: Exiting with failure status due to previous errors\n");
    return st;
}

SBX_HD static SBX_NOINLINE int bi_tar(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    char op = 0; bool verbose = false, gz = false, toout = false, wild = false, null_sep = false;
    SbxArg file{0, 0}; SbxArg cdir{0, 0}; SbxArg files_from{0, 0};
    SbxArg copts[16]; int nco = 0;       // creation options (tar_create)
    int mem[64], nm = 0;
    auto join_opt = [&](const SbxArg &k, const SbxArg &v) -> SbxArg {
        uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, k.n + 1 + v.n + 1);
        if (!b) return SbxArg{0, 0};
        for (uint32_t q = 0; q < k.n; q++) b[q] = k.p[q];
        b[k.n] = '=';
        for (uint32_t q = 0; q < v.n; q++) b[k.n + 1 + q] = v.p[q];
        return SbxArg{b, k.n + 1 + v.n};
    };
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
                else if (c == '0') null_sep = true;
                else if (c == 'f' || c == 'C' || c == 'T') {
                    SbxArg v;
                    if (!bundle && k + 1 < a.n) { v = SbxArg{a.p + k + 1, a.n - k - 1}; k = a.n; }
                    else if (i + 1 < argc) v = av[++i];
                    else { S->why = "tar option argument"; return SBX_UNSUPPORTED; }
                    if (c == 'f') file = v; else if (c == 'C') cdir = v; else files_from = v;
                }
                else { S->why = "tar option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (a.n > 2 && a.p[0] == '-' && a.p[1] == '-') {
            if (sbx_eqs(a.p, a.n, "--help")) {
                sb_s(io->out, "Usage: tar [OPTION...] [FILE]...\nGNU 'tar' (GCPU GPU-OS): supports -c, -x, -t, -z, -v, -f, -C, -T, -O, --null, --mode, --mtime, --transform, --sort=name, --numeric-owner.\n");
                return 0;
            }
            if (sbx_eqs(a.p, a.n, "--list")) op = 't';
            else if (sbx_eqs(a.p, a.n, "--extract") || sbx_eqs(a.p, a.n, "--get")) op = 'x';
            else if (sbx_eqs(a.p, a.n, "--gzip") || sbx_eqs(a.p, a.n, "--gunzip")) gz = true;
            else if (sbx_eqs(a.p, a.n, "--verbose")) verbose = true;
            else if (sbx_eqs(a.p, a.n, "--to-stdout")) toout = true;
            else if (sbx_eqs(a.p, a.n, "--wildcards")) wild = true;
            else if (sbx_eqs(a.p, a.n, "--no-wildcards")) wild = false;
            else if (sbx_eqs(a.p, a.n, "--null")) null_sep = true;
            else if (sbx_eqs(a.p, a.n, "--create")) op = 'c';
            else if (a.n > 8 && (sbx_eq(a.p, 8, (const uint8_t *)"--owner=", 8) || sbx_eq(a.p, 8, (const uint8_t *)"--group=", 8) ||
                                 sbx_eq(a.p, 8, (const uint8_t *)"--mtime=", 8) || sbx_eq(a.p, 7, (const uint8_t *)"--mode=", 7) ||
                                 sbx_eq(a.p, 7, (const uint8_t *)"--sort=", 7) || sbx_eq(a.p, 9, (const uint8_t *)"--format=", 9) ||
                                 sbx_eq(a.p, 12, (const uint8_t *)"--transform=", 12) || sbx_eq(a.p, 8, (const uint8_t *)"--xform=", 8))) {
                if (nco < 16) copts[nco++] = a;
            }
            else if (sbx_eqs(a.p, a.n, "--owner") || sbx_eqs(a.p, a.n, "--group") || sbx_eqs(a.p, a.n, "--mtime") ||
                     sbx_eqs(a.p, a.n, "--mode") || sbx_eqs(a.p, a.n, "--sort") || sbx_eqs(a.p, a.n, "--format") ||
                     sbx_eqs(a.p, a.n, "--transform") || sbx_eqs(a.p, a.n, "--xform")) {
                if (i + 1 >= argc) { S->why = "tar option argument"; return SBX_UNSUPPORTED; }
                SbxArg j = join_opt(a, av[++i]);
                if (!j.p) return SBX_UNSUPPORTED;
                if (nco < 16) copts[nco++] = j;
            }
            else if (sbx_eqs(a.p, a.n, "--numeric-owner") || sbx_eqs(a.p, a.n, "--no-recursion") || sbx_eqs(a.p, a.n, "--verbatim-files-from")) {
                if (nco < 16) copts[nco++] = a;
            }
            else if (a.n > 7 && sbx_eq(a.p, 7, (const uint8_t *)"--file=", 7)) file = SbxArg{a.p + 7, a.n - 7};
            else if (sbx_eqs(a.p, a.n, "--file")) { if (i + 1 >= argc) { S->why = "tar option argument"; return SBX_UNSUPPORTED; } file = av[++i]; }
            else if (a.n > 12 && sbx_eq(a.p, 12, (const uint8_t *)"--directory=", 12)) cdir = SbxArg{a.p + 12, a.n - 12};
            else if (sbx_eqs(a.p, a.n, "--directory")) { if (i + 1 >= argc) { S->why = "tar option argument"; return SBX_UNSUPPORTED; } cdir = av[++i]; }
            else if (a.n > 13 && sbx_eq(a.p, 13, (const uint8_t *)"--files-from=", 13)) files_from = SbxArg{a.p + 13, a.n - 13};
            else if (sbx_eqs(a.p, a.n, "--files-from")) { if (i + 1 >= argc) { S->why = "tar option argument"; return SBX_UNSUPPORTED; } files_from = av[++i]; }
            else { S->why = "tar option"; return SBX_UNSUPPORTED; }
            continue;
        }
        if (nm >= 64) return SBX_UNSUPPORTED;
        mem[nm++] = i;
    }
    bool numeric_list = false;
    for (int k = 0; k < nco; k++) if (sbx_eqs(copts[k].p, copts[k].n, "--numeric-owner")) numeric_list = true;
    if (op == 'c') {
        int cap = nm + 1;
        const uint8_t *ff_d = nullptr; uint32_t ff_n = 0;
        if (files_from.p) {
            if (sbx_eqs(files_from.p, files_from.n, "-")) { ff_d = io->in; ff_n = io->nin; io->took = 1; }
            else {
                uint8_t *fr = sbx_tmp(S->C->A, SBX_PATH_MAX);
                int r = sbx_path_norm(S->cwd, S->ncwd, files_from.p, files_from.n, fr);
                if (r <= 0) { S->why = "tar -T outside"; return SBX_UNSUPPORTED; }
                int idx = sbx_vfs_lookup(S->C->V, fr, (uint32_t)r);
                if (idx < 0 || (S->C->V->ino[idx].flags & SBX_I_DIR)) {
                    sb_s(io->err, "tar: "); sb_put(io->err, files_from.p, files_from.n); sb_s(io->err, ": Cannot open: No such file or directory\n");
                    return 2;
                }
                ff_d = sbx_vfs_data(S->C->V, idx); ff_n = S->C->V->ino[idx].size;
            }
            const uint8_t sep = null_sep ? 0 : '\n';
            for (uint32_t q = 0; q < ff_n; q++) if (ff_d[q] == sep) cap++;
            cap += 2;
        }
        SbxArg *mv = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * cap);
        if (!mv) return SBX_UNSUPPORTED;
        int ntot = 0;
        for (int k = 0; k < nm; k++) mv[ntot++] = av[mem[k]];
        if (ff_d && ff_n) {
            const uint8_t sep = null_sep ? 0 : '\n';
            uint32_t p = 0;
            while (p < ff_n) {
                uint32_t s = p;
                while (p < ff_n && ff_d[p] != sep) p++;
                uint32_t len = p - s;
                if (!null_sep && len > 0 && ff_d[s + len - 1] == '\r') len--;
                if (len > 0 && ntot < cap) mv[ntot++] = SbxArg{ff_d + s, len};
                if (p < ff_n) p++;
            }
        }
        return tar_create(S, io, file, cdir, gz, verbose, copts, nco, mv, ntot);
    }
    if (op != 't' && op != 'x') { S->why = op ? "tar: updating archives" : "tar without a mode"; return SBX_UNSUPPORTED; }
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
            if (op == 't' && verbose) tar_vline(lo, h, nmb, nn, isdir ? 0 : size, isdir, numeric_list);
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
