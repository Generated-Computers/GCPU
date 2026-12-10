// sbx_bin.h - byte-level tools of the GPU shell: od, xxd, md5sum, sha256sum (GNU coreutils 8.30 / xxd 1.10
// formats). Included by sbx_sh_exec.h.
#pragma once

// read all inputs (files or stdin) into one view; false: error printed (st set) or decline (S->unsup)
SBX_HD static SBX_NOINLINE bool bin_input(SbxSh *S, SbxIO *io, const char *cmd, SbxArg *files, int nf, const uint8_t **d, uint32_t *n, int *st) {
    if (!nf) { *d = io->in; *n = io->nin; io->took = 1; return true; }
    if (nf == 1) {
        if (sbx_eqs(files[0].p, files[0].n, "-")) { *d = io->in; *n = io->nin; io->took = 1; return true; }
        if (!sh_readfile(S, io, cmd, files[0], d, n)) { *st = 1; return false; }
        return true;
    }
    uint64_t tot = 0; const uint8_t *dd[16]; uint32_t nn[16];
    if (nf > 16) { S->why = "too many files"; S->unsup = true; return false; }
    for (int k = 0; k < nf; k++) {
        if (sbx_eqs(files[k].p, files[k].n, "-")) { dd[k] = io->in; nn[k] = io->nin; io->took = 1; }
        else if (!sh_readfile(S, io, cmd, files[k], &dd[k], &nn[k])) { S->why = "od / xxd over several files with an error"; S->unsup = true; return false; }
        tot += nn[k];
    }
    uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, tot + 1);
    if (!b) { S->unsup = true; return false; }
    uint64_t o = 0;
    for (int k = 0; k < nf; k++) for (uint32_t q = 0; q < nn[k]; q++) b[o++] = dd[k][q];
    *d = b; *n = (uint32_t)tot;
    return true;
}

// od [-A d|o|x|n] [-t TYPE | -c | -b | -x | -o | -d] [-N n] [-j n] [-v] [-w n] [file...]
SBX_HD static SBX_NOINLINE int bi_od(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    char radix = 'o'; char tc = 'o'; int sz = 2; long N = -1, J = 0; bool dup = true; int width = 16;
    SbxArg files[16]; int nf = 0;
    bool typed = false;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n < 2 || a.p[0] != '-') { if (nf >= 16) return SBX_UNSUPPORTED; files[nf++] = a; continue; }
        for (uint32_t k = 1; k < a.n; k++) {
            uint8_t c = a.p[k];
            auto val = [&]() -> SbxArg { SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0}); k = a.n; return v; };
            if (c == 'c') { if (typed) return SBX_UNSUPPORTED; tc = 'c'; sz = 1; typed = true; }
            else if (c == 'b') { if (typed) return SBX_UNSUPPORTED; tc = 'o'; sz = 1; typed = true; }
            else if (c == 'x') { if (typed) return SBX_UNSUPPORTED; tc = 'x'; sz = 2; typed = true; }
            else if (c == 'o') { if (typed) return SBX_UNSUPPORTED; tc = 'o'; sz = 2; typed = true; }
            else if (c == 'd') { if (typed) return SBX_UNSUPPORTED; tc = 'u'; sz = 2; typed = true; }
            else if (c == 'v') dup = false;
            else if (c == 'A') { SbxArg v = val(); if (v.n != 1 || !(v.p[0] == 'd' || v.p[0] == 'o' || v.p[0] == 'x' || v.p[0] == 'n')) return SBX_UNSUPPORTED; radix = (char)v.p[0]; }
            else if (c == 't') {
                SbxArg v = val();
                if (typed || v.n < 1) return SBX_UNSUPPORTED;
                typed = true;
                tc = (char)v.p[0];
                if (tc == 'c' || tc == 'a') { if (v.n != 1 || tc == 'a') return SBX_UNSUPPORTED; sz = 1; }
                else if (tc == 'x' || tc == 'o' || tc == 'd' || tc == 'u') {
                    if (v.n == 1) sz = 4;
                    else if (v.n == 2 && (v.p[1] == '1' || v.p[1] == '2' || v.p[1] == '4' || v.p[1] == '8')) sz = v.p[1] - '0';
                    else if (v.n == 2 && (v.p[1] == 'C' || v.p[1] == 'S' || v.p[1] == 'I' || v.p[1] == 'L')) sz = v.p[1] == 'C' ? 1 : v.p[1] == 'S' ? 2 : v.p[1] == 'I' ? 4 : 8;
                    else return SBX_UNSUPPORTED;
                } else return SBX_UNSUPPORTED;
            }
            else if (c == 'N' || c == 'j' || c == 'w') {
                SbxArg v = val(); long x;
                if (!sh_num(v, &x) || x < 0) return SBX_UNSUPPORTED;
                if (c == 'N') N = x; else if (c == 'j') J = x; else { if (x <= 0 || x > 256) return SBX_UNSUPPORTED; width = (int)x; }
            } else { S->why = "od option"; return SBX_UNSUPPORTED; }
        }
    }
    if (width % sz) return SBX_UNSUPPORTED;
    const uint8_t *d; uint32_t n; int st = 0;
    if (!bin_input(S, io, "od", files, nf, &d, &n, &st)) return S->unsup ? SBX_UNSUPPORTED : st;
    if (J > (long)n) { S->why = "od -j past the end"; return SBX_UNSUPPORTED; }
    d += J; n -= (uint32_t)J;
    if (N >= 0 && (uint32_t)N < n) n = (uint32_t)N;
    // field width per unit
    int fw;
    if (tc == 'c') fw = 4;
    else {
        static const int wx[9] = {0, 3, 5, 0, 9, 0, 0, 0, 17}, wo[9] = {0, 4, 7, 0, 12, 0, 0, 0, 23}, wd[9] = {0, 5, 7, 0, 12, 0, 0, 0, 21}, wu[9] = {0, 4, 6, 0, 11, 0, 0, 0, 21};
        fw = tc == 'x' ? wx[sz] : tc == 'o' ? wo[sz] : tc == 'd' ? wd[sz] : wu[sz];
    }
    auto offset = [&](uint64_t off) {
        if (radix == 'n') return;
        uint8_t t[24]; int k = 0; int base = radix == 'o' ? 8 : radix == 'd' ? 10 : 16; int w = radix == 'x' ? 6 : 7;
        do { t[k++] = (uint8_t)("0123456789abcdef"[off % base]); off /= base; } while (off);
        for (int q = k; q < w; q++) sb_c(io->out, '0');
        while (k) sb_c(io->out, (char)t[--k]);
    };
    bool prev_eq = false;
    for (uint32_t off = 0; off < n; off += (uint32_t)width) {
        uint32_t L = n - off < (uint32_t)width ? n - off : (uint32_t)width;
        if (dup && off > 0 && L == (uint32_t)width && sbx_eq(d + off, L, d + off - width, L)) {
            if (!prev_eq) sb_s(io->out, "*\n");
            prev_eq = true;
            continue;
        }
        prev_eq = false;
        offset(off);
        for (uint32_t k = 0; k < L; k += (uint32_t)sz) {
            uint8_t t[32]; int nt = 0;
            if (tc == 'c') {
                uint8_t c = d[off + k];
                const char *e = c == 0 ? "\\0" : c == 7 ? "\\a" : c == 8 ? "\\b" : c == 9 ? "\\t" : c == 10 ? "\\n" : c == 11 ? "\\v" : c == 12 ? "\\f" : c == 13 ? "\\r" : 0;
                if (e) { t[nt++] = (uint8_t)e[0]; t[nt++] = (uint8_t)e[1]; }
                else if (c >= 32 && c < 127) t[nt++] = c;
                else { t[nt++] = (uint8_t)('0' + (c >> 6)); t[nt++] = (uint8_t)('0' + ((c >> 3) & 7)); t[nt++] = (uint8_t)('0' + (c & 7)); }
            } else {
                uint64_t v = 0;
                for (int q = sz - 1; q >= 0; q--) v = (v << 8) | (k + q < L ? d[off + k + q] : 0);   // little endian, zero padded
                bool neg = false;
                if (tc == 'd' && sz < 8 && (v >> (8 * sz - 1)) & 1) { neg = true; v = (1ull << (8 * sz)) - v; }
                else if (tc == 'd' && sz == 8 && (v >> 63)) { neg = true; v = (uint64_t)0 - v; }
                int base = tc == 'x' ? 16 : tc == 'o' ? 8 : 10;
                uint8_t r[32]; int k2 = 0;
                do { r[k2++] = (uint8_t)("0123456789abcdef"[v % base]); v /= base; } while (v);
                int digits = tc == 'x' ? 2 * sz : tc == 'o' ? (sz == 1 ? 3 : sz == 2 ? 6 : sz == 4 ? 11 : 22) : 0;
                while (k2 < digits) r[k2++] = '0';
                if (neg) r[k2++] = '-';
                while (k2) t[nt++] = r[--k2];
            }
            for (int q = nt; q < fw; q++) sb_c(io->out, ' ');
            sb_put(io->out, t, (uint32_t)nt);
        }
        sb_c(io->out, '\n');
    }
    if (radix != 'n') { offset(n); sb_c(io->out, '\n'); }
    return st;
}

// xxd [-p] [-u] [-c cols] [-g bytes] [-l len] [-s seek] [file]
SBX_HD static SBX_NOINLINE int bi_xxd(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool plain = false, upper = false; long cols = -1, grp = -1, len = -1, seek = 0;
    SbxArg files[2]; int nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n < 2 || a.p[0] != '-') { if (nf >= 1) { S->why = "xxd outfile"; return SBX_UNSUPPORTED; } files[nf++] = a; continue; }
        if (sbx_eqs(a.p, a.n, "-p") || sbx_eqs(a.p, a.n, "-ps") || sbx_eqs(a.p, a.n, "-plain")) { plain = true; continue; }
        if (sbx_eqs(a.p, a.n, "-u")) { upper = true; continue; }
        uint8_t c = a.p[1];
        if (c == 'c' || c == 'g' || c == 'l' || c == 's') {
            SbxArg v = a.n > 2 ? SbxArg{a.p + 2, a.n - 2} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
            long x; if (!v.p || !sh_num(v, &x) || x < 0) return SBX_UNSUPPORTED;
            if (c == 'c') cols = x; else if (c == 'g') grp = x; else if (c == 'l') len = x; else seek = x;
            continue;
        }
        S->why = "xxd option"; return SBX_UNSUPPORTED;
    }
    const uint8_t *d; uint32_t n; int st = 0;
    if (nf && !sbx_eqs(files[0].p, files[0].n, "-")) {
        {   // xxd's own message (the name unquoted), status 2
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sbx_path_norm(S->cwd, S->ncwd, files[0].p, files[0].n, rel);
            if (r > 0 && sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) == -1) {
                sb_s(io->err, "xxd: "); sb_put(io->err, files[0].p, files[0].n); sb_s(io->err, ": No such file or directory\n");
                return 2;
            }
        }
        if (!sh_readfile(S, io, "xxd", files[0], &d, &n)) {
            if (S->unsup) return SBX_UNSUPPORTED;
            S->why = "xxd missing file"; return SBX_UNSUPPORTED;
        }
    } else { d = io->in; n = io->nin; io->took = 1; }
    (void)st;
    if (seek > (long)n) { S->why = "xxd -s past the end"; return SBX_UNSUPPORTED; }
    d += seek; n -= (uint32_t)seek;
    if (len >= 0 && (uint32_t)len < n) n = (uint32_t)len;
    const char *hx = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    if (plain) {
        long c = cols < 0 ? 30 : cols; if (c == 0) c = 30;
        if (c > 256) return SBX_UNSUPPORTED;
        for (uint32_t k = 0; k < n; k++) {
            sb_c(io->out, hx[d[k] >> 4]); sb_c(io->out, hx[d[k] & 15]);
            if ((k + 1) % c == 0 || k + 1 == n) sb_c(io->out, '\n');
        }
        return 0;
    }
    long c = cols < 0 ? 16 : cols, g = grp < 0 ? 2 : grp;
    if (c <= 0 || c > 256 || g > 256) return SBX_UNSUPPORTED;
    if (g == 0) g = c;
    // hex area width: 2 per byte, a space after each group
    long area = 2 * c + (c + g - 1) / g;
    for (uint32_t off = 0; off < n; off += (uint32_t)c) {
        uint32_t L = n - off < (uint32_t)c ? n - off : (uint32_t)c;
        uint64_t o = off + seek;
        for (int q = 28; q >= 0; q -= 4) sb_c(io->out, "0123456789abcdef"[(o >> q) & 15]);
        sb_s(io->out, ": ");
        long w = 0;
        for (uint32_t k = 0; k < L; k++) {
            sb_c(io->out, hx[d[off + k] >> 4]); sb_c(io->out, hx[d[off + k] & 15]); w += 2;
            if ((k + 1) % g == 0) { sb_c(io->out, ' '); w++; }
        }
        for (; w < area; w++) sb_c(io->out, ' ');
        sb_c(io->out, ' ');
        for (uint32_t k = 0; k < L; k++) { uint8_t x = d[off + k]; sb_c(io->out, x >= 32 && x < 127 ? (char)x : '.'); }
        sb_c(io->out, '\n');
    }
    return 0;
}

// ------------------------------------------------------------------ digests
struct Md5 { uint32_t a, b, c, d; };
SBX_HD static SBX_NOINLINE void md5_block(Md5 *h, const uint8_t *p) {
    static const uint32_t K[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af,
        0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
        0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8,
        0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97,
        0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
        0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
    static const uint8_t R[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
                                  4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    uint32_t M[16];
    for (int k = 0; k < 16; k++) M[k] = (uint32_t)p[4 * k] | ((uint32_t)p[4 * k + 1] << 8) | ((uint32_t)p[4 * k + 2] << 16) | ((uint32_t)p[4 * k + 3] << 24);
    uint32_t a = h->a, b = h->b, c = h->c, d = h->d;
    for (int i = 0; i < 64; i++) {
        uint32_t f; int g;
        if (i < 16) { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
        else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) & 15; }
        else { f = c ^ (b | ~d); g = (7 * i) & 15; }
        uint32_t t = d; d = c; c = b;
        uint32_t x = a + f + K[i] + M[g];
        b = b + ((x << R[i]) | (x >> (32 - R[i])));
        a = t;
    }
    h->a += a; h->b += b; h->c += c; h->d += d;
}
SBX_HD static SBX_NOINLINE void sha256_block(uint32_t *H, const uint8_t *p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t W[64];
    for (int k = 0; k < 16; k++) W[k] = ((uint32_t)p[4 * k] << 24) | ((uint32_t)p[4 * k + 1] << 16) | ((uint32_t)p[4 * k + 2] << 8) | p[4 * k + 3];
    auto rr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (int k = 16; k < 64; k++) {
        uint32_t s0 = rr(W[k - 15], 7) ^ rr(W[k - 15], 18) ^ (W[k - 15] >> 3), s1 = rr(W[k - 2], 17) ^ rr(W[k - 2], 19) ^ (W[k - 2] >> 10);
        W[k] = W[k - 16] + s0 + W[k - 7] + s1;
    }
    uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
    for (int k = 0; k < 64; k++) {
        uint32_t S1 = rr(e, 6) ^ rr(e, 11) ^ rr(e, 25), ch = (e & f) ^ (~e & g), t1 = h + S1 + ch + K[k] + W[k];
        uint32_t S0 = rr(a, 2) ^ rr(a, 13) ^ rr(a, 22), mj = (a & b) ^ (a & c) ^ (b & c), t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
}
// digest of d[0, n) as lowercase hex into out (32 or 64 chars)
SBX_HD static SBX_NOINLINE void bin_digest(bool sha, const uint8_t *d, uint32_t n, char *out) {
    uint8_t blk[64];
    Md5 h{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    uint32_t H[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint64_t bits = (uint64_t)n * 8;
    uint32_t k = 0;
    for (; k + 64 <= n; k += 64) { if (sha) sha256_block(H, d + k); else md5_block(&h, d + k); }
    uint32_t r = n - k;
    for (uint32_t q = 0; q < r; q++) blk[q] = d[k + q];
    blk[r++] = 0x80;
    if (r > 56) { while (r < 64) blk[r++] = 0; if (sha) sha256_block(H, blk); else md5_block(&h, blk); r = 0; }
    while (r < 56) blk[r++] = 0;
    for (int q = 0; q < 8; q++) blk[56 + q] = sha ? (uint8_t)(bits >> (56 - 8 * q)) : (uint8_t)(bits >> (8 * q));
    if (sha) sha256_block(H, blk); else md5_block(&h, blk);
    const char *hx = "0123456789abcdef";
    if (sha) { for (int q = 0; q < 32; q++) { uint8_t b = (uint8_t)(H[q / 4] >> (24 - 8 * (q % 4))); out[2 * q] = hx[b >> 4]; out[2 * q + 1] = hx[b & 15]; } out[64] = 0; }
    else { uint32_t w[4] = {h.a, h.b, h.c, h.d}; for (int q = 0; q < 16; q++) { uint8_t b = (uint8_t)(w[q / 4] >> (8 * (q % 4))); out[2 * q] = hx[b >> 4]; out[2 * q + 1] = hx[b & 15]; } out[32] = 0; }
}
SBX_HD static SBX_NOINLINE int bi_digest(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool sha) {
    const char *nm = sha ? "sha256sum" : "md5sum";
    int st = 0, nf = 0;
    for (int i = 1; i < argc; i++) if (av[i].n > 1 && av[i].p[0] == '-') { if (sbx_eqs(av[i].p, av[i].n, "--")) continue; S->why = "md5sum / sha256sum option"; return SBX_UNSUPPORTED; }
    char hex[65];
    for (int i = 1; i <= argc; i++) {
        const uint8_t *d; uint32_t n; SbxArg name;
        if (i == argc) { if (nf) break; d = io->in; n = io->nin; io->took = 1; name = SbxArg{(const uint8_t *)"-", 1}; }
        else {
            if (sbx_eqs(av[i].p, av[i].n, "--")) continue;
            nf++; name = av[i];
            if (sbx_eqs(av[i].p, av[i].n, "-")) { d = io->in; n = io->nin; io->took = 1; }
            else {
                SbxBuf eb; uint8_t t[4]; eb.p = t; eb.n = 0; eb.cap = 0; eb.trunc = 0;
                SbxIO eio{0, 0, io->out, &eb};
                if (!sh_readfile(S, &eio, nm, av[i], &d, &n)) {
                    if (S->unsup) return SBX_UNSUPPORTED;
                    sb_s(io->err, nm); sb_s(io->err, ": "); sb_put(io->err, av[i].p, av[i].n);
                    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX); int r = sh_path(S, av[i], rel);
                    int idx = r > 0 ? sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) : -1;
                    sb_s(io->err, idx >= 0 || r == 0 ? ": Is a directory\n" : ": No such file or directory\n");
                    st = 1; continue;
                }
            }
        }
        for (uint32_t q = 0; q < name.n; q++) if (name.p[q] == '\\' || name.p[q] == '\n') { S->why = "md5sum of an escaped name"; return SBX_UNSUPPORTED; }
        bin_digest(sha, d, n, hex);
        sb_s(io->out, hex); sb_s(io->out, "  "); sb_put(io->out, name.p, name.n); sb_c(io->out, '\n');
    }
    return st;
}
