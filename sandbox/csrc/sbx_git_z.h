// sbx_git_z.h - SHA-1, zlib inflate and deflate for the GPU git (host- and device-compilable).
//
// Everything works on caller memory (arena buffers); nothing large lives on the GPU stack. Inflate is a table-free
// canonical-Huffman decoder (zlib's puff.c algorithm) with its code tables in a caller struct. Deflate emits fixed-
// Huffman blocks with greedy LZ77 matches (hash chains over a 32 KiB window); any valid zlib stream is fine for git.
#pragma once
#include <stdint.h>
#include "sbx_tools.h"

// ------------------------------------------------------------------ SHA-1
struct GitSha1 { uint32_t h[5]; uint64_t len; uint8_t buf[64]; uint32_t nbuf; };
SBX_HD static inline uint32_t gz_rol(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
SBX_HD static inline void git_sha1_init(GitSha1 *c) {
    c->h[0] = 0x67452301u; c->h[1] = 0xEFCDAB89u; c->h[2] = 0x98BADCFEu; c->h[3] = 0x10325476u; c->h[4] = 0xC3D2E1F0u;
    c->len = 0; c->nbuf = 0;
}
SBX_HD static SBX_NOINLINE void git_sha1_block(uint32_t *h, const uint8_t *p) {
    uint32_t w[16];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t x;
        if (i >= 16) { x = gz_rol(w[(i + 13) & 15] ^ w[(i + 8) & 15] ^ w[(i + 2) & 15] ^ w[i & 15], 1); w[i & 15] = x; }
        else x = w[i];
        uint32_t f, k;
        if (i < 20) { f = (b & c) | (~b & d); k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
        uint32_t t = gz_rol(a, 5) + f + e + k + x;
        e = d; d = c; c = gz_rol(b, 30); b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
}
SBX_HD static inline void git_sha1_update(GitSha1 *c, const uint8_t *p, uint64_t n) {
    c->len += n;
    while (n) {
        if (c->nbuf == 0 && n >= 64) { git_sha1_block(c->h, p); p += 64; n -= 64; continue; }
        uint32_t t = 64 - c->nbuf; if (t > n) t = (uint32_t)n;
        for (uint32_t k = 0; k < t; k++) c->buf[c->nbuf + k] = p[k];
        c->nbuf += t; p += t; n -= t;
        if (c->nbuf == 64) { git_sha1_block(c->h, c->buf); c->nbuf = 0; }
    }
}
SBX_HD static inline void git_sha1_final(GitSha1 *c, uint8_t *out) {
    uint64_t bits = c->len * 8;
    uint8_t pad = 0x80; git_sha1_update(c, &pad, 1);
    uint8_t z = 0; while (c->nbuf != 56) git_sha1_update(c, &z, 1);
    uint8_t L[8]; for (int i = 0; i < 8; i++) L[i] = (uint8_t)(bits >> (56 - 8 * i));
    git_sha1_update(c, L, 8);
    for (int i = 0; i < 5; i++) { out[4 * i] = (uint8_t)(c->h[i] >> 24); out[4 * i + 1] = (uint8_t)(c->h[i] >> 16); out[4 * i + 2] = (uint8_t)(c->h[i] >> 8); out[4 * i + 3] = (uint8_t)c->h[i]; }
}

// ------------------------------------------------------------------ inflate (RFC 1950/1951)
struct GzHuff { int16_t count[16]; int16_t symbol[320]; };
struct GzIn {
    const uint8_t *in; uint64_t nin, pos;
    uint8_t *out; uint64_t cap, n;
    uint32_t bitbuf, bitcnt;
    GzHuff len, dist;
    int16_t lens[320];
    int err;
};
SBX_HD static inline int gz_bits(GzIn *s, int need) {
    uint32_t val = s->bitbuf;
    while (s->bitcnt < (uint32_t)need) {
        if (s->pos >= s->nin) { s->err = 2; return 0; }
        val |= (uint32_t)s->in[s->pos++] << s->bitcnt;
        s->bitcnt += 8;
    }
    s->bitbuf = val >> need; s->bitcnt -= need;
    return (int)(val & ((1u << need) - 1));
}
// canonical Huffman decode, one bit at a time (puff.c's slow path)
SBX_HD static inline int gz_decode_slow(GzIn *s, const GzHuff *h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        code |= gz_bits(s, 1);
        if (s->err) return -1;
        int count = h->count[len];
        if (code - count < first) return h->symbol[index + (code - first)];
        index += count; first += count; first <<= 1; code <<= 1;
    }
    s->err = 3; return -1;
}
SBX_HD static inline int gz_construct(GzHuff *h, const int16_t *length, int n) {
    for (int len = 0; len <= 15; len++) h->count[len] = 0;
    for (int sym = 0; sym < n; sym++) h->count[length[sym]]++;
    if (h->count[0] == n) return 0;
    int left = 1;
    for (int len = 1; len <= 15; len++) { left <<= 1; left -= h->count[len]; if (left < 0) return left; }
    int16_t offs[16]; offs[1] = 0;
    for (int len = 1; len < 15; len++) offs[len + 1] = offs[len] + h->count[len];
    for (int sym = 0; sym < n; sym++) if (length[sym] != 0) h->symbol[offs[length[sym]]++] = (int16_t)sym;
    return left;
}
SBX_HD static SBX_NOINLINE int gz_codes(GzIn *s) {
    static const int16_t lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const int16_t lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const int16_t dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const int16_t dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    for (;;) {
        int sym = gz_decode_slow(s, &s->len);
        if (sym < 0) return -1;
        if (sym < 256) {
            if (s->n >= s->cap) { s->err = 1; return -1; }
            s->out[s->n++] = (uint8_t)sym;
        } else if (sym > 256) {
            sym -= 257;
            if (sym >= 29) { s->err = 4; return -1; }
            int len = lbase[sym] + gz_bits(s, lext[sym]);
            int ds = gz_decode_slow(s, &s->dist);
            if (ds < 0 || ds >= 30) { s->err = 4; return -1; }
            uint32_t dist = (uint32_t)dbase[ds] + (uint32_t)gz_bits(s, dext[ds]);
            if (s->err) return -1;
            if (dist > s->n) { s->err = 5; return -1; }
            if (s->n + len > s->cap) { s->err = 1; return -1; }
            for (int k = 0; k < len; k++) { s->out[s->n] = s->out[s->n - dist]; s->n++; }
        } else return 0;
        if (s->err) return -1;
    }
}
SBX_HD static SBX_NOINLINE int gz_dynamic(GzIn *s, int16_t *lengths /* 320 */) {
    static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    int nlen = gz_bits(s, 5) + 257, ndist = gz_bits(s, 5) + 1, ncode = gz_bits(s, 4) + 4;
    if (s->err || nlen > 286 || ndist > 30) return -1;
    int index;
    for (index = 0; index < ncode; index++) lengths[order[index]] = (int16_t)gz_bits(s, 3);
    for (; index < 19; index++) lengths[order[index]] = 0;
    if (gz_construct(&s->len, lengths, 19) != 0) return -1;
    index = 0;
    while (index < nlen + ndist) {
        int symbol = gz_decode_slow(s, &s->len);
        if (symbol < 0) return -1;
        if (symbol < 16) lengths[index++] = (int16_t)symbol;
        else {
            int16_t len = 0;
            if (symbol == 16) { if (index == 0) return -1; len = lengths[index - 1]; symbol = 3 + gz_bits(s, 2); }
            else if (symbol == 17) symbol = 3 + gz_bits(s, 3);
            else symbol = 11 + gz_bits(s, 7);
            if (index + symbol > nlen + ndist) return -1;
            while (symbol--) lengths[index++] = len;
        }
        if (s->err) return -1;
    }
    if (lengths[256] == 0) return -1;
    int err = gz_construct(&s->len, lengths, nlen);
    if (err && (err < 0 || nlen != s->len.count[0] + s->len.count[1])) return -1;
    err = gz_construct(&s->dist, lengths + nlen, ndist);
    if (err && (err < 0 || ndist != s->dist.count[0] + s->dist.count[1])) return -1;
    return gz_codes(s);
}
// Inflate a zlib stream (header + deflate + adler32). Returns the output length, or -1 (-2: output buffer too small).
// *used: bytes of input consumed (through the adler32 trailer).
SBX_HD static SBX_NOINLINE int64_t gz_inflate(GzIn *s, const uint8_t *in, uint64_t nin, uint8_t *out, uint64_t cap, uint64_t *used) {
    s->in = in; s->nin = nin; s->pos = 0; s->out = out; s->cap = cap; s->n = 0; s->bitbuf = 0; s->bitcnt = 0; s->err = 0;
    if (nin < 2 || (in[0] & 0x0f) != 8 || ((uint32_t)in[0] << 8 | in[1]) % 31 != 0 || (in[1] & 0x20)) return -1;
    s->pos = 2;
    int16_t *scratch = s->lens;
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
            if (len != (~nl & 0xffff)) return -1;
            if (s->pos + len > s->nin) return -1;
            if (s->n + len > s->cap) return -2;
            for (uint32_t k = 0; k < len; k++) s->out[s->n + k] = s->in[s->pos + k];
            s->n += len; s->pos += len;
        } else if (type == 1) {
            int16_t *l = scratch;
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
            if (gz_dynamic(s, scratch) < 0) return s->err == 1 ? -2 : -1;
        } else return -1;
    } while (!last);
    // adler32 trailer
    if (s->pos + 4 > s->nin) return -1;
    uint32_t a = 1, b = 0;
    for (uint64_t k = 0; k < s->n; k++) { a += s->out[k]; if (a >= 65521) a -= 65521; b += a; if (b >= 65521) b -= 65521; }
    uint32_t want = (uint32_t)s->in[s->pos] << 24 | (uint32_t)s->in[s->pos + 1] << 16 | (uint32_t)s->in[s->pos + 2] << 8 | s->in[s->pos + 3];
    if (want != (b << 16 | a)) return -1;
    if (used) *used = s->pos + 4;
    return (int64_t)s->n;
}

// ------------------------------------------------------------------ deflate (fixed Huffman, greedy LZ77)
struct GzOut { uint8_t *p; uint64_t n, cap; uint32_t bb, bc; int err; };
SBX_HD static inline void gzo_bits(GzOut *o, uint32_t v, int n) {    // LSB-first
    o->bb |= v << o->bc; o->bc += n;
    while (o->bc >= 8) { if (o->n < o->cap) o->p[o->n++] = (uint8_t)o->bb; else o->err = 1; o->bb >>= 8; o->bc -= 8; }
}
SBX_HD static inline void gzo_huff(GzOut *o, uint32_t code, int n) {   // Huffman codes go MSB-first
    uint32_t r = 0; for (int i = 0; i < n; i++) r |= ((code >> i) & 1) << (n - 1 - i);
    gzo_bits(o, r, n);
}
SBX_HD static inline void gzo_lit(GzOut *o, int sym) {
    if (sym < 144) gzo_huff(o, 0x30 + sym, 8);
    else if (sym < 256) gzo_huff(o, 0x190 + sym - 144, 9);
    else if (sym < 280) gzo_huff(o, sym - 256, 7);
    else gzo_huff(o, 0xC0 + sym - 280, 8);
}
SBX_HD static inline void gzo_match(GzOut *o, int len, int dist) {
    static const int16_t lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const int8_t lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const int32_t dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const int8_t dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    int li = 28; while (lbase[li] > len) li--;
    if (len == 258) li = 28; else if (li == 28) li = 27;
    gzo_lit(o, 257 + li);
    if (lext[li]) gzo_bits(o, (uint32_t)(len - lbase[li]), lext[li]);
    int di = 29; while (dbase[di] > dist) di--;
    gzo_huff(o, (uint32_t)di, 5);
    if (dext[di]) gzo_bits(o, (uint32_t)(dist - dbase[di]), dext[di]);
}
#define GZ_HBITS 13
#define GZ_WIN 32768
// zlib-compress d[0..n) into out (cap). head: (1 << GZ_HBITS) int32 scratch, prev: GZ_WIN int32 scratch.
// Returns the compressed length, or -1 if cap is too small. A stored stream is emitted when it is not larger.
SBX_HD static SBX_NOINLINE int64_t gz_deflate(const uint8_t *d, uint64_t n, uint8_t *out, uint64_t cap, int32_t *head, int32_t *prev) {
    GzOut o{out, 0, cap, 0, 0, 0};
    if (cap < 2) return -1;
    out[0] = 0x78; out[1] = 0x01; o.n = 2;
    if (n > 64) {
        for (int k = 0; k < (1 << GZ_HBITS); k++) head[k] = -1;
        gzo_bits(&o, 1, 1); gzo_bits(&o, 1, 2);      // last block, fixed Huffman
        uint64_t i = 0;
        auto hash = [&](uint64_t p) { return (uint32_t)(((uint32_t)d[p] << 10 ^ (uint32_t)d[p + 1] << 5 ^ d[p + 2]) * 2654435761u) >> (32 - GZ_HBITS); };
        while (i < n && !o.err) {
            int best = 0, bdist = 0;
            if (i + 3 <= n) {
                uint32_t h = hash(i);
                int32_t c = head[h];
                int chain = 24;
                uint64_t maxl = n - i < 258 ? n - i : 258;
                while (c >= 0 && chain-- > 0 && i - (uint64_t)c <= GZ_WIN - 1) {
                    if (d[c + best] == d[i + best]) {
                        uint64_t l = 0; while (l < maxl && d[c + l] == d[i + l]) l++;
                        if ((int)l > best) { best = (int)l; bdist = (int)(i - c); if (l == maxl) break; }
                    }
                    int32_t nc = prev[c & (GZ_WIN - 1)];
                    if (nc >= c) break;
                    c = nc;
                }
                prev[i & (GZ_WIN - 1)] = head[h]; head[h] = (int32_t)i;
            }
            if (best >= 3) {
                gzo_match(&o, best, bdist);
                for (uint64_t k = 1; k < (uint64_t)best; k++) {
                    uint64_t p = i + k;
                    if (p + 3 <= n) { uint32_t h = hash(p); prev[p & (GZ_WIN - 1)] = head[h]; head[h] = (int32_t)p; }
                }
                i += best;
            } else { gzo_lit(&o, d[i]); i++; }
        }
        gzo_lit(&o, 256);
        if (o.bc) gzo_bits(&o, 0, 8 - o.bc);
    }
    if (n <= 64 || o.err || o.n >= n + 5 * (n / 65535 + 1) + 2) {
        // stored blocks
        o.n = 2; o.err = 0;
        uint64_t i = 0;
        do {
            uint64_t L = n - i; if (L > 65535) L = 65535;
            if (o.n + 5 + L > cap) return -1;
            out[o.n++] = (i + L >= n) ? 1 : 0;
            out[o.n++] = (uint8_t)L; out[o.n++] = (uint8_t)(L >> 8); out[o.n++] = (uint8_t)~L; out[o.n++] = (uint8_t)(~L >> 8);
            for (uint64_t k = 0; k < L; k++) out[o.n++] = d[i + k];
            i += L;
        } while (i < n);
    }
    if (o.n + 4 > cap) return -1;
    uint32_t a = 1, b = 0;
    for (uint64_t k = 0; k < n; k++) { a += d[k]; if (a >= 65521) a -= 65521; b += a; if (b >= 65521) b -= 65521; }
    uint32_t ad = b << 16 | a;
    out[o.n++] = (uint8_t)(ad >> 24); out[o.n++] = (uint8_t)(ad >> 16); out[o.n++] = (uint8_t)(ad >> 8); out[o.n++] = (uint8_t)ad;
    return (int64_t)o.n;
}
