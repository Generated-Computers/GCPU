// sbx_net_crypto.h - symmetric crypto for GCPU's GPU network stack (host- and device-compilable, no allocation).
//
//   SHA-256, SHA-384/512, HMAC, HKDF (RFC 5869) and TLS 1.3's HKDF-Expand-Label; AES-128/256 (encrypt only) with
//   GCM (4-bit Shoup tables); ChaCha20 + Poly1305 AEAD (RFC 8439); X25519 (RFC 7748, TweetNaCl arithmetic); a
//   ChaCha20 DRBG seeded at boot and stirred with GPU timer jitter.
// GPU rules: callers keep every state struct in arena / instance memory (the per-thread stack is a few KiB), the
// deep helpers are __noinline__ with small frames, tables are function-scope statics (never namespace-scope
// arrays: those are host memory in device code). Not constant-time against cache timing (AES T-table): the GPU's
// shared L1/L2 is the residual side channel; ChaCha20-Poly1305 and X25519 are table-free.
#pragma once
#include <stdint.h>
#include <string.h>
#include "sbx_tok.h"   // SBX_HD
#ifdef __CUDA_ARCH__
#define SBX_NOINLINE __noinline__
#else
#define SBX_NOINLINE
#endif

SBX_HD static inline uint32_t nc_be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
SBX_HD static inline uint64_t nc_be64(const uint8_t *p) { return (uint64_t)nc_be32(p) << 32 | nc_be32(p + 4); }
SBX_HD static inline void nc_put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }
SBX_HD static inline void nc_put64(uint8_t *p, uint64_t v) { nc_put32(p, (uint32_t)(v >> 32)); nc_put32(p + 4, (uint32_t)v); }
SBX_HD static inline uint32_t nc_le32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
SBX_HD static inline void nc_putle32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
SBX_HD static inline void nc_cpy(uint8_t *d, const uint8_t *s, uint32_t n) { for (uint32_t k = 0; k < n; k++) d[k] = s[k]; }
SBX_HD static inline void nc_zero(void *d, uint32_t n) { volatile uint8_t *p = (volatile uint8_t *)d; for (uint32_t k = 0; k < n; k++) p[k] = 0; }
SBX_HD static inline bool nc_ct_eq(const uint8_t *a, const uint8_t *b, uint32_t n) { uint8_t d = 0; for (uint32_t k = 0; k < n; k++) d |= a[k] ^ b[k]; return d == 0; }
SBX_HD static inline uint32_t nc_ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
SBX_HD static inline uint64_t nc_ror64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

// ------------------------------------------------------------------ SHA-256 / SHA-384 / SHA-512
enum { NH_SHA256 = 1, NH_SHA384 = 2, NH_SHA512 = 3 };
struct NetSha256 { uint32_t h[8]; uint64_t len; uint32_t nbuf; uint8_t buf[64]; };
struct NetSha512 { uint64_t h[8]; uint64_t len; uint32_t nbuf; uint8_t buf[128]; };

SBX_HD static SBX_NOINLINE void nh256_block(NetSha256 *c, const uint8_t *p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
        0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
        0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    // the message schedule as a 16-word ring in registers (state written to global memory and read back would cost
    // an L2 round trip per word on the GPU)
    uint32_t W[16];
#pragma unroll
    for (int k = 0; k < 16; k++) W[k] = nc_be32(p + 4 * k);
    uint32_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3], e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
#pragma unroll
    for (int k = 0; k < 64; k++) {
        uint32_t w;
        if (k < 16) w = W[k];
        else {
            const uint32_t x = W[(k + 1) & 15], y = W[(k + 14) & 15];
            w = W[k & 15] + (nc_ror(x, 7) ^ nc_ror(x, 18) ^ (x >> 3)) + W[(k + 9) & 15] + (nc_ror(y, 17) ^ nc_ror(y, 19) ^ (y >> 10));
            W[k & 15] = w;
        }
        uint32_t t1 = h + (nc_ror(e, 6) ^ nc_ror(e, 11) ^ nc_ror(e, 25)) + ((e & f) ^ (~e & g)) + K[k] + w;
        uint32_t t2 = (nc_ror(a, 2) ^ nc_ror(a, 13) ^ nc_ror(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d; c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}
SBX_HD static inline void nh256_init(NetSha256 *c) {
    const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (int k = 0; k < 8; k++) c->h[k] = iv[k];
    c->len = 0; c->nbuf = 0;
}
SBX_HD static SBX_NOINLINE void nh256_update(NetSha256 *c, const uint8_t *p, uint64_t n) {
    c->len += n;
    while (n) {
        if (c->nbuf == 0 && n >= 64) { nh256_block(c, p); p += 64; n -= 64; continue; }
        uint32_t t = 64 - c->nbuf; if (t > n) t = (uint32_t)n;
        nc_cpy(c->buf + c->nbuf, p, t); c->nbuf += t; p += t; n -= t;
        if (c->nbuf == 64) { nh256_block(c, c->buf); c->nbuf = 0; }
    }
}
SBX_HD static SBX_NOINLINE void nh256_final(NetSha256 *c, uint8_t *out) {
    uint64_t bits = c->len * 8;
    c->buf[c->nbuf++] = 0x80;
    if (c->nbuf > 56) { while (c->nbuf < 64) c->buf[c->nbuf++] = 0; nh256_block(c, c->buf); c->nbuf = 0; }
    while (c->nbuf < 56) c->buf[c->nbuf++] = 0;
    nc_put64(c->buf + 56, bits);
    nh256_block(c, c->buf);
    for (int k = 0; k < 8; k++) nc_put32(out + 4 * k, c->h[k]);
}

SBX_HD static SBX_NOINLINE void nh512_block(NetSha512 *c, const uint8_t *p) {
    static const uint64_t K[80] = {
        0x428a2f98d728ae22ull, 0x7137449123ef65cdull, 0xb5c0fbcfec4d3b2full, 0xe9b5dba58189dbbcull, 0x3956c25bf348b538ull,
        0x59f111f1b605d019ull, 0x923f82a4af194f9bull, 0xab1c5ed5da6d8118ull, 0xd807aa98a3030242ull, 0x12835b0145706fbeull,
        0x243185be4ee4b28cull, 0x550c7dc3d5ffb4e2ull, 0x72be5d74f27b896full, 0x80deb1fe3b1696b1ull, 0x9bdc06a725c71235ull,
        0xc19bf174cf692694ull, 0xe49b69c19ef14ad2ull, 0xefbe4786384f25e3ull, 0x0fc19dc68b8cd5b5ull, 0x240ca1cc77ac9c65ull,
        0x2de92c6f592b0275ull, 0x4a7484aa6ea6e483ull, 0x5cb0a9dcbd41fbd4ull, 0x76f988da831153b5ull, 0x983e5152ee66dfabull,
        0xa831c66d2db43210ull, 0xb00327c898fb213full, 0xbf597fc7beef0ee4ull, 0xc6e00bf33da88fc2ull, 0xd5a79147930aa725ull,
        0x06ca6351e003826full, 0x142929670a0e6e70ull, 0x27b70a8546d22ffcull, 0x2e1b21385c26c926ull, 0x4d2c6dfc5ac42aedull,
        0x53380d139d95b3dfull, 0x650a73548baf63deull, 0x766a0abb3c77b2a8ull, 0x81c2c92e47edaee6ull, 0x92722c851482353bull,
        0xa2bfe8a14cf10364ull, 0xa81a664bbc423001ull, 0xc24b8b70d0f89791ull, 0xc76c51a30654be30ull, 0xd192e819d6ef5218ull,
        0xd69906245565a910ull, 0xf40e35855771202aull, 0x106aa07032bbd1b8ull, 0x19a4c116b8d2d0c8ull, 0x1e376c085141ab53ull,
        0x2748774cdf8eeb99ull, 0x34b0bcb5e19b48a8ull, 0x391c0cb3c5c95a63ull, 0x4ed8aa4ae3418acbull, 0x5b9cca4f7763e373ull,
        0x682e6ff3d6b2b8a3ull, 0x748f82ee5defb2fcull, 0x78a5636f43172f60ull, 0x84c87814a1f0ab72ull, 0x8cc702081a6439ecull,
        0x90befffa23631e28ull, 0xa4506cebde82bde9ull, 0xbef9a3f7b2c67915ull, 0xc67178f2e372532bull, 0xca273eceea26619cull,
        0xd186b8c721c0c207ull, 0xeada7dd6cde0eb1eull, 0xf57d4f7fee6ed178ull, 0x06f067aa72176fbaull, 0x0a637dc5a2c898a6ull,
        0x113f9804bef90daeull, 0x1b710b35131c471bull, 0x28db77f523047d84ull, 0x32caab7b40c72493ull, 0x3c9ebe0a15c9bebcull,
        0x431d67c49c100d4cull, 0x4cc5d4becb3e42b6ull, 0x597f299cfc657e2aull, 0x5fcb6fab3ad6faecull, 0x6c44198c4a475817ull};
    uint64_t W[16];
#pragma unroll
    for (int k = 0; k < 16; k++) W[k] = nc_be64(p + 8 * k);
    uint64_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3], e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
#pragma unroll
    for (int k = 0; k < 80; k++) {
        uint64_t w;
        if (k < 16) w = W[k];
        else {
            const uint64_t x = W[(k + 1) & 15], y = W[(k + 14) & 15];
            w = W[k & 15] + (nc_ror64(x, 1) ^ nc_ror64(x, 8) ^ (x >> 7)) + W[(k + 9) & 15] + (nc_ror64(y, 19) ^ nc_ror64(y, 61) ^ (y >> 6));
            W[k & 15] = w;
        }
        uint64_t t1 = h + (nc_ror64(e, 14) ^ nc_ror64(e, 18) ^ nc_ror64(e, 41)) + ((e & f) ^ (~e & g)) + K[k] + w;
        uint64_t t2 = (nc_ror64(a, 28) ^ nc_ror64(a, 34) ^ nc_ror64(a, 39)) + ((a & b) ^ (a & cc) ^ (b & cc));
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d; c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}
SBX_HD static inline void nh512_init(NetSha512 *c, bool is384) {
    const uint64_t iv512[8] = {0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull, 0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
                               0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, 0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull};
    const uint64_t iv384[8] = {0xcbbb9d5dc1059ed8ull, 0x629a292a367cd507ull, 0x9159015a3070dd17ull, 0x152fecd8f70e5939ull,
                               0x67332667ffc00b31ull, 0x8eb44a8768581511ull, 0xdb0c2e0d64f98fa7ull, 0x47b5481dbefa4fa4ull};
    for (int k = 0; k < 8; k++) c->h[k] = is384 ? iv384[k] : iv512[k];
    c->len = 0; c->nbuf = 0;
}
SBX_HD static SBX_NOINLINE void nh512_update(NetSha512 *c, const uint8_t *p, uint64_t n) {
    c->len += n;
    while (n) {
        if (c->nbuf == 0 && n >= 128) { nh512_block(c, p); p += 128; n -= 128; continue; }
        uint32_t t = 128 - c->nbuf; if (t > n) t = (uint32_t)n;
        nc_cpy(c->buf + c->nbuf, p, t); c->nbuf += t; p += t; n -= t;
        if (c->nbuf == 128) { nh512_block(c, c->buf); c->nbuf = 0; }
    }
}
SBX_HD static SBX_NOINLINE void nh512_final(NetSha512 *c, uint8_t *out, int outlen) {
    uint64_t bits = c->len * 8;
    c->buf[c->nbuf++] = 0x80;
    if (c->nbuf > 112) { while (c->nbuf < 128) c->buf[c->nbuf++] = 0; nh512_block(c, c->buf); c->nbuf = 0; }
    while (c->nbuf < 120) c->buf[c->nbuf++] = 0;
    nc_put64(c->buf + 120, bits);
    nh512_block(c, c->buf);
    uint8_t t[8];
    for (int k = 0; k < outlen / 8; k++) { nc_put64(t, c->h[k]); nc_cpy(out + 8 * k, t, 8); }
}

// One of the three, chosen at run time (TLS cipher suites and certificate signatures pick it).
struct NetHash { int alg; union { NetSha256 s256; NetSha512 s512; }; };
SBX_HD static inline uint32_t nh_len(int alg) { return alg == NH_SHA256 ? 32u : alg == NH_SHA384 ? 48u : 64u; }
SBX_HD static inline uint32_t nh_block(int alg) { return alg == NH_SHA256 ? 64u : 128u; }
SBX_HD static inline void nh_init(NetHash *h, int alg) { h->alg = alg; if (alg == NH_SHA256) nh256_init(&h->s256); else nh512_init(&h->s512, alg == NH_SHA384); }
SBX_HD static inline void nh_update(NetHash *h, const uint8_t *p, uint64_t n) { if (h->alg == NH_SHA256) nh256_update(&h->s256, p, n); else nh512_update(&h->s512, p, n); }
SBX_HD static inline void nh_final(NetHash *h, uint8_t *out) { if (h->alg == NH_SHA256) nh256_final(&h->s256, out); else nh512_final(&h->s512, out, (int)nh_len(h->alg)); }
// hash of the running transcript without ending it (TLS)
SBX_HD static SBX_NOINLINE void nh_peek(const NetHash *h, NetHash *tmp, uint8_t *out) { *tmp = *h; nh_final(tmp, out); }
SBX_HD static SBX_NOINLINE void nh_digest(NetHash *tmp, int alg, const uint8_t *p, uint64_t n, uint8_t *out) {
    nh_init(tmp, alg); nh_update(tmp, p, n); nh_final(tmp, out);
}

// ------------------------------------------------------------------ HMAC / HKDF
struct NetHmac { NetHash h; uint8_t k[128]; int alg; uint8_t info[2 + 1 + 255 + 1 + 64]; uint8_t t[64]; };   // info, t: scratch (GPU stack)
SBX_HD static SBX_NOINLINE void hmac_init(NetHmac *m, int alg, const uint8_t *key, uint32_t klen) {
    const uint32_t B = nh_block(alg);
    m->alg = alg;
    for (uint32_t k = 0; k < 128; k++) m->k[k] = 0;
    if (klen > B) nh_digest(&m->h, alg, key, klen, m->k); else nc_cpy(m->k, key, klen);
    for (uint32_t k = 0; k < B; k++) m->k[k] ^= 0x36;
    nh_init(&m->h, alg); nh_update(&m->h, m->k, B);
    for (uint32_t k = 0; k < B; k++) m->k[k] ^= 0x36 ^ 0x5c;     // keep the outer pad
}
SBX_HD static inline void hmac_update(NetHmac *m, const uint8_t *p, uint64_t n) { nh_update(&m->h, p, n); }
SBX_HD static SBX_NOINLINE void hmac_final(NetHmac *m, uint8_t *out) {
    uint8_t inner[64];
    nh_final(&m->h, inner);
    nh_init(&m->h, m->alg); nh_update(&m->h, m->k, nh_block(m->alg)); nh_update(&m->h, inner, nh_len(m->alg)); nh_final(&m->h, out);
}
SBX_HD static SBX_NOINLINE void hmac(NetHmac *m, int alg, const uint8_t *key, uint32_t klen, const uint8_t *msg, uint32_t mlen, uint8_t *out) {
    hmac_init(m, alg, key, klen); hmac_update(m, msg, mlen); hmac_final(m, out);
}
// HKDF-Extract: PRK = HMAC(salt, IKM); a missing salt is HashLen zeros
SBX_HD static SBX_NOINLINE void hkdf_extract(NetHmac *m, int alg, const uint8_t *salt, uint32_t slen, const uint8_t *ikm, uint32_t ilen, uint8_t *prk) {
    uint8_t z[64];
    if (!salt || !slen) { for (int k = 0; k < 64; k++) z[k] = 0; salt = z; slen = nh_len(alg); }
    hmac(m, alg, salt, slen, ikm, ilen, prk);
}
SBX_HD static SBX_NOINLINE void hkdf_expand(NetHmac *m, int alg, const uint8_t *prk, uint32_t plen, const uint8_t *info, uint32_t ilen, uint8_t *out, uint32_t olen) {
    uint8_t *t = m->t; uint32_t tn = 0, done = 0; uint8_t ctr = 1;   // (info may be m->info: hmac_* leave both alone)
    const uint32_t H = nh_len(alg);
    while (done < olen) {
        hmac_init(m, alg, prk, plen);
        hmac_update(m, t, tn); hmac_update(m, info, ilen); hmac_update(m, &ctr, 1);
        hmac_final(m, t); tn = H;
        uint32_t c = olen - done < H ? olen - done : H;
        nc_cpy(out + done, t, c); done += c; ctr++;
    }
}
// TLS 1.3 HKDF-Expand-Label(secret, label, context, length): info = u16 length, u8 "tls13 "+label, u8 context
SBX_HD static SBX_NOINLINE void hkdf_label(NetHmac *m, int alg, const uint8_t *secret, const char *label, const uint8_t *ctx, uint32_t clen,
                                           uint8_t *out, uint32_t olen) {
    uint8_t *info = m->info; uint32_t n = 0;
    info[n++] = (uint8_t)(olen >> 8); info[n++] = (uint8_t)olen;
    uint32_t ln = 0; while (label[ln]) ln++;
    info[n++] = (uint8_t)(6 + ln);
    const char *p6 = "tls13 "; for (int k = 0; k < 6; k++) info[n++] = (uint8_t)p6[k];
    for (uint32_t k = 0; k < ln; k++) info[n++] = (uint8_t)label[k];
    info[n++] = (uint8_t)clen; nc_cpy(info + n, ctx, clen); n += clen;
    hkdf_expand(m, alg, secret, nh_len(alg), info, n, out, olen);
}

// ------------------------------------------------------------------ AES (encryption) + GCM
struct NetAes { uint32_t rk[60]; int nr; };
SBX_HD static inline const uint8_t *aes_sbox_tab() {
    static const uint8_t S[256] = {
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0,
        0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
        0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0,
        0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
        0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
        0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
        0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c,
        0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
        0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e,
        0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
        0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16};
    return S;
}
SBX_HD static inline uint8_t aes_sbox(uint8_t x) { return aes_sbox_tab()[x]; }
SBX_HD static inline uint32_t aes_subw(uint32_t w) {
    return (uint32_t)aes_sbox((uint8_t)(w >> 24)) << 24 | (uint32_t)aes_sbox((uint8_t)(w >> 16)) << 16 |
           (uint32_t)aes_sbox((uint8_t)(w >> 8)) << 8 | aes_sbox((uint8_t)w);
}
SBX_HD static SBX_NOINLINE void aes_setkey(NetAes *a, const uint8_t *key, int klen) {
    const int nk = klen / 4; a->nr = nk + 6;
    for (int i = 0; i < nk; i++) a->rk[i] = nc_be32(key + 4 * i);
    uint32_t rcon = 1;
    for (int i = nk; i < 4 * (a->nr + 1); i++) {
        uint32_t t = a->rk[i - 1];
        if (i % nk == 0) { t = aes_subw((t << 8) | (t >> 24)) ^ (rcon << 24); rcon = (rcon << 1) ^ ((rcon >> 7) * 0x11b); }
        else if (nk > 6 && i % nk == 4) t = aes_subw(t);
        a->rk[i] = a->rk[i - nk] ^ t;
    }
}
// T-table round: Te0[x] = (2s, s, s, 3s); the other three are byte rotations of it
SBX_HD static SBX_NOINLINE void aes_encrypt(const NetAes *a, const uint8_t *in, uint8_t *out) {
    static const uint32_t T[256] = {
        0xc66363a5, 0xf87c7c84, 0xee777799, 0xf67b7b8d, 0xfff2f20d, 0xd66b6bbd, 0xde6f6fb1, 0x91c5c554, 0x60303050, 0x02010103, 0xce6767a9, 0x562b2b7d,
        0xe7fefe19, 0xb5d7d762, 0x4dababe6, 0xec76769a, 0x8fcaca45, 0x1f82829d, 0x89c9c940, 0xfa7d7d87, 0xeffafa15, 0xb25959eb, 0x8e4747c9, 0xfbf0f00b,
        0x41adadec, 0xb3d4d467, 0x5fa2a2fd, 0x45afafea, 0x239c9cbf, 0x53a4a4f7, 0xe4727296, 0x9bc0c05b, 0x75b7b7c2, 0xe1fdfd1c, 0x3d9393ae, 0x4c26266a,
        0x6c36365a, 0x7e3f3f41, 0xf5f7f702, 0x83cccc4f, 0x6834345c, 0x51a5a5f4, 0xd1e5e534, 0xf9f1f108, 0xe2717193, 0xabd8d873, 0x62313153, 0x2a15153f,
        0x0804040c, 0x95c7c752, 0x46232365, 0x9dc3c35e, 0x30181828, 0x379696a1, 0x0a05050f, 0x2f9a9ab5, 0x0e070709, 0x24121236, 0x1b80809b, 0xdfe2e23d,
        0xcdebeb26, 0x4e272769, 0x7fb2b2cd, 0xea75759f, 0x1209091b, 0x1d83839e, 0x582c2c74, 0x341a1a2e, 0x361b1b2d, 0xdc6e6eb2, 0xb45a5aee, 0x5ba0a0fb,
        0xa45252f6, 0x763b3b4d, 0xb7d6d661, 0x7db3b3ce, 0x5229297b, 0xdde3e33e, 0x5e2f2f71, 0x13848497, 0xa65353f5, 0xb9d1d168, 0x00000000, 0xc1eded2c,
        0x40202060, 0xe3fcfc1f, 0x79b1b1c8, 0xb65b5bed, 0xd46a6abe, 0x8dcbcb46, 0x67bebed9, 0x7239394b, 0x944a4ade, 0x984c4cd4, 0xb05858e8, 0x85cfcf4a,
        0xbbd0d06b, 0xc5efef2a, 0x4faaaae5, 0xedfbfb16, 0x864343c5, 0x9a4d4dd7, 0x66333355, 0x11858594, 0x8a4545cf, 0xe9f9f910, 0x04020206, 0xfe7f7f81,
        0xa05050f0, 0x783c3c44, 0x259f9fba, 0x4ba8a8e3, 0xa25151f3, 0x5da3a3fe, 0x804040c0, 0x058f8f8a, 0x3f9292ad, 0x219d9dbc, 0x70383848, 0xf1f5f504,
        0x63bcbcdf, 0x77b6b6c1, 0xafdada75, 0x42212163, 0x20101030, 0xe5ffff1a, 0xfdf3f30e, 0xbfd2d26d, 0x81cdcd4c, 0x180c0c14, 0x26131335, 0xc3ecec2f,
        0xbe5f5fe1, 0x359797a2, 0x884444cc, 0x2e171739, 0x93c4c457, 0x55a7a7f2, 0xfc7e7e82, 0x7a3d3d47, 0xc86464ac, 0xba5d5de7, 0x3219192b, 0xe6737395,
        0xc06060a0, 0x19818198, 0x9e4f4fd1, 0xa3dcdc7f, 0x44222266, 0x542a2a7e, 0x3b9090ab, 0x0b888883, 0x8c4646ca, 0xc7eeee29, 0x6bb8b8d3, 0x2814143c,
        0xa7dede79, 0xbc5e5ee2, 0x160b0b1d, 0xaddbdb76, 0xdbe0e03b, 0x64323256, 0x743a3a4e, 0x140a0a1e, 0x924949db, 0x0c06060a, 0x4824246c, 0xb85c5ce4,
        0x9fc2c25d, 0xbdd3d36e, 0x43acacef, 0xc46262a6, 0x399191a8, 0x319595a4, 0xd3e4e437, 0xf279798b, 0xd5e7e732, 0x8bc8c843, 0x6e373759, 0xda6d6db7,
        0x018d8d8c, 0xb1d5d564, 0x9c4e4ed2, 0x49a9a9e0, 0xd86c6cb4, 0xac5656fa, 0xf3f4f407, 0xcfeaea25, 0xca6565af, 0xf47a7a8e, 0x47aeaee9, 0x10080818,
        0x6fbabad5, 0xf0787888, 0x4a25256f, 0x5c2e2e72, 0x381c1c24, 0x57a6a6f1, 0x73b4b4c7, 0x97c6c651, 0xcbe8e823, 0xa1dddd7c, 0xe874749c, 0x3e1f1f21,
        0x964b4bdd, 0x61bdbddc, 0x0d8b8b86, 0x0f8a8a85, 0xe0707090, 0x7c3e3e42, 0x71b5b5c4, 0xcc6666aa, 0x904848d8, 0x06030305, 0xf7f6f601, 0x1c0e0e12,
        0xc26161a3, 0x6a35355f, 0xae5757f9, 0x69b9b9d0, 0x17868691, 0x99c1c158, 0x3a1d1d27, 0x279e9eb9, 0xd9e1e138, 0xebf8f813, 0x2b9898b3, 0x22111133,
        0xd26969bb, 0xa9d9d970, 0x078e8e89, 0x339494a7, 0x2d9b9bb6, 0x3c1e1e22, 0x15878792, 0xc9e9e920, 0x87cece49, 0xaa5555ff, 0x50282878, 0xa5dfdf7a,
        0x038c8c8f, 0x59a1a1f8, 0x09898980, 0x1a0d0d17, 0x65bfbfda, 0xd7e6e631, 0x844242c6, 0xd06868b8, 0x824141c3, 0x299999b0, 0x5a2d2d77, 0x1e0f0f11,
        0x7bb0b0cb, 0xa85454fc, 0x6dbbbbd6, 0x2c16163a};
    const uint32_t *rk = a->rk;
    uint32_t s0 = nc_be32(in) ^ rk[0], s1 = nc_be32(in + 4) ^ rk[1], s2 = nc_be32(in + 8) ^ rk[2], s3 = nc_be32(in + 12) ^ rk[3];
    for (int r = 1; r < a->nr; r++) {
        rk += 4;
        uint32_t t0 = T[s0 >> 24] ^ nc_ror(T[(s1 >> 16) & 255], 8) ^ nc_ror(T[(s2 >> 8) & 255], 16) ^ nc_ror(T[s3 & 255], 24) ^ rk[0];
        uint32_t t1 = T[s1 >> 24] ^ nc_ror(T[(s2 >> 16) & 255], 8) ^ nc_ror(T[(s3 >> 8) & 255], 16) ^ nc_ror(T[s0 & 255], 24) ^ rk[1];
        uint32_t t2 = T[s2 >> 24] ^ nc_ror(T[(s3 >> 16) & 255], 8) ^ nc_ror(T[(s0 >> 8) & 255], 16) ^ nc_ror(T[s1 & 255], 24) ^ rk[2];
        uint32_t t3 = T[s3 >> 24] ^ nc_ror(T[(s0 >> 16) & 255], 8) ^ nc_ror(T[(s1 >> 8) & 255], 16) ^ nc_ror(T[s2 & 255], 24) ^ rk[3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }
    rk += 4;
    const uint8_t *SB = aes_sbox_tab();
    auto sb = [SB](uint32_t a_, uint32_t b_, uint32_t c_, uint32_t d_) {
        return (uint32_t)SB[(a_ >> 24) & 255] << 24 | (uint32_t)SB[(b_ >> 16) & 255] << 16 | (uint32_t)SB[(c_ >> 8) & 255] << 8 | SB[d_ & 255];
    };
    nc_put32(out, sb(s0, s1, s2, s3) ^ rk[0]); nc_put32(out + 4, sb(s1, s2, s3, s0) ^ rk[1]);
    nc_put32(out + 8, sb(s2, s3, s0, s1) ^ rk[2]); nc_put32(out + 12, sb(s3, s0, s1, s2) ^ rk[3]);
}

struct NetGcm { NetAes aes; uint64_t HL[16], HH[16]; };
SBX_HD static SBX_NOINLINE void gcm_setkey(NetGcm *g, const uint8_t *key, int klen) {
    aes_setkey(&g->aes, key, klen);
    uint8_t h[16]; for (int k = 0; k < 16; k++) h[k] = 0;
    aes_encrypt(&g->aes, h, h);
    uint64_t vh = nc_be64(h), vl = nc_be64(h + 8);
    g->HL[8] = vl; g->HH[8] = vh; g->HH[0] = 0; g->HL[0] = 0;
    for (int i = 4; i > 0; i >>= 1) {
        uint32_t T = (uint32_t)(vl & 1) * 0xe1000000u;
        vl = (vh << 63) | (vl >> 1);
        vh = (vh >> 1) ^ ((uint64_t)T << 32);
        g->HL[i] = vl; g->HH[i] = vh;
    }
    for (int i = 2; i <= 8; i *= 2) {
        uint64_t ah = g->HH[i], al = g->HL[i];
        for (int j = 1; j < i; j++) { g->HH[i + j] = ah ^ g->HH[j]; g->HL[i + j] = al ^ g->HL[j]; }
    }
}
// x = x * H (4-bit tables); x is the caller's (local) block
SBX_HD static inline void gcm_mult(const NetGcm *g, uint8_t *x) {
    static const uint16_t last4[16] = {0x0000, 0x1c20, 0x3840, 0x2460, 0x7080, 0x6ca0, 0x48c0, 0x54e0,
                                       0xe100, 0xfd20, 0xd940, 0xc560, 0x9180, 0x8da0, 0xa9c0, 0xb5e0};
    uint8_t lo = x[15] & 0xf;
    uint64_t zh = g->HH[lo], zl = g->HL[lo];
#pragma unroll
    for (int i = 15; i >= 0; i--) {
        lo = x[i] & 0xf; uint8_t hi = (x[i] >> 4) & 0xf;
        if (i != 15) {
            uint8_t rem = (uint8_t)(zl & 0xf);
            zl = (zh << 60) | (zl >> 4); zh = (zh >> 4) ^ ((uint64_t)last4[rem] << 48);
            zh ^= g->HH[lo]; zl ^= g->HL[lo];
        }
        uint8_t rem = (uint8_t)(zl & 0xf);
        zl = (zh << 60) | (zl >> 4); zh = (zh >> 4) ^ ((uint64_t)last4[rem] << 48);
        zh ^= g->HH[hi]; zl ^= g->HL[hi];
    }
    nc_put64(x, zh); nc_put64(x + 8, zl);
}
SBX_HD static inline void gcm_inc32(uint8_t *ctr) { for (int k = 15; k >= 12; k--) if (++ctr[k]) break; }
// AEAD with a 96-bit nonce; dec: in = ciphertext (the caller compares the tag)
SBX_HD static SBX_NOINLINE void gcm_crypt(NetGcm *g, const uint8_t *iv12, const uint8_t *aad, uint32_t naad, const uint8_t *in, uint8_t *out,
                                          uint64_t n, bool dec, uint8_t *tag) {
    uint8_t j0[16], ctr[16], ek[16], x[16];        // per-block state in local memory (L1 write-back), not the struct
    for (int k = 0; k < 12; k++) j0[k] = iv12[k];
    j0[12] = 0; j0[13] = 0; j0[14] = 0; j0[15] = 1;
    for (int k = 0; k < 16; k++) { x[k] = 0; ctr[k] = j0[k]; }
    for (uint32_t off = 0; off < naad; off += 16) {
        uint32_t c = naad - off < 16 ? naad - off : 16u;
        for (uint32_t k = 0; k < c; k++) x[k] ^= aad[off + k];
        gcm_mult(g, x);
    }
    for (uint64_t off = 0; off < n; off += 16) {
        gcm_inc32(ctr);
        aes_encrypt(&g->aes, ctr, ek);
        uint32_t c = n - off < 16 ? (uint32_t)(n - off) : 16u;
        if (c == 16) {
            uint8_t v[16];
#pragma unroll
            for (int k = 0; k < 16; k++) v[k] = in[off + k];
#pragma unroll
            for (int k = 0; k < 16; k++) { uint8_t o = v[k] ^ ek[k]; out[off + k] = o; x[k] ^= dec ? v[k] : o; }
        } else {
            for (uint32_t k = 0; k < c; k++) { uint8_t v = in[off + k], o = v ^ ek[k]; out[off + k] = o; x[k] ^= dec ? v : o; }
        }
        gcm_mult(g, x);
    }
    uint8_t lens[16]; nc_put64(lens, (uint64_t)naad * 8); nc_put64(lens + 8, n * 8);
    for (int k = 0; k < 16; k++) x[k] ^= lens[k];
    gcm_mult(g, x);
    aes_encrypt(&g->aes, j0, ek);
    for (int k = 0; k < 16; k++) tag[k] = x[k] ^ ek[k];
}

// ------------------------------------------------------------------ ChaCha20 / Poly1305 (RFC 8439)
struct NetChacha { uint32_t key[8]; uint8_t ks[64]; };
#define NC_QR(a, b, c, d) a += b; d ^= a; d = (d << 16) | (d >> 16); c += d; b ^= c; b = (b << 12) | (b >> 20); \
                          a += b; d ^= a; d = (d << 8) | (d >> 24);  c += d; b ^= c; b = (b << 7) | (b >> 25);
// one block into o[16] (the caller's registers / local memory)
SBX_HD static inline void chacha_core(const uint32_t *key, uint32_t counter, const uint8_t *nonce, uint32_t *o) {
    uint32_t x[16];
    x[0] = 0x61707865; x[1] = 0x3320646e; x[2] = 0x79622d32; x[3] = 0x6b206574;
#pragma unroll
    for (int k = 0; k < 8; k++) x[4 + k] = key[k];
    x[12] = counter; x[13] = nc_le32(nonce); x[14] = nc_le32(nonce + 4); x[15] = nc_le32(nonce + 8);
    uint32_t a0 = x[0], a1 = x[1], a2 = x[2], a3 = x[3], a4 = x[4], a5 = x[5], a6 = x[6], a7 = x[7];
    uint32_t a8 = x[8], a9 = x[9], a10 = x[10], a11 = x[11], a12 = x[12], a13 = x[13], a14 = x[14], a15 = x[15];
    for (int r = 0; r < 10; r++) {
        NC_QR(a0, a4, a8, a12) NC_QR(a1, a5, a9, a13) NC_QR(a2, a6, a10, a14) NC_QR(a3, a7, a11, a15)
        NC_QR(a0, a5, a10, a15) NC_QR(a1, a6, a11, a12) NC_QR(a2, a7, a8, a13) NC_QR(a3, a4, a9, a14)
    }
    o[0] = a0 + x[0]; o[1] = a1 + x[1]; o[2] = a2 + x[2]; o[3] = a3 + x[3]; o[4] = a4 + x[4]; o[5] = a5 + x[5]; o[6] = a6 + x[6]; o[7] = a7 + x[7];
    o[8] = a8 + x[8]; o[9] = a9 + x[9]; o[10] = a10 + x[10]; o[11] = a11 + x[11]; o[12] = a12 + x[12]; o[13] = a13 + x[13]; o[14] = a14 + x[14]; o[15] = a15 + x[15];
}
SBX_HD static SBX_NOINLINE void chacha_block(NetChacha *c, uint32_t counter, const uint8_t *nonce) {
    uint32_t o[16]; chacha_core(c->key, counter, nonce, o);
    for (int k = 0; k < 16; k++) nc_putle32(c->ks + 4 * k, o[k]);
}
SBX_HD static inline void chacha_setkey(NetChacha *c, const uint8_t *key) { for (int k = 0; k < 8; k++) c->key[k] = nc_le32(key + 4 * k); }
SBX_HD static SBX_NOINLINE void chacha_xor(NetChacha *c, uint32_t counter, const uint8_t *nonce, const uint8_t *in, uint8_t *out, uint64_t n) {
    uint32_t key[8];
    for (int k = 0; k < 8; k++) key[k] = c->key[k];
    for (uint64_t off = 0; off < n; off += 64, counter++) {
        uint32_t o[16];
        chacha_core(key, counter, nonce, o);
        uint32_t m = n - off < 64 ? (uint32_t)(n - off) : 64u;
        if (m == 64) {
            uint8_t v[64];
#pragma unroll
            for (int k = 0; k < 64; k++) v[k] = in[off + k];
#pragma unroll
            for (int k = 0; k < 64; k++) out[off + k] = v[k] ^ (uint8_t)(o[k >> 2] >> (8 * (k & 3)));
        } else for (uint32_t k = 0; k < m; k++) out[off + k] = in[off + k] ^ (uint8_t)(o[k >> 2] >> (8 * (k & 3)));
    }
}
// poly1305-donna (26-bit limbs, 32x32->64 multiplies)
struct NetPoly { uint32_t r[5], h[5], pad[4]; uint8_t buf[16]; uint32_t nbuf; };
SBX_HD static SBX_NOINLINE void poly_init(NetPoly *p, const uint8_t *key) {
    p->r[0] = (nc_le32(key)) & 0x3ffffff; p->r[1] = (nc_le32(key + 3) >> 2) & 0x3ffff03; p->r[2] = (nc_le32(key + 6) >> 4) & 0x3ffc0ff;
    p->r[3] = (nc_le32(key + 9) >> 6) & 0x3f03fff; p->r[4] = (nc_le32(key + 12) >> 8) & 0x00fffff;
    for (int k = 0; k < 5; k++) p->h[k] = 0;
    for (int k = 0; k < 4; k++) p->pad[k] = nc_le32(key + 16 + 4 * k);
    p->nbuf = 0;
}
SBX_HD static SBX_NOINLINE void poly_blocks(NetPoly *p, const uint8_t *m, uint64_t n, uint32_t hibit) {
    const uint32_t r0 = p->r[0], r1 = p->r[1], r2 = p->r[2], r3 = p->r[3], r4 = p->r[4];
    const uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4];
    while (n >= 16) {
        h0 += (nc_le32(m)) & 0x3ffffff; h1 += (nc_le32(m + 3) >> 2) & 0x3ffffff; h2 += (nc_le32(m + 6) >> 4) & 0x3ffffff;
        h3 += (nc_le32(m + 9) >> 6) & 0x3ffffff; h4 += (nc_le32(m + 12) >> 8) | hibit;
        uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
        uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
        uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
        uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
        uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;
        uint32_t c = (uint32_t)(d0 >> 26); h0 = (uint32_t)d0 & 0x3ffffff;
        d1 += c; c = (uint32_t)(d1 >> 26); h1 = (uint32_t)d1 & 0x3ffffff;
        d2 += c; c = (uint32_t)(d2 >> 26); h2 = (uint32_t)d2 & 0x3ffffff;
        d3 += c; c = (uint32_t)(d3 >> 26); h3 = (uint32_t)d3 & 0x3ffffff;
        d4 += c; c = (uint32_t)(d4 >> 26); h4 = (uint32_t)d4 & 0x3ffffff;
        h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
        m += 16; n -= 16;
    }
    p->h[0] = h0; p->h[1] = h1; p->h[2] = h2; p->h[3] = h3; p->h[4] = h4;
}
SBX_HD static SBX_NOINLINE void poly_update(NetPoly *p, const uint8_t *m, uint64_t n) {
    if (p->nbuf) {
        while (n && p->nbuf < 16) { p->buf[p->nbuf++] = *m++; n--; }
        if (p->nbuf < 16) return;
        poly_blocks(p, p->buf, 16, 1u << 24); p->nbuf = 0;
    }
    uint64_t w = n & ~(uint64_t)15;
    if (w) { poly_blocks(p, m, w, 1u << 24); m += w; n -= w; }
    while (n) { p->buf[p->nbuf++] = *m++; n--; }
}
SBX_HD static inline void poly_pad16(NetPoly *p) {     // AEAD: zero-pad to a block boundary
    if (p->nbuf) { while (p->nbuf < 16) p->buf[p->nbuf++] = 0; poly_blocks(p, p->buf, 16, 1u << 24); p->nbuf = 0; }
}
SBX_HD static SBX_NOINLINE void poly_final(NetPoly *p, uint8_t *mac) {
    if (p->nbuf) {
        p->buf[p->nbuf++] = 1; while (p->nbuf < 16) p->buf[p->nbuf++] = 0;
        poly_blocks(p, p->buf, 16, 0); p->nbuf = 0;
    }
    uint32_t h0 = p->h[0], h1 = p->h[1], h2 = p->h[2], h3 = p->h[3], h4 = p->h[4], c;
    c = h1 >> 26; h1 &= 0x3ffffff; h2 += c; c = h2 >> 26; h2 &= 0x3ffffff; h3 += c; c = h3 >> 26; h3 &= 0x3ffffff;
    h4 += c; c = h4 >> 26; h4 &= 0x3ffffff; h0 += c * 5; c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    uint32_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3ffffff;
    uint32_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffff;
    uint32_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffff;
    uint32_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffff;
    uint32_t g4 = h4 + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask; mask = ~mask;
    h0 = (h0 & mask) | g0; h1 = (h1 & mask) | g1; h2 = (h2 & mask) | g2; h3 = (h3 & mask) | g3; h4 = (h4 & mask) | g4;
    h0 = (h0) | (h1 << 26); h1 = (h1 >> 6) | (h2 << 20); h2 = (h2 >> 12) | (h3 << 14); h3 = (h3 >> 18) | (h4 << 8);
    uint64_t f = (uint64_t)h0 + p->pad[0]; h0 = (uint32_t)f;
    f = (uint64_t)h1 + p->pad[1] + (f >> 32); h1 = (uint32_t)f;
    f = (uint64_t)h2 + p->pad[2] + (f >> 32); h2 = (uint32_t)f;
    f = (uint64_t)h3 + p->pad[3] + (f >> 32); h3 = (uint32_t)f;
    nc_putle32(mac, h0); nc_putle32(mac + 4, h1); nc_putle32(mac + 8, h2); nc_putle32(mac + 12, h3);
}
struct NetCcp { NetChacha c; NetPoly p; uint8_t otk[32]; };
SBX_HD static SBX_NOINLINE void ccp_crypt(NetCcp *s, const uint8_t *nonce, const uint8_t *aad, uint32_t naad, const uint8_t *in, uint8_t *out,
                                          uint64_t n, bool dec, uint8_t *tag) {
    chacha_block(&s->c, 0, nonce);
    nc_cpy(s->otk, s->c.ks, 32);
    poly_init(&s->p, s->otk);
    poly_update(&s->p, aad, naad); poly_pad16(&s->p);
    if (dec) poly_update(&s->p, in, n);
    chacha_xor(&s->c, 1, nonce, in, out, n);
    if (!dec) poly_update(&s->p, out, n);
    poly_pad16(&s->p);
    uint8_t lens[16]; for (int k = 0; k < 8; k++) { lens[k] = (uint8_t)((uint64_t)naad >> (8 * k)); lens[8 + k] = (uint8_t)(n >> (8 * k)); }
    poly_update(&s->p, lens, 16);
    poly_final(&s->p, tag);
}

// ------------------------------------------------------------------ X25519 (RFC 7748)
// Radix 2^25.5 (limbs of 26, 25, 26, ... bits, signed 32-bit storage); every add / sub is carried, so the inputs of a
// multiplication are below 2^26 and the 64-bit column sums stay below 2^61. The multiply is fully unrolled (registers).
struct NetX25519 { int32_t x1[10], x2[10], z2[10], x3[10], z3[10], a[10], aa[10], b[10], bb[10], e[10], c[10], d[10], da[10], cb[10], t[10]; uint8_t z[32]; };
SBX_HD static inline int x_w(int i) { return (i & 1) ? 25 : 26; }
SBX_HD static inline void x_carry64(int32_t *h, int64_t *t) {
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
#pragma unroll
        for (int i = 0; i < 10; i++) {
            const int w = x_w(i);
            int64_t c = t[i] >> w;                 // floor
            t[i] -= c * ((int64_t)1 << w);
            if (i < 9) t[i + 1] += c; else t[0] += 19 * c;
        }
    }
    { int64_t c = t[0] >> 26; t[0] -= c * ((int64_t)1 << 26); t[1] += c; }
#pragma unroll
    for (int i = 0; i < 10; i++) h[i] = (int32_t)t[i];
}
SBX_HD static SBX_NOINLINE void x_fmul(int32_t *h, const int32_t *f, const int32_t *g) {
    int32_t F[10], G[10]; int64_t t[10];
#pragma unroll
    for (int i = 0; i < 10; i++) { F[i] = f[i]; G[i] = g[i]; t[i] = 0; }
#pragma unroll
    for (int i = 0; i < 10; i++)
#pragma unroll
        for (int j = 0; j < 10; j++) {
            int64_t p = (int64_t)F[i] * G[j];
            if ((i & 1) && (j & 1)) p *= 2;
            if (i + j >= 10) t[i + j - 10] += 19 * p; else t[i + j] += p;
        }
    x_carry64(h, t);
}
SBX_HD static SBX_NOINLINE void x_fadd(int32_t *h, const int32_t *f, const int32_t *g, int sgn) {   // f + g or f - g, carried
    int64_t t[10];
#pragma unroll
    for (int i = 0; i < 10; i++) t[i] = sgn > 0 ? (int64_t)f[i] + g[i] : (int64_t)f[i] - g[i];
    x_carry64(h, t);
}
SBX_HD static SBX_NOINLINE void x_fmul_small(int32_t *h, const int32_t *f, int32_t k) {
    int64_t t[10];
#pragma unroll
    for (int i = 0; i < 10; i++) t[i] = (int64_t)f[i] * k;
    x_carry64(h, t);
}
SBX_HD static inline void x_cswap(int32_t *f, int32_t *g, int32_t b) {
    const int32_t m = -b;
    for (int i = 0; i < 10; i++) { int32_t x = m & (f[i] ^ g[i]); f[i] ^= x; g[i] ^= x; }
}
SBX_HD static SBX_NOINLINE void x_frombytes(int32_t *h, const uint8_t *s) {
    int off = 0;
    for (int i = 0; i < 10; i++) {
        const int w = x_w(i);
        uint64_t v = 0;
        for (int k = 0; k < 5 && (off >> 3) + k < 32; k++) v |= (uint64_t)s[(off >> 3) + k] << (8 * k);
        v >>= (off & 7);
        if (i == 9) v &= (1ull << 25) - 1;         // bit 255 is ignored
        h[i] = (int32_t)(v & ((1ull << w) - 1));
        off += w;
    }
}
SBX_HD static SBX_NOINLINE void x_tobytes(uint8_t *s, const int32_t *f) {
    int64_t t[10]; int32_t h[10], g[10];
    for (int i = 0; i < 10; i++) t[i] = f[i];
    x_carry64(h, t);                              // limbs in [0, 2^w): the value is in [0, 2^255 + small)
    for (int i = 0; i < 10; i++) t[i] = h[i];
    x_carry64(h, t);
    // g = h + 19; if g >= 2^255 then h >= p and the result is g - 2^255
    int64_t c = 19;
    for (int i = 0; i < 10; i++) { const int w = x_w(i); int64_t v = h[i] + c; c = v >> w; g[i] = (int32_t)(v - c * ((int64_t)1 << w)); }
    const int32_t ge = (int32_t)c;                 // carry out of bit 255
    for (int i = 0; i < 10; i++) h[i] = ge ? g[i] : h[i];
    for (int k = 0; k < 32; k++) s[k] = 0;
    int off = 0;
    for (int i = 0; i < 10; i++) {
        uint64_t v = (uint64_t)(uint32_t)h[i] << (off & 7);
        for (int k = 0; k < 5 && (off >> 3) + k < 32; k++) s[(off >> 3) + k] |= (uint8_t)(v >> (8 * k));
        off += x_w(i);
    }
}
// q = n * p (32-byte little-endian u-coordinates); returns false for an all-zero result (RFC 7748 6.1 check)
SBX_HD static SBX_NOINLINE bool x25519(NetX25519 *w, uint8_t *q, const uint8_t *n, const uint8_t *p) {
    uint8_t *z = w->z;
    for (int i = 0; i < 32; i++) z[i] = n[i];
    z[31] = (n[31] & 127) | 64; z[0] &= 248;
    x_frombytes(w->x1, p);
    for (int i = 0; i < 10; i++) { w->x2[i] = 0; w->z2[i] = 0; w->x3[i] = w->x1[i]; w->z3[i] = 0; }
    w->x2[0] = 1; w->z3[0] = 1;
    int32_t swap = 0;
    for (int t = 254; t >= 0; t--) {
        const int32_t kt = (z[t >> 3] >> (t & 7)) & 1;
        swap ^= kt; x_cswap(w->x2, w->x3, swap); x_cswap(w->z2, w->z3, swap); swap = kt;
        x_fadd(w->a, w->x2, w->z2, 1); x_fmul(w->aa, w->a, w->a);
        x_fadd(w->b, w->x2, w->z2, -1); x_fmul(w->bb, w->b, w->b);
        x_fadd(w->e, w->aa, w->bb, -1);
        x_fadd(w->c, w->x3, w->z3, 1); x_fadd(w->d, w->x3, w->z3, -1);
        x_fmul(w->da, w->d, w->a); x_fmul(w->cb, w->c, w->b);
        x_fadd(w->t, w->da, w->cb, 1); x_fmul(w->x3, w->t, w->t);
        x_fadd(w->t, w->da, w->cb, -1); x_fmul(w->t, w->t, w->t); x_fmul(w->z3, w->x1, w->t);
        x_fmul(w->x2, w->aa, w->bb);
        x_fmul_small(w->t, w->e, 121665); x_fadd(w->t, w->aa, w->t, 1); x_fmul(w->z2, w->e, w->t);
    }
    x_cswap(w->x2, w->x3, swap); x_cswap(w->z2, w->z3, swap);
    // z2^(p-2), p - 2 = 2^255 - 21: square-and-multiply over the bits (constant pattern)
    for (int i = 0; i < 10; i++) w->t[i] = w->z2[i];
    for (int b = 253; b >= 0; b--) { x_fmul(w->t, w->t, w->t); if (b != 2 && b != 4) x_fmul(w->t, w->t, w->z2); }
    x_fmul(w->x2, w->x2, w->t);
    x_tobytes(q, w->x2);
    uint8_t acc = 0; for (int i = 0; i < 32; i++) acc |= q[i];
    return acc != 0;
}
SBX_HD static inline bool x25519_base(NetX25519 *w, uint8_t *pub, const uint8_t *priv) {
    uint8_t nine[32]; for (int k = 0; k < 32; k++) nine[k] = 0; nine[0] = 9;
    return x25519(w, pub, priv, nine);
}

// ------------------------------------------------------------------ random numbers
// ChaCha20 DRBG: key = boot seed (host /dev/urandom at boot: part of boot configuration) mixed with GPU timer jitter
// on every reseed; output blocks never repeat a counter; the key is ratcheted after every request.
struct NetRng { NetChacha c; uint8_t key[32]; uint64_t ctr; uint8_t nonce[12]; };
SBX_HD static inline uint64_t net_jitter() {
#ifdef __CUDA_ARCH__
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t ^ ((uint64_t)clock64() << 21);
#else
    uint64_t lo, hi; __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi)); return (hi << 32) | lo;
#endif
}
SBX_HD static SBX_NOINLINE void rng_seed(NetRng *r, const uint8_t *seed32) {
    nc_cpy(r->key, seed32, 32); r->ctr = 0; for (int k = 0; k < 12; k++) r->nonce[k] = 0;
}
SBX_HD static SBX_NOINLINE void rng_bytes(NetRng *r, uint8_t *out, uint32_t n) {
    uint64_t j = net_jitter();
    for (int k = 0; k < 8; k++) r->nonce[k] ^= (uint8_t)(j >> (8 * k));
    chacha_setkey(&r->c, r->key);
    uint32_t ctr = 0;
    for (uint32_t off = 0; off < n; off += 64) {
        chacha_block(&r->c, ctr++, r->nonce);
        uint32_t m = n - off < 64 ? n - off : 64u;
        nc_cpy(out + off, r->c.ks, m);
    }
    chacha_block(&r->c, ctr, r->nonce);         // ratchet: the next key is never output
    nc_cpy(r->key, r->c.ks, 32);
    r->ctr++;
    nc_zero(r->c.ks, 64);
}
