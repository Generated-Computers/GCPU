// sbx_num.h - exact decimal <-> binary floating point for the GPU userland (host- and device-compilable).
//
// printf-style formatting (%f %e %g) of a double from its exact binary value with round-half-even, like glibc;
// formatting of decimal strings (bash printf, which reads long double) when the decimal itself decides the
// rounding; and decimal -> double conversion on the correctly rounded fast path (else the caller declines).
// Doubles are combined with explicit IEEE round-to-nearest operations on the device (no FMA contraction).
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "sbx_vfs.h"

#ifdef __CUDA_ARCH__
#define NUM_ADD(a, b) __dadd_rn((a), (b))
#define NUM_SUB(a, b) __dsub_rn((a), (b))
#define NUM_MUL(a, b) __dmul_rn((a), (b))
#define NUM_DIV(a, b) __ddiv_rn((a), (b))
#else
#define NUM_ADD(a, b) ((double)((a) + (b)))
#define NUM_SUB(a, b) ((double)((a) - (b)))
#define NUM_MUL(a, b) ((double)((a) * (b)))
#define NUM_DIV(a, b) ((double)((a) / (b)))
#endif

SBX_HD static inline uint64_t num_bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
SBX_HD static inline double num_from_bits(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
SBX_HD static inline bool num_finite(double x) { return ((num_bits(x) >> 52) & 0x7ff) != 0x7ff; }

// ------------------------------------------------------------------ big integers (32-bit limbs, little endian)
#define NUM_LIMBS 48
struct NumBig { uint32_t w[NUM_LIMBS]; int n; };
SBX_HD static inline void big_set(NumBig *b, uint64_t v) { b->n = 0; while (v) { b->w[b->n++] = (uint32_t)v; v >>= 32; } }
SBX_HD static inline bool big_zero(const NumBig *b) { return b->n == 0; }
SBX_HD static inline bool big_mul_small(NumBig *b, uint32_t m, uint32_t add = 0) {
    uint64_t c = add;
    for (int k = 0; k < b->n; k++) { uint64_t t = (uint64_t)b->w[k] * m + c; b->w[k] = (uint32_t)t; c = t >> 32; }
    if (c) { if (b->n >= NUM_LIMBS) return false; b->w[b->n++] = (uint32_t)c; }
    return true;
}
SBX_HD static inline uint32_t big_div_small(NumBig *b, uint32_t d) {
    uint64_t r = 0;
    for (int k = b->n - 1; k >= 0; k--) { uint64_t t = (r << 32) | b->w[k]; b->w[k] = (uint32_t)(t / d); r = t % d; }
    while (b->n && !b->w[b->n - 1]) b->n--;
    return (uint32_t)r;
}
SBX_HD static inline bool big_shl(NumBig *b, int s) {
    if (!b->n || s <= 0) return true;
    int ws = s / 32, bs = s % 32;
    if (b->n + ws + 1 > NUM_LIMBS) return false;
    uint32_t top = 0;
    int n = b->n;
    if (bs) top = b->w[n - 1] >> (32 - bs);
    for (int k = n - 1; k >= 0; k--) {
        uint32_t lo = (bs && k > 0) ? b->w[k - 1] >> (32 - bs) : 0;
        b->w[k + ws] = bs ? (b->w[k] << bs) | lo : b->w[k];
    }
    for (int k = 0; k < ws; k++) b->w[k] = 0;
    b->n = n + ws;
    if (top) b->w[b->n++] = top;
    return true;
}

// ------------------------------------------------------------------ exact digits
// A decimal: value = 0.d[0] d[1] ... d[nd-1] x 10^dp, plus *sticky when nonzero digits follow d[nd-1].
struct NumDec { uint8_t d[400]; int nd, dp; bool sticky, neg; };

// Digits of |x| (finite): all integer digits, then fractional digits until `want` digits exist after the first
// nonzero digit (sig) or after the decimal point (!sig). false: does not fit (huge precision).
SBX_HD static SBX_NOINLINE bool num_digits_me(uint64_t m, int e, int want, bool sig, NumDec *D, NumBig *B);
SBX_HD static SBX_NOINLINE bool num_digits(double x, int want, bool sig, NumDec *D, NumBig *B) {
    uint64_t u = num_bits(x);
    int ex = (int)((u >> 52) & 0x7ff);
    uint64_t m = u & ((1ull << 52) - 1);
    if (ex == 0x7ff) return false;
    if (ex == 0) ex = 1; else m |= 1ull << 52;
    bool ok = num_digits_me(m, ex - 1075, want, sig, D, B);
    D->neg = u >> 63;
    return ok;
}
// Digits of m * 2^e (m < 2^62).
SBX_HD static SBX_NOINLINE bool num_digits_me(uint64_t m, int e, int want, bool sig, NumDec *D, NumBig *B) {
    D->neg = false; D->nd = 0; D->dp = 0; D->sticky = false;
    if (m == 0) { D->d[0] = 0; D->nd = 1; D->dp = 1; return true; }
    // integer part
    NumBig *I = B, *F = B + 1;
    if (e >= 0) { big_set(I, m); if (!big_shl(I, e)) return false; F->n = 0; }
    else if (e > -63) { big_set(I, m >> -e); big_set(F, m & ((1ull << -e) - 1)); }
    else { I->n = 0; big_set(F, m); }
    int k = e < 0 ? -e : 0;                  // F / 2^k is the fraction
    // integer digits: produced least significant first into D->d, then reversed in place (no stack buffer)
    int nt = 0;
    while (!big_zero(I)) {
        uint32_t r = big_div_small(I, 1000000000u);
        for (int q = 0; q < 9; q++) { if (nt >= 400) return false; D->d[nt++] = (uint8_t)(r % 10); r /= 10; }
    }
    while (nt && D->d[nt - 1] == 0) nt--;
    for (int a = 0, b = nt - 1; a < b; a++, b--) { uint8_t t = D->d[a]; D->d[a] = D->d[b]; D->d[b] = t; }
    D->nd = nt; D->dp = nt;
    // fraction digits: F = F * 10, digit = F >> k
    int nsig = nt, nfrac = 0;
    while (!big_zero(F)) {
        if (sig ? nsig >= want : nfrac >= want) { D->sticky = true; break; }
        if (!big_mul_small(F, 10)) return false;
        // digit = F >> k ; F &= 2^k - 1
        int wk = k / 32, bk = k % 32;
        uint32_t dg = 0;
        if (wk < F->n) {
            uint64_t hi = F->n > wk + 1 ? F->w[wk + 1] : 0;
            uint64_t v = (hi << 32 | F->w[wk]) >> bk;
            dg = (uint32_t)v;
            F->w[wk] &= bk ? ((1u << bk) - 1) : 0;
            for (int q = wk + 1; q < F->n; q++) F->w[q] = 0;
            F->n = wk + 1;
            while (F->n && !F->w[F->n - 1]) F->n--;
        }
        nfrac++;
        if (nsig == 0 && dg == 0 && D->nd == 0) { D->dp--; continue; }    // leading zeros of a pure fraction
        if (D->nd >= 400) return false;
        D->d[D->nd++] = (uint8_t)dg; nsig++;
    }
    if (D->nd == 0) { D->d[0] = 0; D->nd = 1; D->dp = 1; }
    return true;
}

// Digits of a decimal string ([+-]digits[.digits][e[+-]digits]); false if it is not one (or too long).
SBX_HD static SBX_NOINLINE bool num_dec_parse(const uint8_t *s, uint32_t n, NumDec *D) {
    uint32_t i = 0; D->neg = false; D->nd = 0; D->dp = 0; D->sticky = false;
    if (i < n && (s[i] == '+' || s[i] == '-')) { D->neg = s[i] == '-'; i++; }
    bool any = false, point = false; int lead = 0;
    for (; i < n; i++) {
        uint8_t c = s[i];
        if (c == '.') { if (point) return false; point = true; continue; }
        if (c < '0' || c > '9') break;
        any = true;
        if (D->nd == 0 && c == '0') { if (point) D->dp--; continue; }
        if (D->nd >= 380) return false;
        D->d[D->nd++] = (uint8_t)(c - '0');
        if (!point) D->dp++;
        (void)lead;
    }
    if (!any) return false;
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        i++; bool en = false; int ev = 0; bool ed = false;
        if (i < n && (s[i] == '+' || s[i] == '-')) { en = s[i] == '-'; i++; }
        for (; i < n && s[i] >= '0' && s[i] <= '9'; i++) { ed = true; if (ev < 10000) ev = ev * 10 + (s[i] - '0'); }
        if (!ed) return false;
        D->dp += en ? -ev : ev;
    }
    if (i != n) return false;
    while (D->nd && D->d[D->nd - 1] == 0) D->nd--;
    if (D->nd == 0) { D->d[0] = 0; D->nd = 1; D->dp = 1; }
    return true;
}

// Round D to `keep` digits (keep may be <= 0: the value rounds to 0 or to one unit at position keep).
// Round half to even (glibc's default rounding of exact values). *tie set if it was an exact half.
SBX_HD static SBX_NOINLINE void num_round(NumDec *D, int keep, bool *tie) {
    if (tie) *tie = false;
    if (keep >= D->nd) return;
    bool up;
    if (keep < 0) { D->nd = 1; D->d[0] = 0; D->dp += 1; D->sticky = false; return; }   // far below: 0
    uint8_t nx = D->d[keep];
    bool rest = D->sticky;
    for (int k = keep + 1; k < D->nd && !rest; k++) if (D->d[k]) rest = true;
    bool allzero_before = true;
    for (int k = 0; k < keep; k++) if (D->d[k]) allzero_before = false;
    if (nx > 5 || (nx == 5 && rest)) up = true;
    else if (nx < 5) up = false;
    else { if (tie) *tie = true; up = keep > 0 ? (D->d[keep - 1] & 1) : false; }
    (void)allzero_before;
    D->nd = keep; D->sticky = false;
    if (keep == 0) {
        if (up) { D->d[0] = 1; D->nd = 1; D->dp += 1; }
        else { D->d[0] = 0; D->nd = 1; }
        return;
    }
    if (up) {
        int k = keep - 1;
        while (k >= 0 && D->d[k] == 9) { D->d[k] = 0; k--; }
        if (k >= 0) D->d[k]++;
        else { for (int q = D->nd; q > 0; q--) D->d[q] = D->d[q - 1]; D->d[0] = 1; D->nd++; D->dp++; }
    }
}

struct NumSpec { bool left, plus, space, alt, zero; int width, prec; char conv; };

// The decimal exponent D would have after num_round(D, keep), without changing D (no copy on the GPU stack).
SBX_HD static SBX_NOINLINE int num_round_dp(const NumDec *D, int keep) {
    if (keep >= D->nd || keep < 0) return keep < 0 ? D->dp + 1 : D->dp;
    uint8_t nx = D->d[keep];
    bool rest = D->sticky;
    for (int k = keep + 1; k < D->nd && !rest; k++) if (D->d[k]) rest = true;
    bool up = nx > 5 || (nx == 5 && rest) || (nx == 5 && !rest && keep > 0 && (D->d[keep - 1] & 1));
    if (keep == 0) return up ? D->dp + 1 : D->dp;
    if (!up) return D->dp;
    for (int k = 0; k < keep; k++) if (D->d[k] != 9) return D->dp;
    return D->dp + 1;           // 99..9 rounds up to 100..0
}

SBX_HD static inline void num_pad(SbxBuf *o, int n, char c) { for (int k = 0; k < n && !o->trunc; k++) sb_c(o, c); }

// Emit body (sign separate) with width / flags.
SBX_HD static SBX_NOINLINE void num_emit(SbxBuf *o, const NumSpec &f, bool neg, const uint8_t *body, int nb) {
    char sign = neg ? '-' : f.plus ? '+' : f.space ? ' ' : 0;
    int len = nb + (sign ? 1 : 0);
    int pad = f.width > len ? f.width - len : 0;
    if (!f.left && !f.zero) num_pad(o, pad, ' ');
    if (sign) sb_c(o, sign);
    if (!f.left && f.zero) num_pad(o, pad, '0');
    sb_put(o, body, (uint32_t)nb);
    if (f.left) num_pad(o, pad, ' ');
}

// %f %e %g (and capitals) of an exact decimal D (already holding enough digits). body scratch >= 420 bytes.
SBX_HD static SBX_NOINLINE bool num_fmt_dec(SbxBuf *o, const NumSpec &f, NumDec *D, uint8_t *b) {
    int prec = f.prec < 0 ? 6 : f.prec;
    char c = f.conv;
    bool upper = c == 'E' || c == 'G' || c == 'F';
    char lc = upper ? (char)(c + 32) : c;
    bool zero = D->nd == 1 && D->d[0] == 0;
    int nb = 0;
    bool strip = false;
    if (lc == 'g') {
        int P = prec == 0 ? 1 : prec;
        int X = zero ? 0 : num_round_dp(D, P) - 1;
        if (P > X && X >= -4) { lc = 'f'; prec = P - 1 - X; } else { lc = 'e'; prec = P - 1; }
        strip = !f.alt;
    }
    if (prec > 380) return false;
    if (lc == 'f') {
        num_round(D, D->dp + prec, 0);
        bool z2 = D->nd == 1 && D->d[0] == 0;
        if (z2) { D->dp = 1; }
        // integer part
        if (D->dp <= 0) b[nb++] = '0';
        else for (int k = 0; k < D->dp; k++) b[nb++] = (uint8_t)('0' + (k < D->nd ? D->d[k] : 0));
        if (prec > 0 || f.alt) b[nb++] = '.';
        for (int k = 0; k < prec; k++) {
            int idx = D->dp + k;
            b[nb++] = (uint8_t)('0' + (idx >= 0 && idx < D->nd ? D->d[idx] : 0));
        }
    } else {
        num_round(D, prec + 1, 0);
        int X = (D->nd == 1 && D->d[0] == 0) ? 0 : D->dp - 1;
        b[nb++] = (uint8_t)('0' + D->d[0]);
        if (prec > 0 || f.alt) b[nb++] = '.';
        for (int k = 1; k <= prec; k++) b[nb++] = (uint8_t)('0' + (k < D->nd ? D->d[k] : 0));
        if (strip) {
            // %g: remove trailing zeros of the mantissa (before writing the exponent)
            bool has_pt = false; for (int k = 0; k < nb; k++) if (b[k] == '.') has_pt = true;
            if (has_pt) { while (nb && b[nb - 1] == '0') nb--; if (nb && b[nb - 1] == '.') nb--; }
            strip = false;
        }
        b[nb++] = upper ? 'E' : 'e';
        b[nb++] = X < 0 ? '-' : '+';
        int ax = X < 0 ? -X : X;
        if (ax >= 100) { b[nb++] = (uint8_t)('0' + ax / 100); ax %= 100; b[nb++] = (uint8_t)('0' + ax / 10); b[nb++] = (uint8_t)('0' + ax % 10); }
        else { b[nb++] = (uint8_t)('0' + ax / 10); b[nb++] = (uint8_t)('0' + ax % 10); }
    }
    if (strip) {
        bool has_pt = false; for (int k = 0; k < nb; k++) if (b[k] == '.') has_pt = true;
        if (has_pt) { while (nb && b[nb - 1] == '0') nb--; if (nb && b[nb - 1] == '.') nb--; }
    }
    num_emit(o, f, D->neg, b, nb);
    return true;
}

// %f %e %g of a double (exact). scratch: >= sizeof(NumDec) + 2 * sizeof(NumBig) + 512 bytes (arena).
SBX_HD static SBX_NOINLINE bool num_fmt_double(SbxBuf *o, const NumSpec &f, double x, uint8_t *scratch) {
    if (!num_finite(x)) return false;
    NumDec *D = (NumDec *)scratch;
    NumBig *B = (NumBig *)(scratch + ((sizeof(NumDec) + 15) & ~15ull));
    uint8_t *b = scratch + ((sizeof(NumDec) + 15) & ~15ull) + 2 * sizeof(NumBig);
    int prec = f.prec < 0 ? 6 : f.prec;
    char lc = f.conv | 32;
    bool ok = lc == 'f' ? num_digits(x, prec + 2, false, D, B) : num_digits(x, (prec == 0 ? 1 : prec) + 2, true, D, B);
    if (!ok) return false;
    return num_fmt_dec(o, f, D, b);
}

// Decimal string -> double, correctly rounded on the fast path (<= 15 significant digits, |exp10| <= 22 + slack).
// false: not a number of that form (the caller declines).
SBX_HD static SBX_NOINLINE bool num_parse_fast(const uint8_t *s, uint32_t n, double *out) {
    uint32_t i = 0; bool neg = false;
    if (i < n && (s[i] == '+' || s[i] == '-')) { neg = s[i] == '-'; i++; }
    uint64_t M = 0; int nd = 0, e10 = 0; bool any = false, point = false;
    for (; i < n; i++) {
        uint8_t c = s[i];
        if (c == '.') { if (point) break; point = true; continue; }
        if (c < '0' || c > '9') break;
        any = true;
        if (M == 0 && c == '0') { if (point) e10--; continue; }
        if (nd >= 19) { if (c != '0') return false; if (!point) e10++; continue; }   // only zeros may follow
        M = M * 10 + (uint64_t)(c - '0'); nd++;
        if (point) e10--;
    }
    if (!any) return false;
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        uint32_t j = i + 1; bool en = false; int ev = 0; bool ed = false;
        if (j < n && (s[j] == '+' || s[j] == '-')) { en = s[j] == '-'; j++; }
        for (; j < n && s[j] >= '0' && s[j] <= '9'; j++) { ed = true; if (ev < 100000) ev = ev * 10 + (s[j] - '0'); }
        if (ed) { e10 += en ? -ev : ev; i = j; }
    }
    if (i != n) return false;
    // trailing zeros of M into the exponent
    while (M && M % 10 == 0 && nd > 15) { M /= 10; nd--; e10++; }
    if (M == 0) { *out = neg ? -0.0 : 0.0; return true; }
    if (M >= (1ull << 53)) return false;
    static const double p10[23] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                   1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    double v = (double)M;
    if (e10 == 0) {}
    else if (e10 > 0 && e10 <= 22) v = NUM_MUL(v, p10[e10]);
    else if (e10 < 0 && e10 >= -22) v = NUM_DIV(v, p10[-e10]);
    else if (e10 > 22 && e10 <= 22 + 15) {
        // M * 10^(e10 - 22) exact as an integer < 2^53, then one rounding
        uint64_t t = M;
        for (int k = 0; k < e10 - 22; k++) { if (t > (1ull << 53) / 10) return false; t *= 10; }
        v = NUM_MUL((double)t, p10[22]);
    } else return false;
    *out = neg ? -v : v;
    return true;
}

// An integer with printf flags (%d %o %u %x %X): precision = minimum digits, # prefixes, 0 padding.
SBX_HD static SBX_NOINLINE void num_putint(SbxBuf *o, const NumSpec &f, bool neg, uint64_t u, int base, bool upper) {
    uint8_t d[72]; int nd = 0;
    uint64_t orig = u;
    const char *dig = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    do { d[nd++] = (uint8_t)dig[u % base]; u /= base; } while (u);
    if (f.prec == 0 && orig == 0) nd = 0;          // %.0d of 0 prints nothing
    uint8_t b[96]; int nb = 0;
    int zeros = f.prec > nd ? f.prec - nd : 0;
    if (f.alt && base == 8 && zeros == 0 && (nd == 0 || d[nd - 1] != '0')) zeros = 1;
    if (f.alt && base == 16 && orig != 0) { b[nb++] = '0'; b[nb++] = upper ? 'X' : 'x'; }
    for (int k = 0; k < zeros && nb < 90; k++) b[nb++] = '0';
    for (int k = nd - 1; k >= 0 && nb < 95; k--) b[nb++] = d[k];
    NumSpec g = f; if (f.prec >= 0) g.zero = false;
    num_emit(o, g, neg, b, nb);
}

// value comparison of two decimals (a->sticky: a is slightly above its digits); both nonnegative
SBX_HD static inline int num_deccmp(const NumDec *a, const NumDec *b) {
    bool za = a->nd == 1 && a->d[0] == 0 && !a->sticky, zb = b->nd == 1 && b->d[0] == 0 && !b->sticky;
    if (za || zb) return za && zb ? 0 : za ? -1 : 1;
    if (a->dp != b->dp) return a->dp < b->dp ? -1 : 1;
    int n = a->nd > b->nd ? a->nd : b->nd;
    for (int k = 0; k < n; k++) {
        int x = k < a->nd ? a->d[k] : 0, y = k < b->nd ? b->d[k] : 0;
        if (x != y) return x < y ? -1 : 1;
    }
    if (a->sticky != b->sticky) return a->sticky ? 1 : -1;
    return 0;
}
// Shortest digits that read back as x (David Gay's mode 0, as jq 1.6 prints): the correctly rounded p-digit
// decimal for the smallest p inside x's rounding interval. scratch: 3 NumDec + 2 NumBig.
SBX_HD static SBX_NOINLINE bool num_shortest(double x, NumDec *D, NumBig *B) {
    uint64_t u = num_bits(x);
    int ex = (int)((u >> 52) & 0x7ff);
    uint64_t m = u & ((1ull << 52) - 1);
    if (ex == 0x7ff) return false;
    bool pow2 = m == 0 && ex > 1;
    if (ex == 0) ex = 1; else m |= 1ull << 52;
    int e = ex - 1075;
    NumDec *X = D + 1, *Lo = D + 2, *Hi = D + 3;
    if (!num_digits_me(m, e, 20, true, X, B)) return false;
    if (pow2) { if (!num_digits_me(4 * m - 1, e - 2, 24, true, Lo, B)) return false; }
    else if (!num_digits_me(2 * m - 1, e - 1, 24, true, Lo, B)) return false;
    if (!num_digits_me(2 * m + 1, e - 1, 24, true, Hi, B)) return false;
    bool even = (m & 1) == 0;
    for (int p = 1; p <= 17; p++) {
        *D = *X;
        num_round(D, p, 0);
        while (D->nd > 1 && D->d[D->nd - 1] == 0) D->nd--;
        int cl = num_deccmp(D, Lo), ch = num_deccmp(D, Hi);
        if ((cl > 0 || (cl == 0 && even)) && (ch < 0 || (ch == 0 && even))) { D->neg = u >> 63; return true; }
    }
    return false;
}
