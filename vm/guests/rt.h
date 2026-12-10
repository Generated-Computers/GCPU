// Tiny guest runtime for rvvm benchmark programs. The same sources also build natively on the
// host (RVVM_HOST) so every emulated result can be checked against real compiled code.
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef RVVM_HOST
void rt_write(const char* s, unsigned n);
#else
static inline long rt_sys3(long n, long a, long b, long c) {
    register long a0 __asm__("a0") = a;
    register long a1 __asm__("a1") = b;
    register long a2 __asm__("a2") = c;
    register long a7 __asm__("a7") = n;
    __asm__ volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
    return a0;
}
static inline void rt_write(const char* s, unsigned n) {
    while (n) { long k = rt_sys3(64, 1, (long)s, n); if (k <= 0) return; s += k; n -= (unsigned)k; }
}
void* memset(void* d, int c, size_t n) { unsigned char* p = (unsigned char*)d; while (n--) *p++ = (unsigned char)c; return d; }
void* memcpy(void* d, const void* s, size_t n) { unsigned char* p = (unsigned char*)d; const unsigned char* q = (const unsigned char*)s; while (n--) *p++ = *q++; return d; }
#endif

static inline unsigned rt_strlen(const char* s) { unsigned n = 0; while (s[n]) n++; return n; }
static inline void print_str(const char* s) { rt_write(s, rt_strlen(s)); }
static inline void print_u32(uint32_t v) {
    char b[12]; int i = 11; b[i] = 0;
    do { b[--i] = (char)('0' + v % 10); v /= 10; } while (v);
    rt_write(b + i, (unsigned)(11 - i));
}
static inline void print_hex(uint32_t v) {
    char b[8];
    for (int i = 7; i >= 0; i--) { b[i] = "0123456789abcdef"[v & 15]; v >>= 4; }
    rt_write(b, 8);
}
// xorshift32: deterministic per-hart data
static inline uint32_t rng_next(uint32_t* s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return *s = x; }
static inline uint32_t rng_seed(uint32_t hart, uint32_t salt) { uint32_t s = hart * 2654435761u + salt; return s ? s : 1u; }

static volatile uint32_t rt_sink;  // keeps repeated (quiet) work from being optimised away

int main(uint32_t hart, const uint8_t* input, uint32_t input_len);
