// Sieve of Eratosthenes over a byte array; n varies per hart (30000..59999).
#include "rt.h"
#define MAXN 60000
static uint8_t comp[MAXN + 1];
static int work(uint32_t hart, int quiet) {
    uint32_t n = 30000 + (hart * 7919u) % 30000, count = 0, last = 0;
    for (uint32_t i = 0; i <= n; i++) comp[i] = 0;
    for (uint32_t i = 2; i * i <= n; i++)
        if (!comp[i])
            for (uint32_t j = i * i; j <= n; j += i) comp[j] = 1;
    for (uint32_t i = 2; i <= n; i++)
        if (!comp[i]) { count++; last = i; }
    if (!quiet) { print_str("sieve n="); print_u32(n); print_str(" primes="); print_u32(count); }
    if (!quiet) { print_str(" last="); print_u32(last); print_str("\n"); }
    return 0;
}

// The first input word (if any) repeats the work, for longer single-hart runs.
int main(uint32_t hart, const uint8_t* in, uint32_t len) {
    uint32_t reps = len >= 4 ? (uint32_t)in[0] | (uint32_t)in[1] << 8 | (uint32_t)in[2] << 16 | (uint32_t)in[3] << 24 : 1;
    for (uint32_t r = 1; r < reps; r++) work(hart, 1);
    return work(hart, 0);
}
