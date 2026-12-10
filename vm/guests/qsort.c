// Recursive quicksort (median of three, insertion sort for small ranges) of per-hart random data.
#include "rt.h"
#define MAXN 3000
static uint32_t a[MAXN];
static void isort(uint32_t* v, int lo, int hi) {
    for (int i = lo + 1; i <= hi; i++) {
        uint32_t x = v[i]; int j = i - 1;
        while (j >= lo && v[j] > x) { v[j + 1] = v[j]; j--; }
        v[j + 1] = x;
    }
}
static void qs(uint32_t* v, int lo, int hi) {
    while (hi - lo > 12) {
        int mid = lo + (hi - lo) / 2;
        uint32_t x = v[lo], y = v[mid], z = v[hi];
        uint32_t p = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y));
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p) i++;
            while (v[j] > p) j--;
            if (i <= j) { uint32_t t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; }
        }
        if (j - lo < hi - i) { qs(v, lo, j); lo = i; } else { qs(v, i, hi); hi = j; }
    }
    isort(v, lo, hi);
}
static int work(uint32_t hart, int quiet) {
    uint32_t s = rng_seed(hart, 0x51a7), n = 1500 + (hart * 37u) % 1500;
    uint32_t mod = (hart & 1) ? 0xffffffffu : 1000;  // half the harts sort with many duplicates
    for (uint32_t i = 0; i < n; i++) { uint32_t r = rng_next(&s); a[i] = mod == 0xffffffffu ? r : r % mod; }
    qs(a, 0, (int)n - 1);
    uint32_t ok = 1, sum = 0;
    for (uint32_t i = 0; i < n; i++) { if (i && a[i - 1] > a[i]) ok = 0; sum = sum * 31u + a[i]; }
    if (!quiet) { print_str("qsort n="); print_u32(n); print_str(ok ? " sorted" : " UNSORTED"); print_str(" sum="); print_hex(sum); print_str("\n"); }
    return ok ? 0 : 1;
}

// The first input word (if any) repeats the work, for longer single-hart runs.
int main(uint32_t hart, const uint8_t* in, uint32_t len) {
    uint32_t reps = len >= 4 ? (uint32_t)in[0] | (uint32_t)in[1] << 8 | (uint32_t)in[2] << 16 | (uint32_t)in[3] << 24 : 1;
    for (uint32_t r = 1; r < reps; r++) work(hart, 1);
    return work(hart, 0);
}
