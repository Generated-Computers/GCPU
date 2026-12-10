// String work: generate random words, insert them into an open-addressing FNV-1a hash table
// (string compares on collision), then look up a second stream of words.
#include "rt.h"
#define NWORDS 600
#define TAB 2048
static char store[NWORDS * 17];
static uint32_t tab[TAB];   // index+1 into words, 0 = empty
static uint32_t cnt[TAB];
static char* words[NWORDS];
static uint32_t fnv(const char* s) { uint32_t h = 2166136261u; while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; } return h; }
static int eq(const char* a, const char* b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }
static void gen(uint32_t* s, char* w, uint32_t alpha) {
    uint32_t n = 3 + rng_next(s) % 6;
    for (uint32_t i = 0; i < n; i++) w[i] = (char)('a' + rng_next(s) % alpha);
    w[n] = 0;
}
static int work(uint32_t hart, int quiet) {
    uint32_t s = rng_seed(hart, 0x5157), alpha = 3 + hart % 5, distinct = 0, hits = 0;
    for (uint32_t i = 0; i < TAB; i++) { tab[i] = 0; cnt[i] = 0; }
    for (uint32_t i = 0; i < NWORDS; i++) {
        char* w = words[i] = store + i * 17;
        gen(&s, w, alpha);
        uint32_t h = fnv(w) & (TAB - 1);
        while (tab[h] && !eq(words[tab[h] - 1], w)) h = (h + 1) & (TAB - 1);
        if (!tab[h]) { tab[h] = i + 1; distinct++; }
        cnt[h]++;
    }
    char q[17];
    for (uint32_t i = 0; i < 1200; i++) {
        gen(&s, q, alpha);
        uint32_t h = fnv(q) & (TAB - 1);
        while (tab[h] && !eq(words[tab[h] - 1], q)) h = (h + 1) & (TAB - 1);
        if (tab[h]) hits += cnt[h];
    }
    if (!quiet) { print_str("strhash alpha="); print_u32(alpha); print_str(" distinct="); print_u32(distinct); }
    if (!quiet) { print_str(" hits="); print_u32(hits); print_str("\n"); }
    return 0;
}

// The first input word (if any) repeats the work, for longer single-hart runs.
int main(uint32_t hart, const uint8_t* in, uint32_t len) {
    uint32_t reps = len >= 4 ? (uint32_t)in[0] | (uint32_t)in[1] << 8 | (uint32_t)in[2] << 16 | (uint32_t)in[3] << 24 : 1;
    for (uint32_t r = 1; r < reps; r++) work(hart, 1);
    return work(hart, 0);
}
