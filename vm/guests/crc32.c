// Table-driven CRC-32 (the table is built at run time) over per-hart random buffers, checked
// against a bitwise CRC of the first buffer.
#include "rt.h"
#define MAXLEN 8192
static uint32_t table[256];
static uint8_t buf[MAXLEN];
static uint32_t crc_tab(const uint8_t* p, uint32_t n) {
    uint32_t c = 0xffffffffu;
    while (n--) c = table[(c ^ *p++) & 0xff] ^ (c >> 8);
    return ~c;
}
static uint32_t crc_bit(const uint8_t* p, uint32_t n) {
    uint32_t c = 0xffffffffu;
    while (n--) { c ^= *p++; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1))); }
    return ~c;
}
static int work(uint32_t hart, int quiet) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
        table[i] = c;
    }
    uint32_t s = rng_seed(hart, 0xc3c3), n = 2048 + (hart * 131u) % 6144, acc = 0, ok = 1;
    for (int pass = 0; pass < 8; pass++) {
        for (uint32_t i = 0; i < n; i += 4) { uint32_t r = rng_next(&s); buf[i] = (uint8_t)r; buf[i + 1] = (uint8_t)(r >> 8); buf[i + 2] = (uint8_t)(r >> 16); buf[i + 3] = (uint8_t)(r >> 24); }
        uint32_t c = crc_tab(buf, n);
        if (pass == 0 && c != crc_bit(buf, n)) ok = 0;
        acc ^= c + (uint32_t)pass;
    }
    if (!quiet) { print_str("crc32 n="); print_u32(n); print_str(" acc="); print_hex(acc); print_str(ok ? " ok\n" : " MISMATCH\n"); }
    return ok ? 0 : 1;
}

// The first input word (if any) repeats the work, for longer single-hart runs.
int main(uint32_t hart, const uint8_t* in, uint32_t len) {
    uint32_t reps = len >= 4 ? (uint32_t)in[0] | (uint32_t)in[1] << 8 | (uint32_t)in[2] << 16 | (uint32_t)in[3] << 24 : 1;
    for (uint32_t r = 1; r < reps; r++) work(hart, 1);
    return work(hart, 0);
}
