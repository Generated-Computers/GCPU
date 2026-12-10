// Native build of a guest benchmark: runs main() for harts [lo, hi) and prints
// "<hart> <exit> <hex of stdout>" per hart, so results can be compared with the emulator.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static char obuf[1 << 16];
static unsigned olen;
void rt_write(const char* s, unsigned n) { while (n-- && olen < sizeof obuf) obuf[olen++] = *s++; }
int guest_main(uint32_t hart, const uint8_t* input, uint32_t input_len);
int main(int argc, char** argv) {
    uint32_t lo = (uint32_t)atoi(argv[1]), hi = (uint32_t)atoi(argv[2]), reps = argc > 3 ? (uint32_t)atoi(argv[3]) : 1;
    uint8_t in[4] = {(uint8_t)reps, (uint8_t)(reps >> 8), (uint8_t)(reps >> 16), (uint8_t)(reps >> 24)};
    for (uint32_t h = lo; h < hi; h++) {
        olen = 0;
        int e = guest_main(h, in, argc > 3 ? 4 : 0) & 255;
        printf("%u %d ", h, e);
        for (unsigned i = 0; i < olen; i++) printf("%02x", (unsigned char)obuf[i]);
        printf("\n");
    }
    return 0;
}
