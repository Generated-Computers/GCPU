// Collatz trajectories (64-bit values) for 256 consecutive starts that depend on the hart.
#include "rt.h"
static int work(uint32_t hart, int quiet) {
    uint32_t start = 1 + hart * 977u, total = 0, maxsteps = 0, argmax = 0;
    for (uint32_t k = start; k < start + 256; k++) {
        uint64_t v = k; uint32_t steps = 0;
        while (v != 1) { v = (v & 1) ? 3 * v + 1 : v >> 1; steps++; }
        total += steps;
        if (steps > maxsteps) { maxsteps = steps; argmax = k; }
    }
    rt_sink += total + maxsteps;
    if (!quiet) { print_str("collatz start="); print_u32(start); print_str(" total="); print_u32(total); }
    if (!quiet) { print_str(" max="); print_u32(maxsteps); print_str("@"); print_u32(argmax); print_str("\n"); }
    return 0;
}

// The first input word (if any) repeats the work, for longer single-hart runs.
int main(uint32_t hart, const uint8_t* in, uint32_t len) {
    uint32_t reps = len >= 4 ? (uint32_t)in[0] | (uint32_t)in[1] << 8 | (uint32_t)in[2] << 16 | (uint32_t)in[3] << 24 : 1;
    for (uint32_t r = 1; r < reps; r++) work(hart, 1);
    return work(hart, 0);
}
