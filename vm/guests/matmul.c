// Integer matrix multiply C = A * B (32x32), then C = C * B again; checksum of C.
#include "rt.h"
#define N 32
static int32_t A[N][N], B[N][N], C[N][N], D[N][N];
static void mm(int32_t (*x)[N], int32_t (*y)[N], int32_t (*z)[N]) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int k = 0; k < N; k++) acc += x[i][k] * y[k][j];
            z[i][j] = acc;
        }
}
static int work(uint32_t hart, int quiet) {
    uint32_t s = rng_seed(hart, 0x3a3a);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) { A[i][j] = (int32_t)(rng_next(&s) % 201) - 100; B[i][j] = (int32_t)(rng_next(&s) % 201) - 100; }
    mm(A, B, C);
    mm(C, B, D);
    uint32_t sum = 0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) sum = sum * 33u + (uint32_t)D[i][j];
    if (!quiet) { print_str("matmul n=32 sum="); print_hex(sum); print_str("\n"); }
    return 0;
}

// The first input word (if any) repeats the work, for longer single-hart runs.
int main(uint32_t hart, const uint8_t* in, uint32_t len) {
    uint32_t reps = len >= 4 ? (uint32_t)in[0] | (uint32_t)in[1] << 8 | (uint32_t)in[2] << 16 | (uint32_t)in[3] << 24 : 1;
    for (uint32_t r = 1; r < reps; r++) work(hart, 1);
    return work(hart, 0);
}
