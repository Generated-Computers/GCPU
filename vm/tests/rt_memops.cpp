// Test the program's memcpy & co. (native/gcpu_memops.h, part of the GPU runtime) on the host, for every alignment,
// overlap and length up to 4 KiB, against the C library. A real 4 GiB-aligned window: only its first and last MiB are
// accessible and everything around it is not, so a range that leaves the window must end the program (gcpu_fault), never
// touch the memory around it. UndefinedBehaviorSanitizer stops at a misaligned 8- or 16-byte access: on the GPU that is
// a fault of the whole GPU.
//
//   g++ -std=c++17 -O1 -g -fsanitize=alignment,undefined -fno-sanitize-recover=all -o /tmp/rt_memops tests/rt_memops.cpp
//   /tmp/rt_memops      (in vm/)
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <sys/mman.h>
#include <vector>

static uint32_t g_hi;
static sigjmp_buf jb;
static uint32_t gcpu_fault;
static inline uint32_t win_hi() { return g_hi; }
[[noreturn]] static void thread_exit() { siglongjmp(jb, 1); }
struct uint4v { uint32_t x, y, z, w; } __attribute__((aligned(16)));

#include "../native/gcpu_memops.h"

static uint8_t *W;                 // window base
static const size_t MIB = 1 << 20;
static long fails = 0, checks = 0;
#define FAIL(...) do { if (fails++ < 20) { printf(__VA_ARGS__); printf("\n"); } } while (0)

static int sgn(int v) { return (v > 0) - (v < 0); }
template <class F> static bool faults(F f) { gcpu_fault = 0; if (sigsetjmp(jb, 0) == 0) { f(); return false; } return gcpu_fault != 0; }

int main() {
    const size_t res = 12ull << 30;
    uint8_t *r = (uint8_t *)mmap(nullptr, res, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) { perror("mmap"); return 2; }
    W = (uint8_t *)(((uintptr_t)r + (4ull << 30) - 1) & ~((4ull << 30) - 1));
    if (mprotect(W, MIB, PROT_READ | PROT_WRITE) || mprotect(W + (4ull << 30) - MIB, MIB, PROT_READ | PROT_WRITE)) { perror("mprotect"); return 2; }
    g_hi = (uint32_t)((uintptr_t)W >> 32);
    uint8_t *A = W + 4096, *B = W + 65536, *R = W + 2 * 65536, *X = W + 3 * 65536;
    unsigned seed = 1;
    auto rnd = [&]() { seed = seed * 1103515245u + 12345u; return (uint8_t)(seed >> 16); };
    std::vector<size_t> lens;
    for (size_t n = 0; n <= 160; n++) lens.push_back(n);
    for (size_t n : {255, 256, 257, 1000, 1023, 1024, 1025, 4095, 4096, 4097}) lens.push_back(n);

    // memcpy (no overlap)
    for (int da = 0; da < 16; da++) for (int sa = 0; sa < 16; sa++) for (size_t n : lens) {
        for (size_t i = 0; i < n + 64; i++) { A[i] = rnd(); B[i] = 0xEE; X[i] = 0xEE; }
        memcpy(X + 16 + da, A + sa, n);
        void *ret = __gcpu_memcpy(B + 16 + da, A + sa, n); checks++;
        if (ret != B + 16 + da || memcmp(B, X, n + 48)) FAIL("memcpy da=%d sa=%d n=%zu", da, sa, n);
    }
    // memmove (every overlap, both directions)
    for (int sa = 0; sa < 16; sa++) for (int delta = -40; delta <= 40; delta++) for (size_t n : lens) {
        if (n > 1100) continue;
        for (size_t i = 0; i < n + 200; i++) A[i] = X[i] = rnd();
        uint8_t *s = A + 64 + sa, *d = s + delta;
        memmove(X + 64 + sa + delta, X + 64 + sa, n);
        void *ret = __gcpu_memmove(d, s, n); checks++;
        if (ret != d || memcmp(A, X, n + 200)) FAIL("memmove sa=%d delta=%d n=%zu", sa, delta, n);
    }
    // memset
    for (int da = 0; da < 16; da++) for (size_t n : lens) for (int c : {0, 0xAB, 0x1FF, -1}) {
        for (size_t i = 0; i < n + 64; i++) B[i] = X[i] = 0xEE;
        memset(X + 16 + da, c, n);
        void *ret = __gcpu_memset(B + 16 + da, c, n); checks++;
        if (ret != B + 16 + da || memcmp(B, X, n + 48)) FAIL("memset da=%d n=%zu c=%d", da, n, c);
    }
    // memcmp: equal, and one difference at every position, both signs
    for (int aa = 0; aa < 16; aa++) for (int ba = 0; ba < 16; ba++) for (size_t n = 0; n <= 70; n++) {
        for (size_t i = 0; i < n; i++) A[aa + i] = B[ba + i] = rnd();
        checks++; if (sgn(__gcpu_memcmp(A + aa, B + ba, n)) != 0) FAIL("memcmp eq aa=%d ba=%d n=%zu", aa, ba, n);
        for (size_t k = 0; k < n; k++) {
            uint8_t o = B[ba + k];
            for (uint8_t v : {(uint8_t)(o + 1), (uint8_t)(o - 1), (uint8_t)(o ^ 0x80)}) {
                B[ba + k] = v; checks++;
                if (sgn(__gcpu_memcmp(A + aa, B + ba, n)) != sgn(memcmp(A + aa, B + ba, n))) FAIL("memcmp aa=%d ba=%d n=%zu k=%zu", aa, ba, n, k);
            }
            B[ba + k] = o;
        }
    }
    // memchr
    for (int sa = 0; sa < 16; sa++) for (size_t n = 0; n <= 90; n++) for (int c : {0, 0x41, 0x80, 0x1C1}) {
        for (size_t i = 0; i < n + 16; i++) { A[sa + i] = (uint8_t)(0x10 + (i % 7)); }
        for (long k = -1; k < (long)n; k++) {
            if (k >= 0) A[sa + k] = (uint8_t)c;
            checks++;
            if (__gcpu_memchr(A + sa, c, n) != memchr(A + sa, c, n)) FAIL("memchr sa=%d n=%zu c=%d k=%ld", sa, n, c, k);
            if (k >= 0) A[sa + k] = (uint8_t)(0x10 + (k % 7));
        }
    }
    // strlen, strcmp, strncmp
    for (int aa = 0; aa < 16; aa++) for (size_t n = 0; n <= 90; n++) {
        for (size_t i = 0; i < n; i++) A[aa + i] = (uint8_t)(1 + rnd() % 255);
        A[aa + n] = 0; A[aa + n + 1] = 'x';
        checks++; if (__gcpu_strlen((char *)A + aa) != n) FAIL("strlen aa=%d n=%zu", aa, n);
        for (int ba = 0; ba < 16; ba += 3) {
            memcpy(B + ba, A + aa, n + 1);
            for (long k = -1; k <= (long)n; k++) {
                uint8_t o = k >= 0 ? B[ba + k] : 0;
                for (int v : {-1, 1, 0x80, 300}) {
                    if (k >= 0) B[ba + k] = (uint8_t)(o + v);
                    const char *x = (char *)A + aa, *y = (char *)B + ba;
                    checks++; if (sgn(__gcpu_strcmp(x, y)) != sgn(strcmp(x, y))) FAIL("strcmp aa=%d ba=%d n=%zu k=%ld v=%d", aa, ba, n, k, v);
                    for (size_t m : {(size_t)0, (size_t)1, n / 2, n, n + 1, n + 7, (size_t)100}) {
                        checks++; if (sgn(__gcpu_strncmp(x, y, m)) != sgn(strncmp(x, y, m))) FAIL("strncmp aa=%d ba=%d n=%zu k=%ld v=%d m=%zu", aa, ba, n, k, v, m);
                    }
                    if (k >= 0) B[ba + k] = o;
                    if (k < 0) break;
                }
            }
        }
    }
    // the window's edges: everything that would leave the window faults (never touches the PROT_NONE memory)
    uint8_t *E = W + (4ull << 30);        // one past the window
    struct { const char *what; bool want; bool got; } edge[] = {
        {"memcpy to the end", false, faults([&] { __gcpu_memcpy(E - 100, A, 100); })},
        {"memcpy past the end", true, faults([&] { __gcpu_memcpy(E - 100, A, 101); })},
        {"memcpy from past the end", true, faults([&] { __gcpu_memcpy(A, E - 100, 101); })},
        {"memmove past the end", true, faults([&] { __gcpu_memmove(E - 50, E - 60, 51); })},
        {"memmove overlap at the end", false, faults([&] { __gcpu_memmove(E - 50, E - 61, 50); })},
        {"memset past the end", true, faults([&] { __gcpu_memset(E - 10, 0, 11); })},
        {"memset 4 GiB", true, faults([&] { __gcpu_memset(W, 0, 4ull << 30 | 1); })},
        {"memcmp past the end", true, faults([&] { __gcpu_memcmp(E - 10, A, 11); })},
        {"memchr past the end", true, faults([&] { __gcpu_memchr(E - 10, 'z', 11); })},
        {"memchr huge n", true, faults([&] { __gcpu_memchr(E - 10, 'a', ~(size_t)0); })},
        {"strlen unterminated at the end", true, faults([&] { memset(E - MIB, 'a', MIB); __gcpu_strlen((char *)E - MIB); })},
        {"strcmp unterminated at the end", true, faults([&] { memset(E - MIB, 'a', MIB); __gcpu_strcmp((char *)E - 1000, (char *)E - 2000); })},
        {"strncmp unterminated, n past the end", true, faults([&] { memset(E - MIB, 'a', MIB); __gcpu_strncmp((char *)E - 1000, (char *)E - 2000, 5000); })},
        {"strncmp n within the window", false, faults([&] { memset(E - MIB, 'a', MIB); __gcpu_strncmp((char *)E - 1000, (char *)E - 2000, 1000); })},
        {"pointer outside the window", true, faults([&] { __gcpu_memcpy(A, (uint8_t *)A + (8ull << 30), 8); })},
        {"strlen outside the window", true, faults([&] { __gcpu_strlen((char *)A - (4ull << 30)); })},
        {"null pointer", true, faults([&] { __gcpu_memset(nullptr, 0, 1); })},
    };
    for (auto &e : edge) { checks++; if (e.want != e.got) FAIL("edge: %s: fault %d, want %d", e.what, e.got, e.want); }
    printf("%ld checks, %ld failures\n", checks, fails);
    return fails != 0;
}
