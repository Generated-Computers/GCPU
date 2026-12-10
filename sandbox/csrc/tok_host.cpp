// Host build of sbx_tok.h for differential tests (ctypes).
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "sbx_tok.h"
static SbxTok T; static std::vector<uint8_t> img;
extern "C" int sbx_host_load(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    img.resize(n); if (fread(img.data(), 1, n, f) != (size_t)n) return -3; fclose(f);
    return sbx_tok_load(&T, img.data(), n);
}
extern "C" int sbx_host_encode(const uint8_t *s, int n, int32_t *out) {
    std::vector<uint8_t> clean(3 * (size_t)n + 1);
    int m = sbx_utf8_sanitize(s, n, clean.data());
    std::vector<int32_t> scratch(SBX_BPE_SCRATCH(m) + 16);
    return sbx_encode(T, clean.data(), m, out, scratch.data());
}
extern "C" int sbx_host_pretok(const uint8_t *s, int n, int32_t *ends) {
    int k = 0; for (int i = 0; i < n;) { i = sbx_pretok_next(T, s, n, i); ends[k++] = i; } return k;
}
extern "C" int sbx_host_decode(const int32_t *ids, int n, uint8_t *out, int cap) { return sbx_decode(T, ids, n, out, cap); }
