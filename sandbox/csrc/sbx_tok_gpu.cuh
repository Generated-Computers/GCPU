// sbx_tok_gpu.cuh - block-parallel encode for sbx_tok.h.
//
// Pre-tokenization is a left-to-right scan, but some positions always start a pre-token, whatever precedes
// them, so the text can be cut there and the pieces encoded independently:
//   (a) p right after '\n' when s[p] is not whitespace: every alternative that can contain a newline
//       (' '?[^\s..]+[\r\n]*  and  \s*[\r\n]+) ends at the last newline of its run, and the run ends at p;
//   (b) p at ' ' when s[p - 1] is not whitespace: no alternative extends a letter/number/symbol run, or the
//       optional-prefix forms, across a space.
// Each thread takes the first cut point at or after its share of the bytes, encodes its segment with the
// sequential code, and a block-wide scan packs the ids.
#pragma once
#include "sbx_tok.h"

__device__ static inline bool sbx_is_ws_cls(int c) { return c == SBX_WS || c == SBX_NL; }

// Class of the character that ends right before byte p (p > 0).
__device__ static inline int sbx_cls_before(const SbxTok &T, const uint8_t *s, int n, int p) {
    int q = p - 1;
    while (q > 0 && (s[q] & 0xC0) == 0x80 && p - q < 4) q--;
    int l;
    return sbx_cls_at(T, s, n, q, &l);
}

__device__ static inline bool sbx_cut_ok(const SbxTok &T, const uint8_t *s, int n, int p) {
    if (p <= 0 || p >= n) return p == 0 || p == n;
    int l;
    if (s[p - 1] == '\n' && (s[p] & 0xC0) != 0x80 && !sbx_is_ws_cls(sbx_cls_at(T, s, n, p, &l))) return true;
    if (s[p] == ' ' && !sbx_is_ws_cls(sbx_cls_before(T, s, n, p))) return true;
    return false;
}

// Encode s[0, n) (valid UTF-8) with the whole block. out_tmp: n int32 (ids at their segment's byte offset),
// out: n int32 result; scratch: SBX_BPE_SCRATCH(n) int32 (each thread uses the slice of its segment).
// Returns the id count (to every thread). Shared memory: 3 * blockDim.x ints passed in `sh`.
__device__ int sbx_encode_block(const SbxTok &T, const uint8_t *s, int n, int32_t *out_tmp, int32_t *out,
                                int32_t *scratch, int *sh) {
    const int t = threadIdx.x, B = blockDim.x;
    int *seg = sh, *cnt = sh + B + 1;
    int share = (n + B - 1) / B;
    int p = min(n, t * share);
    while (p < n && !sbx_cut_ok(T, s, n, p)) p++;
    seg[t] = p;
    if (t == 0) seg[B] = n;
    __syncthreads();
    // a segment ends at the next thread's start (cut points are monotone in t)
    int a = seg[t], e = seg[t + 1];
    for (int k = t + 1; k <= B && e < a; k++) e = seg[k];
    int c = 0;
    if (a < e) {
        // the pieces at [a, e) are independent; scratch slice: 9 * a + 2 * t keeps slices disjoint
        c = sbx_encode(T, s + a, e - a, out_tmp + a, scratch + 9 * a + 2 * t);
    }
    cnt[t] = c;
    __syncthreads();
    if (t == 0) {          // exclusive scan (B is small)
        int acc = 0;
        for (int k = 0; k < B; k++) { int v = cnt[k]; cnt[k] = acc; acc += v; }
        cnt[B] = acc;
    }
    __syncthreads();
    for (int k = 0; k < c; k++) out[cnt[t] + k] = out_tmp[a + k];
    __syncthreads();
    return cnt[B];
}
