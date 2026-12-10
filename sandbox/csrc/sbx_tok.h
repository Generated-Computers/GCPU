// sbx_tok.h - byte-level BPE tokenizer (Qwen4 / GPT-2 family) for host and device.
//
// Exact re-implementation of the HF `tokenizers` pipeline for this tokenizer.json:
//   pre-tokenizer: Split(regex, Isolated) + ByteLevel(no prefix space)
//   model: BPE with ignore_merges (a pre-token that is a whole vocab entry is emitted as is)
// It never produces added/special tokens from text (allow_special = false): a tool output that contains the
// string "<|im_start|>" is encoded as plain text, so it cannot forge a control token.
//
// Tables come from py/tok_build.py (one file, mapped as is). Everything here is plain C++ usable from CUDA
// device code: no allocation, no STL; callers pass scratch memory.
#pragma once
#include <stdint.h>
#include <string.h>

#ifndef SBX_HD
#ifdef __CUDACC__
#define SBX_HD __host__ __device__
#else
#define SBX_HD
#endif
#endif

#define SBX_BPE_SCRATCH(L) (9 * (L) + 2)

enum { SBX_LM = 0, SBX_N = 1, SBX_WS = 2, SBX_NL = 3, SBX_OTHER = 4 };

struct SbxTok {
    uint32_t vocab, nmerge, mcap, vcap;
    const uint8_t *cls;       // [0x110000] character class
    const uint32_t *off;      // [vocab + 1]
    const uint8_t *bytes;     // token bytes
    const uint64_t *mh;       // [mcap][2]: key (a << 32 | b) + 1, (rank | new_id << 32); key 0 = empty
    const uint64_t *vh;       // [vcap][2]: fnv(bytes), id
    const uint32_t *byte_id;  // [256]
};

// Parse a table file image. The header is read from `img` (host memory); the table pointers are set relative
// to `base`, the address the same bytes have where they will be read from (== img on the host, or a device
// copy for CUDA).
static inline int sbx_tok_load_at(SbxTok *T, const uint8_t *img, const uint8_t *base, uint64_t len) {
    const uint32_t *h = (const uint32_t *)img;
    img = base;
    if (len < 32 || h[0] != 0x54584253u || h[1] != 1) return -1;
    T->vocab = h[2]; T->nmerge = h[3]; T->mcap = h[4]; T->vcap = h[5];
    uint32_t blen = h[6];
    uint64_t o = 32;
    T->cls = img + o; o += 0x110000;
    T->off = (const uint32_t *)(img + o); o += 4ull * (T->vocab + 1);
    T->bytes = img + o; o += blen;
    o += (8 - o % 8) % 8;
    T->mh = (const uint64_t *)(img + o); o += 16ull * T->mcap;
    T->vh = (const uint64_t *)(img + o); o += 16ull * T->vcap;
    T->byte_id = (const uint32_t *)(img + o); o += 4 * 256;
    return o == len ? 0 : -2;
}
static inline int sbx_tok_load(SbxTok *T, const uint8_t *img, uint64_t len) { return sbx_tok_load_at(T, img, img, len); }

SBX_HD static inline uint64_t sbx_mix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
    return k;
}

// Decode one UTF-8 codepoint at s[i] (input must be valid UTF-8: see sbx_utf8_sanitize).
SBX_HD static inline uint32_t sbx_cp(const uint8_t *s, int n, int i, int *len) {
    uint8_t c = s[i];
    if (c < 0x80) { *len = 1; return c; }
    if ((c >> 5) == 6 && i + 1 < n) { *len = 2; return ((c & 31u) << 6) | (s[i + 1] & 63u); }
    if ((c >> 4) == 14 && i + 2 < n) { *len = 3; return ((c & 15u) << 12) | ((s[i + 1] & 63u) << 6) | (s[i + 2] & 63u); }
    if ((c >> 3) == 30 && i + 3 < n) {
        *len = 4;
        return ((c & 7u) << 18) | ((s[i + 1] & 63u) << 12) | ((s[i + 2] & 63u) << 6) | (s[i + 3] & 63u);
    }
    *len = 1; return 0xFFFD;
}

SBX_HD static inline int sbx_cls_at(const SbxTok &T, const uint8_t *s, int n, int i, int *len) {
    uint32_t cp = sbx_cp(s, n, i, len);
    return cp < 0x110000 ? T.cls[cp] : SBX_OTHER;
}

// Replace invalid UTF-8 with U+FFFD (one per maximal invalid subpart, as Python's errors="replace").
// out must hold 3 * n bytes. Returns the output length.
SBX_HD static inline int sbx_utf8_sanitize(const uint8_t *s, int n, uint8_t *out) {
    int o = 0;
    for (int i = 0; i < n;) {
        uint8_t c = s[i];
        int need = 0; uint32_t lo = 0x80, hi = 0xBF;
        if (c < 0x80) { out[o++] = c; i++; continue; }
        else if (c >= 0xC2 && c <= 0xDF) need = 1;
        else if (c == 0xE0) { need = 2; lo = 0xA0; }
        else if (c >= 0xE1 && c <= 0xEC) need = 2;
        else if (c == 0xED) { need = 2; hi = 0x9F; }
        else if (c >= 0xEE && c <= 0xEF) need = 2;
        else if (c == 0xF0) { need = 3; lo = 0x90; }
        else if (c >= 0xF1 && c <= 0xF3) need = 3;
        else if (c == 0xF4) { need = 3; hi = 0x8F; }
        int k = 1;
        if (need) {
            for (; k <= need && i + k < n; k++) {
                uint8_t d = s[i + k];
                if (k == 1 ? (d < lo || d > hi) : (d < 0x80 || d > 0xBF)) break;
            }
        }
        if (need && k == need + 1) { for (int t = 0; t <= need; t++) out[o++] = s[i + t]; i += need + 1; }
        else { out[o++] = 0xEF; out[o++] = 0xBF; out[o++] = 0xBD; i += (k > 1 ? k : 1); }
    }
    return o;
}

// End of the pre-token that starts at s[i] (leftmost-first semantics of the regex alternation).
SBX_HD static inline int sbx_pretok_next(const SbxTok &T, const uint8_t *s, int n, int i) {
    int l0, l1;
    int c0 = sbx_cls_at(T, s, n, i, &l0);
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)   (case folding: s also matches U+017F)
    if (s[i] == '\'' && i + 1 < n) {
        uint8_t a = s[i + 1] | 0x20, b = (i + 2 < n) ? (s[i + 2] | 0x20) : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if (s[i + 1] == 0xC5 && i + 2 < n && s[i + 2] == 0xBF) return i + 3;   // 'ſ
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (c0 == SBX_LM || ((c0 == SBX_WS || c0 == SBX_OTHER) && i + l0 < n && sbx_cls_at(T, s, n, i + l0, &l1) == SBX_LM)) {
        int j = i + l0;
        while (j < n && sbx_cls_at(T, s, n, j, &l1) == SBX_LM) j += l1;
        return j;
    }
    // 3. \p{N}
    if (c0 == SBX_N) return i + l0;
    // 4. ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        int j = i;
        if (s[i] == ' ' && i + 1 < n && sbx_cls_at(T, s, n, i + 1, &l1) == SBX_OTHER) j = i + 1;
        if (j < n && sbx_cls_at(T, s, n, j, &l1) == SBX_OTHER) {
            while (j < n && sbx_cls_at(T, s, n, j, &l1) == SBX_OTHER) j += l1;
            while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
            return j;
        }
    }
    // whitespace run [i, j); last newline and last character start in it
    int j = i, last_nl = -1, last_start = i;
    while (j < n) {
        int c = sbx_cls_at(T, s, n, j, &l1);
        if (c != SBX_WS && c != SBX_NL) break;
        if (c == SBX_NL) last_nl = j;
        last_start = j;
        j += l1;
    }
    if (j == i) return i + l0;            // unreachable for valid tables: every class is covered above
    // 5. \s*[\r\n]+
    if (last_nl >= 0) return last_nl + 1;
    // 6. \s+(?!\S)
    if (j == n) return j;
    if (last_start > i) return last_start;
    // 7. \s+
    return j;
}

// Whole-vocab lookup (ignore_merges). Returns id or -1.
SBX_HD static inline int sbx_vocab_find(const SbxTok &T, const uint8_t *b, int L) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int k = 0; k < L; k++) { h ^= b[k]; h *= 0x100000001b3ull; }
    if (!h) h = 1;
    uint64_t p = sbx_mix64(h) & (T.vcap - 1);
    for (;;) {
        uint64_t key = T.vh[2 * p];
        if (!key) return -1;
        if (key == h) {
            uint32_t id = (uint32_t)T.vh[2 * p + 1];
            uint32_t a = T.off[id], e = T.off[id + 1];
            if ((int)(e - a) == L) { int k = 0; while (k < L && T.bytes[a + k] == b[k]) k++; if (k == L) return (int)id; }
        }
        p = (p + 1) & (T.vcap - 1);
    }
}

SBX_HD static inline uint64_t sbx_merge_find(const SbxTok &T, uint32_t a, uint32_t b) {
    uint64_t key = (((uint64_t)a << 32) | b) + 1;   // +1: the pair (0, 0) is a real merge, 0 marks empty
    uint64_t p = sbx_mix64(key) & (T.mcap - 1);
    for (;;) {
        uint64_t k = T.mh[2 * p];
        if (!k) return ~0ull;
        if (k == key) return T.mh[2 * p + 1];   // rank | new_id << 32
        p = (p + 1) & (T.mcap - 1);
    }
}

// BPE-encode one pre-token b[0..L). scratch: SBX_BPE_SCRATCH(L) int32. Writes ids to out, returns their count.
// Merge order is HF's: lowest rank first, ties by position (leftmost); a binary heap of (rank, pos) with lazy
// invalidation, so long pre-tokens (whitespace runs, base64) stay O(L log L).
SBX_HD static inline int sbx_bpe(const SbxTok &T, const uint8_t *b, int L, int32_t *out, int32_t *scratch) {
    int v = sbx_vocab_find(T, b, L);
    if (v >= 0) { out[0] = v; return 1; }
    int32_t *sym = scratch, *nxt = scratch + L, *prv = scratch + 2 * L;
    // heap: every pair ever formed is pushed once (L - 1 initial + 2 per merge), stale ones popped lazily
    uint64_t *heap = (uint64_t *)(((uintptr_t)(scratch + 3 * L) + 7) & ~(uintptr_t)7);   // 3 * L entries
    const int hcap = 3 * L;
    int hn = 0;
    for (int k = 0; k < L; k++) { sym[k] = T.byte_id[b[k]]; nxt[k] = k + 1 < L ? k + 1 : -1; prv[k] = k - 1; }
    // heap entry: rank << 32 | pos  (rank < 2^31, pos < 2^31) -> min-heap orders by rank then pos
    auto push = [&](int pos) {
        if (pos < 0 || nxt[pos] < 0) return;
        uint64_t m = sbx_merge_find(T, (uint32_t)sym[pos], (uint32_t)sym[nxt[pos]]);
        if (m == ~0ull) return;
        uint64_t e = ((m & 0xFFFFFFFFull) << 32) | (uint32_t)pos;
        if (hn >= hcap) return;   // cannot happen (see above); guarded anyway
        int c = hn++;
        while (c > 0) { int p = (c - 1) >> 1; if (heap[p] <= e) break; heap[c] = heap[p]; c = p; }
        heap[c] = e;
    };
    for (int k = 0; k + 1 < L; k++) push(k);
    while (hn > 0) {
        uint64_t e = heap[0];
        uint64_t last = heap[--hn];
        int c = 0;
        for (;;) {
            int l = 2 * c + 1;
            if (l >= hn) break;
            int r = l + 1;
            int m = (r < hn && heap[r] < heap[l]) ? r : l;
            if (heap[m] >= last) break;
            heap[c] = heap[m]; c = m;
        }
        if (hn > 0) heap[c] = last;
        int pos = (int)(e & 0xFFFFFFFFu);
        uint32_t rank = (uint32_t)(e >> 32);
        if (sym[pos] < 0 || nxt[pos] < 0) continue;            // merged away
        uint64_t m = sbx_merge_find(T, (uint32_t)sym[pos], (uint32_t)sym[nxt[pos]]);
        if (m == ~0ull || (uint32_t)(m & 0xFFFFFFFFull) != rank) continue;   // stale: the pair changed
        int q = nxt[pos];
        sym[pos] = (int32_t)(m >> 32);
        sym[q] = -1;
        nxt[pos] = nxt[q];
        if (nxt[q] >= 0) prv[nxt[q]] = pos;
        if (prv[pos] >= 0) push(prv[pos]);
        push(pos);
    }
    int o = 0;
    for (int k = 0; k >= 0; k = nxt[k]) out[o++] = sym[k];
    return o;
}

// Single-threaded encode of valid UTF-8 text. out: n ids max; scratch: SBX_BPE_SCRATCH(n) int32.
SBX_HD static inline int sbx_encode(const SbxTok &T, const uint8_t *s, int n, int32_t *out, int32_t *scratch) {
    int o = 0;
    for (int i = 0; i < n;) {
        int e = sbx_pretok_next(T, s, n, i);
        o += sbx_bpe(T, s + i, e - i, out + o, scratch);
        i = e;
    }
    return o;
}

// Detokenize ids into bytes; returns the byte count (out must be large enough).
SBX_HD static inline int sbx_decode(const SbxTok &T, const int32_t *ids, int n, uint8_t *out, int cap) {
    int o = 0;
    for (int k = 0; k < n; k++) {
        uint32_t id = (uint32_t)ids[k];
        if (id >= T.vocab) continue;
        uint32_t a = T.off[id], e = T.off[id + 1];
        for (uint32_t t = a; t < e && o < cap; t++) out[o++] = T.bytes[t];
    }
    return o;
}
