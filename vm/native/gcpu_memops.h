// GCPU native: memcpy & co. for the program, in the runtime (not instrumented). sandbox_pass.cpp sends the program's
// calls of these and its long or variable-length llvm.mem* to them, so each one checks its whole range once:
// [p, p + n) must lie in the window, or the program ends (gcpu_fault). Wide accesses are always naturally aligned
// (a misaligned one is a fault of the whole GPU).
// The includer defines win_hi(), thread_exit(), gcpu_fault and uint4v. Host test: vm/tests/rt_memops.cpp.
#pragma once
static inline void win_check_range(const void *p, size_t n) {
    const uint64_t a = (uint64_t)p;
    if ((uint32_t)(a >> 32) != win_hi() || n > (1ull << 32) - (uint32_t)a) {
        gcpu_fault = 1;
        thread_exit();
    }
}
static inline size_t win_rem(const void *p) {
    const uint64_t a = (uint64_t)p;
    if ((uint32_t)(a >> 32) != win_hi()) {
        gcpu_fault = 1;
        thread_exit();
    }
    return (size_t)((1ull << 32) - (uint32_t)a);
}

extern "C" void *__gcpu_memcpy(void *dst_, const void *src_, size_t n) {
    if (!n) return dst_;
    win_check_range(dst_, n);
    win_check_range(src_, n);
    uint8_t *d = (uint8_t *)dst_;
    const uint8_t *s = (const uint8_t *)src_;
    if (n < 16) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
        return dst_;
    }
    size_t lead = (8u - ((uintptr_t)d & 7u)) & 7u;
    for (size_t i = 0; i < lead; i++) d[i] = s[i];
    d += lead; s += lead; n -= lead;
    const size_t srem = (uintptr_t)s & 7u;
    if (srem == 0) {
        if (n >= 32 && (((uintptr_t)d ^ (uintptr_t)s) & 15u) == 0) {
            if ((uintptr_t)d & 8u) { *(uint64_t *)d = *(const uint64_t *)s; d += 8; s += 8; n -= 8; }
            uint4v *d16 = (uint4v *)d; const uint4v *s16 = (const uint4v *)s;
            size_t q = n >> 4, i = 0;
            for (; i + 4 <= q; i += 4) {
                uint4v v0 = s16[i], v1 = s16[i + 1], v2 = s16[i + 2], v3 = s16[i + 3];
                d16[i] = v0; d16[i + 1] = v1; d16[i + 2] = v2; d16[i + 3] = v3;
            }
            for (; i < q; i++) d16[i] = s16[i];
            size_t done = q << 4; d += done; s += done; n -= done;
        }
        uint64_t *d8 = (uint64_t *)d; const uint64_t *s8 = (const uint64_t *)s;
        size_t q = n >> 3, i = 0;
        for (; i + 4 <= q; i += 4) {
            uint64_t v0 = s8[i], v1 = s8[i + 1], v2 = s8[i + 2], v3 = s8[i + 3];
            d8[i] = v0; d8[i + 1] = v1; d8[i + 2] = v2; d8[i + 3] = v3;
        }
        for (; i < q; i++) d8[i] = s8[i];
        size_t done = q << 3; d += done; s += done; n -= done;
    } else if (n >= 16) {
        // s - srem is aligned to 8 and within [w - NPY_WIN_MARGIN, w + 4 GiB)
        const uint64_t *s8 = (const uint64_t *)(s - srem);
        uint64_t *d8 = (uint64_t *)d;
        const unsigned shl = (unsigned)(srem * 8u), shr = 64u - shl;
        uint64_t cur = s8[0];
        size_t q = (n - 8u) >> 3, i = 0;
        for (; i + 4 <= q; i += 4) {
            uint64_t a1 = s8[i + 1], a2 = s8[i + 2], a3 = s8[i + 3], a4 = s8[i + 4];
            d8[i]     = (cur >> shl) | (a1 << shr);
            d8[i + 1] = (a1  >> shl) | (a2 << shr);
            d8[i + 2] = (a2  >> shl) | (a3 << shr);
            d8[i + 3] = (a3  >> shl) | (a4 << shr);
            cur = a4;
        }
        for (; i < q; i++) {
            uint64_t nxt = s8[i + 1];
            d8[i] = (cur >> shl) | (nxt << shr);
            cur = nxt;
        }
        size_t done = q << 3; d += done; s += done; n -= done;
    }
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst_;
}

extern "C" void *__gcpu_memmove(void *dst_, const void *src_, size_t n) {
    if (!n || dst_ == src_) return dst_;
    win_check_range(dst_, n);
    win_check_range(src_, n);
    uint8_t *d = (uint8_t *)dst_;
    const uint8_t *s = (const uint8_t *)src_;
    if (d < s || (uintptr_t)(d - s) >= n) return __gcpu_memcpy(dst_, src_, n);
    // Overlapping, dst above src: copy from the end down. When both are aligned alike, the bytes above the last
    // 8-aligned end go first, then whole aligned words down to the start (d itself need not be aligned), then the rest.
    if (n >= 16 && (((uintptr_t)d ^ (uintptr_t)s) & 7u) == 0) {
        while (((uintptr_t)(d + n)) & 7u) { n--; d[n] = s[n]; }
        while (n >= 8) { n -= 8; *(uint64_t *)(d + n) = *(const uint64_t *)(s + n); }
    }
    while (n--) d[n] = s[n];
    return dst_;
}

extern "C" void *__gcpu_memset(void *dst_, int c, size_t n) {
    if (!n) return dst_;
    win_check_range(dst_, n);
    uint8_t *d = (uint8_t *)dst_;
    const uint8_t b = (uint8_t)c;
    if (n < 16) {
        for (size_t i = 0; i < n; i++) d[i] = b;
        return dst_;
    }
    size_t lead = (8u - ((uintptr_t)d & 7u)) & 7u;
    for (size_t i = 0; i < lead; i++) d[i] = b;
    d += lead; n -= lead;
    const uint32_t w32 = (uint32_t)b * 0x01010101u;
    const uint64_t w64 = ((uint64_t)w32 << 32) | w32;
    if (n >= 16) {
        if ((uintptr_t)d & 8u) { *(uint64_t *)d = w64; d += 8; n -= 8; }
        uint4v *d16 = (uint4v *)d;
        const uint4v v16{w32, w32, w32, w32};
        size_t q = n >> 4, i = 0;
        for (; i + 4 <= q; i += 4) { d16[i] = v16; d16[i + 1] = v16; d16[i + 2] = v16; d16[i + 3] = v16; }
        for (; i < q; i++) d16[i] = v16;
        size_t done = q << 4; d += done; n -= done;
    }
    while (n >= 8) { *(uint64_t *)d = w64; d += 8; n -= 8; }
    for (size_t i = 0; i < n; i++) d[i] = b;
    return dst_;
}

extern "C" int __gcpu_memcmp(const void *a_, const void *b_, size_t n) {
    if (!n) return 0;
    win_check_range(a_, n);
    win_check_range(b_, n);
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    if (n >= 16 && (((uintptr_t)a ^ (uintptr_t)b) & 7u) == 0) {
        size_t lead = (8u - ((uintptr_t)a & 7u)) & 7u;
        for (size_t i = 0; i < lead; i++) if (a[i] != b[i]) return (int)a[i] - (int)b[i];
        a += lead; b += lead; n -= lead;
        const uint64_t *a8 = (const uint64_t *)a, *b8 = (const uint64_t *)b;
        size_t q = n >> 3;
        for (size_t i = 0; i < q; i++) {
            if (a8[i] != b8[i]) {
                const uint8_t *pa = (const uint8_t *)(a8 + i), *pb = (const uint8_t *)(b8 + i);
                for (size_t k = 0; k < 8; k++) if (pa[k] != pb[k]) return (int)pa[k] - (int)pb[k];
            }
        }
        size_t done = q << 3; a += done; b += done; n -= done;
    }
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) return (int)a[i] - (int)b[i];
    return 0;
}

extern "C" void *__gcpu_memchr(const void *s_, int c, size_t n) {
    if (!n) return nullptr;
    win_check_range(s_, n);
    const uint8_t *s = (const uint8_t *)s_;
    const uint8_t b = (uint8_t)c;
    while (n && ((uintptr_t)s & 7u)) {
        if (*s == b) return (void *)s;
        s++; n--;
    }
    if (n >= 8) {
        const uint64_t mask = (uint64_t)b * 0x0101010101010101ull;
        const uint64_t *s8 = (const uint64_t *)s;
        size_t q = n >> 3;
        for (size_t i = 0; i < q; i++) {
            uint64_t x = s8[i] ^ mask;
            if ((x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull) {
                const uint8_t *p = (const uint8_t *)(s8 + i);
                for (size_t k = 0; k < 8; k++) if (p[k] == b) return (void *)(p + k);
            }
        }
        size_t done = q << 3; s += done; n -= done;
    }
    for (size_t i = 0; i < n; i++) if (s[i] == b) return (void *)(s + i);
    return nullptr;
}

extern "C" size_t __gcpu_strlen(const char *s_) {
    size_t rem = win_rem(s_);
    const uint8_t *s = (const uint8_t *)s_, *p = s;
    while (rem && ((uintptr_t)p & 7u)) {
        if (!*p) return (size_t)(p - s);
        p++; rem--;
    }
    while (rem >= 8) {
        uint64_t w = *(const uint64_t *)p;
        if ((w - 0x0101010101010101ull) & ~w & 0x8080808080808080ull) {
            for (size_t k = 0; k < 8; k++) if (!p[k]) return (size_t)(p + k - s);
        }
        p += 8; rem -= 8;
    }
    while (rem--) {
        if (!*p) return (size_t)(p - s);
        p++;
    }
    gcpu_fault = 1;
    thread_exit();
}

extern "C" int __gcpu_strcmp(const char *a_, const char *b_) {
    size_t ra = win_rem(a_), rb = win_rem(b_);
    size_t rem = ra < rb ? ra : rb;
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    if ((((uintptr_t)a ^ (uintptr_t)b) & 7u) == 0) {
        while (rem && ((uintptr_t)a & 7u)) {
            if (*a != *b || !*a) return (int)*a - (int)*b;
            a++; b++; rem--;
        }
        while (rem >= 8) {
            uint64_t wa = *(const uint64_t *)a, wb = *(const uint64_t *)b;
            if (wa != wb || ((wa - 0x0101010101010101ull) & ~wa & 0x8080808080808080ull)) {
                for (size_t k = 0; k < 8; k++) if (a[k] != b[k] || !a[k]) return (int)a[k] - (int)b[k];
            }
            a += 8; b += 8; rem -= 8;
        }
    }
    while (rem--) {
        if (*a != *b || !*a) return (int)*a - (int)*b;
        a++; b++;
    }
    gcpu_fault = 1;
    thread_exit();
}

extern "C" int __gcpu_strncmp(const char *a_, const char *b_, size_t n) {
    if (!n) return 0;
    size_t ra = win_rem(a_), rb = win_rem(b_);
    size_t lim = ra < rb ? ra : rb;
    const bool hit_end = n > lim;
    size_t rem = hit_end ? lim : n;
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    if (rem >= 16 && (((uintptr_t)a ^ (uintptr_t)b) & 7u) == 0) {
        while (rem && ((uintptr_t)a & 7u)) {
            if (*a != *b || !*a) return (int)*a - (int)*b;
            a++; b++; rem--;
        }
        while (rem >= 8) {
            uint64_t wa = *(const uint64_t *)a, wb = *(const uint64_t *)b;
            if (wa != wb || ((wa - 0x0101010101010101ull) & ~wa & 0x8080808080808080ull)) {
                for (size_t k = 0; k < 8; k++) if (a[k] != b[k] || !a[k]) return (int)a[k] - (int)b[k];
            }
            a += 8; b += 8; rem -= 8;
        }
    }
    while (rem--) {
        if (*a != *b || !*a) return (int)*a - (int)*b;
        a++; b++;
    }
    if (hit_end) { gcpu_fault = 1; thread_exit(); }
    return 0;
}

