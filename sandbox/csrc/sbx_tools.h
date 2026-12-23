// sbx_tools.h - opencode-compatible file tools over the GPU workspace (host- and device-compilable).
//
//   read(filePath, offset?, limit?)   write(filePath, content)   edit(filePath, oldString, newString, replaceAll?)
//   glob(pattern, path?)              grep(pattern, path?, include?)   list(path?)   todowrite(todos)
// Output formats follow opencode 1.15 (checked against recorded traces): the model sees what it was trained on.
#pragma once
#include "sbx_re.h"

// ------------------------------------------------------------------ arena
// cap excludes SBX_ARENA_RESERVE bytes at the end: after an out-of-memory, sbx_tmp() hands that reserve out
// (oom is set, so the call's result is discarded and it goes to the jail), so scratch buffers never fail.
#define SBX_ARENA_RESERVE 8192
struct SbxArena { uint8_t *p; uint64_t n, cap; uint32_t oom; };
SBX_HD static inline void *sbx_alloc(SbxArena *A, uint64_t bytes) {
    uint64_t o = (A->n + 15) & ~15ull;
    if (o + bytes > A->cap) { A->oom = 1; return 0; }
    A->n = o + bytes;
    return A->p + o;
}
SBX_HD static inline uint8_t *sbx_tmp(SbxArena *A, uint32_t bytes) {
    uint8_t *b = (uint8_t *)sbx_alloc(A, bytes);
    if (!b) { A->oom = 1; return A->p + A->cap; }     // the reserve (bytes <= SBX_ARENA_RESERVE)
    return b;
}
#ifdef __CUDA_ARCH__
#define SBX_NOINLINE __noinline__
#else
#define SBX_NOINLINE
#endif

// GPU stack guard for the recursive parts of the shell language (parser, expansion, [[ ]], arithmetic, awk / jq
// compilers and evaluators): stack bytes used since sbx_sh_run started. Past the room the command declines (the
// jail runs it). On the host the stack is large: no limit there (the depth counters still apply).
// Bound: peak use <= room + the kernel's ptxas "cumulative stack size" (its deepest static call chain) + a little
// that ptxas does not count across the recursive functions (measured on sh_gpu_test, 2026-12-09: crashes with a
// 64 B margin, clean from 320 B; sm_103 on a B300, 2026-12-21: clean with no margin). So a caller with stack limit L
// and kernel chain K sets SbxSh.stack_room to L - K - 576. 0 means SBX_SH_STACK, sized for agentd: limit 7168,
// agd_kernel chain SBX_AGD_CHAIN -> 7168 - SBX_AGD_CHAIN - 576 (sm_80: 1792).
// SBX_AGD_CHAIN: the budget for agd_kernel's chain (tests/stack_budget.py checks it), per architecture: sm_80 needs at
// most 4800 B; sm_103 (CUDA 13.1) 5008 B, with larger frames, so sm_100 and newer get 5120. Device code sees the value
// of the architecture it was compiled for; host code must ask the device (agentd.cu: g_agd_chain).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define SBX_AGD_CHAIN 5120
#else
#define SBX_AGD_CHAIN 4800
#endif
#define SBX_SH_STACK (7168 - SBX_AGD_CHAIN - 576)
// The default room when the host raised the stack limit (agentd: AGENTD_STACK > 7168 sets L - chain - 576); 0: SBX_SH_STACK.
#ifdef __CUDACC__
static __device__ uint32_t g_sbx_sh_room;
#endif
SBX_HD static SBX_NOINLINE uintptr_t sbx_sp() { volatile uint8_t c = 0; return (uintptr_t)&c + c; }
SBX_HD static inline bool sbx_stack_low(uintptr_t sp0, uint32_t room) {
#ifdef __CUDA_ARCH__
    uintptr_t sp = sbx_sp();
    return sp0 > sp && sp0 - sp > (room ? room : (g_sbx_sh_room ? g_sbx_sh_room : (uint32_t)SBX_SH_STACK));
#else
    (void)sp0; (void)room; return false;
#endif
}

// ------------------------------------------------------------------ sorting (heap sort of int indices)
template <typename Less>
SBX_HD static inline void sbx_sort(int *a, int n, Less less) {
    auto sift = [&](int i, int m) {
        for (;;) {
            int l = 2 * i + 1, best = i;
            if (l < m && less(a[best], a[l])) best = l;
            if (l + 1 < m && less(a[best], a[l + 1])) best = l + 1;
            if (best == i) return;
            int t = a[i]; a[i] = a[best]; a[best] = t; i = best;
        }
    };
    for (int i = n / 2 - 1; i >= 0; i--) sift(i, n);
    for (int m = n - 1; m > 0; m--) { int t = a[0]; a[0] = a[m]; a[m] = t; sift(0, m); }
}
SBX_HD static inline int sbx_cmp(const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    uint32_t m = na < nb ? na : nb;
    for (uint32_t i = 0; i < m; i++) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return na < nb ? -1 : na > nb ? 1 : 0;
}

// ------------------------------------------------------------------ glob
// Matching work. The star backtracking below is O(pattern x name) in the worst case ("*aaaa...b" against long
// names: ~10 s on one GPU thread for 100 names of 1000 bytes), and callers match one pattern against every file,
// so callers share a step counter (work): past SBX_MATCH_WORK steps matching fails and the caller declines.
#define SBX_MATCH_WORK (1ull << 24)
// Match one path segment (no '/') against a segment pattern: * ? [..] (with ! or ^ negation), escapes.
SBX_HD static inline bool sbx_fnmatch(const uint8_t *p, int np, const uint8_t *s, int ns, bool icase, uint64_t *work = 0) {
    int pi = 0, si = 0, star_p = -1, star_s = 0;
    while (si < ns) {
        if (work && ++*work > SBX_MATCH_WORK) return false;
        if (pi < np) {
            uint8_t c = p[pi];
            if (c == '*') { star_p = pi++; star_s = si; continue; }
            if (c == '?') { pi++; si++; continue; }
            if (c == '[') {
                int j = pi + 1; bool neg = false, ok = false;
                if (j < np && (p[j] == '!' || p[j] == '^')) { neg = true; j++; }
                bool first = true;
                uint8_t x = icase ? sbx_lower(s[si]) : s[si];
                while (j < np && (p[j] != ']' || first)) {
                    first = false;
                    uint8_t lo = p[j], hi = lo;
                    if (j + 2 < np && p[j + 1] == '-' && p[j + 2] != ']') { hi = p[j + 2]; j += 3; } else j++;
                    if (icase) { lo = sbx_lower(lo); hi = sbx_lower(hi); }
                    if (x >= lo && x <= hi) ok = true;
                }
                if (work) *work += (uint64_t)(j - pi);
                if (j < np && ok != neg) { pi = j + 1; si++; continue; }
            } else {
                if (c == '\\' && pi + 1 < np) c = p[++pi];
                if ((icase ? sbx_lower(c) == sbx_lower(s[si]) : c == s[si])) { pi++; si++; continue; }
            }
        }
        if (star_p >= 0) { pi = star_p + 1; si = ++star_s; continue; }
        return false;
    }
    while (pi < np && p[pi] == '*') pi++;
    return pi == np;
}

// Path glob: segments split on '/'; '**' matches any number of segments. Hidden segments (leading '.') only
// match a pattern segment that starts with '.' unless dot is set.
SBX_HD static inline bool sbx_globmatch(const uint8_t *p, int np, const uint8_t *s, int ns, bool dot, uint64_t *work = 0) {
    // iterative with one '**' backtrack point per level (enough for agent patterns)
    int pi = 0, si = 0, bp = -1, bs = 0;
    for (;;) {
        if (work && ++*work > SBX_MATCH_WORK) return false;
        if (pi >= np) {
            if (si >= ns) return true;
        } else {
            int pe = pi; while (pe < np && p[pe] != '/') pe++;
            if (pe - pi == 2 && p[pi] == '*' && p[pi + 1] == '*') {
                bp = pe < np ? pe + 1 : pe; bs = si;
                pi = bp;
                if (pi >= np) {    // trailing '**' matches the rest (no hidden segments unless dot)
                    if (dot) return true;
                    int k = si;
                    while (k < ns) { if (s[k] == '.' && (k == 0 || s[k - 1] == '/')) return false; k++; }
                    return true;
                }
                continue;
            }
            if (si < ns) {
                int se = si; while (se < ns && s[se] != '/') se++;
                bool hidden_ok = dot || s[si] != '.' || p[pi] == '.';
                if (hidden_ok && sbx_fnmatch(p + pi, pe - pi, s + si, se - si, false, work)) {
                    bool plast = pe >= np, slast = se >= ns;
                    if (plast && slast) return true;
                    if (!plast && !slast) { pi = pe + 1; si = se + 1; continue; }
                }
            }
        }
        // backtrack: '**' swallows one more segment
        if (bp < 0 || bs >= ns) return false;
        if (!dot && s[bs] == '.') return false;
        while (bs < ns && s[bs] != '/') bs++;
        if (bs >= ns) return false;
        bs++;
        pi = bp; si = bs;
    }
}

// Expand {a,b} alternatives and test each. Each nesting level takes 512 bytes of arena scratch, released when it
// returns. Expansion is exponential in the number of brace groups, so nesting depth and the number of expansions
// tried per match are bounded (time, GPU stack): past the budget the pattern does not match.
#define SBX_GLOB_MAXDEPTH 3      // each level is a GPU stack frame on top of the grep chain: 7 levels overflowed 6144 B
#define SBX_GLOB_BUDGET 1024
SBX_HD static bool sbx_glob_any(const uint8_t *p, int np, const uint8_t *s, int ns, bool dot, SbxArena *A, int depth = 0,
                                int *budget = 0, uint64_t *work = 0) {
    int local = SBX_GLOB_BUDGET;
    if (!budget) budget = &local;
    if (depth > SBX_GLOB_MAXDEPTH || --*budget < 0) { if (work) *work = SBX_MATCH_WORK + 1; return false; }   // too complex: caller declines
    int lb = -1, rb = -1;
    for (int i = 0; i < np; i++) { if (p[i] == '{' && lb < 0) lb = i; else if (p[i] == '}' && lb >= 0) { rb = i; break; } }
    if (lb < 0 || rb < 0) return sbx_globmatch(p, np, s, ns, dot, work);
    uint64_t mark = A->n;
    uint8_t *tmp = (uint8_t *)sbx_alloc(A, 512);
    if (!tmp) return false;
    bool hit = false;
    int a = lb + 1;
    for (int i = lb + 1; i <= rb && !hit; i++) {
        if (i == rb || p[i] == ',') {
            int t = 0;
            for (int k = 0; k < lb && t < 500; k++) tmp[t++] = p[k];
            for (int k = a; k < i && t < 500; k++) tmp[t++] = p[k];
            for (int k = rb + 1; k < np && t < 500; k++) tmp[t++] = p[k];
            hit = sbx_glob_any(tmp, t, s, ns, dot, A, depth + 1, budget, work);
            a = i + 1;
        }
    }
    A->n = mark;
    return hit;
}

// ------------------------------------------------------------------ tool helpers
struct SbxCtx {
    SbxVfs *V; SbxArena *A; SbxBuf *out;
    int32_t *re_scratch;                   // SBX_RE_SCRATCH
    SbxRe *re;                             // regex workspace (large: caller memory)
};

SBX_HD static inline void sb_abspath(SbxBuf *b, const SbxVfs *V, int idx) {
    sb_relpath(b, V->paths + V->ino[idx].path_off, V->ino[idx].path_len);
}

// Resolve a tool path argument (absolute /workspace/... or relative to the root) -> rel path in buf; -1 if
// it is not a workspace path.
SBX_HD static inline int sbx_tool_path(const uint8_t *arg, uint32_t n, uint8_t *rel) {
    return sbx_path_norm((const uint8_t *)"", 0, arg, n, rel);
}

// read: opencode format with "N: " line numbers, 2000-line default limit, 2000-char line cap.
SBX_HD static SBX_NOINLINE int sbx_tool_read(SbxCtx *C, const uint8_t *path, uint32_t np, int offset, int limit) {
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    SbxBuf *o = C->out;
    int r = sbx_tool_path(path, np, rel);
    int idx = r < 0 ? -1 : sbx_vfs_lookup(C->V, rel, (uint32_t)r);
    if (idx < 0) { sb_s(o, "File not found: "); sb_put(o, path, np); return 1; }
    const SbxInode &I = C->V->ino[idx];
    if (limit <= 0) limit = 2000;
    if (offset <= 0) offset = 1;
    sb_s(o, "<path>"); sb_abspath(o, C->V, idx); sb_s(o, "</path>\n");
    if (I.flags & SBX_I_DIR) {
        sb_s(o, "<type>directory</type>\n<entries>\n");
        int cnt = 0;
        for (uint32_t ce = sbx_vfs_child_head(C->V, rel, (uint32_t)r); ce && ce <= C->V->n_ino; ce = C->V->ino[ce - 1].next_sib) {
            const SbxInode &J = C->V->ino[ce - 1];
            if ((J.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
            const uint8_t *pp = C->V->paths + J.path_off;
            uint32_t s = r ? r + 1 : 0;
            sb_put(o, pp + s, J.path_len - s);
            if (J.flags & SBX_I_DIR) sb_c(o, '/');
            sb_c(o, '\n'); cnt++;
        }
        sb_s(o, "</entries>");
        return 0;
    }
    const uint8_t *d = sbx_vfs_data(C->V, idx);
    uint32_t n = I.size;
    int total = 0;
    for (uint32_t i = 0; i < n; i++) if (d[i] == '\n') total++;
    if (n && d[n - 1] != '\n') total++;
    sb_s(o, "<type>file</type>\n<content>\n");
    int line = 1; uint32_t i = 0, shown_last = 0;
    while (i < n && (int64_t)line < (int64_t)offset + limit) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        if (line >= offset) {
            sb_u(o, (uint64_t)line); sb_s(o, ": ");
            uint32_t L = e - i;
            if (L > 2000) { sb_put(o, d + i, 2000); sb_s(o, "..."); } else sb_put(o, d + i, L);
            sb_c(o, '\n');
            shown_last = (uint32_t)line;
        }
        line++; i = e + 1;
    }
    if (total == 0) {
        // empty file: opencode still prints the footer
    }
    if ((int)shown_last < total) {
        sb_s(o, "\n(Showing lines "); sb_u(o, (uint64_t)offset); sb_c(o, '-'); sb_u(o, shown_last);
        sb_s(o, " of "); sb_u(o, (uint64_t)total); sb_s(o, ". Use offset="); sb_u(o, shown_last + 1);
        sb_s(o, " to continue.)\n</content>");
    } else {
        sb_s(o, "\n(End of file - total "); sb_u(o, (uint64_t)total); sb_s(o, " lines)\n</content>");
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int sbx_tool_write(SbxCtx *C, const uint8_t *path, uint32_t np, const uint8_t *d, uint32_t n) {
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    int r = sbx_tool_path(path, np, rel);
    if (r <= 0) { sb_s(C->out, "Error: path is outside the workspace: "); sb_put(C->out, path, np); return 1; }
    int idx = sbx_vfs_write(C->V, rel, (uint32_t)r, d, n);
    if (idx == -2) { sb_s(C->out, "Error: cannot write a file at a directory path: "); sb_put(C->out, path, np); return 1; }
    if (idx < 0) { sb_s(C->out, "Error: workspace is full"); return 1; }
    sb_s(C->out, "Wrote file successfully.");
    return 0;
}

// count occurrences of needle in hay (non-overlapping), first position in *first
SBX_HD static inline int sbx_count(const uint8_t *h, uint32_t nh, const uint8_t *nd, uint32_t nn, uint32_t *first) {
    if (nn == 0 || nn > nh) return 0;
    int c = 0;
    for (uint32_t i = 0; i + nn <= nh;) {
        uint32_t k = 0; while (k < nn && h[i + k] == nd[k]) k++;
        if (k == nn) { if (!c) *first = i; c++; i += nn; } else i++;
    }
    return c;
}

SBX_HD static SBX_NOINLINE int sbx_tool_edit(SbxCtx *C, const uint8_t *path, uint32_t np, const uint8_t *old, uint32_t no,
                                       const uint8_t *nw, uint32_t nn, bool all) {
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    SbxBuf *o = C->out;
    if (sbx_eq(old, no, nw, nn)) { sb_s(o, "No changes to apply: oldString and newString are identical."); return 1; }
    int r = sbx_tool_path(path, np, rel);
    int idx = r < 0 ? -1 : sbx_vfs_lookup(C->V, rel, (uint32_t)r);
    if (no == 0) {   // empty oldString: create / overwrite the file with newString (opencode semantics)
        if (r <= 0) { sb_s(o, "Error: path is outside the workspace"); return 1; }
        if (sbx_vfs_write(C->V, rel, (uint32_t)r, nw, nn) < 0) { sb_s(o, "Error: workspace is full"); return 1; }
        sb_s(o, "Edit applied successfully."); return 0;
    }
    if (idx < 0 || (C->V->ino[idx].flags & SBX_I_DIR)) { sb_s(o, "File "); sb_put(o, path, np); sb_s(o, " not found"); return 1; }
    const uint8_t *d = sbx_vfs_data(C->V, idx);
    uint32_t n = C->V->ino[idx].size, first = 0;
    int cnt = sbx_count(d, n, old, no, &first);
    if (cnt == 0) {
        sb_s(o, "Could not find oldString in the file. It must match exactly, including whitespace, indentation, and line endings.");
        return 1;
    }
    if (cnt > 1 && !all) {
        sb_s(o, "Found multiple matches for oldString. Provide more surrounding lines in oldString to identify the correct match.");
        return 1;
    }
    uint64_t newlen = (uint64_t)n + (uint64_t)(all ? cnt : 1) * nn - (uint64_t)(all ? cnt : 1) * no;
    uint8_t *buf = (uint8_t *)sbx_alloc(C->A, newlen + 1);
    if (!buf) { sb_s(o, "Error: out of memory"); return 1; }
    uint32_t w = 0;
    for (uint32_t i = 0; i < n;) {
        bool hit = false;
        if (i + no <= n && (all || i == first)) { uint32_t k = 0; while (k < no && d[i + k] == old[k]) k++; hit = k == no; }
        if (hit) { for (uint32_t k = 0; k < nn; k++) buf[w++] = nw[k]; i += no; }
        else buf[w++] = d[i++];
    }
    if (sbx_vfs_write(C->V, rel, (uint32_t)r, buf, w) < 0) { sb_s(o, "Error: workspace is full"); return 1; }
    sb_s(o, "Edit applied successfully.");
    return 0;
}

// Candidate files under `dir` (rel) whose path relative to dir matches the glob, newest first.
SBX_HD static inline int sbx_collect(SbxCtx *C, const uint8_t *dir, uint32_t nd, const uint8_t *pat, uint32_t npat,
                                     int *idx, int cap, bool files_only) {
    SbxVfs *V = C->V;
    int m = 0;
    bool has_slash = false;
    uint64_t work = 0;
    for (uint32_t k = 0; k < npat; k++) if (pat[k] == '/') has_slash = true;
    for (uint32_t k = 0; k < V->n_ino && m < cap; k++) {
        if (work > SBX_MATCH_WORK) return -1;
        if (!sbx_vfs_under(V, (int)k, dir, nd, false)) continue;
        const SbxInode &I = V->ino[k];
        if (files_only && (I.flags & SBX_I_DIR)) continue;
        const uint8_t *p = V->paths + I.path_off;
        uint32_t s = nd ? nd + 1 : 0;
        // never list VCS internals (ripgrep skips .git)
        if (I.path_len - s >= 4 && p[s] == '.' && p[s + 1] == 'g' && p[s + 2] == 'i' && p[s + 3] == 't' &&
            (I.path_len - s == 4 || p[s + 4] == '/')) continue;
        if (npat) {
            if (has_slash) { if (!sbx_glob_any(pat, (int)npat, p + s, (int)(I.path_len - s), true, C->A, 0, 0, &work)) continue; }
            else {   // no '/': match the basename at any depth (gitignore/ripgrep semantics)
                uint32_t b = I.path_len; while (b > s && p[b - 1] != '/') b--;
                if (!sbx_glob_any(pat, (int)npat, p + b, (int)(I.path_len - b), true, C->A, 0, 0, &work)) continue;
            }
        }
        idx[m++] = (int)k;
    }
    if (work > SBX_MATCH_WORK) return -1;
    // ascending under `less` with less = "newer": newest first (ties: older inode first)
    sbx_sort(idx, m, [&](int a, int b) {
        return V->ino[a].mtime != V->ino[b].mtime ? V->ino[a].mtime > V->ino[b].mtime : a < b;
    });
    return m;
}

SBX_HD static SBX_NOINLINE int sbx_tool_glob(SbxCtx *C, const uint8_t *pat, uint32_t npat, const uint8_t *path, uint32_t npath) {
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    int r = npath ? sbx_tool_path(path, npath, rel) : 0;
    if (r < 0) { sb_s(C->out, "Error: path is outside the workspace"); return 1; }
    int *idx = (int *)sbx_alloc(C->A, 4ull * (C->V->n_ino + 1));
    if (!idx) { sb_s(C->out, "Error: out of memory"); return 1; }
    int m = sbx_collect(C, rel, (uint32_t)r, pat, npat, idx, (int)C->V->n_ino, true);
    if (m < 0) { sb_s(C->out, "Error: this glob pattern is too expensive for the GPU sandbox. Use a simpler pattern or a more specific path."); return 1; }
    if (m == 0) { sb_s(C->out, "No files found"); return 0; }
    int show = m < 100 ? m : 100;
    for (int k = 0; k < show; k++) { if (k) sb_c(C->out, '\n'); sb_abspath(C->out, C->V, idx[k]); }
    if (m > 100) sb_s(C->out, "\n\n(Results are truncated: showing first 100 results. Consider using a more specific path or pattern.)");
    return 0;
}

SBX_HD static SBX_NOINLINE int sbx_tool_grep(SbxCtx *C, const uint8_t *pat, uint32_t npat, const uint8_t *path, uint32_t npath,
                                       const uint8_t *inc, uint32_t ninc) {
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    SbxBuf *o = C->out;
    int r = npath ? sbx_tool_path(path, npath, rel) : 0;
    if (r < 0) { sb_s(o, "Error: path is outside the workspace"); return 1; }
    if (!sbx_re_compile(C->re, pat, (int)npat, true, false, false, false)) { sb_s(o, "Error: invalid regex"); return 1; }
    int *idx = (int *)sbx_alloc(C->A, 4ull * (C->V->n_ino + 1));
    if (!idx) { sb_s(o, "Error: out of memory"); return 1; }
    // a single file path?
    int single = r > 0 ? sbx_vfs_lookup(C->V, rel, (uint32_t)r) : -1;
    int m;
    if (single >= 0 && !(C->V->ino[single].flags & SBX_I_DIR)) { idx[0] = single; m = 1; }
    else {
        m = sbx_collect(C, rel, (uint32_t)r, inc, ninc, idx, (int)C->V->n_ino, true);
        if (m < 0) { sb_s(o, "Error: this include pattern is too expensive for the GPU sandbox. Use a simpler pattern or a more specific path."); return 1; }
    }
    // pass 1: count matching lines
    int total = 0;
    for (int f = 0; f < m; f++) {
        const uint8_t *d = sbx_vfs_data(C->V, idx[f]);
        uint32_t n = C->V->ino[idx[f]].size;
        for (uint32_t i = 0; i < n;) {
            uint32_t e = i; while (e < n && d[e] != '\n') e++;
            int ms, me;
            if (sbx_re_search(C->re, d + i, (int)(e - i), 0, &ms, &me, C->re_scratch)) total++;
            i = e + 1;
        }
    }
    if (C->re->over) {
        sb_s(o, "Error: this search is too large for the GPU sandbox (pattern x data). Use a more specific pattern, path or include.");
        return 1;
    }
    C->re->steps = 0;      // pass 2 repeats (part of) pass 1's searches: within the same budget
    if (total == 0) { sb_s(o, "No files found"); return 0; }
    sb_s(o, "Found "); sb_u(o, (uint64_t)total); sb_s(o, " matches");
    if (total > 100) sb_s(o, " (showing first 100)");
    int shown = 0;
    for (int f = 0; f < m && shown < 100; f++) {
        const uint8_t *d = sbx_vfs_data(C->V, idx[f]);
        uint32_t n = C->V->ino[idx[f]].size;
        bool header = false;
        int lineno = 1;
        for (uint32_t i = 0; i < n && shown < 100;) {
            uint32_t e = i; while (e < n && d[e] != '\n') e++;
            int ms, me;
            if (sbx_re_search(C->re, d + i, (int)(e - i), 0, &ms, &me, C->re_scratch)) {
                if (!header) { sb_c(o, '\n'); sb_abspath(o, C->V, idx[f]); sb_c(o, ':'); header = true; }
                sb_s(o, "\n  Line "); sb_u(o, (uint64_t)lineno); sb_s(o, ": ");
                uint32_t L = e - i; if (L > 2000) L = 2000;
                sb_put(o, d + i, L);
                sb_c(o, '\n');          // ripgrep's line text keeps its newline
                shown++;
            }
            lineno++; i = e + 1;
        }
        if (header) sb_c(o, '\n');
    }
    if (total > 100) {
        sb_s(o, "\n(Results truncated: showing 100 of "); sb_u(o, (uint64_t)total); sb_s(o, " matches (");
        sb_u(o, (uint64_t)(total - 100)); sb_s(o, " hidden). Consider using a more specific path or pattern.)");
    }
    return 0;
}

// list: a tree of the directory (2-space indent per level, directories with '/').
SBX_HD static SBX_NOINLINE int sbx_tool_list(SbxCtx *C, const uint8_t *path, uint32_t npath) {
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    int r = npath ? sbx_tool_path(path, npath, rel) : 0;
    if (r < 0) { sb_s(C->out, "Error: path is outside the workspace"); return 1; }
    SbxVfs *V = C->V;
    int *idx = (int *)sbx_alloc(C->A, 4ull * (V->n_ino + 1));
    if (!idx) return 1;
    int m = 0;
    for (uint32_t k = 0; k < V->n_ino; k++) if (sbx_vfs_under(V, (int)k, rel, (uint32_t)r, false)) idx[m++] = (int)k;
    sbx_sort(idx, m, [&](int a, int b) {
        return sbx_cmp(V->paths + V->ino[a].path_off, V->ino[a].path_len, V->paths + V->ino[b].path_off, V->ino[b].path_len) < 0;
    });
    sb_relpath(C->out, rel, (uint32_t)r);
    sb_s(C->out, "/\n");
    uint32_t base = r ? r + 1 : 0;
    for (int k = 0; k < m && k < 1000; k++) {
        const SbxInode &I = V->ino[idx[k]];
        const uint8_t *p = V->paths + I.path_off;
        int depth = 1; uint32_t b = base;
        for (uint32_t q = base; q < I.path_len; q++) if (p[q] == '/') { depth++; b = q + 1; }
        for (int d = 0; d < depth; d++) sb_s(C->out, "  ");
        sb_put(C->out, p + b, I.path_len - b);
        if (I.flags & SBX_I_DIR) sb_c(C->out, '/');
        sb_c(C->out, '\n');
    }
    return 0;
}

// JSON re-indent (JSON.stringify(x, null, 2)) for todowrite: tokens are copied verbatim, whitespace rebuilt.
SBX_HD static inline int sbx_json_pretty(SbxBuf *o, const uint8_t *s, uint32_t n) {
    int depth = 0;
    bool fresh = false;   // just opened a container: an immediate close prints "[]"/"{}"
    for (uint32_t i = 0; i < n && !o->trunc;) {     // (once the output is full, deep nesting would only burn time on indents)
        uint8_t c = s[i];
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') { i++; continue; }
        if (c == '{' || c == '[') {
            uint32_t j = i + 1; while (j < n && (s[j] == ' ' || s[j] == '\n' || s[j] == '\t' || s[j] == '\r')) j++;
            if (j < n && (s[j] == '}' || s[j] == ']')) { sb_c(o, (char)c); sb_c(o, (char)s[j]); i = j + 1; fresh = false; continue; }
            sb_c(o, (char)c); depth++; sb_c(o, '\n'); for (int d = 0; d < depth; d++) sb_s(o, "  ");
            i++; fresh = true; continue;
        }
        if (c == '}' || c == ']') {
            depth--; sb_c(o, '\n'); for (int d = 0; d < depth; d++) sb_s(o, "  "); sb_c(o, (char)c); i++; continue;
        }
        if (c == ',') { sb_c(o, ','); sb_c(o, '\n'); for (int d = 0; d < depth; d++) sb_s(o, "  "); i++; continue; }
        if (c == ':') { sb_s(o, ": "); i++; continue; }
        if (c == '"') {
            uint32_t j = i + 1;
            while (j < n && s[j] != '"') { if (s[j] == '\\') j++; j++; }
            uint32_t e = j < n ? j + 1 : n;        // an unterminated string ends at the input's end
            sb_put(o, s + i, e - i); i = e; continue;
        }
        uint32_t j = i;
        while (j < n && s[j] != ',' && s[j] != '}' && s[j] != ']' && s[j] != ' ' && s[j] != '\n' && s[j] != '\t' && s[j] != '\r') j++;
        sb_put(o, s + i, j - i); i = j;
        (void)fresh;
    }
    return 0;
}
