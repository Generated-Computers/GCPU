// sbx_re.h - regular expressions for grep/sed/find on the GPU workspace (host- and device-compilable).
//
// Parse -> AST -> Pike VM program. Matching is a Thompson/Pike simulation (no backtracking), so time is
// O(len * program) whatever the pattern: an agent cannot stall the GPU with a pathological regex.
// Syntax: ERE / Rust-regex subset: literals, ., [] classes (ranges, negation, [:posix:], escapes), \d\w\s and
// negations, \b \B, ^ $, ( ), (?: ), (?i), |, * + ? {n} {n,} {n,m} (and lazy forms).
// BRE mode (plain grep / sed without -E): \( \) \| \+ \? \{ \} are operators and the bare characters literal.
// Matching is per line and byte-wise (. and classes match one byte).
#pragma once
#include <stdint.h>
#include "sbx_vfs.h"

#define SBX_RE_MAXN 384     // AST nodes
#define SBX_RE_MAXI 768     // program instructions
#define SBX_RE_MAXC 48      // character classes
#define SBX_RE_MAXDEPTH 10  // nesting of groups / repetitions: parser and code generator recurse (GPU stack)
#define SBX_RE_MAXWORK 32768   // AST nodes visited by the code generator (empty bodies repeated {255}{255}... emit nothing)
// Matching budget of one compiled pattern, in VM thread steps (Pike) or byte compares (literal). One search is linear,
// but callers that collect every match of a line (grep -o, sed s///g) restart it per match: quadratic in the line.
// Past the budget searches fail and R->over is set; callers then decline (the jail answers) or report an error.
#define SBX_RE_STEPS (1ull << 23)

enum { RN_LIT, RN_ANY, RN_CLS, RN_CAT, RN_ALT, RN_REP, RN_BOL, RN_EOL, RN_WB, RN_NWB, RN_EMPTY, RN_GROUP, RN_BOW, RN_EOW };
enum { RI_CHAR, RI_ANY, RI_CLS, RI_SPLIT, RI_JMP, RI_MATCH, RI_BOL, RI_EOL, RI_WB, RI_NWB, RI_SAVE, RI_BOW, RI_EOW };   // SAVE: capture slot x (sed)

struct SbxReNode { uint8_t kind; uint8_t lazy; int16_t a, b; int16_t min, max; int32_t c; };  // CAT/ALT: a, b
struct SbxReInst { uint8_t op; uint8_t pad[3]; int32_t x, y; };
struct SbxRe {
    SbxReNode node[SBX_RE_MAXN]; int nn;
    SbxReInst prog[SBX_RE_MAXI]; int ni;
    uint32_t cls[SBX_RE_MAXC][8]; int nc;
    int16_t gstack[SBX_RE_MAXN]; int gtop;   // explicit stack for code generation (CAT chains)
    int depth, work;                         // recursion depth, code-generation steps (both bounded)
    uint64_t steps; bool over;               // matching work so far (SBX_RE_STEPS)
    int root; bool icase, bre, posix, err;   // posix: '\\' is literal inside [] (grep/sed), else Rust/PCRE
    bool dotall;                             // '.' also matches '\n' (awk)
    bool caps; int ngroups;                  // capturing groups compiled to RI_SAVE (sed \1..\9; sbx_re_caps)
    // literal fast path: the whole pattern is a plain string
    uint8_t lit[256]; int nlit; bool is_lit;
    // parser state
    const uint8_t *p; int n, i;
};

SBX_HD static inline uint8_t sbx_lower(uint8_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }
SBX_HD static inline bool sbx_isword(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
}
SBX_HD static inline void sbx_bit(uint32_t *b, int c) { b[c >> 5] |= 1u << (c & 31); }

SBX_HD static inline int re_node(SbxRe *R, int kind, int a = -1, int b = -1, int c = 0) {
    if (R->nn >= SBX_RE_MAXN) { R->err = true; return 0; }
    SbxReNode *N = &R->node[R->nn];
    N->kind = (uint8_t)kind; N->lazy = 0; N->a = (int16_t)a; N->b = (int16_t)b; N->c = c; N->min = N->max = 0;
    return R->nn++;
}
SBX_HD static inline int re_newcls(SbxRe *R) {
    if (R->nc >= SBX_RE_MAXC) { R->err = true; return 0; }
    for (int k = 0; k < 8; k++) R->cls[R->nc][k] = 0;
    return R->nc++;
}
SBX_HD static inline void re_cls_escape(uint32_t *b, uint8_t e) {
    for (int c = 0; c < 256; c++) {
        bool in = false;
        if (e == 'd' || e == 'D') in = c >= '0' && c <= '9';
        else if (e == 'w' || e == 'W') in = sbx_isword((uint8_t)c) && c < 0x80;
        else if (e == 's' || e == 'S') in = c == ' ' || (c >= 9 && c <= 13);
        if (e == 'D' || e == 'W' || e == 'S') in = !in;
        if (in) sbx_bit(b, c);
    }
}
SBX_HD static inline bool re_posix(uint32_t *b, const uint8_t *p, int n) {
    for (int c = 0; c < 128; c++) {
        bool in;
        if (sbx_eqs(p, n, "alpha")) in = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        else if (sbx_eqs(p, n, "digit")) in = c >= '0' && c <= '9';
        else if (sbx_eqs(p, n, "alnum")) in = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        else if (sbx_eqs(p, n, "space")) in = c == ' ' || (c >= 9 && c <= 13);
        else if (sbx_eqs(p, n, "upper")) in = c >= 'A' && c <= 'Z';
        else if (sbx_eqs(p, n, "lower")) in = c >= 'a' && c <= 'z';
        else if (sbx_eqs(p, n, "xdigit")) in = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        else if (sbx_eqs(p, n, "punct")) in = c > 32 && c < 127 && !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'));
        else if (sbx_eqs(p, n, "blank")) in = c == ' ' || c == '\t';
        else if (sbx_eqs(p, n, "print")) in = c >= 32 && c < 127;
        else if (sbx_eqs(p, n, "graph")) in = c > 32 && c < 127;
        else if (sbx_eqs(p, n, "cntrl")) in = c < 32 || c == 127;
        else return false;
        if (in) sbx_bit(b, c);
    }
    return true;
}

SBX_HD static int re_alt(SbxRe *R);

SBX_HD static inline int re_class(SbxRe *R) {   // after '['
    int k = re_newcls(R);
    uint32_t *b = R->cls[k];
    bool neg = false, first = true;
    int close_at = -2;     // the first ":]" at or after the last scan start (-1: none): rescanning is quadratic
    if (R->i < R->n && R->p[R->i] == '^') { neg = true; R->i++; }
    while (R->i < R->n) {
        uint8_t c = R->p[R->i];
        if (c == ']' && !first) { R->i++; break; }
        first = false;
        if (c == '[' && R->i + 1 < R->n && R->p[R->i + 1] == ':') {
            int s = R->i + 2, e = s;
            if (close_at == -2 || (close_at >= 0 && close_at < s)) {
                while (e + 1 < R->n && !(R->p[e] == ':' && R->p[e + 1] == ']')) e++;
                close_at = e + 1 < R->n ? e : -1;
            }
            e = close_at;
            if (e >= 0 && re_posix(b, R->p + s, e - s)) { R->i = e + 2; continue; }
        }
        int lo;
        if (c == '\\' && R->i + 1 < R->n && !R->posix) {
            uint8_t e = R->p[R->i + 1];
            R->i += 2;
            if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') { re_cls_escape(b, e); continue; }
            lo = e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e;
        } else { lo = c; R->i++; }
        int hi = lo;
        if (R->i + 1 < R->n && R->p[R->i] == '-' && R->p[R->i + 1] != ']') {
            hi = R->p[R->i + 1]; R->i += 2;
            if (hi == '\\' && R->i < R->n) hi = R->p[R->i++];
        }
        for (int x = lo; x <= hi && x < 256; x++) {
            sbx_bit(b, x);
            if (R->icase) { sbx_bit(b, sbx_lower((uint8_t)x)); if (x >= 'a' && x <= 'z') sbx_bit(b, x - 32); }
        }
    }
    if (neg) for (int w = 0; w < 8; w++) b[w] = ~b[w];
    return re_node(R, RN_CLS, -1, -1, k);
}

// is the character at i (in this mode) the operator op? BRE: "\op" for ( ) | + ? { }
SBX_HD static inline int re_op(const SbxRe *R, int i, char op) {
    if (i >= R->n) return 0;
    bool special = op == '(' || op == ')' || op == '|' || op == '+' || op == '?' || op == '{' || op == '}';
    if (R->bre && special) return (R->p[i] == '\\' && i + 1 < R->n && R->p[i + 1] == op) ? 2 : 0;
    return R->p[i] == op ? 1 : 0;
}

SBX_HD static inline int re_atom(SbxRe *R) {
    int k;
    if ((k = re_op(R, R->i, '('))) {
        R->i += k;
        bool cap = R->caps;
        if (!R->bre && R->i + 1 < R->n && R->p[R->i] == '?') {
            cap = false;
            if (R->p[R->i + 1] == ':') R->i += 2;
            else if (R->p[R->i + 1] == 'i') {        // (?i) or (?i:...)
                R->icase = true; R->i += 2;
                if (R->i < R->n && R->p[R->i] == ')') { R->i++; return re_node(R, RN_EMPTY); }
                if (R->i < R->n && R->p[R->i] == ':') R->i++;
            }
            else { R->err = true; return 0; }       // (?= (?! (?<= (?P<..>: not compiled (the caller declines)
        }
        if (++R->depth > SBX_RE_MAXDEPTH) { R->err = true; return 0; }
        const int gi = cap ? ++R->ngroups : 0;
        int a = re_alt(R);
        R->depth--;
        if ((k = re_op(R, R->i, ')'))) R->i += k; else R->err = true;
        if (cap) a = re_node(R, RN_GROUP, a, -1, gi);
        return a;
    }
    uint8_t c = R->p[R->i];
    if (c == '.') { R->i++; return re_node(R, RN_ANY); }
    if (c == '[') { R->i++; return re_class(R); }
    if (c == '^') { R->i++; return re_node(R, RN_BOL); }
    if (c == '$') { R->i++; return re_node(R, RN_EOL); }
    if (c == '\\' && R->i + 1 < R->n) {
        uint8_t e = R->p[R->i + 1];
        R->i += 2;
        if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
            int q = re_newcls(R); re_cls_escape(R->cls[q], e); return re_node(R, RN_CLS, -1, -1, q);
        }
        if (e == 'b') return re_node(R, RN_WB);
        if (e == 'B') return re_node(R, RN_NWB);
        if (e == '<') return re_node(R, RN_BOW);   // GNU: start / end of a word
        if (e == '>') return re_node(R, RN_EOW);
        if (e == 'n') return re_node(R, RN_LIT, -1, -1, '\n');
        if (e == 't') return re_node(R, RN_LIT, -1, -1, '\t');
        if (e == 'r') return re_node(R, RN_LIT, -1, -1, '\r');
        return re_node(R, RN_LIT, -1, -1, e);
    }
    R->i++;
    return re_node(R, RN_LIT, -1, -1, c);
}

SBX_HD static inline int re_postfix(SbxRe *R) {
    int a = re_atom(R);
    for (;;) {
        int k, mn, mx;
        if (R->i < R->n && R->p[R->i] == '*') { R->i++; mn = 0; mx = -1; }
        else if ((k = re_op(R, R->i, '+'))) { R->i += k; mn = 1; mx = -1; }
        else if ((k = re_op(R, R->i, '?'))) { R->i += k; mn = 0; mx = 1; }
        else if ((k = re_op(R, R->i, '{'))) {
            int j = R->i + k, v = 0, w = -1; bool dig = false;
            while (j < R->n && R->p[j] >= '0' && R->p[j] <= '9') { v = v > 9999 ? v : v * 10 + (R->p[j] - '0'); j++; dig = true; }
            if (!dig) break;                                   // a literal '{'
            if (j < R->n && R->p[j] == ',') {
                j++; w = -1; bool d2 = false; int t = 0;
                while (j < R->n && R->p[j] >= '0' && R->p[j] <= '9') { t = t > 9999 ? t : t * 10 + (R->p[j] - '0'); j++; d2 = true; }
                if (d2) w = t;
            } else w = v;
            int kc = re_op(R, j, '}');
            if (!kc) break;
            R->i = j + kc; mn = v; mx = w;
            if (mn > 255 || mx > 255) { R->err = true; return a; }
        } else break;
        bool lazy = false;
        if (!R->bre && R->i < R->n && R->p[R->i] == '?') { R->i++; lazy = true; }
        int r = re_node(R, RN_REP, a);
        R->node[r].min = (int16_t)mn; R->node[r].max = (int16_t)mx; R->node[r].lazy = lazy;
        a = r;
    }
    return a;
}

SBX_HD static inline int re_cat(SbxRe *R) {
    int a = -1;
    while (R->i < R->n && !re_op(R, R->i, '|') && !re_op(R, R->i, ')')) {
        int b = re_postfix(R);
        if (R->err) return 0;
        a = a < 0 ? b : re_node(R, RN_CAT, a, b);
    }
    return a < 0 ? re_node(R, RN_EMPTY) : a;
}

SBX_HD static int re_alt(SbxRe *R) {
    int a = re_cat(R), k;
    while ((k = re_op(R, R->i, '|'))) {
        R->i += k;
        int b = re_cat(R);
        a = re_node(R, RN_ALT, a, b);
    }
    return a;
}

SBX_HD static inline int re_emit(SbxRe *R, int op, int x = 0, int y = 0) {
    if (R->ni >= SBX_RE_MAXI) { R->err = true; return 0; }
    SbxReInst *I = &R->prog[R->ni];
    I->op = (uint8_t)op; I->x = x; I->y = y;
    return R->ni++;
}

// Code generation (counted repetition re-emits the sub-program). Concatenation chains (left-nested by the
// parser) are walked with an explicit stack in R, so recursion depth is only the group/alternation nesting;
// no large locals (GPU stack frames stay small).
SBX_HD static void re_gen(SbxRe *R, int nd) {
    if (R->err) return;
    if (++R->depth > SBX_RE_MAXDEPTH) { R->err = true; return; }
    // descend the left spine of a CAT chain, remembering right children
    int base = R->gtop;
    while (R->node[nd].kind == RN_CAT) {
        if (R->gtop >= SBX_RE_MAXN) { R->err = true; return; }
        R->gstack[R->gtop++] = R->node[nd].b;
        nd = R->node[nd].a;
    }
    for (;;) {
        const SbxReNode N = R->node[nd];
        if (++R->work > SBX_RE_MAXWORK) { R->err = true; return; }
        switch (N.kind) {
        case RN_LIT: re_emit(R, RI_CHAR, R->icase ? sbx_lower((uint8_t)N.c) : N.c); break;
        case RN_ANY: re_emit(R, RI_ANY); break;
        case RN_CLS: re_emit(R, RI_CLS, N.c); break;
        case RN_BOL: re_emit(R, RI_BOL); break;
        case RN_EOL: re_emit(R, RI_EOL); break;
        case RN_WB: re_emit(R, RI_WB); break;
        case RN_NWB: re_emit(R, RI_NWB); break;
        case RN_BOW: re_emit(R, RI_BOW); break;
        case RN_EOW: re_emit(R, RI_EOW); break;
        case RN_EMPTY: break;
        case RN_CAT: re_gen(R, nd); break;      // a CAT as a right child: its own chain
        case RN_GROUP: re_emit(R, RI_SAVE, 2 * N.c); re_gen(R, N.a); re_emit(R, RI_SAVE, 2 * N.c + 1); break;
        case RN_ALT: {
            // a|b|c is parsed left-nested: walk the left spine (alternatives in priority order) iteratively,
            // so recursion depth does not grow with the number of alternatives
            int abase = R->gtop, cur = nd;
            while (R->node[cur].kind == RN_ALT) {
                if (R->gtop >= SBX_RE_MAXN) { R->err = true; return; }
                R->gstack[R->gtop++] = R->node[cur].b;
                cur = R->node[cur].a;
            }
            int jholes = -1;                         // JMPs to the end, chained through .x
            for (;;) {
                bool last = R->gtop == abase;
                int sp = -1;
                if (!last) { sp = re_emit(R, RI_SPLIT); R->prog[sp].x = R->ni; }
                re_gen(R, cur);
                if (last || R->err) break;
                int jm = re_emit(R, RI_JMP);
                R->prog[jm].x = jholes; jholes = jm;
                R->prog[sp].y = R->ni;
                cur = R->gstack[--R->gtop];
            }
            R->gtop = abase;
            if (R->err) break;
            while (jholes >= 0) { int nx = R->prog[jholes].x; R->prog[jholes].x = R->ni; jholes = nx; }
            break;
        }
        case RN_REP: {
            for (int k = 0; k < N.min; k++) re_gen(R, N.a);
            // SPLIT x = preferred branch: the body when greedy, the exit when lazy
            if (N.max < 0) {                     // x*
                int sp = re_emit(R, RI_SPLIT);
                int body = R->ni; re_gen(R, N.a);
                re_emit(R, RI_JMP, sp);
                int ex = R->ni;
                R->prog[sp].x = N.lazy ? ex : body; R->prog[sp].y = N.lazy ? body : ex;
            } else {
                // optional copies; their exits are chained through .y (-1 terminates) and patched at the end
                int chain = -1;
                for (int k = N.min; k < N.max && !R->err; k++) {
                    int sp = re_emit(R, RI_SPLIT);
                    R->prog[sp].x = R->ni; R->prog[sp].y = chain; chain = sp;
                    re_gen(R, N.a);
                }
                int ex = R->ni;
                if (R->err) break;
                while (chain >= 0) {
                    int nx = R->prog[chain].y, body = R->prog[chain].x;
                    R->prog[chain].x = N.lazy ? ex : body; R->prog[chain].y = N.lazy ? body : ex;
                    chain = nx;
                }
            }
            break;
        }
        }
        if (R->err || R->gtop == base) break;
        nd = R->gstack[--R->gtop];
        // a right child that is itself a CAT chain: descend its spine too
        while (R->node[nd].kind == RN_CAT) {
            if (R->gtop >= SBX_RE_MAXN) { R->err = true; return; }
            R->gstack[R->gtop++] = R->node[nd].b;
            nd = R->node[nd].a;
        }
    }
    R->gtop = base;
    R->depth--;
}

// Compile. extended: ERE/Rust (else BRE); icase; fixed: literal string; posix: POSIX bracket escapes (shell
// grep/sed) instead of Rust's (the opencode grep tool runs ripgrep).
SBX_HD static inline bool sbx_re_compile(SbxRe *R, const uint8_t *p, int n, bool extended, bool icase, bool fixed,
                                         bool posix = false, bool caps = false) {
    R->caps = caps; R->ngroups = 0;
    R->nn = R->ni = R->nc = 0; R->err = false; R->icase = icase; R->bre = !extended; R->posix = posix || !extended; R->dotall = false;
    R->gtop = 0; R->depth = 0; R->work = 0; R->steps = 0; R->over = false;
    R->p = p; R->n = n; R->i = 0;
    // literal fast path
    bool lit = fixed;
    if (!fixed) {
        lit = true;
        for (int k = 0; k < n; k++) {
            uint8_t c = p[k];
            if (c == '.' || c == '[' || c == '*' || c == '^' || c == '$' || c == '\\' ||
                (extended && (c == '(' || c == ')' || c == '|' || c == '+' || c == '?' || c == '{'))) { lit = false; break; }
        }
    }
    if (lit && n <= 256) {
        R->is_lit = true; R->nlit = n;
        for (int k = 0; k < n; k++) R->lit[k] = icase ? sbx_lower(p[k]) : p[k];
        return true;
    }
    R->is_lit = false;
    if (fixed) return false;
    R->root = re_alt(R);
    if (R->i < R->n) R->err = true;          // unbalanced ')'
    if (R->err) return false;
    re_gen(R, R->root);
    re_emit(R, RI_MATCH);
    return !R->err;
}

#define SBX_RE_SCRATCH(R) (7 * (R)->ni + 8)   // int32 scratch for sbx_re_search

// Leftmost-first match within line s[0, n), starting the search at `from`. Sets [*ms, *me) on success.
// longest: leftmost-longest (POSIX: awk) instead of leftmost-first.
// scratch: SBX_RE_SCRATCH(R) int32 (caller memory: no large per-thread stack on the GPU).
SBX_HD static inline bool sbx_re_search(SbxRe *R, const uint8_t *s, int n, int from, int *ms, int *me,
                                        int32_t *scratch, bool longest = false) {
    if (R->steps > SBX_RE_STEPS) { R->over = true; return false; }
    if (R->is_lit) {
        int L = R->nlit;
        if (L == 0) { *ms = *me = from; return true; }
        uint64_t st = 0;
        for (int i = from; i + L <= n; i++) {
            int k = 0;
            if (R->icase) { while (k < L && sbx_lower(s[i + k]) == R->lit[k]) k++; }
            else { while (k < L && s[i + k] == R->lit[k]) k++; }
            st += k + 1;
            if (k == L) { R->steps += st; *ms = i; *me = i + L; return true; }
        }
        R->steps += st;
        return false;
    }
    // Pike VM, one capture (match start) per thread; lists are in priority order, marks are generation stamps
    const int NI = R->ni;
    int32_t *clist = scratch, *nlist = scratch + NI, *cst = scratch + 2 * NI, *nst = scratch + 3 * NI;
    uint32_t *mark = (uint32_t *)(scratch + 4 * NI);
    int32_t *stack = scratch + 5 * NI;                       // 2 * NI + 8
    for (int k = 0; k < NI; k++) mark[k] = 0;
    uint32_t cgen = 1;                                         // generation of clist's marks
    int nc = 0, nn = 0, best_s = -1, best_e = -1;
    uint64_t work = 0;                                         // states visited (budget)
    auto add = [&](int32_t *list, int32_t *st, int &cnt, int pc0, int start, int pos, uint32_t gen) {
        int sp = 0; stack[sp++] = pc0;
        while (sp) {
            int pc = stack[--sp];
            work++;
            if (mark[pc] == gen) continue;
            mark[pc] = gen;
            const SbxReInst &I = R->prog[pc];
            switch (I.op) {
            case RI_JMP: stack[sp++] = I.x; break;
            case RI_SAVE: stack[sp++] = pc + 1; break;
            case RI_SPLIT: stack[sp++] = I.y; stack[sp++] = I.x; break;   // x first (higher priority)
            case RI_BOL: if (pos == 0) stack[sp++] = pc + 1; break;
            case RI_EOL: if (pos == n) stack[sp++] = pc + 1; break;
            case RI_WB: case RI_NWB: case RI_BOW: case RI_EOW: {
                bool a = pos > 0 && sbx_isword(s[pos - 1]), b = pos < n && sbx_isword(s[pos]);
                if (I.op == RI_BOW ? (!a && b) : I.op == RI_EOW ? (a && !b) : ((a != b) == (I.op == RI_WB))) stack[sp++] = pc + 1;
                break;
            }
            default: list[cnt] = pc; st[cnt] = start; cnt++;
            }
        }
    };
    for (int pos = from; pos <= n; pos++) {
        R->steps += work + nc + 1; work = 0;
        if (R->steps > SBX_RE_STEPS) { R->over = true; return false; }
        if (best_s < 0) add(clist, cst, nc, 0, pos, pos, cgen);   // a match may start here (lowest priority)
        if (nc == 0) {
            if (best_s >= 0) break;
            cgen++;                    // nothing alive: try the next start position with fresh marks
            continue;
        }
        uint32_t ngen = cgen + 1;
        nn = 0;
        uint8_t c = pos < n ? s[pos] : 0;
        for (int k = 0; k < nc; k++) {
            const SbxReInst &I = R->prog[clist[k]];
            if (I.op == RI_MATCH) {
                if (!longest) { best_s = cst[k]; best_e = pos; break; }   // cut lower-priority threads
                // threads are in start order: the first match seen has the leftmost start; keep its longest end
                if (best_s < 0 || cst[k] < best_s || (cst[k] == best_s && pos > best_e)) { best_s = cst[k]; best_e = pos; }
                continue;
            }
            if (pos >= n) continue;
            bool ok = false;
            if (I.op == RI_CHAR) ok = (R->icase ? sbx_lower(c) : c) == (uint8_t)I.x;
            else if (I.op == RI_ANY) ok = c != '\n' || R->dotall;
            else if (I.op == RI_CLS) ok = (R->cls[I.x][c >> 5] >> (c & 31)) & 1;
            if (ok) add(nlist, nst, nn, clist[k] + 1, cst[k], pos + 1, ngen);
        }
        for (int k = 0; k < nn; k++) { clist[k] = nlist[k]; cst[k] = nst[k]; }
        nc = nn;
        cgen = ngen;
        if (best_s >= 0 && nc == 0) break;
    }
    if (best_s < 0) return false;
    *ms = best_s; *me = best_e;
    return true;
}
