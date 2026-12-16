// sbx_jq.h - a jq 1.6 subset on the GPU workspace (host- and device-compilable), exact or declined.
//
// Values are parsed into the arena; a filter is parsed to an AST and evaluated eagerly (each filter produces the
// list of its outputs). Numbers are doubles printed with jq 1.6's shortest round-trip format (exact interval
// check, sbx_num.h). Object keys keep insertion order; sort / group_by / unique / min_by / max_by follow jq 1.6
// (stable, ties: max_by takes the last). Errors that jq would report (wrong types, parse errors) decline, so the
// jail produces jq's own message. Regexes (test / sub / gsub / match) use sbx_re in its Perl-like mode on ASCII
// text; regexes that can match the empty string decline (jq 1.6 loops on them).
#pragma once
#include "sbx_num.h"

enum { JV_NULL = 0, JV_FALSE, JV_TRUE, JV_NUM, JV_STR, JV_ARR, JV_OBJ };
struct Jv { uint8_t k; uint32_t n; double d; const uint8_t *s; Jv **a; SbxArg *key; };

struct JqCtx {
    SbxSh *S; SbxArena *A;
    const char *why;
    Jv *vnull, *vtrue, *vfalse;
    int depth;
    uint64_t steps;
    uint8_t *scratch;
    SbxBuf *err;
    bool rt;                  // why is a jq runtime error (jq prints em and goes on with the next input), not a decline
    uint8_t *em; uint32_t emn;
    const void *rP, *rx; Jv *rin; const void *renv; void *rout;   // jq_rt_partial's arguments (no stack for them)
};
#define JQ_MAXDEPTH 24        // jq_eval nesting (GPU stack: each level is jq_eval + one case function)
#define JQ_FAIL(J, w) do { if (!(J)->why) (J)->why = (w); } while (0)

SBX_HD static inline Jv *jq_new(JqCtx *J, uint8_t k) {
    Jv *v = (Jv *)sbx_alloc(J->A, sizeof(Jv));
    if (!v) { JQ_FAIL(J, "out of memory"); return J->vnull; }
    v->k = k; v->n = 0; v->d = 0; v->s = 0; v->a = 0; v->key = 0;
    return v;
}
SBX_HD static inline Jv *jq_num(JqCtx *J, double d) { Jv *v = jq_new(J, JV_NUM); v->d = d; return v; }
SBX_HD static inline Jv *jq_str(JqCtx *J, const uint8_t *s, uint32_t n) { Jv *v = jq_new(J, JV_STR); v->s = s; v->n = n; return v; }
SBX_HD static inline Jv *jq_bool(JqCtx *J, bool b) { return b ? J->vtrue : J->vfalse; }
SBX_HD static inline bool jq_truthy(const Jv *v) { return !(v->k == JV_NULL || v->k == JV_FALSE); }

// growable lists (arena)
struct JqList { Jv **v; int n, cap; };
SBX_HD static inline bool jl_push(JqCtx *J, JqList *L, Jv *x) {
    if (L->n >= L->cap) {
        int nc = L->cap ? L->cap * 2 : 8;
        if (nc > (1 << 22)) { JQ_FAIL(J, "jq: too many values"); return false; }
        Jv **b = (Jv **)sbx_alloc(J->A, sizeof(Jv *) * nc);
        if (!b) { JQ_FAIL(J, "out of memory"); return false; }
        for (int k = 0; k < L->n; k++) b[k] = L->v[k];
        L->v = b; L->cap = nc;
    }
    L->v[L->n++] = x;
    return true;
}
SBX_HD static inline Jv *jq_arr(JqCtx *J, JqList *L) { Jv *v = jq_new(J, JV_ARR); v->a = L->v; v->n = (uint32_t)L->n; return v; }

// UTF-8 validity (jq would replace invalid bytes)
SBX_HD static inline bool jq_utf8_ok(const uint8_t *s, uint32_t n) {
    for (uint32_t i = 0; i < n;) {
        uint8_t c = s[i];
        if (c < 0x80) { i++; continue; }
        int L = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (!L || i + L > n || c == 0xC0 || c == 0xC1 || c > 0xF4) return false;
        for (int k = 1; k < L; k++) if ((s[i + k] & 0xC0) != 0x80) return false;
        i += L;
    }
    return true;
}
SBX_HD static inline uint32_t jq_cplen(const uint8_t *s, uint32_t n) { uint32_t c = 0; for (uint32_t i = 0; i < n; i++) if ((s[i] & 0xC0) != 0x80) c++; return c; }

// ------------------------------------------------------------------ JSON text -> values (iterative)
SBX_HD static SBX_NOINLINE bool jq_parse_string(JqCtx *J, const uint8_t *s, uint32_t n, uint32_t *i, const uint8_t **out, uint32_t *on) {
    uint32_t k = *i + 1, e = k; bool esc = false;
    while (e < n && s[e] != '"') { if (s[e] == '\\') { esc = true; e++; } else if (s[e] < 0x20) { JQ_FAIL(J, "jq: control character in a string"); return false; } e++; }
    if (e >= n) { JQ_FAIL(J, "jq: unterminated string"); return false; }
    if (!jq_utf8_ok(s + k, e - k)) { JQ_FAIL(J, "jq: invalid UTF-8"); return false; }
    if (!esc) { *out = s + k; *on = e - k; *i = e + 1; return true; }
    uint8_t *b = (uint8_t *)sbx_alloc(J->A, e - k + 1);
    if (!b) { JQ_FAIL(J, "out of memory"); return false; }
    uint32_t o = 0;
    for (uint32_t p = k; p < e; p++) {
        uint8_t c = s[p];
        if (c != '\\') { b[o++] = c; continue; }
        uint8_t x = s[++p];
        switch (x) {
            case '"': b[o++] = '"'; break; case '\\': b[o++] = '\\'; break; case '/': b[o++] = '/'; break;
            case 'b': b[o++] = 8; break; case 'f': b[o++] = 12; break; case 'n': b[o++] = '\n'; break;
            case 'r': b[o++] = '\r'; break; case 't': b[o++] = '\t'; break;
            case 'u': {
                if (p + 4 >= e + 1 || p + 4 > e) { JQ_FAIL(J, "jq: \\u escape"); return false; }
                uint32_t cp = 0;
                for (int q = 1; q <= 4; q++) { uint8_t h = s[p + q]; int v = h >= '0' && h <= '9' ? h - '0' : (h | 32) >= 'a' && (h | 32) <= 'f' ? (h | 32) - 'a' + 10 : -1; if (v < 0) { JQ_FAIL(J, "jq: \\u escape"); return false; } cp = cp * 16 + v; }
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDFFF) { JQ_FAIL(J, "jq: surrogate escape"); return false; }
                if (cp < 0x80) b[o++] = (uint8_t)cp;
                else if (cp < 0x800) { b[o++] = (uint8_t)(0xC0 | (cp >> 6)); b[o++] = (uint8_t)(0x80 | (cp & 63)); }
                else { b[o++] = (uint8_t)(0xE0 | (cp >> 12)); b[o++] = (uint8_t)(0x80 | ((cp >> 6) & 63)); b[o++] = (uint8_t)(0x80 | (cp & 63)); }
                break;
            }
            default: JQ_FAIL(J, "jq: bad escape"); return false;
        }
    }
    *out = b; *on = o; *i = e + 1;
    return true;
}
SBX_HD static inline bool jq_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// One JSON value from s[*i...]. Containers are built with an explicit stack.
struct JqPFr { JqList items; JqList keys; bool obj; };
SBX_HD static SBX_NOINLINE Jv *jq_close(JqCtx *J, JqPFr &g) {
    Jv *v = jq_new(J, g.obj ? JV_OBJ : JV_ARR);
    if (g.obj) {
        // duplicate keys: the last value wins, at the first key's position
        SbxArg *ks = (SbxArg *)sbx_alloc(J->A, sizeof(SbxArg) * (g.keys.n + 1));
        Jv **vs = (Jv **)sbx_alloc(J->A, sizeof(Jv *) * (g.keys.n + 1));
        if (!ks || !vs) { JQ_FAIL(J, "out of memory"); return 0; }
        int m = 0;
        for (int q = 0; q < g.keys.n; q++) {
            int at = -1;
            for (int r = 0; r < m; r++) if (sbx_eq(ks[r].p, ks[r].n, g.keys.v[q]->s, g.keys.v[q]->n)) at = r;
            if (at >= 0) vs[at] = g.items.v[q];
            else { ks[m] = SbxArg{g.keys.v[q]->s, g.keys.v[q]->n}; vs[m] = g.items.v[q]; m++; }
        }
        v->key = ks; v->a = vs; v->n = (uint32_t)m;
    } else { v->a = g.items.v; v->n = (uint32_t)g.items.n; }
    return v;
}
SBX_HD static SBX_NOINLINE Jv *jq_parse_value(JqCtx *J, const uint8_t *s, uint32_t n, uint32_t *pi) {
    JqPFr *st = (JqPFr *)sbx_alloc(J->A, sizeof(JqPFr) * 129);
    if (!st) { JQ_FAIL(J, "out of memory"); return 0; }
    int d = 0;
    uint32_t i = *pi;
    for (;;) {
        while (i < n && jq_ws(s[i])) i++;
        if (i >= n) { JQ_FAIL(J, "jq: unexpected end of input"); return 0; }
        uint8_t c = s[i];
        Jv *val = 0;
        bool close = false;
        if (d > 0 && st[d - 1].obj && st[d - 1].keys.n == st[d - 1].items.n) {
            if (c == '}' && st[d - 1].keys.n == 0) { i++; close = true; }
            else {
                if (c != '"') { JQ_FAIL(J, "jq: object key"); return 0; }
                const uint8_t *ks; uint32_t kn;
                if (!jq_parse_string(J, s, n, &i, &ks, &kn)) return 0;
                while (i < n && jq_ws(s[i])) i++;
                if (i >= n || s[i] != ':') { JQ_FAIL(J, "jq: missing ':'"); return 0; }
                i++;
                if (!jl_push(J, &st[d - 1].keys, jq_str(J, ks, kn))) return 0;
                continue;
            }
        } else if (c == '[' || c == '{') {
            if (d >= 128) { JQ_FAIL(J, "jq: nesting too deep"); return 0; }
            JqPFr &f = st[d++]; f.obj = c == '{'; f.items.v = 0; f.items.n = f.items.cap = 0; f.keys.v = 0; f.keys.n = f.keys.cap = 0;
            i++;
            if (f.obj) continue;
            while (i < n && jq_ws(s[i])) i++;
            if (i < n && s[i] == ']') { i++; close = true; }
            else continue;
        } else if (c == '"') { const uint8_t *vs; uint32_t vn; if (!jq_parse_string(J, s, n, &i, &vs, &vn)) return 0; val = jq_str(J, vs, vn); }
        else if (c == 't' && i + 4 <= n && sbx_eq(s + i, 4, (const uint8_t *)"true", 4)) { val = J->vtrue; i += 4; }
        else if (c == 'f' && i + 5 <= n && sbx_eq(s + i, 5, (const uint8_t *)"false", 5)) { val = J->vfalse; i += 5; }
        else if (c == 'n' && i + 4 <= n && sbx_eq(s + i, 4, (const uint8_t *)"null", 4)) { val = J->vnull; i += 4; }
        else if (c == '-' || (c >= '0' && c <= '9')) {
            uint32_t e = i + 1;
            while (e < n && ((s[e] >= '0' && s[e] <= '9') || s[e] == '.' || s[e] == 'e' || s[e] == 'E' || s[e] == '+' || s[e] == '-')) e++;
            double x;
            if (!num_parse_fast(s + i, e - i, &x)) { JQ_FAIL(J, "jq: number off the exact fast path"); return 0; }
            val = jq_num(J, x); i = e;
        } else { JQ_FAIL(J, "jq: invalid JSON"); return 0; }
        // place the value / close containers
        for (;;) {
            if (close) { val = jq_close(J, st[d - 1]); if (!val) return 0; d--; close = false; }
            if (d == 0) { *pi = i; return val; }
            JqPFr &f = st[d - 1];
            if (!jl_push(J, &f.items, val)) return 0;
            while (i < n && jq_ws(s[i])) i++;
            if (i < n && s[i] == ',') { i++; break; }
            if (i < n && s[i] == (f.obj ? '}' : ']')) { i++; close = true; continue; }
            JQ_FAIL(J, "jq: invalid JSON"); return 0;
        }
    }
}

// ------------------------------------------------------------------ order, equality
SBX_HD static inline int jq_rank(const Jv *v) { return v->k == JV_NULL ? 0 : v->k == JV_FALSE ? 1 : v->k == JV_TRUE ? 2 : v->k == JV_NUM ? 3 : v->k == JV_STR ? 4 : v->k == JV_ARR ? 5 : 6; }
SBX_HD static int jq_cmp(JqCtx *J, const Jv *a, const Jv *b);
SBX_HD static SBX_NOINLINE int *jq_sorted_keys(JqCtx *J, const Jv *o) {
    int *ix = (int *)sbx_alloc(J->A, sizeof(int) * (o->n + 1));
    if (!ix) { JQ_FAIL(J, "out of memory"); return 0; }
    for (uint32_t k = 0; k < o->n; k++) ix[k] = (int)k;
    for (uint32_t k = 1; k < o->n; k++) {      // insertion sort (keys are distinct)
        int x = ix[k]; int j = (int)k - 1;
        while (j >= 0 && sbx_cmp(o->key[ix[j]].p, o->key[ix[j]].n, o->key[x].p, o->key[x].n) > 0) { ix[j + 1] = ix[j]; j--; }
        ix[j + 1] = x;
    }
    return ix;
}
SBX_HD static SBX_NOINLINE int jq_cmp(JqCtx *J, const Jv *a, const Jv *b) {
    if (++J->depth > 64 || sbx_stack_low(J->S->sp0, J->S->stack_room)) { JQ_FAIL(J, "jq: values nested too deep"); J->depth--; return 0; }
    int r = jq_rank(a) - jq_rank(b);
    if (r) { J->depth--; return r < 0 ? -1 : 1; }
    int c = 0;
    switch (a->k) {
        case JV_NUM: c = a->d < b->d ? -1 : a->d > b->d ? 1 : 0; break;
        case JV_STR: c = sbx_cmp(a->s, a->n, b->s, b->n); break;
        case JV_ARR:
            for (uint32_t k = 0; k < a->n && k < b->n && !c; k++) c = jq_cmp(J, a->a[k], b->a[k]);
            if (!c) c = a->n < b->n ? -1 : a->n > b->n ? 1 : 0;
            break;
        case JV_OBJ: {
            int *ka = jq_sorted_keys(J, a), *kb = jq_sorted_keys(J, b);
            if (!ka || !kb) break;
            for (uint32_t k = 0; k < a->n && k < b->n && !c; k++) c = sbx_cmp(a->key[ka[k]].p, a->key[ka[k]].n, b->key[kb[k]].p, b->key[kb[k]].n);
            if (!c) c = a->n < b->n ? -1 : a->n > b->n ? 1 : 0;
            for (uint32_t k = 0; k < a->n && !c; k++) c = jq_cmp(J, a->a[ka[k]], b->a[kb[k]]);
            break;
        }
    }
    J->depth--;
    return c < 0 ? -1 : c > 0 ? 1 : 0;
}
SBX_HD static inline Jv *jq_get(const Jv *o, const uint8_t *k, uint32_t n) {
    for (uint32_t q = 0; q < o->n; q++) if (sbx_eq(o->key[q].p, o->key[q].n, k, n)) return o->a[q];
    return 0;
}

// ------------------------------------------------------------------ output
// jq 1.6 number text: shortest round-trip digits, exponent form when decpt <= -4 or decpt > ndigits + 15
SBX_HD static SBX_NOINLINE bool jq_numtext(JqCtx *J, double x, SbxBuf *o) {
    if (x != x) { sb_s(o, "null"); return true; }
    if (!num_finite(x)) { JQ_FAIL(J, "jq: infinite number"); return false; }
    if (x == 0) { sb_s(o, num_bits(x) >> 63 ? "-0" : "0"); return true; }
    NumDec *D = (NumDec *)J->scratch;
    if (!num_shortest(x, D, (NumBig *)(J->scratch + ((4 * sizeof(NumDec) + 15) & ~15ull)))) { JQ_FAIL(J, "jq: number format"); return false; }
    if (D->neg) sb_c(o, '-');
    int dp = D->dp, nd = D->nd;
    if (dp <= -4 || dp > nd + 15) {
        sb_c(o, (char)('0' + D->d[0]));
        if (nd > 1) { sb_c(o, '.'); for (int k = 1; k < nd; k++) sb_c(o, (char)('0' + D->d[k])); }
        sb_c(o, 'e');
        int e = dp - 1;
        if (e < 0) { sb_c(o, '-'); e = -e; } else sb_c(o, '+');
        if (e < 10) sb_c(o, '0');
        uint8_t t[8]; int k = 0; do { t[k++] = (uint8_t)('0' + e % 10); e /= 10; } while (e);
        while (k) sb_c(o, (char)t[--k]);
    } else if (dp <= 0) {
        sb_s(o, "0.");
        for (int k = dp; k < 0; k++) sb_c(o, '0');
        for (int k = 0; k < nd; k++) sb_c(o, (char)('0' + D->d[k]));
    } else {
        for (int k = 0; k < nd; k++) { sb_c(o, (char)('0' + D->d[k])); if (k + 1 == dp && k + 1 < nd) sb_c(o, '.'); }
        for (int k = nd; k < dp; k++) sb_c(o, '0');
    }
    return true;
}
SBX_HD static SBX_NOINLINE void jq_strtext(SbxBuf *o, const uint8_t *s, uint32_t n) {
    sb_c(o, '"');
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = s[k];
        switch (c) {
            case '"': sb_s(o, "\\\""); break; case '\\': sb_s(o, "\\\\"); break;
            case '\n': sb_s(o, "\\n"); break; case '\t': sb_s(o, "\\t"); break; case '\r': sb_s(o, "\\r"); break;
            case 8: sb_s(o, "\\b"); break; case 12: sb_s(o, "\\f"); break;
            default:
                if (c < 0x20 || c == 0x7f) { const char *h = "0123456789abcdef"; sb_s(o, "\\u00"); sb_c(o, h[c >> 4]); sb_c(o, h[c & 15]); }
                else sb_c(o, (char)c);
        }
    }
    sb_c(o, '"');
}
// indent < 0: compact; sortk: -S. Iterative (an explicit stack in the arena): output depth costs no GPU stack.
struct JqDFr { const Jv *v; uint32_t k; int *ix; };
SBX_HD static SBX_NOINLINE bool jq_dump(JqCtx *J, const Jv *v, SbxBuf *o, int indent, int level, bool sortk, bool tab) {
    const int MAXD = 512;
    JqDFr *st = 0; int d = 0;
    auto nl = [&](int lv) { if (indent < 0) return; sb_c(o, '\n'); for (int q = 0; q < lv; q++) { if (tab) sb_c(o, '\t'); else for (int z = 0; z < indent; z++) sb_c(o, ' '); } };
    const Jv *cur = v;
    for (;;) {
        // emit cur (a scalar, an empty container, or open a container)
        bool opened = false;
        switch (cur->k) {
            case JV_NULL: sb_s(o, "null"); break;
            case JV_FALSE: sb_s(o, "false"); break;
            case JV_TRUE: sb_s(o, "true"); break;
            case JV_NUM: if (!jq_numtext(J, cur->d, o)) return false; break;
            case JV_STR: jq_strtext(o, cur->s, cur->n); break;
            case JV_ARR: case JV_OBJ:
                if (!cur->n) { sb_s(o, cur->k == JV_ARR ? "[]" : "{}"); break; }
                if (!st) { st = (JqDFr *)sbx_alloc(J->A, sizeof(JqDFr) * (MAXD + 1)); if (!st) { JQ_FAIL(J, "out of memory"); return false; } }
                if (d >= MAXD) { JQ_FAIL(J, "jq: output nested too deep"); return false; }
                st[d].v = cur; st[d].k = 0; st[d].ix = 0;
                if (cur->k == JV_OBJ && sortk) { st[d].ix = jq_sorted_keys(J, cur); if (!st[d].ix) return false; }
                d++;
                sb_c(o, cur->k == JV_ARR ? '[' : '{');
                opened = true;
                break;
            default: return false;
        }
        (void)opened;
        // next element of the innermost open container (closing finished ones)
        for (;;) {
            if (d == 0) return true;
            JqDFr &f = st[d - 1];
            const int lv = level + d;
            if (f.k < f.v->n) {
                uint32_t q = f.ix ? (uint32_t)f.ix[f.k] : f.k;
                if (f.k) sb_c(o, ',');
                nl(lv);
                if (f.v->k == JV_OBJ) { jq_strtext(o, f.v->key[q].p, f.v->key[q].n); sb_c(o, ':'); if (indent >= 0) sb_c(o, ' '); }
                f.k++;
                cur = f.v->a[q];
                break;
            }
            nl(lv - 1); sb_c(o, f.v->k == JV_ARR ? ']' : '}');
            d--;
        }
    }
}
SBX_HD static SBX_NOINLINE Jv *jq_tojson(JqCtx *J, const Jv *v) {
    SbxBuf o; o.cap = 1 << 16; o.p = (uint8_t *)sbx_alloc(J->A, o.cap); o.n = 0; o.trunc = 0;
    if (!o.p) { JQ_FAIL(J, "out of memory"); return J->vnull; }
    if (!jq_dump(J, v, &o, -1, 0, false, false)) return J->vnull;
    if (o.trunc) { JQ_FAIL(J, "jq: tojson too long"); return J->vnull; }
    return jq_str(J, o.p, o.n);
}

// ------------------------------------------------------------------ filters
enum { Q_IDENT = 1, Q_RECURSE, Q_FIELD, Q_INDEX, Q_SLICE, Q_ITER, Q_PIPE, Q_COMMA, Q_LIT, Q_STR, Q_ARR, Q_OBJ, Q_NEG,
       Q_BIN, Q_AND, Q_OR, Q_ALT, Q_IF, Q_REDUCE, Q_AS, Q_VAR, Q_CALL, Q_TRY, Q_FORMAT, Q_EMPTYARR };
struct JqNode {
    uint8_t k; uint8_t op;            // op: binary operator char ('+' '-' '*' '/' '%' '=' (==) '!' (!=) '<' 'l' (<=) '>' 'g' (>=))
    int a, b, c;                      // children
    const uint8_t *name; uint32_t nn; // field / variable / function / format name
    Jv *lit;
    int *args; int nargs;             // call arguments, string parts, object entries (key, value pairs)
};
struct JqProg { JqNode *nd; int n, cap; };

struct JqDefs { const uint8_t *nm[32]; uint32_t nn[32]; int node[32]; int n; };   // def NAME: BODY; (no parameters)
struct JqP { JqCtx *J; JqProg *P; const uint8_t *s; uint32_t n, i; int depth; JqDefs *defs;
             int nonterm1, nonterm2; };   // the last if/reduce node and the last `TERM?`: no Terms in jq 1.6's grammar
SBX_HD static inline void jp_ws(JqP *p) {
    for (;;) {
        while (p->i < p->n && jq_ws(p->s[p->i])) p->i++;
        if (p->i < p->n && p->s[p->i] == '#') { while (p->i < p->n && p->s[p->i] != '\n') p->i++; continue; }
        break;
    }
}
SBX_HD static inline bool jp_is(JqP *p, const char *t) {
    jp_ws(p);
    uint32_t k = 0; while (t[k]) { if (p->i + k >= p->n || p->s[p->i + k] != (uint8_t)t[k]) return false; k++; }
    // keywords must not run into an identifier
    if (sh_isname(t[k - 1]) && p->i + k < p->n && sh_isname(p->s[p->i + k])) return false;
    return true;
}
SBX_HD static inline bool jp_eat(JqP *p, const char *t) { if (!jp_is(p, t)) return false; p->i += sbx_strlen(t); return true; }
SBX_HD static inline int jp_node(JqP *p, int k) {
    JqProg *P = p->P;
    if (P->n >= P->cap) { JQ_FAIL(p->J, "jq: filter too large"); return 0; }
    JqNode &x = P->nd[P->n]; memset(&x, 0, sizeof(JqNode)); x.k = (uint8_t)k; x.a = x.b = x.c = -1;
    return P->n++;
}
SBX_HD static int jp_pipe(JqP *p);
SBX_HD static int jp_postfix(JqP *p);

SBX_HD static SBX_NOINLINE bool jp_ident(JqP *p, const uint8_t **nm, uint32_t *nn) {
    jp_ws(p);
    uint32_t b = p->i;
    if (p->i >= p->n || !(sh_isname0(p->s[p->i]))) return false;
    while (p->i < p->n && (sh_isname(p->s[p->i]) || (p->s[p->i] == ':' && p->i + 1 < p->n && p->s[p->i + 1] == ':'))) { if (p->s[p->i] == ':') p->i++; p->i++; }
    *nm = p->s + b; *nn = p->i - b;
    return true;
}

// "..." with \( ) interpolation -> Q_LIT or Q_STR (parts)
SBX_HD static SBX_NOINLINE int jp_string(JqP *p) {
    JqCtx *J = p->J;
    p->i++;                                    // opening quote
    int nd = jp_node(p, Q_STR);
    int *parts = (int *)sbx_alloc(J->A, sizeof(int) * 32); int np = 0;     // arena: the parser recurses through here
    if (!parts) { JQ_FAIL(J, "out of memory"); return 0; }
    uint8_t *buf = (uint8_t *)sbx_alloc(J->A, p->n - p->i + 1); uint32_t bo = 0;
    if (!buf) { JQ_FAIL(J, "out of memory"); return 0; }
    auto flush = [&]() -> bool {
        if (!bo) return true;
        if (np >= 32) { JQ_FAIL(J, "jq: string too complex"); return false; }
        int l = jp_node(p, Q_LIT); p->P->nd[l].lit = jq_str(J, buf, bo);
        parts[np++] = l;
        buf += bo; bo = 0;
        return true;
    };
    while (p->i < p->n && p->s[p->i] != '"') {
        uint8_t c = p->s[p->i];
        if (c != '\\') { buf[bo++] = c; p->i++; continue; }
        uint8_t e = p->i + 1 < p->n ? p->s[p->i + 1] : 0;
        p->i += 2;
        switch (e) {
            case 'n': buf[bo++] = '\n'; break; case 't': buf[bo++] = '\t'; break; case 'r': buf[bo++] = '\r'; break;
            case 'b': buf[bo++] = 8; break; case 'f': buf[bo++] = 12; break; case '"': buf[bo++] = '"'; break;
            case '\\': buf[bo++] = '\\'; break; case '/': buf[bo++] = '/'; break;
            case 'u': {
                uint32_t cp = 0;
                for (int q = 0; q < 4; q++) {
                    uint8_t h = p->i < p->n ? p->s[p->i++] : 0;
                    int v = h >= '0' && h <= '9' ? h - '0' : (h | 32) >= 'a' && (h | 32) <= 'f' ? (h | 32) - 'a' + 10 : -1;
                    if (v < 0) { JQ_FAIL(J, "jq: \\u escape"); return 0; }
                    cp = cp * 16 + (uint32_t)v;
                }
                if (cp >= 0xD800 && cp <= 0xDFFF) { JQ_FAIL(J, "jq: surrogate escape"); return 0; }
                if (cp < 0x80) buf[bo++] = (uint8_t)cp;
                else if (cp < 0x800) { buf[bo++] = (uint8_t)(0xC0 | (cp >> 6)); buf[bo++] = (uint8_t)(0x80 | (cp & 63)); }
                else { buf[bo++] = (uint8_t)(0xE0 | (cp >> 12)); buf[bo++] = (uint8_t)(0x80 | ((cp >> 6) & 63)); buf[bo++] = (uint8_t)(0x80 | (cp & 63)); }
                break;
            }
            case '(': {
                if (!flush()) return 0;
                int e2 = jp_pipe(p);
                if (!jp_eat(p, ")")) { JQ_FAIL(J, "jq: interpolation"); return 0; }
                if (np >= 32) { JQ_FAIL(J, "jq: string too complex"); return 0; }
                parts[np++] = e2;
                break;
            }
            default: JQ_FAIL(J, "jq: string escape"); return 0;
        }
    }
    if (p->i >= p->n) { JQ_FAIL(J, "jq: unterminated string"); return 0; }
    p->i++;
    if (!jq_utf8_ok(buf, bo)) { JQ_FAIL(J, "jq: invalid UTF-8"); return 0; }
    if (np == 0) { JqNode &x = p->P->nd[nd]; x.k = Q_LIT; x.lit = jq_str(J, buf, bo); return nd; }
    if (!flush()) return 0;
    if (np == 1 && p->P->nd[parts[0]].k == Q_LIT) { JqNode &x = p->P->nd[nd]; x.k = Q_LIT; x.lit = p->P->nd[parts[0]].lit; return nd; }
    int *pa = (int *)sbx_alloc(J->A, sizeof(int) * np);
    if (!pa) return 0;
    for (int k = 0; k < np; k++) pa[k] = parts[k];
    p->P->nd[nd].args = pa; p->P->nd[nd].nargs = np;
    return nd;
}

// .foo .[e] .[a:b] .[] chains after a term
SBX_HD static SBX_NOINLINE int jp_suffix(JqP *p, int t) {
    int lastpp = -1;                 // the pipe of the last .foo / .[e] / .[] step (its `?` covers only that step)
    for (;;) {
        if (p->J->why) return t;
        jp_ws(p);
        if (p->i >= p->n) return t;
        uint8_t c = p->s[p->i];
        int step = -1;
        if (c == '.' && p->i + 1 < p->n && (sh_isname0(p->s[p->i + 1]) || p->s[p->i + 1] == '"' || p->s[p->i + 1] == '[')) {
            p->i++;
            if (p->s[p->i] == '"') {
                int sn = jp_string(p);
                if (p->P->nd[sn].k != Q_LIT) { JQ_FAIL(p->J, "jq: interpolated field name"); return t; }
                step = jp_node(p, Q_FIELD); p->P->nd[step].name = p->P->nd[sn].lit->s; p->P->nd[step].nn = p->P->nd[sn].lit->n;
            } else if (p->s[p->i] == '[') continue;
            else {
                const uint8_t *nm; uint32_t nn;
                jp_ident(p, &nm, &nn);
                step = jp_node(p, Q_FIELD); p->P->nd[step].name = nm; p->P->nd[step].nn = nn;
            }
        } else if (c == '[') {
            p->i++;
            jp_ws(p);
            if (p->i < p->n && p->s[p->i] == ']') { p->i++; step = jp_node(p, Q_ITER); }
            else {
                int a = -1, b = -1;
                if (!jp_is(p, ":")) a = jp_pipe(p);
                if (jp_eat(p, ":")) {
                    if (!jp_is(p, "]")) b = jp_pipe(p);
                    step = jp_node(p, Q_SLICE); p->P->nd[step].a = a; p->P->nd[step].b = b;
                } else { step = jp_node(p, Q_INDEX); p->P->nd[step].a = a; }
                if (!jp_eat(p, "]")) { JQ_FAIL(p->J, "jq: missing ]"); return t; }
            }
        } else if (c == '?') {
            // jq 1.6: `.a?` / `.[e]?` / `.[]?` (INDEX_OPT, EACH_OPT) suppress the error of that step only;
            // `TERM?` is try TERM (which also stops on errors raised after it: the try's continuation)
            p->i++;
            int tr = jp_node(p, Q_TRY);
            if (t == lastpp) { p->P->nd[tr].a = p->P->nd[t].b; p->P->nd[tr].op = 's'; p->P->nd[t].b = tr; }
            else { p->P->nd[tr].a = t; p->P->nd[tr].op = 'g'; t = tr; p->nonterm2 = tr; }
            lastpp = -1;
            continue;
        } else return t;
        int pp = jp_node(p, Q_PIPE); p->P->nd[pp].a = t; p->P->nd[pp].b = step;
        t = pp; lastpp = pp;
    }
}

// { ... } (out of jp_term: the parser recurses through jp_term, keep its frame small)
SBX_HD static SBX_NOINLINE int jp_object(JqP *p) {
    JqCtx *J = p->J; (void)J; int t = -1;
        p->i++;
        int *ents = (int *)sbx_alloc(J->A, sizeof(int) * 128); int ne = 0;
        if (!ents) { JQ_FAIL(J, "out of memory"); return 0; }
        while (!jp_eat(p, "}")) {
            if (J->why) return 0;
            if (ne) { if (!jp_eat(p, ",")) { JQ_FAIL(J, "jq: object syntax"); return 0; } }
            if (ne >= 126) { JQ_FAIL(J, "jq: object too large"); return 0; }
            jp_ws(p);
            int key = -1, val = -1;
            if (p->i < p->n && p->s[p->i] == '"') key = jp_string(p);
            else if (p->i < p->n && p->s[p->i] == '(') { p->i++; key = jp_pipe(p); if (!jp_eat(p, ")")) { JQ_FAIL(J, "jq: object key"); return 0; } }
            else if (p->i < p->n && p->s[p->i] == '$') {
                p->i++; const uint8_t *nm; uint32_t nn;
                if (!jp_ident(p, &nm, &nn)) { JQ_FAIL(J, "jq: object key"); return 0; }
                key = jp_node(p, Q_LIT); p->P->nd[key].lit = jq_str(J, nm, nn);
                val = jp_node(p, Q_VAR); p->P->nd[val].name = nm; p->P->nd[val].nn = nn;
            } else {
                const uint8_t *nm; uint32_t nn;
                if (!jp_ident(p, &nm, &nn)) { JQ_FAIL(J, "jq: object key"); return 0; }
                key = jp_node(p, Q_LIT); p->P->nd[key].lit = jq_str(J, nm, nn);
            }
            if (val < 0) {
                if (jp_eat(p, ":")) {
                    // the value: an expression without ',' (jq: ExpD)
                    val = jp_postfix(p);
                    if (val == p->nonterm1 || val == p->nonterm2) { JQ_FAIL(J, "jq 1.6 syntax: an object value that is no Term"); return 0; }
                    while (jp_is(p, "|")) {
                        p->i++; int r = jp_postfix(p);
                        if (r == p->nonterm1 || r == p->nonterm2) { JQ_FAIL(J, "jq 1.6 syntax: an object value that is no Term"); return 0; }
                        int pp = jp_node(p, Q_PIPE); p->P->nd[pp].a = val; p->P->nd[pp].b = r; val = pp;
                    }
                } else {
                    // {name} = {name: .name}
                    if (p->P->nd[key].k != Q_LIT) { JQ_FAIL(J, "jq: object shorthand"); return 0; }
                    val = jp_node(p, Q_FIELD); p->P->nd[val].name = p->P->nd[key].lit->s; p->P->nd[val].nn = p->P->nd[key].lit->n;
                }
            }
            ents[ne++] = key; ents[ne++] = val;
        }
        int *e = (int *)sbx_alloc(J->A, sizeof(int) * (ne + 1));
        if (!e) return 0;
        for (int k = 0; k < ne; k++) e[k] = ents[k];
        t = jp_node(p, Q_OBJ); p->P->nd[t].args = e; p->P->nd[t].nargs = ne;
    return t;
}
// if ... then ... (elif ...) else ... end
SBX_HD static SBX_NOINLINE int jp_if(JqP *p) {
    JqCtx *J = p->J; (void)J; int t = -1;
        p->i += 2;
        int cond = jp_pipe(p);
        if (!jp_eat(p, "then")) { JQ_FAIL(J, "jq: if syntax"); return 0; }
        int th = jp_pipe(p);
        t = jp_node(p, Q_IF); p->P->nd[t].a = cond; p->P->nd[t].b = th;
        int cur = t;
        for (;;) {
            if (jp_eat(p, "elif")) {
                int c2 = jp_pipe(p);
                if (!jp_eat(p, "then")) { JQ_FAIL(J, "jq: if syntax"); return 0; }
                int t2 = jp_pipe(p);
                int e = jp_node(p, Q_IF); p->P->nd[e].a = c2; p->P->nd[e].b = t2;
                p->P->nd[cur].c = e; cur = e;
                continue;
            }
            if (jp_eat(p, "else")) { p->P->nd[cur].c = jp_pipe(p); }
            else { JQ_FAIL(J, "jq 1.6: if without else"); return 0; }
            if (!jp_eat(p, "end")) { JQ_FAIL(J, "jq: if syntax"); return 0; }
            break;
        }
        p->nonterm1 = t;
    return t;
}
// reduce SRC as $x (INIT; UPDATE)
SBX_HD static SBX_NOINLINE int jp_reduce(JqP *p) {
    JqCtx *J = p->J; (void)J; int t = -1;
        p->i += 6;
        int src = jp_postfix(p);
        if (!jp_eat(p, "as") || !jp_eat(p, "$")) { JQ_FAIL(J, "jq: reduce syntax"); return 0; }
        const uint8_t *nm; uint32_t nn;
        if (!jp_ident(p, &nm, &nn) || !jp_eat(p, "(")) { JQ_FAIL(J, "jq: reduce syntax"); return 0; }
        int init = jp_pipe(p);
        if (!jp_eat(p, ";")) { JQ_FAIL(J, "jq: reduce syntax"); return 0; }
        int upd = jp_pipe(p);
        if (!jp_eat(p, ")")) { JQ_FAIL(J, "jq: reduce syntax"); return 0; }
        t = jp_node(p, Q_REDUCE); JqNode &x = p->P->nd[t]; x.a = src; x.b = init; x.c = upd; x.name = nm; x.nn = nn;
        p->nonterm1 = t;
    return t;
}
SBX_HD static SBX_NOINLINE int jp_term(JqP *p) {
    JqCtx *J = p->J;
    if (++p->depth > 40 || sbx_stack_low(J->S->sp0, J->S->stack_room)) { JQ_FAIL(J, "jq: filter nested too deep"); return 0; }
    jp_ws(p);
    if (p->i >= p->n) { JQ_FAIL(J, "jq: syntax"); return 0; }
    uint8_t c = p->s[p->i];
    int t = -1;
    if (c == '.') {
        if (p->i + 1 < p->n && p->s[p->i + 1] == '.') { p->i += 2; t = jp_node(p, Q_RECURSE); }
        else if (p->i + 1 < p->n && (sh_isname0(p->s[p->i + 1]) || p->s[p->i + 1] == '"' || p->s[p->i + 1] == '[')) { t = jp_node(p, Q_IDENT); }
        else { p->i++; t = jp_node(p, Q_IDENT); }
    } else if (c == '"') t = jp_string(p);
    else if ((c >= '0' && c <= '9')) {
        uint32_t e = p->i;
        while (e < p->n && ((p->s[e] >= '0' && p->s[e] <= '9') || p->s[e] == '.' || p->s[e] == 'e' || p->s[e] == 'E' ||
                            ((p->s[e] == '+' || p->s[e] == '-') && (p->s[e - 1] == 'e' || p->s[e - 1] == 'E')))) e++;
        double x;
        if (!num_parse_fast(p->s + p->i, e - p->i, &x)) { JQ_FAIL(J, "jq: number constant"); return 0; }
        t = jp_node(p, Q_LIT); p->P->nd[t].lit = jq_num(J, x); p->i = e;
    } else if (c == '(') {
        p->i++;
        t = jp_pipe(p);
        if (!jp_eat(p, ")")) { JQ_FAIL(J, "jq: missing )"); return 0; }
        if (t == p->nonterm1) p->nonterm1 = -1;
        if (t == p->nonterm2) p->nonterm2 = -1;
    } else if (c == '[') {
        p->i++;
        if (jp_eat(p, "]")) t = jp_node(p, Q_EMPTYARR);
        else {
            int b = jp_pipe(p);
            if (!jp_eat(p, "]")) { JQ_FAIL(J, "jq: missing ]"); return 0; }
            t = jp_node(p, Q_ARR); p->P->nd[t].a = b;
        }
    } else if (c == '{') {
        t = jp_object(p); if (J->why) return 0;
    } else if (c == '$') {
        p->i++;
        const uint8_t *nm; uint32_t nn;
        if (!jp_ident(p, &nm, &nn)) { JQ_FAIL(J, "jq: variable"); return 0; }
        if (sbx_eqs(nm, nn, "__loc__")) { JQ_FAIL(J, "jq: $__loc__"); return 0; }
        t = jp_node(p, Q_VAR); p->P->nd[t].name = nm; p->P->nd[t].nn = nn;
    } else if (c == '@') {
        p->i++;
        const uint8_t *nm; uint32_t nn;
        if (!jp_ident(p, &nm, &nn)) { JQ_FAIL(J, "jq: format"); return 0; }
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == '"') { JQ_FAIL(J, "jq: format string"); return 0; }
        t = jp_node(p, Q_FORMAT); p->P->nd[t].name = nm; p->P->nd[t].nn = nn;
    } else if (jp_is(p, "if")) {
        t = jp_if(p); if (J->why) return 0;
    } else if (jp_is(p, "reduce")) {
        t = jp_reduce(p); if (J->why) return 0;
    } else if (jp_is(p, "def")) {
        // a definition inside a term (e.g. after "(" ): parsed by jp_pipe
        t = jp_pipe(p);
    } else if (jp_is(p, "try") || jp_is(p, "label") || jp_is(p, "foreach") || jp_is(p, "import") || jp_is(p, "include")) {
        JQ_FAIL(J, "jq: def / try / label / foreach"); return 0;
    } else if (sh_isname0(c)) {
        const uint8_t *nm; uint32_t nn;
        jp_ident(p, &nm, &nn);
        if (sbx_eqs(nm, nn, "true") || sbx_eqs(nm, nn, "false") || sbx_eqs(nm, nn, "null")) {
            t = jp_node(p, Q_LIT); p->P->nd[t].lit = nm[0] == 't' ? J->vtrue : nm[0] == 'f' ? J->vfalse : J->vnull;
        } else {
            int args[8]; int na = 0;
            if (jp_eat(p, "(")) {
                for (;;) {
                    if (na >= 8) { JQ_FAIL(J, "jq: too many arguments"); return 0; }
                    args[na++] = jp_pipe(p);
                    if (jp_eat(p, ";")) continue;
                    if (!jp_eat(p, ")")) { JQ_FAIL(J, "jq: call syntax"); return 0; }
                    break;
                }
            }
            int ud = -1;
            if (na == 0 && p->defs) for (int k = p->defs->n - 1; k >= 0 && ud < 0; k--) if (sbx_eq(p->defs->nm[k], p->defs->nn[k], nm, nn)) ud = p->defs->node[k];
            if (ud >= 0) t = ud;                              // a user definition: its body
            else if (na == 0 && sbx_eqs(nm, nn, "env")) {          // def env: $ENV;
                t = jp_node(p, Q_VAR); p->P->nd[t].name = (const uint8_t *)"ENV"; p->P->nd[t].nn = 3;
            } else {
                t = jp_node(p, Q_CALL); JqNode &x = p->P->nd[t]; x.name = nm; x.nn = nn;
                int *a = (int *)sbx_alloc(J->A, sizeof(int) * (na + 1));
                if (!a) return 0;
                for (int k = 0; k < na; k++) a[k] = args[k];
                p->P->nd[t].args = a; p->P->nd[t].nargs = na;
            }
        }
    } else { JQ_FAIL(J, "jq: syntax"); return 0; }
    t = jp_suffix(p, t);
    p->depth--;
    return t;
}
SBX_HD static SBX_NOINLINE int jp_postfix(JqP *p) {
    jp_ws(p);
    if (p->i < p->n && p->s[p->i] == '-' && !(p->i + 1 < p->n && p->s[p->i + 1] == '=')) {
        p->i++;
        int a = jp_postfix(p);
        int t = jp_node(p, Q_NEG); p->P->nd[t].a = a;
        return t;
    }
    return jp_term(p);
}
// binary operators by precedence: 1 '//' (right), 2 or, 3 and, 4 comparisons (non-assoc), 5 + -, 6 * / %
SBX_HD static SBX_NOINLINE int jp_binop(JqP *p, int *prec, char *op, uint32_t *len) {
    jp_ws(p);
    if (p->i >= p->n) return 0;
    const uint8_t *s = p->s + p->i; uint32_t m = p->n - p->i;
    uint8_t c = s[0], d = m > 1 ? s[1] : 0;
    *len = 1;
    if (c == '/' && d == '/') { if (m > 2 && s[2] == '=') return 0; *prec = 1; *op = 'A'; *len = 2; return 1; }
    if (jp_is(p, "or")) { *prec = 2; *op = 'O'; *len = 2; return 1; }
    if (jp_is(p, "and")) { *prec = 3; *op = 'N'; *len = 3; return 1; }
    if (c == '=' && d == '=') { *prec = 4; *op = '='; *len = 2; return 1; }
    if (c == '!' && d == '=') { *prec = 4; *op = '!'; *len = 2; return 1; }
    if (c == '<') { *prec = 4; if (d == '=') { *op = 'l'; *len = 2; } else *op = '<'; return 1; }
    if (c == '>') { *prec = 4; if (d == '=') { *op = 'g'; *len = 2; } else *op = '>'; return 1; }
    if (d == '=' && (c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '|')) return 0;   // update-assignment: unsupported
    if (c == '=' ) return 0;
    if (c == '+' || c == '-') { *prec = 5; *op = (char)c; return 1; }
    if (c == '*' || c == '/' || c == '%') { *prec = 6; *op = (char)c; return 1; }
    return 0;
}
SBX_HD static SBX_NOINLINE int jp_bin(JqP *p, int minp) {
    if (++p->depth > 40) { JQ_FAIL(p->J, "jq: filter nested too deep"); return 0; }
    int l = jp_postfix(p);
    for (;;) {
        if (p->J->why) break;
        int pr; char op; uint32_t len;
        if (!jp_binop(p, &pr, &op, &len) || pr < minp) break;
        p->i += len;
        int r = jp_bin(p, pr == 1 ? 1 : pr + 1);
        int t;
        if (op == 'A') { t = jp_node(p, Q_ALT); }
        else if (op == 'O') t = jp_node(p, Q_OR);
        else if (op == 'N') t = jp_node(p, Q_AND);
        else { t = jp_node(p, Q_BIN); p->P->nd[t].op = (uint8_t)op; }
        p->P->nd[t].a = l; p->P->nd[t].b = r;
        l = t;
        if (pr == 4) { int pr2; char op2; uint32_t len2; if (jp_binop(p, &pr2, &op2, &len2) && pr2 == 4) { JQ_FAIL(p->J, "jq: chained comparison"); break; } }
    }
    p->depth--;
    return l;
}
SBX_HD static SBX_NOINLINE int jp_comma(JqP *p) {
    int l = jp_bin(p, 1);
    while (!p->J->why && jp_is(p, ",")) {
        p->i++;
        int r = jp_bin(p, 1);
        int t = jp_node(p, Q_COMMA); p->P->nd[t].a = l; p->P->nd[t].b = r;
        l = t;
    }
    return l;
}
// def NAME: BODY; ... REST -- parameterless definitions; a call of NAME is BODY's node (shared subtree)
SBX_HD static SBX_NOINLINE int jp_defs(JqP *p) {
        int nd0 = p->defs ? p->defs->n : 0;
        while (!p->J->why && jp_is(p, "def")) {
            p->i += 3;
            jp_ws(p);
            const uint8_t *nm; uint32_t nn;
            if (!jp_ident(p, &nm, &nn)) { JQ_FAIL(p->J, "jq: def syntax"); return 0; }
            if (!jp_eat(p, ":")) { JQ_FAIL(p->J, "jq: def with parameters"); return 0; }
            int body = jp_pipe(p);
            if (p->J->why || !jp_eat(p, ";")) { JQ_FAIL(p->J, "jq: def syntax"); return 0; }
            if (!p->defs) { p->defs = (JqDefs *)sbx_alloc(p->J->A, sizeof(JqDefs)); if (!p->defs) { JQ_FAIL(p->J, "out of memory"); return 0; } p->defs->n = 0; }
            if (p->defs->n >= 32) { JQ_FAIL(p->J, "jq: too many defs"); return 0; }
            p->defs->nm[p->defs->n] = nm; p->defs->nn[p->defs->n] = nn; p->defs->node[p->defs->n] = body; p->defs->n++;
            jp_ws(p);
        }
        int r = jp_pipe(p);
        if (p->defs) p->defs->n = nd0;           // the definitions' scope ends with the expression after them
        return r;
}
SBX_HD static SBX_NOINLINE int jp_pipe(JqP *p) {
    if (++p->depth > 40) { JQ_FAIL(p->J, "jq: filter nested too deep"); return 0; }
    // def NAME: BODY; REST (jp_defs, out of line: jp_pipe is on every nesting level of the parser)
    if (jp_is(p, "def")) { int r = jp_defs(p); p->depth--; return r; }
    // term as $x | body
    uint32_t save = p->i;
    int src = jp_postfix(p);
    if (!p->J->why && jp_is(p, "as")) {
        if (src == p->nonterm1 || src == p->nonterm2) { JQ_FAIL(p->J, "jq 1.6 syntax: `as` after a non-Term"); return 0; }
        p->i += 2;
        if (!jp_eat(p, "$")) { JQ_FAIL(p->J, "jq: destructuring"); return 0; }
        const uint8_t *nm; uint32_t nn;
        if (!jp_ident(p, &nm, &nn) || !jp_eat(p, "|")) { JQ_FAIL(p->J, "jq: as syntax"); return 0; }
        int body = jp_pipe(p);
        int t = jp_node(p, Q_AS); JqNode &x = p->P->nd[t]; x.a = src; x.b = body; x.name = nm; x.nn = nn;
        p->depth--;
        return t;
    }
    p->i = save;
    int l = jp_comma(p);
    if (!p->J->why && jp_is(p, "|") && !(p->i + 1 < p->n && p->s[p->i + 1] == '=')) {
        p->i++;
        int r = jp_pipe(p);
        int t = jp_node(p, Q_PIPE); p->P->nd[t].a = l; p->P->nd[t].b = r;
        l = t;
    }
    p->depth--;
    return l;
}

// ------------------------------------------------------------------ evaluation (each filter -> list of outputs)
struct JqEnv { const uint8_t *name; uint32_t nn; Jv *v; const JqEnv *next; };
SBX_HD static bool jq_eval(JqCtx *J, const JqProg *P, int nd, Jv *in, const JqEnv *env, JqList *out);

// ---- jq 1.6 runtime errors ("jq: error (at <stdin>:N): MSG", exit 5): the message text exactly as jq builds it
SBX_HD static const char *jq_kname(uint8_t k) {
    switch (k) { case JV_NULL: return "null"; case JV_FALSE: case JV_TRUE: return "boolean"; case JV_NUM: return "number";
                 case JV_STR: return "string"; case JV_ARR: return "array"; default: return "object"; }
}
SBX_HD static SBX_NOINLINE SbxBuf *jq_rt_begin(JqCtx *J, uint32_t cap) {
    if (J->why) return 0;
    SbxBuf *b = (SbxBuf *)sbx_alloc(J->A, sizeof(SbxBuf));
    uint8_t *m = (uint8_t *)sbx_alloc(J->A, cap);
    if (!b || !m) { JQ_FAIL(J, "out of memory"); return 0; }
    b->p = m; b->cap = cap; b->n = 0; b->trunc = 0;
    return b;
}
SBX_HD static SBX_NOINLINE void jq_rt_end(JqCtx *J, SbxBuf *b) {
    if (b->trunc) { JQ_FAIL(J, "jq: error message too long"); return; }
    J->em = b->p; J->emn = (uint32_t)b->n; J->why = "jq runtime error"; J->rt = true;
}
// jv_dump_string_trunc(v, buf, 15): the compact dump, cut to 11 bytes + "..." past 14
SBX_HD static SBX_NOINLINE void jq_rt_val(JqCtx *J, const Jv *v, SbxBuf *b) {
    uint8_t t[24]; SbxBuf d; d.p = t; d.cap = sizeof(t); d.n = 0; d.trunc = 0;
    const char *w = J->why;
    if (!jq_dump(J, v, &d, -1, 0, false, false) && !d.trunc) { if (!w) JQ_FAIL(J, "jq: error value"); return; }
    if (d.n > 14 || d.trunc) { sb_put(b, t, 11); sb_s(b, "..."); } else sb_put(b, t, (uint32_t)d.n);
}
SBX_HD static SBX_NOINLINE void jq_rt_iter(JqCtx *J, const Jv *v) {        // Cannot iterate over TYPE (VALUE)
    SbxBuf *b = jq_rt_begin(J, 64); if (!b) return;
    sb_s(b, "Cannot iterate over "); sb_s(b, jq_kname(v->k)); sb_s(b, " ("); jq_rt_val(J, v, b); sb_c(b, ')');
    if (!J->why) jq_rt_end(J, b);
}
SBX_HD static SBX_NOINLINE void jq_rt_index(JqCtx *J, const Jv *v, const uint8_t *k, uint32_t kn, bool num) {
    SbxBuf *b = jq_rt_begin(J, 48 + kn); if (!b) return;           // Cannot index TYPE with string "K" / with number
    sb_s(b, "Cannot index "); sb_s(b, jq_kname(v->k));
    if (num) sb_s(b, " with number");
    else { sb_s(b, " with string \""); sb_put(b, k, kn); sb_c(b, '"'); }
    jq_rt_end(J, b);
}
SBX_HD static SBX_NOINLINE void jq_rt_msg(JqCtx *J, const char *m, const Jv *v, const char *m2) {   // [m] or TYPE (VALUE) m2
    SbxBuf *bf = jq_rt_begin(J, 96); if (!bf) return;
    if (m) sb_s(bf, m);
    if (v) { sb_s(bf, jq_kname(v->k)); sb_s(bf, " ("); jq_rt_val(J, v, bf); sb_s(bf, ") "); sb_s(bf, m2); }
    if (!J->why) jq_rt_end(J, bf);
}
SBX_HD static SBX_NOINLINE void jq_rt_bin(JqCtx *J, const Jv *a, const Jv *b, const char *what) {   // type_error2
    SbxBuf *bf = jq_rt_begin(J, 96); if (!bf) return;
    sb_s(bf, jq_kname(a->k)); sb_s(bf, " ("); jq_rt_val(J, a, bf); sb_s(bf, ") and ");
    sb_s(bf, jq_kname(b->k)); sb_s(bf, " ("); jq_rt_val(J, b, bf); sb_s(bf, ") "); sb_s(bf, what);
    if (!J->why) jq_rt_end(J, bf);
}
// The generator of x.a failed with a jq error after producing L: jq (lazy) first ran the rest of the expression on
// those outputs. mode 'p' pipe (x.b on each), 'a' `as` binding, 's' select, 'i' if (cond), 'd' `//`.
// Gives false: the earlier error (the continuation's own one first, as in jq's order).
SBX_HD static SBX_NOINLINE bool jq_rt_partial(JqCtx *J, const JqList *L);
SBX_HD static SBX_NOINLINE Jv *jq_field(JqCtx *J, Jv *v, const uint8_t *k, uint32_t n) {
    if (v->k == JV_NULL) return J->vnull;
    if (v->k != JV_OBJ) { jq_rt_index(J, v, k, n, false); return J->vnull; }
    Jv *r = jq_get(v, k, n);
    return r ? r : J->vnull;
}
SBX_HD static SBX_NOINLINE Jv *jq_index(JqCtx *J, Jv *v, Jv *k) {
    if (k->k == JV_STR) return jq_field(J, v, k->s, k->n);
    if (k->k == JV_NUM) {
        if (v->k == JV_NULL) return J->vnull;
        if (v->k != JV_ARR) { jq_rt_index(J, v, 0, 0, true); return J->vnull; }
        double d = k->d; if (d != d) { JQ_FAIL(J, "jq: nan index"); return J->vnull; }
        double f = d >= 0 ? (double)(int64_t)d : -(double)(int64_t)(-d);
        if (f > d) f -= 1;                    // floor
        int64_t i = (int64_t)f;
        if (i < 0) i += v->n;
        if (i < 0 || i >= (int64_t)v->n) return J->vnull;
        return v->a[i];
    }
    if (k->k == JV_NULL && v->k == JV_NULL) return J->vnull;
    JQ_FAIL(J, "jq: index type"); return J->vnull;
}
// codepoint index -> byte offset
SBX_HD static inline uint32_t jq_cpoff(const uint8_t *s, uint32_t n, int64_t cp) {
    uint32_t i = 0; int64_t c = 0;
    while (i < n && c < cp) { i++; while (i < n && (s[i] & 0xC0) == 0x80) i++; c++; }
    return i;
}
SBX_HD static SBX_NOINLINE Jv *jq_slice(JqCtx *J, Jv *v, Jv *a, Jv *b) {
    if (v->k == JV_NULL) return J->vnull;
    if (v->k != JV_ARR && v->k != JV_STR) { JQ_FAIL(J, "jq: slice type"); return J->vnull; }
    int64_t len = v->k == JV_ARR ? v->n : jq_cplen(v->s, v->n);
    auto idx = [&](Jv *x, int64_t dflt) -> int64_t {
        if (!x || x->k == JV_NULL) return dflt;
        if (x->k != JV_NUM) { JQ_FAIL(J, "jq: slice index type"); return 0; }
        double d = x->d;
        double f = d >= 0 ? (double)(int64_t)d : -(double)(int64_t)(-d);
        if (f > d) f -= 1;
        int64_t i = (int64_t)f;
        if (i < 0) i += len;
        if (i < 0) i = 0;
        if (i > len) i = len;
        return i;
    };
    int64_t s0 = idx(a, 0), s1 = idx(b, len);
    if (b && b->k == JV_NUM && b->d != (double)(int64_t)b->d) { JQ_FAIL(J, "jq: fractional slice end"); return J->vnull; }
    if (s1 < s0) s1 = s0;
    if (v->k == JV_ARR) { Jv *r = jq_new(J, JV_ARR); r->a = v->a + s0; r->n = (uint32_t)(s1 - s0); return r; }
    uint32_t b0 = jq_cpoff(v->s, v->n, s0), b1 = jq_cpoff(v->s, v->n, s1);
    return jq_str(J, v->s + b0, b1 - b0);
}
SBX_HD static SBX_NOINLINE Jv *jq_concat(JqCtx *J, const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    uint8_t *p = (uint8_t *)sbx_alloc(J->A, (uint64_t)na + nb + 1);
    if (!p) { JQ_FAIL(J, "out of memory"); return J->vnull; }
    for (uint32_t k = 0; k < na; k++) p[k] = a[k];
    for (uint32_t k = 0; k < nb; k++) p[na + k] = b[k];
    return jq_str(J, p, na + nb);
}
SBX_HD static SBX_NOINLINE Jv *jq_objset(JqCtx *J, const Jv *o, const uint8_t *k, uint32_t kn, Jv *val) {
    Jv *r = jq_new(J, JV_OBJ);
    uint32_t n = o ? o->n : 0;
    r->key = (SbxArg *)sbx_alloc(J->A, sizeof(SbxArg) * (n + 1)); r->a = (Jv **)sbx_alloc(J->A, sizeof(Jv *) * (n + 1));
    if (!r->key || !r->a) { JQ_FAIL(J, "out of memory"); return J->vnull; }
    bool found = false;
    for (uint32_t q = 0; q < n; q++) { r->key[q] = o->key[q]; r->a[q] = o->a[q]; if (sbx_eq(o->key[q].p, o->key[q].n, k, kn)) { r->a[q] = val; found = true; } }
    r->n = n;
    if (!found) { r->key[n] = SbxArg{k, kn}; r->a[n] = val; r->n = n + 1; }
    return r;
}
SBX_HD static SBX_NOINLINE Jv *jq_arith(JqCtx *J, uint8_t op, Jv *a, Jv *b) {
    if (op == '=' || op == '!') { bool eq = jq_cmp(J, a, b) == 0; return jq_bool(J, op == '=' ? eq : !eq); }
    if (op == '<' || op == 'l' || op == '>' || op == 'g') {
        int c = jq_cmp(J, a, b);
        return jq_bool(J, op == '<' ? c < 0 : op == 'l' ? c <= 0 : op == '>' ? c > 0 : c >= 0);
    }
    if (op == '+') {
        if (a->k == JV_NULL) return b;
        if (b->k == JV_NULL) return a;
        if (a->k == JV_NUM && b->k == JV_NUM) return jq_num(J, NUM_ADD(a->d, b->d));
        if (a->k == JV_STR && b->k == JV_STR) return jq_concat(J, a->s, a->n, b->s, b->n);
        if (a->k == JV_ARR && b->k == JV_ARR) {
            Jv *r = jq_new(J, JV_ARR); r->a = (Jv **)sbx_alloc(J->A, sizeof(Jv *) * (a->n + b->n + 1));
            if (!r->a) { JQ_FAIL(J, "out of memory"); return J->vnull; }
            for (uint32_t k = 0; k < a->n; k++) r->a[k] = a->a[k];
            for (uint32_t k = 0; k < b->n; k++) r->a[a->n + k] = b->a[k];
            r->n = a->n + b->n; return r;
        }
        if (a->k == JV_OBJ && b->k == JV_OBJ) {
            Jv *r = a;
            for (uint32_t k = 0; k < b->n; k++) r = jq_objset(J, r, b->key[k].p, b->key[k].n, b->a[k]);
            return r;
        }
        jq_rt_bin(J, a, b, "cannot be added"); return J->vnull;
    }
    if (op == '-') {
        if (a->k == JV_NUM && b->k == JV_NUM) return jq_num(J, NUM_SUB(a->d, b->d));
        if (a->k == JV_ARR && b->k == JV_ARR) {
            JqList L; L.v = 0; L.n = L.cap = 0;
            for (uint32_t k = 0; k < a->n; k++) {
                bool del = false;
                for (uint32_t q = 0; q < b->n && !del; q++) if (jq_cmp(J, a->a[k], b->a[q]) == 0) del = true;
                if (!del && !jl_push(J, &L, a->a[k])) return J->vnull;
            }
            return jq_arr(J, &L);
        }
        jq_rt_bin(J, a, b, "cannot be subtracted"); return J->vnull;
    }
    if (op == '*') {
        if (a->k == JV_NUM && b->k == JV_NUM) return jq_num(J, NUM_MUL(a->d, b->d));
        JQ_FAIL(J, "jq: * on these types"); return J->vnull;
    }
    if (op == '/') {
        if (a->k == JV_NUM && b->k == JV_NUM) { if (b->d == 0) { JQ_FAIL(J, "jq: division by zero"); return J->vnull; } return jq_num(J, NUM_DIV(a->d, b->d)); }
        JQ_FAIL(J, "jq: / on these types"); return J->vnull;
    }
    if (op == '%') {
        if (a->k == JV_NUM && b->k == JV_NUM) {
            if (!(a->d > -9.2e18 && a->d < 9.2e18 && b->d > -9.2e18 && b->d < 9.2e18)) { JQ_FAIL(J, "jq: % range"); return J->vnull; }
            int64_t x = (int64_t)a->d, y = (int64_t)b->d;
            if (y == 0) { JQ_FAIL(J, "jq: modulo by zero"); return J->vnull; }
            if (y < 0) y = -y;                          // jq 1.6: (intmax_t)a % abs((intmax_t)b)... sign follows a
            return jq_num(J, (double)(x % y));
        }
        JQ_FAIL(J, "jq: % on these types"); return J->vnull;
    }
    JQ_FAIL(J, "jq: operator"); return J->vnull;
}

// stable merge sort of vals by keys (jq_cmp); returns the permutation
SBX_HD static SBX_NOINLINE int *jq_sortperm(JqCtx *J, Jv **keys, int n) {
    int *ix = (int *)sbx_alloc(J->A, sizeof(int) * (n + 1)), *tmp = (int *)sbx_alloc(J->A, sizeof(int) * (n + 1));
    if (!ix || !tmp) { JQ_FAIL(J, "out of memory"); return 0; }
    for (int k = 0; k < n; k++) ix[k] = k;
    for (int w = 1; w < n; w *= 2) {
        for (int lo = 0; lo < n; lo += 2 * w) {
            int mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = mid, o = lo;
            while (i < mid && j < hi) { if (jq_cmp(J, keys[ix[j]], keys[ix[i]]) < 0) tmp[o++] = ix[j++]; else tmp[o++] = ix[i++]; }
            while (i < mid) tmp[o++] = ix[i++];
            while (j < hi) tmp[o++] = ix[j++];
        }
        int *t = ix; ix = tmp; tmp = t;
    }
    return ix;
}

// regex on ASCII strings (sbx_re Perl-like mode); flags: "g" "i" "x" (x declines)
SBX_HD static SBX_NOINLINE SbxRe *jq_re(JqCtx *J, Jv *re, Jv *flags, bool *global) {
    *global = false; bool icase = false;
    if (re->k != JV_STR) { JQ_FAIL(J, "jq: regex is not a string"); return 0; }
    if (flags && flags->k != JV_NULL) {
        if (flags->k != JV_STR) { JQ_FAIL(J, "jq: regex flags"); return 0; }
        for (uint32_t k = 0; k < flags->n; k++) { uint8_t c = flags->s[k]; if (c == 'g') *global = true; else if (c == 'i') icase = true; else { JQ_FAIL(J, "jq: regex flag"); return 0; } }
    }
    for (uint32_t k = 0; k < re->n; k++) {
        uint8_t c = re->s[k];
        if (c >= 0x80) { JQ_FAIL(J, "jq: non-ASCII regex"); return 0; }
        if (c == '\\' && k + 1 < re->n) {
            uint8_t e = re->s[k + 1];
            if (!(e == 's' || e == 'S' || e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 'b' || e == 'B' || e == 'n' || e == 't' ||
                  e == 'r' || e == '.' || e == '\\' || e == '/' || e == '(' || e == ')' || e == '[' || e == ']' || e == '{' || e == '}' ||
                  e == '*' || e == '+' || e == '?' || e == '|' || e == '^' || e == '$' || e == '-')) { JQ_FAIL(J, "jq: regex escape"); return 0; }
            k++;
        }
        if (c == '(' && k + 1 < re->n && re->s[k + 1] == '?') { JQ_FAIL(J, "jq: regex group syntax"); return 0; }
    }
    SbxRe *R = (SbxRe *)sbx_alloc(J->A, sizeof(SbxRe));
    if (!R || !sbx_re_compile(R, re->s, (int)re->n, true, icase, false, false)) { JQ_FAIL(J, "jq: regex not supported"); return 0; }
    // Oniguruma: '.' does not match newline, $ only at the end (single line): as sbx_re
    return R;
}
SBX_HD static SBX_NOINLINE bool jq_ascii(const Jv *s) { for (uint32_t k = 0; k < s->n; k++) if (s->s[k] >= 0x80) return false; return true; }

SBX_HD static SBX_NOINLINE bool jq_call(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out);

SBX_HD static bool jq_eval(JqCtx *J, const JqProg *P, int nd, Jv *in, const JqEnv *env, JqList *out);
SBX_HD static SBX_NOINLINE bool jq_rt_partial(JqCtx *J, const JqList *L) {
    if (!J->rt) return false;                       // a decline: nothing to replay
    const JqProg *P = (const JqProg *)J->rP; const JqNode &x = *(const JqNode *)J->rx; Jv *in = J->rin;
    const JqEnv *env = (const JqEnv *)J->renv; JqList *out = (JqList *)J->rout;
    const char mode = x.k == Q_PIPE ? 'p' : x.k == Q_AS ? 'a' : x.k == Q_IF ? 'i' : x.k == Q_ALT ? 'd' : 's';
    const char *w = J->why; uint8_t *em = J->em; uint32_t emn = J->emn;
    J->why = 0; J->rt = false;
    bool ok = true;
    for (int k = 0; k < L->n && ok; k++) {
        Jv *v = L->v[k];
        if (mode == 'p') ok = jq_eval(J, P, x.b, v, env, out);
        else if (mode == 'a') { JqEnv e{x.name, x.nn, v, env}; ok = jq_eval(J, P, x.b, in, &e, out); }
        else if (mode == 's') { if (jq_truthy(v)) ok = jl_push(J, out, in); }
        else if (mode == 'd') { if (jq_truthy(v)) ok = jl_push(J, out, v); }
        else if (mode == 'i') {
            if (jq_truthy(v)) ok = jq_eval(J, P, x.b, in, env, out);
            else if (x.c >= 0) ok = jq_eval(J, P, x.c, in, env, out);
            else ok = jl_push(J, out, in);
        }
        if (J->why) ok = false;
    }
    if (ok) { J->why = w; J->rt = true; J->em = em; J->emn = emn; }
    return false;
}

SBX_HD static SBX_NOINLINE bool jq_ev_ident(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 ok = jl_push(J, out, in); break;

    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_lit(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 ok = jl_push(J, out, x.lit); break;

    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_field(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 { Jv *r = jq_field(J, in, x.name, x.nn); ok = !J->why && jl_push(J, out, r); break; }

    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_iter(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:

        if (in->k == JV_ARR || in->k == JV_OBJ) { for (uint32_t k = 0; k < in->n && ok; k++) ok = jl_push(J, out, in->a[k]); }
        else { jq_rt_iter(J, in); ok = false; }
        break;
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_recurse(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        // pre-order: the value, then recursively its children
        JqList st; st.v = 0; st.n = st.cap = 0;
        ok = jl_push(J, &st, in);
        while (ok && st.n) {
            Jv *v = st.v[--st.n];
            ok = jl_push(J, out, v);
            if (v->k == JV_ARR || v->k == JV_OBJ) for (int k = (int)v->n - 1; k >= 0 && ok; k--) ok = jl_push(J, &st, v->a[k]);
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_index(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList A; A.v = 0; A.n = A.cap = 0;
        JqList B; B.v = 0; B.n = B.cap = 0;
        if ((x.a >= 0 && !jq_eval(J, P, x.a, in, env, &A)) || (x.k == Q_SLICE && x.b >= 0 && !jq_eval(J, P, x.b, in, env, &B))) {
            if (J->rt && (A.n || B.n)) { J->rt = false; J->why = "jq: error after the index's outputs"; }
            ok = false; break;
        }
        if (x.k == Q_INDEX) { for (int k = 0; k < A.n && ok; k++) { Jv *r = jq_index(J, in, A.v[k]); ok = !J->why && jl_push(J, out, r); } }
        else {
            int na = x.a >= 0 ? A.n : 1, nb = x.b >= 0 ? B.n : 1;
            for (int q = 0; q < nb && ok; q++) for (int k = 0; k < na && ok; k++) {
                Jv *r = jq_slice(J, in, x.a >= 0 ? A.v[k] : 0, x.b >= 0 ? B.v[q] : 0);
                ok = !J->why && jl_push(J, out, r);
            }
        }
        break;
    }
    }
    return ok;
}

// A chain of pipes / commas (nested on either side) as its operands in order, kept in the node (args, nargs): the
// evaluator walks the chain in a loop, so its GPU stack does not grow with the chain's length
SBX_HD static SBX_NOINLINE bool jq_chain(JqCtx *J, const JqProg *P, const JqNode &x) {
    if (x.args) return true;
    const uint8_t k = x.k;
    // (an inner node of the chain that is flattened already is expanded again: same operands)
    int n = 0, sp = 0, cap = 16;
    int *st = (int *)sbx_alloc(J->A, sizeof(int) * 64), *ops = (int *)sbx_alloc(J->A, sizeof(int) * cap);
    if (!st || !ops) { JQ_FAIL(J, "out of memory"); return false; }
    st[sp++] = (int)(&x - P->nd);
    while (sp) {                      // in-order over the nested nodes of the same kind (right child pushed first)
        int nd = st[--sp];
        const JqNode &y = P->nd[nd];
        if (y.k == k) {
            if (sp + 2 > 64) { JQ_FAIL(J, "jq: chain too deep"); return false; }
            st[sp++] = y.b; st[sp++] = y.a; continue;
        }
        if (n >= cap) {
            int *o2 = (int *)sbx_alloc(J->A, sizeof(int) * cap * 2);
            if (!o2) { JQ_FAIL(J, "out of memory"); return false; }
            for (int q = 0; q < n; q++) o2[q] = ops[q];
            ops = o2; cap *= 2;
        }
        ops[n++] = nd;
    }
    JqNode &w = (JqNode &)x; w.nargs = n; w.args = ops;
    return true;
}
// The stages ops[from..n) of a pipe chain on the values *cur (cold path: after a jq error in stage from-1, jq (lazy)
// ran the later stages on that stage's outputs so far first; their own error comes first). Arguments P / env / out:
// J->rP, J->renv, J->rout.
SBX_HD static SBX_NOINLINE bool jq_pipe_rest(JqCtx *J, const int *ops, int n, int from, const JqList *cur0) {
    const JqProg *P = (const JqProg *)J->rP; const JqEnv *env = (const JqEnv *)J->renv; JqList *out = (JqList *)J->rout;
    JqList cur = *cur0;
    for (int i = from; i < n - 1; i++) {
        JqList nx; nx.v = 0; nx.n = nx.cap = 0;
        for (int k = 0; k < cur.n; k++) if (!jq_eval(J, P, ops[i], cur.v[k], env, &nx)) {
            if (!J->rt) return false;
            const char *w = J->why; uint8_t *em = J->em; uint32_t emn = J->emn;
            J->why = 0; J->rt = false;
            J->rP = P; J->renv = env; J->rout = out;
            if (jq_pipe_rest(J, ops, n, i + 1, &nx)) { J->why = w; J->rt = true; J->em = em; J->emn = emn; }
            return false;
        }
        cur = nx;
    }
    for (int k = 0; k < cur.n; k++) if (!jq_eval(J, P, ops[n - 1], cur.v[k], env, out)) return false;
    return true;
}
// (J->rP / rx / renv / rout set by the caller: no stack for them on the evaluator's chain)
SBX_HD static SBX_NOINLINE bool jq_pipe_err(JqCtx *J, int from, const JqList *L) {
    if (!J->rt) return false;
    const JqNode &x = *(const JqNode *)J->rx;
    const char *w = J->why; uint8_t *em = J->em; uint32_t emn = J->emn;
    J->why = 0; J->rt = false;
    if (jq_pipe_rest(J, x.args, x.nargs, from, L)) { J->why = w; J->rt = true; J->em = em; J->emn = emn; }
    return false;
}
// a | b | c ...: stage by stage in a loop (the chain's length costs no GPU stack). The chain is flattened at parse
// time (jq_chains); two stages take the smaller frame of jq_ev_pipe2.
SBX_HD static SBX_NOINLINE bool jq_ev_pipe(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    JqList cur; cur.v = 0; cur.n = cur.cap = 0;
    const int n = x.nargs;
    if (!jq_eval(J, P, x.args[0], in, env, &cur)) return (J->rP = P, J->rx = &x, J->renv = env, J->rout = out, jq_pipe_err(J, 1, &cur));
    for (int i = 1; i < n - 1; i++) {
        JqList nx; nx.v = 0; nx.n = nx.cap = 0;
        for (int k = 0; k < cur.n; k++) if (!jq_eval(J, P, x.args[i], cur.v[k], env, &nx)) return (J->rP = P, J->rx = &x, J->renv = env, J->rout = out, jq_pipe_err(J, i + 1, &nx));
        cur = nx;
    }
    for (int k = 0; k < cur.n; k++) if (!jq_eval(J, P, x.args[n - 1], cur.v[k], env, out)) return false;
    return true;
}
SBX_HD static SBX_NOINLINE bool jq_ev_pipe2(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    JqList L; L.v = 0; L.n = L.cap = 0;
    if (!jq_eval(J, P, x.a, in, env, &L)) return (J->rP = P, J->rx = &x, J->renv = env, J->rout = out, jq_pipe_err(J, 1, &L));
    for (int k = 0; k < L.n; k++) if (!jq_eval(J, P, x.b, L.v[k], env, out)) return false;
    return true;
}
// flatten every pipe / comma chain of the program (before it runs)
SBX_HD static SBX_NOINLINE bool jq_chains(JqCtx *J, const JqProg *P) {
    for (int k = 0; k < P->n; k++) {
        JqNode &y = P->nd[k];
        if ((y.k == Q_PIPE || y.k == Q_COMMA) && !jq_chain(J, P, y)) return false;
        if (y.k == Q_CALL && y.nargs == 1 && (sbx_eqs(y.name, y.nn, "map") || sbx_eqs(y.name, y.nn, "select"))) y.op = 'M';
    }
    return true;
}

SBX_HD static SBX_NOINLINE bool jq_ev_comma(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    for (int k = 0; k < x.nargs; k++) if (!jq_eval(J, P, x.args[k], in, env, out)) return false;
    return true;
}

SBX_HD static SBX_NOINLINE bool jq_ev_emptyarr(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 { Jv *r = jq_new(J, JV_ARR); ok = jl_push(J, out, r); break; }

    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_arr(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (!jq_eval(J, P, x.a, in, env, &L)) { ok = false; break; }
        ok = jl_push(J, out, jq_arr(J, &L));
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_obj(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        // cartesian product over the outputs of keys and values, in order
        JqList cur; cur.v = 0; cur.n = cur.cap = 0;
        Jv *empty = jq_new(J, JV_OBJ);
        ok = jl_push(J, &cur, empty);
        for (int e = 0; e + 1 < x.nargs && ok && cur.n; e += 2) {      // jq: no combination left, no more entries run
            JqList K; K.v = 0; K.n = K.cap = 0; JqList V; V.v = 0; V.n = V.cap = 0;
            bool kf = !jq_eval(J, P, x.args[e], in, env, &K);
            if (kf || !jq_eval(J, P, x.args[e + 1], in, env, &V)) {
                // jq nests the entries (the first one outermost, its key before its value): an error is jq's first one
                // only if it came before any output of its generator and every generator before it had an output
                if (J->rt && (!cur.n || (kf ? K.n != 0 : (V.n != 0 || !K.n)))) { J->rt = false; J->why = "jq: error inside an object's generator"; }
                ok = false; break;
            }
            JqList nx; nx.v = 0; nx.n = nx.cap = 0;
            for (int c = 0; c < cur.n && ok; c++) for (int k = 0; k < K.n && ok; k++) for (int v = 0; v < V.n && ok; v++) {
                if (K.v[k]->k != JV_STR) { JQ_FAIL(J, "jq: object key is not a string"); ok = false; break; }
                ok = jl_push(J, &nx, jq_objset(J, cur.v[c], K.v[k]->s, K.v[k]->n, V.v[v]));
            }
            cur = nx;
        }
        for (int c = 0; c < cur.n && ok; c++) ok = jl_push(J, out, cur.v[c]);
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_str(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        // string interpolation: product of the parts' outputs (strings as is, others as JSON). jq evaluates the last
        // part first (the outermost loop): an empty part ends it there, an error is its first one if before any output
        JqList *Ls = (JqList *)sbx_alloc(J->A, sizeof(JqList) * (x.nargs + 1));
        if (!Ls) { JQ_FAIL(J, "out of memory"); ok = false; break; }
        bool none = false;
        for (int p = x.nargs - 1; p >= 0 && ok && !none; p--) {
            Ls[p].v = 0; Ls[p].n = Ls[p].cap = 0;
            if (!jq_eval(J, P, x.args[p], in, env, &Ls[p])) { if (J->rt && Ls[p].n) { J->rt = false; J->why = "jq: error after a string part's outputs"; } ok = false; }
            else if (!Ls[p].n) none = true;
        }
        if (!ok || none) break;
        JqList cur; cur.v = 0; cur.n = cur.cap = 0;
        ok = jl_push(J, &cur, jq_str(J, (const uint8_t *)"", 0));
        for (int p = 0; p < x.nargs && ok; p++) {
            JqList V = Ls[p];
            JqList nx; nx.v = 0; nx.n = nx.cap = 0;
            for (int v = 0; v < V.n && ok; v++) for (int c = 0; c < cur.n && ok; c++) {
                Jv *t = V.v[v]->k == JV_STR ? V.v[v] : jq_tojson(J, V.v[v]);
                ok = jl_push(J, &nx, jq_concat(J, cur.v[c]->s, cur.v[c]->n, t->s, t->n));
            }
            cur = nx;
        }
        for (int c = 0; c < cur.n && ok; c++) ok = jl_push(J, out, cur.v[c]);
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_neg(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (!jq_eval(J, P, x.a, in, env, &L)) { if (J->rt && L.n) { J->rt = false; J->why = "jq: error after an operand's outputs"; } ok = false; break; }
        for (int k = 0; k < L.n && ok; k++) {
            if (L.v[k]->k != JV_NUM) { JQ_FAIL(J, "jq: negating a non-number"); ok = false; break; }
            ok = jl_push(J, out, jq_num(J, -L.v[k]->d));
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_bin(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList A; A.v = 0; A.n = A.cap = 0; JqList B; B.v = 0; B.n = B.cap = 0;
        // jq: for each output of the right side (evaluated first), for each of the left
        if (!jq_eval(J, P, x.b, in, env, &B)) { if (J->rt && B.n) { J->rt = false; J->why = "jq: error after an operand's outputs"; } ok = false; break; }
        if (!B.n) break;
        if (!jq_eval(J, P, x.a, in, env, &A)) {
            if (J->rt && A.n) { J->rt = false; J->why = "jq: error after an operand's outputs"; }
            ok = false; break;
        }
        for (int q = 0; q < B.n && ok; q++) for (int k = 0; k < A.n && ok; k++) {
            Jv *r = jq_arith(J, x.op, A.v[k], B.v[q]);
            ok = !J->why && jl_push(J, out, r);
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_and(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList A; A.v = 0; A.n = A.cap = 0;
        if (!jq_eval(J, P, x.a, in, env, &A)) { if (J->rt && A.n) { J->rt = false; J->why = "jq: error after an operand's outputs"; } ok = false; break; }
        for (int k = 0; k < A.n && ok; k++) {
            bool t = jq_truthy(A.v[k]);
            if (x.k == Q_AND && !t) { ok = jl_push(J, out, J->vfalse); continue; }
            if (x.k == Q_OR && t) { ok = jl_push(J, out, J->vtrue); continue; }
            JqList B; B.v = 0; B.n = B.cap = 0;
            if (!jq_eval(J, P, x.b, in, env, &B)) { ok = false; break; }
            for (int q = 0; q < B.n && ok; q++) ok = jl_push(J, out, jq_bool(J, jq_truthy(B.v[q])));
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_alt(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList A; A.v = 0; A.n = A.cap = 0;
        const char *sv = J->why;
        bool good = jq_eval(J, P, x.a, in, env, &A);
        if (!good) { if (sv == 0 && J->why) { ok = (J->rP = P, J->rx = &x, J->rin = in, J->renv = env, J->rout = out, jq_rt_partial(J, &A)); break; } }   // jq 1.6: `//` passes errors on
        int before = out->n;
        for (int k = 0; k < A.n && ok; k++) if (jq_truthy(A.v[k])) ok = jl_push(J, out, A.v[k]);
        if (ok && out->n == before) ok = jq_eval(J, P, x.b, in, env, out);
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_if(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList C; C.v = 0; C.n = C.cap = 0;
        if (!jq_eval(J, P, x.a, in, env, &C)) { ok = (J->rP = P, J->rx = &x, J->rin = in, J->renv = env, J->rout = out, jq_rt_partial(J, &C)); break; }
        for (int k = 0; k < C.n && ok; k++) {
            if (jq_truthy(C.v[k])) ok = jq_eval(J, P, x.b, in, env, out);
            else if (x.c >= 0) ok = jq_eval(J, P, x.c, in, env, out);
            else ok = jl_push(J, out, in);
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_as(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList S; S.v = 0; S.n = S.cap = 0;
        if (!jq_eval(J, P, x.a, in, env, &S)) { ok = (J->rP = P, J->rx = &x, J->rin = in, J->renv = env, J->rout = out, jq_rt_partial(J, &S)); break; }
        for (int k = 0; k < S.n && ok; k++) {
            JqEnv e{x.name, x.nn, S.v[k], env};
            ok = jq_eval(J, P, x.b, in, &e, out);
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_reduce(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        JqList S; S.v = 0; S.n = S.cap = 0; JqList I; I.v = 0; I.n = I.cap = 0;
        if (!jq_eval(J, P, x.a, in, env, &S) || !jq_eval(J, P, x.b, in, env, &I)) { ok = false; break; }
        for (int i0 = 0; i0 < I.n && ok; i0++) {
            Jv *acc = I.v[i0];
            for (int k = 0; k < S.n && ok; k++) {
                JqEnv e{x.name, x.nn, S.v[k], env};
                JqList U; U.v = 0; U.n = U.cap = 0;
                if (!jq_eval(J, P, x.c, acc, &e, &U)) { ok = false; break; }
                acc = U.n ? U.v[U.n - 1] : J->vnull;       // jq 1.6: the last output (empty -> null)
            }
            if (ok) ok = jl_push(J, out, acc);
        }
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_ev_var(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        const JqEnv *e = env;
        while (e && !sbx_eq(e->name, e->nn, x.name, x.nn)) e = e->next;
        if (!e) { JQ_FAIL(J, "jq: undefined variable"); ok = false; break; }
        ok = jl_push(J, out, e->v);
        break;
    }
    }
    return ok;
}

SBX_HD static SBX_NOINLINE bool jq_try_catch(JqCtx *J, const JqProg *P, const JqNode &x) {   // true: the error is caught
    if (!J->rt) return false;
    const JqNode &y = P->nd[x.a];
    bool simple = x.op == 'g' || y.k == Q_ITER || y.k == Q_FIELD || (y.k == Q_INDEX && y.a >= 0 && P->nd[y.a].k == Q_LIT);
    if (simple) { J->why = 0; J->rt = false; return true; }
    J->rt = false; J->why = "jq: error in the index of a step's ?"; return false;
}

SBX_HD static SBX_NOINLINE bool jq_ev_format(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    bool ok = true;
    switch (0) { default:
 {
        if (sbx_eqs(x.name, x.nn, "json")) { ok = jl_push(J, out, jq_tojson(J, in)); break; }
        if (sbx_eqs(x.name, x.nn, "text")) { ok = jl_push(J, out, in->k == JV_STR ? in : jq_tojson(J, in)); break; }
        if (sbx_eqs(x.name, x.nn, "csv") || sbx_eqs(x.name, x.nn, "tsv")) {
            bool csv = x.name[0] == 'c';
            if (in->k != JV_ARR) { JQ_FAIL(J, "jq: @csv / @tsv of a non-array"); ok = false; break; }
            SbxBuf o; o.cap = 1 << 16; o.p = (uint8_t *)sbx_alloc(J->A, o.cap); o.n = 0; o.trunc = 0;
            if (!o.p) { ok = false; break; }
            for (uint32_t k = 0; k < in->n && ok; k++) {
                if (k) sb_c(&o, csv ? ',' : '\t');
                Jv *e = in->a[k];
                if (e->k == JV_NUM) ok = jq_numtext(J, e->d, &o);
                else if (e->k == JV_TRUE || e->k == JV_FALSE) sb_s(&o, e->k == JV_TRUE ? "true" : "false");
                else if (e->k == JV_NULL) {}
                else if (e->k == JV_STR) {
                    if (csv) { sb_c(&o, '"'); for (uint32_t q = 0; q < e->n; q++) { if (e->s[q] == '"') sb_c(&o, '"'); sb_c(&o, (char)e->s[q]); } sb_c(&o, '"'); }
                    else for (uint32_t q = 0; q < e->n; q++) {
                        uint8_t c = e->s[q];
                        if (c == '\t') sb_s(&o, "\\t"); else if (c == '\n') sb_s(&o, "\\n"); else if (c == '\r') sb_s(&o, "\\r"); else if (c == '\\') sb_s(&o, "\\\\");
                        else sb_c(&o, (char)c);
                    }
                } else { JQ_FAIL(J, "jq: @csv of a container"); ok = false; }
            }
            if (ok && o.trunc) { JQ_FAIL(J, "jq: @csv too long"); ok = false; }
            if (ok) ok = jl_push(J, out, jq_str(J, o.p, o.n));
            break;
        }
        JQ_FAIL(J, "jq: format"); ok = false;
        break;
    }
    }
    return ok;
}

// map(f) / select(f): the common filters with a filter argument, in a small frame (they recurse into the evaluator)
SBX_HD static SBX_NOINLINE bool jq_ev_call(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    return jq_call(J, P, x, in, env, out);
}
// map(f) / select(f) (op 'M'): the common filters with a filter argument, in a small frame (they recurse)
SBX_HD static SBX_NOINLINE bool jq_ev_ms(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    JqList L; L.v = 0; L.n = L.cap = 0;
    if (x.name[0] == 'm') {
        if (in->k != JV_ARR && in->k != JV_OBJ) return jq_call(J, P, x, in, env, out);
        for (uint32_t k = 0; k < in->n; k++) if (!jq_eval(J, P, x.args[0], in->a[k], env, &L)) return false;
        return jl_push(J, out, jq_arr(J, &L)) && !J->why;
    }
    if (!jq_eval(J, P, x.args[0], in, env, &L)) {
        if (J->rt) {               // a jq error after some outputs of f: jq emitted . for the truthy ones first
            const char *w = J->why; J->why = 0;
            for (int k = 0; k < L.n; k++) if (jq_truthy(L.v[k]) && !jl_push(J, out, in)) return false;
            J->why = w;
        }
        return false;
    }
    for (int k = 0; k < L.n; k++) if (jq_truthy(L.v[k]) && !jl_push(J, out, in)) return false;
    return !J->why;
}

// Forms whose outputs before a jq error (and the error itself) are the ones jq's lazy evaluation gives: a runtime
// error passing any other form declines (binary operators and string parts run right to left in jq, reduce, first(f)..)
SBX_HD static SBX_NOINLINE bool jq_rt_lazy(const JqProg *P, const JqNode &x) {
    switch (x.k) {
    case Q_IDENT: case Q_LIT: case Q_FIELD: case Q_ITER: case Q_INDEX: case Q_SLICE: case Q_PIPE: case Q_COMMA: case Q_ARR:
    case Q_OBJ: case Q_TRY: case Q_ALT: case Q_IF: case Q_AS: case Q_VAR: case Q_EMPTYARR: case Q_BIN: case Q_AND: case Q_OR:
    case Q_NEG: case Q_STR: case Q_FORMAT: return true;
    case Q_CALL:
        return x.nargs == 0 || (x.nargs == 1 && (sbx_eqs(x.name, x.nn, "map") || sbx_eqs(x.name, x.nn, "select") ||
               sbx_eqs(x.name, x.nn, "sort_by") || sbx_eqs(x.name, x.nn, "group_by") || sbx_eqs(x.name, x.nn, "unique_by") ||
               sbx_eqs(x.name, x.nn, "min_by") || sbx_eqs(x.name, x.nn, "max_by") ||
               sbx_eqs(x.name, x.nn, "first") || sbx_eqs(x.name, x.nn, "last"))) ||
               (x.nargs == 2 && sbx_eqs(x.name, x.nn, "limit")) ||
               (x.nargs == 1 && P->nd[x.args[0]].k == Q_LIT && (sbx_eqs(x.name, x.nn, "has") || sbx_eqs(x.name, x.nn, "split") ||
                sbx_eqs(x.name, x.nn, "join") || sbx_eqs(x.name, x.nn, "test") || sbx_eqs(x.name, x.nn, "startswith") ||
                sbx_eqs(x.name, x.nn, "endswith")));
    default: return false;
    }
}
// Each filter node -> its outputs. The cases are separate functions so that the recursion (one jq_eval + one case
// frame per AST level) stays small on the GPU stack; J->depth bounds it.
SBX_HD static SBX_NOINLINE bool jq_eval(JqCtx *J, const JqProg *P, int nd, Jv *in, const JqEnv *env, JqList *out) {
    if (J->why) return false;
    if (++J->depth > JQ_MAXDEPTH || sbx_stack_low(J->S->sp0, J->S->stack_room)) { JQ_FAIL(J, "jq: evaluation too deep"); J->depth--; return false; }
    if (++J->steps > 20000000ull && !(J->S->gpu_only && J->S->dl)) { JQ_FAIL(J, "jq: step budget"); J->depth--; return false; }
    if ((J->steps & 255) == 0 && sh_late(J->S)) { J->S->late = true; JQ_FAIL(J, "time limit"); J->depth--; return false; }
    const JqNode &x = P->nd[nd];
    bool ok;
    switch (x.k) {
    case Q_IDENT: ok = jq_ev_ident(J, P, x, in, env, out); break;
    case Q_LIT: ok = jq_ev_lit(J, P, x, in, env, out); break;
    case Q_FIELD: ok = jq_ev_field(J, P, x, in, env, out); break;
    case Q_ITER: ok = jq_ev_iter(J, P, x, in, env, out); break;
    case Q_RECURSE: ok = jq_ev_recurse(J, P, x, in, env, out); break;
    case Q_INDEX: case Q_SLICE: ok = jq_ev_index(J, P, x, in, env, out); break;
    case Q_PIPE: ok = x.nargs == 2 ? jq_ev_pipe2(J, P, x, in, env, out) : jq_ev_pipe(J, P, x, in, env, out); break;
    case Q_COMMA: ok = jq_ev_comma(J, P, x, in, env, out); break;
    case Q_EMPTYARR: ok = jq_ev_emptyarr(J, P, x, in, env, out); break;
    case Q_ARR: ok = jq_ev_arr(J, P, x, in, env, out); break;
    case Q_OBJ: ok = jq_ev_obj(J, P, x, in, env, out); break;
    case Q_STR: ok = jq_ev_str(J, P, x, in, env, out); break;
    case Q_NEG: ok = jq_ev_neg(J, P, x, in, env, out); break;
    case Q_BIN: ok = jq_ev_bin(J, P, x, in, env, out); break;
    case Q_AND: case Q_OR: ok = jq_ev_and(J, P, x, in, env, out); break;
    case Q_ALT: ok = jq_ev_alt(J, P, x, in, env, out); break;
    case Q_IF: ok = jq_ev_if(J, P, x, in, env, out); break;
    case Q_AS: ok = jq_ev_as(J, P, x, in, env, out); break;
    case Q_REDUCE: ok = jq_ev_reduce(J, P, x, in, env, out); break;
    case Q_VAR: ok = jq_ev_var(J, P, x, in, env, out); break;
    // `?`: a jq error ends the outputs (those before it stay); a step's `?` (.a? .[]?) covers that step only, a
    // term's `?` is jq 1.6's try (jq_try_catch; jq_run_all declines an error left with such a try). No frame of its own.
    case Q_TRY: ok = jq_eval(J, P, x.a, in, env, out) || jq_try_catch(J, P, x); break;
    case Q_FORMAT: ok = jq_ev_format(J, P, x, in, env, out); break;
    case Q_CALL: ok = x.op == 'M' ? jq_ev_ms(J, P, x, in, env, out) : jq_ev_call(J, P, x, in, env, out); break;
    default: JQ_FAIL(J, "jq: node"); ok = false;
    }
    J->depth--;
    if (J->rt && !jq_rt_lazy(P, x)) { J->rt = false; J->why = "jq: error inside an eagerly evaluated form"; }
    return ok && !J->why;
}

// one output of filter f on input v (declines when f has none or several)
SBX_HD static SBX_NOINLINE Jv *jq_one(JqCtx *J, const JqProg *P, int f, Jv *v, const JqEnv *env) {
    JqList L; L.v = 0; L.n = L.cap = 0;
    if (!jq_eval(J, P, f, v, env, &L)) return 0;
    if (L.n != 1) { JQ_FAIL(J, "jq: argument with several outputs"); return 0; }
    return L.v[0];
}
SBX_HD static SBX_NOINLINE bool jq_contains(JqCtx *J, Jv *a, Jv *b) {
    if (a->k != b->k && !((a->k == JV_TRUE || a->k == JV_FALSE) && (b->k == JV_TRUE || b->k == JV_FALSE))) { JQ_FAIL(J, "jq: contains on different types"); return false; }
    if (a->k == JV_STR) {
        if (b->n == 0) return true;
        for (uint32_t k = 0; k + b->n <= a->n; k++) if (sbx_eq(a->s + k, b->n, b->s, b->n)) return true;
        return false;
    }
    if (a->k == JV_ARR) {
        for (uint32_t q = 0; q < b->n; q++) {
            bool any = false;
            for (uint32_t k = 0; k < a->n && !any; k++) { if (a->a[k]->k == b->a[q]->k || ((a->a[k]->k == JV_TRUE || a->a[k]->k == JV_FALSE) && (b->a[q]->k == JV_TRUE || b->a[q]->k == JV_FALSE))) any = jq_contains(J, a->a[k], b->a[q]); }
            if (!any) return false;
        }
        return true;
    }
    if (a->k == JV_OBJ) {
        for (uint32_t q = 0; q < b->n; q++) { Jv *x = jq_get(a, b->key[q].p, b->key[q].n); if (!x || !jq_contains(J, x, b->a[q])) return false; }
        return true;
    }
    return jq_cmp(J, a, b) == 0;
}

SBX_HD static SBX_NOINLINE int jq_call0(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    auto is = [&](const char *s, int ar) { return x.nargs == ar && sbx_eqs(x.name, x.nn, s); };
    auto fail = [&](const char *w) { JQ_FAIL(J, w); return 0; };
    const int *A = x.args;
    // ---- arity 0
    if (is("empty", 0)) return 1;
    if (is("not", 0)) return jl_push(J, out, jq_bool(J, !jq_truthy(in))) ? 1 : 0;
    if (is("length", 0)) {
        switch (in->k) {
            case JV_NULL: return jl_push(J, out, jq_num(J, 0)) ? 1 : 0;
            case JV_NUM: return jl_push(J, out, jq_num(J, in->d < 0 ? -in->d : in->d)) ? 1 : 0;
            case JV_STR: return jl_push(J, out, jq_num(J, jq_cplen(in->s, in->n))) ? 1 : 0;
            case JV_ARR: case JV_OBJ: return jl_push(J, out, jq_num(J, in->n)) ? 1 : 0;
        }
        jq_rt_msg(J, 0, in, "has no length"); return 0;
    }
    if (is("utf8bytelength", 0)) { if (in->k != JV_STR) return fail("jq: utf8bytelength"); return jl_push(J, out, jq_num(J, in->n)) ? 1 : 0; }
    if (is("type", 0)) {
        static const char *tn[] = {"null", "boolean", "boolean", "number", "string", "array", "object"};
        return jl_push(J, out, jq_str(J, (const uint8_t *)tn[in->k], sbx_strlen(tn[in->k]))) ? 1 : 0;
    }
    if (is("keys", 0) || is("keys_unsorted", 0)) {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (in->k == JV_OBJ) {
            int *ix = x.name[4] == '_' ? 0 : jq_sorted_keys(J, in);
            for (uint32_t k = 0; k < in->n; k++) { uint32_t q = ix ? (uint32_t)ix[k] : k; if (!jl_push(J, &L, jq_str(J, in->key[q].p, in->key[q].n))) return 0; }
        } else if (in->k == JV_ARR) { for (uint32_t k = 0; k < in->n; k++) if (!jl_push(J, &L, jq_num(J, k))) return 0; }
        else { jq_rt_msg(J, 0, in, "has no keys"); return 0; }
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("add", 0)) {
        if (in->k != JV_ARR && in->k != JV_OBJ) return fail("jq: add of a scalar");
        Jv *acc = J->vnull;
        for (uint32_t k = 0; k < in->n; k++) { acc = jq_arith(J, '+', acc, in->a[k]); if (J->why) return 0; }
        return jl_push(J, out, acc) ? 1 : 0;
    }
    if (is("any", 0) || is("all", 0)) {
        if (in->k != JV_ARR) return fail("jq: any / all of a non-array");
        bool any = x.name[1] == 'n', r = !any;
        for (uint32_t k = 0; k < in->n; k++) { bool t = jq_truthy(in->a[k]); if (any && t) r = true; if (!any && !t) r = false; }
        return jl_push(J, out, jq_bool(J, r)) ? 1 : 0;
    }
    if (is("flatten", 0) || is("flatten", 1)) {
        double depth = 1e9;
        if (x.nargs == 1) { Jv *d = jq_one(J, P, A[0], in, env); if (!d) return 0; if (d->k != JV_NUM || d->d < 0) return fail("jq: flatten depth"); depth = d->d; }
        if (in->k != JV_ARR) return fail("jq: flatten of a non-array");
        JqList L; L.v = 0; L.n = L.cap = 0;
        struct It { Jv *a; uint32_t i; int d; };
        It *st = (It *)sbx_alloc(J->A, sizeof(It) * 64); int sp = 0;
        if (!st) return fail("out of memory");
        st[sp++] = It{in, 0, 0};
        while (sp) {
            It &t = st[sp - 1];
            if (t.i >= t.a->n) { sp--; continue; }
            Jv *e = t.a->a[t.i++];
            if (e->k == JV_ARR && t.d < depth) { if (sp >= 64) return fail("jq: flatten depth"); st[sp++] = It{e, 0, t.d + 1}; }
            else if (!jl_push(J, &L, e)) return 0;
        }
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("floor", 0) || is("sqrt", 0)) {
        if (in->k != JV_NUM) return fail("jq: floor / sqrt of a non-number");
        return jl_push(J, out, jq_num(J, x.name[0] == 'f' ? floor(in->d) : sqrt(in->d))) ? 1 : 0;
    }
    if (is("tostring", 0)) return jl_push(J, out, in->k == JV_STR ? in : jq_tojson(J, in)) ? 1 : 0;
    if (is("tojson", 0)) return jl_push(J, out, jq_tojson(J, in)) ? 1 : 0;
    if (is("tonumber", 0)) {
        if (in->k == JV_NUM) return jl_push(J, out, in) ? 1 : 0;
        if (in->k != JV_STR) return fail("jq: tonumber");
        double d;
        if (!num_parse_fast(in->s, in->n, &d)) return fail("jq: tonumber of this string");
        return jl_push(J, out, jq_num(J, d)) ? 1 : 0;
    }
    if (is("fromjson", 0)) {
        if (in->k != JV_STR) return fail("jq: fromjson");
        uint32_t i = 0; Jv *v = jq_parse_value(J, in->s, in->n, &i);
        if (!v) return 0;
        while (i < in->n && jq_ws(in->s[i])) i++;
        if (i != in->n) return fail("jq: fromjson trailing text");
        return jl_push(J, out, v) ? 1 : 0;
    }
    if (is("ascii_downcase", 0) || is("ascii_upcase", 0)) {
        if (in->k != JV_STR) { jq_rt_msg(J, "explode input must be a string", 0, 0); return 0; }
        uint8_t *b = (uint8_t *)sbx_alloc(J->A, in->n + 1);
        if (!b) return fail("out of memory");
        bool dn = x.name[6] == 'd';
        for (uint32_t k = 0; k < in->n; k++) { uint8_t c = in->s[k]; if (dn && c >= 'A' && c <= 'Z') c += 32; if (!dn && c >= 'a' && c <= 'z') c -= 32; b[k] = c; }
        return jl_push(J, out, jq_str(J, b, in->n)) ? 1 : 0;
    }
    if (is("sort", 0) || is("unique", 0) || is("min", 0) || is("max", 0) || is("reverse", 0)) {
        if (in->k != JV_ARR && x.name[0] == 's') { jq_rt_msg(J, 0, in, "cannot be sorted, as it is not an array"); return 0; }
        if (in->k != JV_ARR) return fail("jq: sort of a non-array");
        int n = (int)in->n;
        if (x.name[0] == 'r') {
            JqList L; L.v = 0; L.n = L.cap = 0;
            for (int k = n - 1; k >= 0; k--) if (!jl_push(J, &L, in->a[k])) return 0;
            return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
        }
        if (x.name[0] == 'm') {
            if (!n) return jl_push(J, out, J->vnull) ? 1 : 0;
            bool mn = x.name[1] == 'i'; Jv *best = in->a[0];
            for (int k = 1; k < n; k++) { int c = jq_cmp(J, in->a[k], best); if (mn ? c < 0 : c >= 0) best = in->a[k]; }
            return jl_push(J, out, best) ? 1 : 0;
        }
        int *ix = jq_sortperm(J, in->a, n);
        if (!ix) return 0;
        JqList L; L.v = 0; L.n = L.cap = 0;
        for (int k = 0; k < n; k++) {
            if (x.name[0] == 'u' && L.n && jq_cmp(J, L.v[L.n - 1], in->a[ix[k]]) == 0) continue;
            if (!jl_push(J, &L, in->a[ix[k]])) return 0;
        }
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("to_entries", 0)) {
        if (in->k != JV_OBJ && in->k != JV_ARR) { jq_rt_msg(J, 0, in, "has no keys"); return 0; }   // keys_unsorted
        if (in->k != JV_OBJ) return fail("jq: to_entries of a non-object");
        JqList L; L.v = 0; L.n = L.cap = 0;
        for (uint32_t k = 0; k < in->n; k++) {
            Jv *e = jq_objset(J, 0, (const uint8_t *)"key", 3, jq_str(J, in->key[k].p, in->key[k].n));
            e = jq_objset(J, e, (const uint8_t *)"value", 5, in->a[k]);
            if (!jl_push(J, &L, e)) return 0;
        }
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("from_entries", 0)) {
        if (in->k != JV_ARR) return fail("jq: from_entries of a non-array");
        Jv *o = jq_new(J, JV_OBJ);
        for (uint32_t k = 0; k < in->n; k++) {
            Jv *e = in->a[k];
            if (e->k != JV_OBJ) return fail("jq: from_entries entry");
            Jv *key = jq_get(e, (const uint8_t *)"key", 3), *val = jq_get(e, (const uint8_t *)"value", 5);
            if (!key || key->k != JV_STR) return fail("jq: from_entries key form");
            o = jq_objset(J, o, key->s, key->n, val ? val : J->vnull);
        }
        return jl_push(J, out, o) ? 1 : 0;
    }
    if (is("first", 0) || is("last", 0)) {
        Jv *i = jq_num(J, x.name[0] == 'f' ? 0 : -1);
        Jv *r = jq_index(J, in, i);
        return (!J->why && jl_push(J, out, r)) ? 1 : 0;
    }
    if (is("values", 0) || is("nulls", 0) || is("booleans", 0) || is("numbers", 0) || is("strings", 0) || is("arrays", 0) ||
        is("objects", 0) || is("iterables", 0) || is("scalars", 0)) {
        bool keep;
        switch (x.name[0]) {
            case 'v': keep = in->k != JV_NULL; break;
            case 'n': keep = x.name[1] == 'u' && x.name[2] == 'l' ? in->k == JV_NULL : in->k == JV_NUM; break;
            case 'b': keep = in->k == JV_TRUE || in->k == JV_FALSE; break;
            case 's': keep = x.name[1] == 't' ? in->k == JV_STR : !(in->k == JV_ARR || in->k == JV_OBJ); break;
            case 'a': keep = in->k == JV_ARR; break;
            case 'o': keep = in->k == JV_OBJ; break;
            default: keep = in->k == JV_ARR || in->k == JV_OBJ;
        }
        return (keep ? jl_push(J, out, in) : true) ? 1 : 0;
    }
    if (is("recurse", 0)) { JqNode r; memset(&r, 0, sizeof(r)); r.k = Q_RECURSE; JqProg tmp = *P; (void)tmp; JqList L; L.v = 0; L.n = L.cap = 0;
        // same as ..
        JqList st; st.v = 0; st.n = st.cap = 0;
        if (!jl_push(J, &st, in)) return 0;
        while (st.n) { Jv *v = st.v[--st.n]; if (!jl_push(J, out, v)) return 0; if (v->k == JV_ARR || v->k == JV_OBJ) for (int k = (int)v->n - 1; k >= 0; k--) if (!jl_push(J, &st, v->a[k])) return 0; }
        (void)L; return 1;
    }
    return -1;
}
SBX_HD static SBX_NOINLINE int jq_call1(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    auto is = [&](const char *s, int ar) { return x.nargs == ar && sbx_eqs(x.name, x.nn, s); };
    auto fail = [&](const char *w) { JQ_FAIL(J, w); return 0; };
    const int *A = x.args;
    // ---- arity 1 (filters evaluated per element)
    if (is("map", 1)) {
        if (in->k != JV_ARR && in->k != JV_OBJ) { jq_rt_iter(J, in); return 0; }   // def map(f): [.[] | f];
        JqList L; L.v = 0; L.n = L.cap = 0;
        for (uint32_t k = 0; k < in->n; k++) if (!jq_eval(J, P, A[0], in->a[k], env, &L)) return 0;
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("map_values", 1)) {
        if (in->k != JV_ARR && in->k != JV_OBJ) return fail("jq: map_values of a scalar");
        if (in->k == JV_OBJ) {
            Jv *o = jq_new(J, JV_OBJ);
            for (uint32_t k = 0; k < in->n; k++) { Jv *v = jq_one(J, P, A[0], in->a[k], env); if (!v) return 0; o = jq_objset(J, o, in->key[k].p, in->key[k].n, v); }
            return jl_push(J, out, o) ? 1 : 0;
        }
        JqList L; L.v = 0; L.n = L.cap = 0;
        for (uint32_t k = 0; k < in->n; k++) { Jv *v = jq_one(J, P, A[0], in->a[k], env); if (!v || !jl_push(J, &L, v)) return 0; }
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("select", 1)) {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (!jq_eval(J, P, A[0], in, env, &L)) { (J->rP = P, J->rx = &x, J->rin = in, J->renv = env, J->rout = out, jq_rt_partial(J, &L)); return 0; }
        for (int k = 0; k < L.n; k++) if (jq_truthy(L.v[k]) && !jl_push(J, out, in)) return 0;
        return 1;
    }
    if (is("has", 1)) {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (!jq_eval(J, P, A[0], in, env, &L)) return 0;
        for (int k = 0; k < L.n; k++) {
            Jv *key = L.v[k];
            if (in->k == JV_OBJ && key->k == JV_STR) { if (!jl_push(J, out, jq_bool(J, jq_get(in, key->s, key->n) != 0))) return 0; }
            else if (in->k == JV_ARR && key->k == JV_NUM) { if (!jl_push(J, out, jq_bool(J, key->d >= 0 && key->d < in->n))) return 0; }
            else {
                // jv_has: "Cannot check whether TYPE has a KEYTYPE key"
                SbxBuf *bf = jq_rt_begin(J, 80); if (!bf) return 0;
                sb_s(bf, "Cannot check whether "); sb_s(bf, jq_kname(in->k)); sb_s(bf, " has a "); sb_s(bf, jq_kname(key->k)); sb_s(bf, " key");
                jq_rt_end(J, bf); return 0;
            }
        }
        return 1;
    }
    return -1;
}
SBX_HD static SBX_NOINLINE int jq_call1b(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    auto is = [&](const char *s, int ar) { return x.nargs == ar && sbx_eqs(x.name, x.nn, s); };
    auto fail = [&](const char *w) { JQ_FAIL(J, w); return 0; };
    const int *A = x.args;
    if (is("sort_by", 1) || is("group_by", 1) || is("unique_by", 1) || is("min_by", 1) || is("max_by", 1)) {
        if (in->k != JV_ARR) return fail("jq: sort_by of a non-array");
        int n = (int)in->n;
        Jv **keys = (Jv **)sbx_alloc(J->A, sizeof(Jv *) * (n + 1));
        if (!keys) return fail("out of memory");
        for (int k = 0; k < n; k++) { JqList L; L.v = 0; L.n = L.cap = 0; if (!jq_eval(J, P, A[0], in->a[k], env, &L)) return 0; keys[k] = jq_arr(J, &L); }
        char c0 = (char)x.name[0], c1 = (char)x.name[1];
        if (c0 == 'm') {
            if (!n) return jl_push(J, out, J->vnull) ? 1 : 0;
            bool mn = c1 == 'i'; int best = 0;
            for (int k = 1; k < n; k++) { int c = jq_cmp(J, keys[k], keys[best]); if (mn ? c < 0 : c >= 0) best = k; }
            return jl_push(J, out, in->a[best]) ? 1 : 0;
        }
        int *ix = jq_sortperm(J, keys, n);
        if (!ix) return 0;
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (c0 == 's') { for (int k = 0; k < n; k++) if (!jl_push(J, &L, in->a[ix[k]])) return 0; return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0; }
        // groups of equal keys
        for (int k = 0; k < n;) {
            JqList G; G.v = 0; G.n = G.cap = 0;
            int e = k;
            while (e < n && jq_cmp(J, keys[ix[e]], keys[ix[k]]) == 0) { if (!jl_push(J, &G, in->a[ix[e]])) return 0; e++; }
            if (!jl_push(J, &L, c0 == 'g' ? jq_arr(J, &G) : G.v[0])) return 0;
            k = e;
        }
        return jl_push(J, out, jq_arr(J, &L)) ? 1 : 0;
    }
    if (is("any", 1) || is("all", 1)) {
        if (in->k != JV_ARR && in->k != JV_OBJ) return fail("jq: any(f) of a scalar");
        bool any = x.name[1] == 'n', r = !any;
        for (uint32_t k = 0; k < in->n; k++) {
            JqList L; L.v = 0; L.n = L.cap = 0;
            if (!jq_eval(J, P, A[0], in->a[k], env, &L)) return 0;
            for (int q = 0; q < L.n; q++) { bool t = jq_truthy(L.v[q]); if (any && t) r = true; if (!any && !t) r = false; }
        }
        return jl_push(J, out, jq_bool(J, r)) ? 1 : 0;
    }
    if (is("first", 1) || is("last", 1)) {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (!jq_eval(J, P, A[0], in, env, &L)) {
            if (!(J->rt && L.n && x.name[0] == 'f')) return 0;
            J->rt = false; J->why = 0;                  // def first(f): label $out | f | ., break $out;  (never sees the error)
        }
        if (!L.n) return 1;
        return jl_push(J, out, x.name[0] == 'f' ? L.v[0] : L.v[L.n - 1]) ? 1 : 0;
    }
    if (is("limit", 2)) {
        Jv *n = jq_one(J, P, A[0], in, env);
        if (!n || n->k != JV_NUM) return fail("jq: limit count");
        // jq 1.6: label $out | foreach f as $item (0; .+1; $item, if . >= $n then break $out ..): limit(0; f) gives
        // f's first output; a negative count gives all of f
        double lim = n->d == 0 ? 1 : n->d;
        JqList L; L.v = 0; L.n = L.cap = 0;
        bool good = jq_eval(J, P, A[1], in, env, &L);
        if (!good && !J->rt) return 0;
        if (!good && lim > 0 && L.n >= lim) { J->rt = false; J->why = 0; good = true; }   // stopped before the error
        const char *w = J->why; J->why = 0;
        for (int k = 0; k < L.n && (lim < 0 || k < lim); k++) if (!jl_push(J, out, L.v[k])) return 0;
        J->why = w;
        return good ? 1 : 0;
    }
    if (is("range", 1) || is("range", 2)) {
        Jv *a = jq_one(J, P, A[0], in, env), *b = x.nargs == 2 ? jq_one(J, P, A[1], in, env) : 0;
        if (!a || (x.nargs == 2 && !b)) return 0;
        double lo = x.nargs == 2 ? a->d : 0, hi = x.nargs == 2 ? b->d : a->d;
        if (a->k != JV_NUM || (b && b->k != JV_NUM) || hi - lo > 1e6) return fail("jq: range");
        for (double v = lo; v < hi; v = NUM_ADD(v, 1.0)) if (!jl_push(J, out, jq_num(J, v))) return 0;
        return 1;
    }
    if (is("with_entries", 1)) {
        if (in->k != JV_OBJ) return fail("jq: with_entries of a non-object");
        Jv *o = jq_new(J, JV_OBJ);
        for (uint32_t k = 0; k < in->n; k++) {
            Jv *e = jq_objset(J, 0, (const uint8_t *)"key", 3, jq_str(J, in->key[k].p, in->key[k].n));
            e = jq_objset(J, e, (const uint8_t *)"value", 5, in->a[k]);
            JqList L; L.v = 0; L.n = L.cap = 0;
            if (!jq_eval(J, P, A[0], e, env, &L)) return 0;
            for (int q = 0; q < L.n; q++) {
                Jv *r = L.v[q];
                if (r->k != JV_OBJ) return fail("jq: with_entries result");
                Jv *key = jq_get(r, (const uint8_t *)"key", 3), *val = jq_get(r, (const uint8_t *)"value", 5);
                if (!key || key->k != JV_STR) return fail("jq: with_entries key form");
                o = jq_objset(J, o, key->s, key->n, val ? val : J->vnull);
            }
        }
        return jl_push(J, out, o) ? 1 : 0;
    }
    return -1;
}
SBX_HD static SBX_NOINLINE int jq_callv(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    auto is = [&](const char *s, int ar) { return x.nargs == ar && sbx_eqs(x.name, x.nn, s); };
    auto fail = [&](const char *w) { JQ_FAIL(J, w); return 0; };
    const int *A = x.args;
    // ---- arity 1, value arguments (each output of the argument)
    if (x.nargs >= 1) {
        JqList L; L.v = 0; L.n = L.cap = 0;
        if (!jq_eval(J, P, A[0], in, env, &L)) return 0;
        for (int k = 0; k < L.n; k++) {
            Jv *a = L.v[k];
            if (is("contains", 1)) { bool r = jq_contains(J, in, a); if (J->why || !jl_push(J, out, jq_bool(J, r))) return 0; continue; }
            if (is("inside", 1)) { bool r = jq_contains(J, a, in); if (J->why || !jl_push(J, out, jq_bool(J, r))) return 0; continue; }
            if (is("startswith", 1) || is("endswith", 1)) {
                if (in->k != JV_STR || a->k != JV_STR) { jq_rt_msg(J, x.name[0] == 's' ? "startswith() requires string inputs" : "endswith() requires string inputs", 0, 0); return 0; }
                bool r = a->n <= in->n && (x.name[0] == 's' ? sbx_eq(in->s, a->n, a->s, a->n) : sbx_eq(in->s + in->n - a->n, a->n, a->s, a->n));
                if (!jl_push(J, out, jq_bool(J, r))) return 0;
                continue;
            }
            if (is("ltrimstr", 1) || is("rtrimstr", 1)) {
                Jv *r = in;
                if (in->k == JV_STR && a->k == JV_STR && a->n <= in->n) {
                    if (x.name[0] == 'l' && sbx_eq(in->s, a->n, a->s, a->n)) r = jq_str(J, in->s + a->n, in->n - a->n);
                    if (x.name[0] == 'r' && sbx_eq(in->s + in->n - a->n, a->n, a->s, a->n)) r = jq_str(J, in->s, in->n - a->n);
                }
                if (!jl_push(J, out, r)) return 0;
                continue;
            }
            if (is("split", 1)) {
                if (in->k != JV_STR || a->k != JV_STR) { jq_rt_msg(J, "split input and separator must be strings", 0, 0); return 0; }
                if (a->n == 0) return fail("jq: split by \"\"");
                JqList R; R.v = 0; R.n = R.cap = 0;
                if (in->n) {
                    uint32_t b = 0;
                    for (uint32_t i = 0; i + a->n <= in->n;) { if (sbx_eq(in->s + i, a->n, a->s, a->n)) { if (!jl_push(J, &R, jq_str(J, in->s + b, i - b))) return 0; i += a->n; b = i; } else i++; }
                    if (!jl_push(J, &R, jq_str(J, in->s + b, in->n - b))) return 0;
                }
                if (!jl_push(J, out, jq_arr(J, &R))) return 0;
                continue;
            }
            if (is("join", 1)) {
                if ((in->k == JV_NULL || in->k == JV_NUM || in->k == JV_STR || in->k == JV_TRUE || in->k == JV_FALSE) && a->k == JV_STR) { jq_rt_iter(J, in); return 0; }
                if (in->k != JV_ARR || a->k != JV_STR) return fail("jq: join types");
                if (!in->n) { if (!jl_push(J, out, jq_str(J, (const uint8_t *)"", 0))) return 0; continue; }
                Jv *acc = jq_str(J, (const uint8_t *)"", 0);
                for (uint32_t q = 0; q < in->n; q++) {
                    Jv *e = in->a[q];
                    Jv *t = e->k == JV_NULL ? jq_str(J, (const uint8_t *)"", 0) : e->k == JV_STR ? e : (e->k == JV_ARR || e->k == JV_OBJ) ? 0 : jq_tojson(J, e);
                    if (q) acc = jq_concat(J, acc->s, acc->n, a->s, a->n);
                    if (!t) { jq_rt_bin(J, acc, e, "cannot be added"); return 0; }   // jq 1.6's join: . + $x + $i
                    acc = jq_concat(J, acc->s, acc->n, t->s, t->n);
                }
                if (!jl_push(J, out, acc)) return 0;
                continue;
            }
            if (is("test", 1) || is("test", 2) || is("sub", 2) || is("gsub", 2) || is("sub", 3) || is("gsub", 3)) {
                const bool sub0 = x.name[0] != 't';
                if (in->k != JV_STR && !sub0) { jq_rt_msg(J, 0, in, "cannot be matched, as it is not a string"); return 0; }
                if (in->k != JV_STR) return fail("jq: regex on a non-string");
                if (!jq_ascii(in)) return fail("jq: regex on non-ASCII text");
                bool sub = x.name[0] != 't';
                Jv *flags = 0;
                int fi = sub ? 2 : 1;
                if (x.nargs > fi) { flags = jq_one(J, P, A[fi], in, env); if (!flags) return 0; }
                bool global = false;
                SbxRe *R = jq_re(J, a, flags, &global);
                if (!R) return 0;
                int ms, me;
                if (!sub) {
                    bool m = sbx_re_search(R, in->s, (int)in->n, 0, &ms, &me, J->S->C->re_scratch);
                    if (R->over) return fail("jq: regex budget");
                    if (!jl_push(J, out, jq_bool(J, m))) return 0;
                    continue;
                }
                if (x.name[0] == 'g') global = true;
                Jv *empty = jq_new(J, JV_OBJ);
                Jv *rep = jq_one(J, P, A[1], empty, env);
                if (!rep) return 0;
                if (rep->k != JV_STR) return fail("jq: replacement is not a string");
                SbxBuf o; o.cap = in->n * 2 + rep->n * 8 + 64; o.p = (uint8_t *)sbx_alloc(J->A, o.cap); o.n = 0; o.trunc = 0;
                if (!o.p) return fail("out of memory");
                uint32_t pos = 0;
                while (pos <= in->n) {
                    if (!sbx_re_search(R, in->s, (int)in->n, (int)pos, &ms, &me, J->S->C->re_scratch)) break;
                    if (me == ms) return fail("jq: regex matching the empty string");
                    sb_put(&o, in->s + pos, (uint32_t)ms - pos);
                    sb_put(&o, rep->s, rep->n);
                    pos = (uint32_t)me;
                    if (!global) break;
                }
                if (R->over) return fail("jq: regex budget");
                sb_put(&o, in->s + pos, in->n - pos);
                if (o.trunc) return fail("jq: sub result too long");
                if (!jl_push(J, out, jq_str(J, o.p, o.n))) return 0;
                continue;
            }
            return fail("jq: builtin not on the GPU");
        }
        return 1;
    }
    return 0;
}
SBX_HD static SBX_NOINLINE bool jq_call(JqCtx *J, const JqProg *P, const JqNode &x, Jv *in, const JqEnv *env, JqList *out) {
    int r = jq_call0(J, P, x, in, env, out);
    if (r < 0) r = jq_call1(J, P, x, in, env, out);
    if (r < 0) r = jq_call1b(J, P, x, in, env, out);
    if (r < 0) { if (x.nargs >= 1) r = jq_callv(J, P, x, in, env, out); else { JQ_FAIL(J, "jq: builtin not on the GPU"); r = 0; } }
    return r > 0 && !J->why;
}

// ------------------------------------------------------------------ jq [-c -r -j -n -s -S -e --tab --indent n --arg k v --argjson k j] filter [files]
// ------------------------------------------------------------------ jq 1.6's parse errors (jv_parse.c's scanner)
// Replays jq's tokenizer over the input text: counts the top-level values it completes before the first error and
// gives that error's message, line and column exactly as jq prints them. decline: a form not modeled here.
struct JqPErr { const char *msg; bool eof, decline; uint32_t line, col, nvals; };
SBX_HD static SBX_NOINLINE void jq_jvp_check(SbxArena *Ar, const uint8_t *d, uint32_t n, JqPErr *E) {
    E->msg = 0; E->eof = false; E->decline = false; E->line = 1; E->col = 0; E->nvals = 0;
    // stack kinds: 'A' array (+count), 'O' object (+count), 'K' a key (string) waiting for its value
    const int MAXD = 512;
    uint8_t *kind = (uint8_t *)sbx_alloc(Ar, MAXD); uint32_t *cnt = (uint32_t *)sbx_alloc(Ar, 4 * MAXD); int sp = 0;   // arena: GPU stack
    if (!kind || !cnt) { E->decline = true; return; }
    int next = 0;                      // p->next: 0 none, 1 a value, 2 a string value
    bool instr = false, esc = false; uint32_t tok = 0, tok0 = 0; int ucount = 0;
    auto lit = [&](uint32_t end) -> const char * {      // check_literal over d[tok0, end)
        if (!tok) return 0;
        const uint8_t *t = d + tok0; uint32_t L = tok; tok = 0;
        const char *pat = 0;
        if (t[0] == 't') pat = "true"; else if (t[0] == 'f') pat = "false";
        else if (t[0] == 'n') pat = (L == 3) ? "nan" : "null";
        (void)end;
        if (pat) {
            uint32_t pl = 0; while (pat[pl]) pl++;
            if (L != pl) return "Invalid literal";
            for (uint32_t k = 0; k < pl; k++) if (t[k] != (uint8_t)pat[k]) return "Invalid literal";
            if (t[0] == 'n' && L == 3) { E->decline = true; return 0; }   // nan
        } else {
            // a number as strtod reads it: [+-] digits [. digits] [eE [+-] digits]; anything else (hex, inf) declines
            uint32_t k = 0; bool dig = false;
            if (k < L && (t[k] == '+' || t[k] == '-')) k++;
            while (k < L && t[k] >= '0' && t[k] <= '9') { k++; dig = true; }
            if (k < L && t[k] == '.') { k++; while (k < L && t[k] >= '0' && t[k] <= '9') { k++; dig = true; } }
            if (dig && k < L && (t[k] == 'e' || t[k] == 'E')) {
                uint32_t q = k + 1; if (q < L && (t[q] == '+' || t[q] == '-')) q++;
                bool ed = false; while (q < L && t[q] >= '0' && t[q] <= '9') { q++; ed = true; }
                if (ed) k = q;
            }
            for (uint32_t z = 0; z < L; z++) if (t[z] == 'x' || t[z] == 'X' || t[z] == 'i' || t[z] == 'I' || t[z] == 'n' || t[z] == 'N') { if (dig && k != L) { E->decline = true; return 0; } }
            if (!dig || k != L) return "Invalid numeric literal";
            if (t[0] == '+') { E->decline = true; return 0; }
        }
        if (next) return "Expected separator between values";
        next = 1; return 0;
    };
    auto done = [&]() { if (sp == 0 && next) { E->nvals++; next = 0; } };
    for (uint32_t i = 0; i < n; i++) {
        uint8_t ch = d[i];
        E->col++;
        if (ch == '\n') { E->line++; E->col = 0; }
        if (ch == 036) { E->decline = true; return; }
        const char *m = 0;
        if (instr) {
            if (esc) {
                esc = false;
                if (ch == 'u') ucount = 4;
                else if (!(ch == '"' || ch == '\\' || ch == '/' || ch == 'b' || ch == 'f' || ch == 'n' || ch == 'r' || ch == 't')) { E->decline = true; return; }
            } else if (ucount) {
                bool hx = (ch >= '0' && ch <= '9') || ((ch | 32) >= 'a' && (ch | 32) <= 'f');
                if (!hx) { E->decline = true; return; }
                ucount--;
            } else if (ch == '\\') esc = true;
            else if (ch == '"') {
                instr = false;
                if (next) m = "Expected separator between values"; else next = 2;
            }
            if (m) { E->msg = m; return; }
            done();
            continue;
        }
        const bool ws = ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
        const bool st = ch == '[' || ch == ',' || ch == ']' || ch == '{' || ch == ':' || ch == '}';
        if (!ws && !st && ch != '"') { if (!tok) tok0 = i; tok++; continue; }
        m = lit(i);
        if (E->decline) return;
        if (!m && st) {
            switch (ch) {
            case '[': case '{':
                if (next) { m = "Expected separator between values"; break; }
                if (sp >= MAXD) { E->decline = true; return; }
                kind[sp] = ch == '[' ? 'A' : 'O'; cnt[sp] = 0; sp++;
                break;
            case ':':
                if (!next) { m = "Expected string key before ':'"; break; }
                if (sp == 0 || kind[sp - 1] != 'O') { m = "':' not as part of an object"; break; }
                if (next != 2) { m = "Object keys must be strings"; break; }
                if (sp >= MAXD) { E->decline = true; return; }
                kind[sp] = 'K'; cnt[sp] = 0; sp++; next = 0;
                break;
            case ',':
                if (!next) { m = "Expected value before ','"; break; }
                if (sp == 0) { m = "',' not as part of an object or array"; break; }
                if (kind[sp - 1] == 'A') { cnt[sp - 1]++; next = 0; }
                else if (kind[sp - 1] == 'K') { sp--; cnt[sp - 1]++; next = 0; }
                else m = "Objects must consist of key:value pairs";
                break;
            case ']':
                if (sp == 0 || kind[sp - 1] != 'A') { m = "Unmatched ']'"; break; }
                if (next) cnt[sp - 1]++;
                else if (cnt[sp - 1] != 0) { m = "Expected another array element"; break; }
                sp--; next = 1;
                break;
            case '}':
                if (sp == 0) { m = "Unmatched '}'"; break; }
                if (next) {
                    if (kind[sp - 1] != 'K') { m = "Objects must consist of key:value pairs"; break; }
                    sp--; cnt[sp - 1]++;
                } else {
                    if (kind[sp - 1] != 'O') { m = "Unmatched '}'"; break; }
                    if (cnt[sp - 1] != 0) { m = "Expected another key-value pair"; break; }
                }
                sp--; next = 1;
                break;
            }
        }
        if (ch == '"' && !m) instr = true;
        if (m) { E->msg = m; return; }
        done();
    }
    // end of input
    if (instr) { E->msg = "Unfinished string"; E->eof = true; return; }
    const char *m = lit(n);
    if (E->decline) return;
    if (m) { E->msg = m; E->eof = true; return; }
    if (sp != 0) { E->msg = "Unfinished JSON term"; E->eof = true; return; }
    done();
}

// A file's text for jq (-f, --slurpfile, --rawfile, inputs); false: jq's error printed (*st = 2) or decline.
SBX_HD static SBX_NOINLINE bool jq_readf(SbxSh *S, SbxIO *io, const SbxArg &f, const uint8_t **d, uint32_t *n, int *st) {
    if (sbx_eqs(f.p, f.n, "-") || sbx_eqs(f.p, f.n, "/dev/stdin")) { *d = io->in; *n = io->nin; io->took = 1; return true; }
    if (sbx_eqs(f.p, f.n, "/dev/null")) { *d = (const uint8_t *)""; *n = 0; return true; }
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    int r = sbx_path_norm(S->cwd, S->ncwd, f.p, f.n, rel);
    if (r < 0) { S->why = "path outside workspace"; return false; }
    int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
    if (idx == -1) { sb_s(io->err, "jq: error: Could not open file "); sb_put(io->err, f.p, f.n); sb_s(io->err, ": No such file or directory\n"); *st = 2; return false; }
    if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { S->why = "jq: a directory as a file"; return false; }
    *d = sbx_vfs_data(S->C->V, idx); *n = S->C->V->ino[idx].size;
    return true;
}
// Several input files as one text (jq's parser runs across them); missing ones are reported and skipped (*st = 2).
SBX_HD static SBX_NOINLINE bool jq_cat_files(SbxSh *S, SbxIO *io, const SbxArg *files, int nf, const uint8_t **d, uint32_t *dn, int *st) {
    const uint8_t **fdp = (const uint8_t **)sbx_alloc(S->C->A, sizeof(uint8_t *) * nf); uint32_t *fdn = (uint32_t *)sbx_alloc(S->C->A, 4ull * nf);
    if (!fdp || !fdn) return false;
    uint64_t tot = 0;
    for (int k = 0; k < nf; k++) {
        int fs = 0;
        if (!jq_readf(S, io, files[k], &fdp[k], &fdn[k], &fs)) { if (!fs) return false; *st = fs; fdp[k] = 0; fdn[k] = 0; continue; }
        tot += fdn[k];
    }
    uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, tot + 1);
    if (!b) return false;
    uint64_t q = 0;
    for (int k = 0; k < nf; k++) for (uint32_t z = 0; z < fdn[k]; z++) b[q++] = fdp[k][z];
    *d = b; *dn = (uint32_t)tot;
    return true;
}

// $ENV: the exported variables (in the order the shell made them; jq reads environ), bound in front of env
SBX_HD static SBX_NOINLINE JqEnv *jq_env_bind(JqCtx *J, SbxSh *S, JqEnv *env) {
    Jv *o = jq_new(J, JV_OBJ);
    int ne = 0; for (int k = 0; k < S->nvar; k++) if ((S->var[k].flags & SHV_EXPORT) && !(S->var[k].flags & SHV_ANY_ARR)) ne++;
    SbxArg *ks = (SbxArg *)sbx_alloc(J->A, sizeof(SbxArg) * (ne + 1)); Jv **vs = (Jv **)sbx_alloc(J->A, sizeof(Jv *) * (ne + 1));
    JqEnv *e = (JqEnv *)sbx_alloc(J->A, sizeof(JqEnv));
    if (!ks || !vs || !e) return 0;
    int q = 0;
    for (int k = 0; k < S->nvar; k++) {
        const ShVar &v = S->var[k];
        if (!(v.flags & SHV_EXPORT) || (v.flags & SHV_ANY_ARR)) continue;
        if (!jq_utf8_ok(v.val, v.vlen)) { S->why = "jq: $ENV with invalid UTF-8"; return 0; }
        ks[q] = SbxArg{v.name, v.nlen}; vs[q] = jq_str(J, v.val, v.vlen); q++;
    }
    o->key = ks; o->a = vs; o->n = (uint32_t)q;
    e->name = (const uint8_t *)"ENV"; e->nn = 3; e->v = o; e->next = env;
    return e;
}
// --slurpfile NAME FILE (raw: --rawfile): the variable, bound in front of env; 0: error printed (*st) or decline
SBX_HD static SBX_NOINLINE JqEnv *jq_file_var(JqCtx *J, SbxSh *S, SbxIO *io, const SbxArg &name, const SbxArg &file, bool raw, JqEnv *env, int *st) {
    const uint8_t *fd; uint32_t fdn;
    if (!jq_readf(S, io, file, &fd, &fdn, st)) return 0;
    JqEnv *e = (JqEnv *)sbx_alloc(J->A, sizeof(JqEnv));
    if (!e) return 0;
    e->name = name.p; e->nn = name.n; e->next = env;
    if (raw) {
        if (!jq_utf8_ok(fd, fdn)) { S->why = "jq: invalid UTF-8"; return 0; }
        e->v = jq_str(J, fd, fdn);
    } else {
        JqList vs; vs.v = 0; vs.n = vs.cap = 0;
        for (uint32_t q = 0;;) {
            while (q < fdn && jq_ws(fd[q])) q++;
            if (q >= fdn) break;
            Jv *x = jq_parse_value(J, fd, fdn, &q);
            if (!x) { S->why = J->why ? J->why : "jq input"; return 0; }
            if (!jl_push(J, &vs, x)) return 0;
        }
        e->v = jq_arr(J, &vs);
    }
    return e;
}

struct JqPrep {                 // jq_prepare's options for jq_compile / jq_inputs
    JqCtx *J; const uint8_t *filt; uint32_t nfilt; bool nullin, rawin, slurp, stdin_prog;
    SbxArg *files; int nf, fl, indent; JqEnv *env; JqProg *P; int root;
};
struct JqRunArgs { JqPrep *Q; JqCtx *J; const JqProg *P; int root; JqList ins; const JqEnv *env; int fl, indent, fstatus;
                  // where jq 1.6 says an input value is, for its runtime errors: lmode 0 "<unknown>" (-n), 1 LABEL:LINE
                  // (endp[k]: the offset of the byte that completed value k, dn: at EOF), 2 not modeled
                  int lmode; const uint8_t *lab; uint32_t nlab; const uint8_t *d; uint32_t dn; uint32_t *endp; };
// jq_util_input_next_input reads its input with fgets(buf, 4096): the line count is the number of chunks (at most
// 4095 bytes, up to a newline) read so far that ended in a newline, the chunk holding the value's last byte included
SBX_HD static SBX_NOINLINE uint32_t jq_rt_line(const uint8_t *d, uint32_t dn, uint32_t pos) {
    uint32_t line = 0, st = 0;
    while (st < dn) {
        uint32_t e = st;
        while (e < dn && e - st < 4095 && d[e] != '\n') e++;
        bool nl = e < dn && d[e] == '\n' && e - st < 4095;
        if (nl) { e++; line++; }
        if (pos < e) return line;
        st = e;
    }
    return line;
}
// Input k ended with a jq runtime error: its line "jq: error (at LABEL:LINE): MSG" (stderr, collected in *E)
SBX_HD static SBX_NOINLINE bool jq_rt_report(JqRunArgs *R, int k, SbxBuf **Ep) {
    JqCtx *J = R->J; SbxSh *S = J->S; const JqProg *P = R->P;
    if (R->lmode == 2 || R->fstatus) { S->why = "jq: runtime error with this input form"; return false; }
    for (int q = 0; q < P->n; q++) if (P->nd[q].k == Q_TRY && P->nd[q].op == 'g') { S->why = "jq: runtime error with a try in the filter"; return false; }
    SbxBuf *E = *Ep;
    if (!E) { E = (SbxBuf *)sbx_alloc(J->A, sizeof(SbxBuf)); uint8_t *m = (uint8_t *)sbx_alloc(J->A, 1 << 16);
              if (!E || !m) return false; E->p = m; E->cap = 1 << 16; E->n = 0; E->trunc = 0; *Ep = E; }
    sb_s(E, "jq: error (at ");
    if (R->lmode == 0) sb_s(E, "<unknown>");
    else { sb_put(E, R->lab, R->nlab); sb_c(E, ':'); sb_u(E, jq_rt_line(R->d, R->dn, R->endp[k])); }
    sb_s(E, "): "); sb_put(E, J->em, J->emn); sb_c(E, '\n');
    if (E->trunc) { S->why = "jq: too many errors"; return false; }
    J->why = 0; J->rt = false;
    return true;
}
// jq's stderr is unbuffered, its stdout block-buffered (4 KiB): the error lines come first unless the output passed a buffer
SBX_HD static SBX_NOINLINE bool jq_rt_flush(JqRunArgs *R, SbxIO *io, SbxBuf *E, uint64_t o0) {
    SbxBuf *o = io->out;
    if (io->err != o) { sb_put(io->err, E->p, (uint32_t)E->n); return true; }
    uint32_t on = (uint32_t)(o->n - o0);
    if (on > 4096 || o->trunc) { R->J->S->why = "jq: error and output order"; return false; }
    uint8_t *t = (uint8_t *)sbx_alloc(R->J->A, on + 1);
    if (!t) return false;
    memcpy(t, o->p + o0, on); o->n = o0;
    sb_put(o, E->p, (uint32_t)E->n); sb_put(o, t, on);
    return true;
}
// Run the program on every input and print the results (out of bi_jq: only this frame sits on the evaluator's chain)
SBX_HD static SBX_NOINLINE int jq_run_all(JqRunArgs *R, SbxIO *io) {
    JqCtx *J = R->J; const JqProg *P = R->P; JqList *ins = &R->ins; const int fl = R->fl;
    SbxSh *S = J->S;
    SbxBuf *o = io->out;
    const uint64_t o0 = o->n;
    SbxBuf *E = 0;                                  // the runtime errors (stderr: unbuffered, before the outputs)
    int st = 14;                                    // jq 1.6 process(): 14 no output, 0/11 (-e) the last output, 5 an error
    for (int k = 0; k < ins->n; k++) {
        JqList outs; outs.v = 0; outs.n = outs.cap = 0;
        bool good = jq_eval(J, P, R->root, ins->v[k], R->env, &outs);
        if (!good && !J->rt) { S->why = J->why ? J->why : "jq"; return SBX_UNSUPPORTED; }
        st = 14;
        for (int q = 0; q < outs.n; q++) {
            Jv *v = outs.v[q];
            if ((fl & 1) && v->k == JV_STR) sb_put(o, v->s, v->n);
            else if (!jq_dump(J, v, o, (fl & 4) ? -1 : R->indent == 0 ? -1 : R->indent, 0, (fl & 8) != 0, (fl & 16) != 0)) { S->why = J->why ? J->why : "jq output"; return SBX_UNSUPPORTED; }
            if (!(fl & 2)) sb_c(o, '\n');
            st = (fl & 32) && (v->k == JV_NULL || v->k == JV_FALSE) ? 11 : 0;
        }
        if (!good) { if (!jq_rt_report(R, k, &E)) return SBX_UNSUPPORTED; st = 5; }
    }
    if (E && !jq_rt_flush(R, io, E, o0)) return SBX_UNSUPPORTED;
    // jq's stdout is block-buffered: its file errors come first unless the output passed a buffer (4 KiB)
    if (R->fstatus && io->out == io->err && o->n - o0 > 4096) { S->why = "jq: error and output order"; return SBX_UNSUPPORTED; }
    if (fl & 32) return st >= 10 ? st - 10 : st;
    if (R->fstatus) return R->fstatus;
    return st >= 10 ? 0 : st;
}

#define JQ_PREPARED (-9999)
// Parse the options, the program and the inputs (JQ_PREPARED: R is ready for jq_run_all; else the exit status)
SBX_HD static SBX_NOINLINE int jq_prepare(SbxSh *S, int argc, SbxArg *av, SbxIO *io, JqRunArgs *R) {
    JqCtx *J = (JqCtx *)sbx_alloc(S->C->A, sizeof(JqCtx));
    if (!J) return SBX_UNSUPPORTED;
    memset(J, 0, sizeof(JqCtx));
    J->S = S; J->A = S->C->A; J->err = io->err;
    J->scratch = (uint8_t *)sbx_alloc(J->A, 4 * sizeof(NumDec) + 2 * sizeof(NumBig) + 64);
    J->vnull = (Jv *)sbx_alloc(J->A, 3 * sizeof(Jv));
    if (!J->scratch || !J->vnull) return SBX_UNSUPPORTED;
    J->vfalse = J->vnull + 1; J->vtrue = J->vnull + 2;
    memset(J->vnull, 0, 3 * sizeof(Jv)); J->vnull->k = JV_NULL; J->vfalse->k = JV_FALSE; J->vtrue->k = JV_TRUE;
    bool compact = false, raw = false, join = false, nullin = false, slurp = false, sortk = false, tab = false, estat = false;
    bool rawin = false, ffile = false, stdin_prog = false;
    int indent = 2;
    const uint8_t *filt = 0; uint32_t nfilt = 0;
    SbxArg *files = (SbxArg *)sbx_alloc(J->A, sizeof(SbxArg) * 16); int nf = 0;     // arena: small frame
    if (!files) return SBX_UNSUPPORTED;
    auto readf = [&](const SbxArg &f, const uint8_t **d, uint32_t *n, int *st) -> bool { return jq_readf(S, io, f, d, n, st); };
    JqEnv *env = 0;
    bool opts = true;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (opts && a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "--")) { opts = false; continue; }
            if (a.p[1] == '-') {
                if (sbx_eqs(a.p, a.n, "--compact-output")) { compact = true; tab = false; }
                else if (sbx_eqs(a.p, a.n, "--raw-output")) raw = true;
                else if (sbx_eqs(a.p, a.n, "--join-output")) raw = join = true;
                else if (sbx_eqs(a.p, a.n, "--null-input")) nullin = true;
                else if (sbx_eqs(a.p, a.n, "--slurp")) slurp = true;
                else if (sbx_eqs(a.p, a.n, "--sort-keys")) sortk = true;
                else if (sbx_eqs(a.p, a.n, "--tab")) { tab = true; compact = false; }
                else if (sbx_eqs(a.p, a.n, "--raw-input")) rawin = true;
                else if (sbx_eqs(a.p, a.n, "--from-file")) ffile = true;
                else if ((sbx_eqs(a.p, a.n, "--slurpfile") || sbx_eqs(a.p, a.n, "--rawfile")) && i + 2 < argc) {
                    int fst = 0;
                    JqEnv *e = jq_file_var(J, S, io, av[i + 1], av[i + 2], a.n == 9, env, &fst);
                    if (!e) { if (fst) return fst; return SBX_UNSUPPORTED; }
                    env = e; i += 2;
                }
                else if (sbx_eqs(a.p, a.n, "--exit-status")) estat = true;
                else if (sbx_eqs(a.p, a.n, "--monochrome-output")) {}
                else if (sbx_eqs(a.p, a.n, "--indent") && i + 1 < argc) { long v; if (!sh_num(av[++i], &v) || v < 0 || v > 7) return SBX_UNSUPPORTED; indent = (int)v; tab = false; }
                else if ((sbx_eqs(a.p, a.n, "--arg") || sbx_eqs(a.p, a.n, "--argjson")) && i + 2 < argc) {
                    JqEnv *e = (JqEnv *)sbx_alloc(J->A, sizeof(JqEnv));
                    if (!e) return SBX_UNSUPPORTED;
                    e->name = av[i + 1].p; e->nn = av[i + 1].n; e->next = env;
                    if (a.n == 5) { if (!jq_utf8_ok(av[i + 2].p, av[i + 2].n)) return SBX_UNSUPPORTED; e->v = jq_str(J, av[i + 2].p, av[i + 2].n); }
                    else { uint32_t q = 0; e->v = jq_parse_value(J, av[i + 2].p, av[i + 2].n, &q); if (!e->v) { S->why = J->why; return SBX_UNSUPPORTED; } }
                    env = e; i += 2;
                } else { S->why = "jq option"; return SBX_UNSUPPORTED; }
                continue;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                switch (a.p[k]) {
                    case 'c': compact = true; tab = false; break; case 'r': raw = true; break; case 'j': raw = join = true; break;
                    case 'n': nullin = true; break; case 's': slurp = true; break; case 'S': sortk = true; break;
                    case 'e': estat = true; break; case 'M': break; case 'R': rawin = true; break; case 'f': ffile = true; break;
                    case 'V': sb_s(io->out, "jq-1.6\n"); return 0;
                    case 'a': case 'C': case 'h': case 'L': S->why = "jq option"; return SBX_UNSUPPORTED;
                    default:                 // jq 1.6: not an option at all
                        sb_s(io->err, "jq: Unknown option "); sb_put(io->err, a.p, a.n);
                        sb_s(io->err, "\nUse jq --help for help with command-line options,\nor see the jq manpage, or online docs  at https://stedolan.github.io/jq\n");
                        return 2;
                }
            }
            continue;
        }
        if (!filt) { filt = a.p; nfilt = a.n; continue; }
        if (nf >= 16) return SBX_UNSUPPORTED;
        files[nf++] = a;
    }
    if (!filt) { S->why = "jq without a filter"; return SBX_UNSUPPORTED; }
    env = jq_env_bind(J, S, env);                     // $ENV
    if (!env) return SBX_UNSUPPORTED;
    if (ffile) {                 // -f FILE: the filter's text is in FILE (the first argument), the rest are inputs
        const uint8_t *fd; uint32_t fdn; int fst = 0;
        stdin_prog = sbx_eqs(filt, nfilt, "/dev/stdin");
        {   // jq 1.6 opens the program file itself: "-" is a file name there
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sbx_path_norm(S->cwd, S->ncwd, filt, nfilt, rel);
            if (sbx_eqs(filt, nfilt, "-") || (r > 0 && sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) == -1)) {
                sb_s(io->err, "jq: Could not open "); sb_put(io->err, filt, nfilt); sb_s(io->err, ": No such file or directory\n");
                return 2;
            }
        }
        if (!readf(SbxArg{filt, nfilt}, &fd, &fdn, &fst)) { if (fst) { S->why = "jq -f of a missing file"; } return SBX_UNSUPPORTED; }
        filt = fd; nfilt = fdn;
        // jq: an empty program is the identity; comments run to the end of the line
        bool blank = true; for (uint32_t q = 0; q < nfilt; q++) if (!jq_ws(filt[q])) blank = false;
        if (blank) { filt = (const uint8_t *)"."; nfilt = 1; }
    }
    const int fl = (raw ? 1 : 0) | (join ? 2 : 0) | (compact ? 4 : 0) | (sortk ? 8 : 0) | (tab ? 16 : 0) | (estat ? 32 : 0);
    JqPrep *Q = (JqPrep *)sbx_alloc(J->A, sizeof(JqPrep));
    if (!Q) return SBX_UNSUPPORTED;
    Q->J = J; Q->filt = filt; Q->nfilt = nfilt; Q->nullin = nullin; Q->rawin = rawin; Q->slurp = slurp; Q->stdin_prog = stdin_prog;
    Q->files = files; Q->nf = nf; Q->fl = fl; Q->indent = indent; Q->env = env; Q->P = 0; Q->root = 0;
    R->Q = Q;
    return JQ_PREPARED;
}
// the filter's parse (out of jq_prepare: the parser recurses, the options' frame is gone)
SBX_HD static SBX_NOINLINE int jq_compile(SbxSh *S, JqPrep *Q) {
    JqCtx *J = Q->J; const uint8_t *filt = Q->filt; uint32_t nfilt = Q->nfilt;
    JqProg *P = (JqProg *)sbx_alloc(J->A, sizeof(JqProg));
    if (!P) return SBX_UNSUPPORTED;
    P->cap = (int)(nfilt * 6 + 32); P->n = 0;
    P->nd = (JqNode *)sbx_alloc(J->A, sizeof(JqNode) * P->cap);
    if (!P->nd) return SBX_UNSUPPORTED;
    JqP p; p.J = J; p.P = P; p.s = filt; p.n = nfilt; p.i = 0; p.depth = 0; p.defs = 0; p.nonterm1 = p.nonterm2 = -1;
    int root = jp_pipe(&p);
    jp_ws(&p);
    if (J->why || p.i != p.n) { S->why = J->why ? J->why : "jq filter syntax"; return SBX_UNSUPPORTED; }
    if (!jq_chains(J, P)) { S->why = J->why; return SBX_UNSUPPORTED; }
    Q->P = P; Q->root = root;
    return JQ_PREPARED;
}
// the inputs (with -n jq does not open them: no input / inputs here); out of jq_prepare's frame (JSON values recurse)
SBX_HD static SBX_NOINLINE int jq_inputs(SbxSh *S, SbxIO *io, JqPrep *Q, JqRunArgs *R) {
    JqCtx *J = Q->J; const bool nullin = Q->nullin, rawin = Q->rawin, slurp = Q->slurp, stdin_prog = Q->stdin_prog;
    const SbxArg *files = Q->files; const int nf = Q->nf;
    auto readf = [&](const SbxArg &f, const uint8_t **d, uint32_t *n, int *st) -> bool { return jq_readf(S, io, f, d, n, st); };
    const uint8_t *d = (const uint8_t *)""; uint32_t dn = 0;
    int fstatus = 0;
    if (nullin) {}
    else if (!nf && stdin_prog) { d = (const uint8_t *)""; dn = 0; }     // -f -: stdin held the program
    else if (!nf) { d = io->in; dn = io->nin; io->took = 1; }
    else if (nf == 1 && !sbx_eqs(files[0].p, files[0].n, "-")) {
        if (!readf(files[0], &d, &dn, &fstatus)) { if (fstatus) return fstatus; return SBX_UNSUPPORTED; }
    } else {
        if (!jq_cat_files(S, io, files, nf, &d, &dn, &fstatus)) return SBX_UNSUPPORTED;
    }
    JqList ins; ins.v = 0; ins.n = ins.cap = 0;
    uint32_t *endp = 0;
    if (!nullin && rawin) {
        if (!jq_utf8_ok(d, dn)) { S->why = "jq: invalid UTF-8"; return SBX_UNSUPPORTED; }
        if (slurp) { if (!jl_push(J, &ins, jq_str(J, d, dn))) return SBX_UNSUPPORTED; }
        else for (uint32_t i = 0; i < dn;) {
            uint32_t e = i; while (e < dn && d[e] != '\n') e++;
            if (!jl_push(J, &ins, jq_str(J, d + i, e - i))) return SBX_UNSUPPORTED;
            i = e + 1;
        }
    } else if (!nullin) {
        // jq 1.6's own tokenizer decides how many values there are and where a parse error is (jq_jvp_check)
        JqPErr pe; jq_jvp_check(J->A, d, dn, &pe);
        if (pe.decline) { S->why = "jq: input outside the modeled JSON forms"; return SBX_UNSUPPORTED; }
        uint32_t i = 0;
        endp = (uint32_t *)sbx_alloc(J->A, 4 * (pe.nvals + 1));
        if (!endp) return SBX_UNSUPPORTED;
        for (;;) {
            if (pe.msg && ins.n >= pe.nvals) break;
            while (i < dn && jq_ws(d[i])) i++;
            if (i >= dn) break;
            Jv *v = jq_parse_value(J, d, dn, &i);
            if (!v) { S->why = J->why ? J->why : "jq input"; return SBX_UNSUPPORTED; }
            if ((uint32_t)ins.n <= pe.nvals) {
                // jq completes a string / array / object at its last byte, a number or literal at the byte after it
                uint8_t c = d[i - 1];
                endp[ins.n] = (v->k == JV_STR || v->k == JV_ARR || v->k == JV_OBJ) && (c == '"' || c == ']' || c == '}') ? i - 1 : i;
            }
            if (!jl_push(J, &ins, v)) return SBX_UNSUPPORTED;
        }
        if (ins.n != pe.nvals) { S->why = "jq: input values differ from jq's tokenizer"; return SBX_UNSUPPORTED; }
        if (pe.msg) {
            if (slurp) { S->why = "jq -s of invalid JSON"; return SBX_UNSUPPORTED; }
            sb_s(io->err, "parse error: "); sb_s(io->err, pe.msg); if (pe.eof) sb_s(io->err, " at EOF");
            sb_s(io->err, " at line "); sb_u(io->err, pe.line); sb_s(io->err, ", column "); sb_u(io->err, pe.col); sb_c(io->err, '\n');
            fstatus = 2 + 2;                 // jq 1.6 main: a parse error ends the run with status 2 + 2
        }
    }
    if (nullin) { ins.n = 0; if (!jl_push(J, &ins, J->vnull)) return SBX_UNSUPPORTED; }
    else if (slurp && !rawin) { Jv *all = jq_arr(J, &ins); ins.v = 0; ins.n = ins.cap = 0; if (!jl_push(J, &ins, all)) return SBX_UNSUPPORTED; }
    if (nullin && dn && !slurp) { /* inputs unread: jq would not complain */ }
    // flags: 1 raw, 2 join, 4 compact, 8 sortk, 16 tab, 32 estat
    R->J = J; R->P = Q->P; R->root = Q->root; R->ins = ins; R->env = Q->env; R->fl = Q->fl; R->indent = Q->indent; R->fstatus = fstatus;
    R->d = d; R->dn = dn; R->endp = endp; R->lab = (const uint8_t *)"<stdin>"; R->nlab = 7;
    R->lmode = nullin ? 0 : (rawin || nf > 1 || stdin_prog || !endp) ? 2 : 1;
    if (R->lmode == 1 && nf == 1) { if (sbx_eqs(files[0].p, files[0].n, "-")) R->lmode = 2; else { R->lab = files[0].p; R->nlab = files[0].n; } }
    if (R->lmode == 1 && slurp) { endp[0] = dn; }
    return JQ_PREPARED;
}
// jq: the preparation's frame is gone before the evaluator runs (its recursion is guarded by the stack room)
SBX_HD SBX_EXT SBX_NOINLINE int bi_jq(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    JqRunArgs *R = (JqRunArgs *)sbx_alloc(S->C->A, sizeof(JqRunArgs));
    if (!R) return SBX_UNSUPPORTED;
    int st = jq_prepare(S, argc, av, io, R);
    if (st != JQ_PREPARED) return st;
    st = jq_compile(S, R->Q);
    if (st != JQ_PREPARED) return st;
    st = jq_inputs(S, io, R->Q, R);
    if (st != JQ_PREPARED) return st;
    return jq_run_all(R, io);
}
