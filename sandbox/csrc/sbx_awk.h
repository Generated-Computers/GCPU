// sbx_awk.h - awk on the GPU workspace, exact to mawk 1.3.4-20200120 (the jail's awk) or declined.
//
// The program is compiled (recursive descent, bounded depth) to a stack bytecode and run by one loop with an
// explicit value stack and call stack in the arena (no recursion while running, whatever the awk program does).
// Exactness points reproduced from mawk: numbers print as integers only within +-2147483647 (else OFMT / CONVFMT
// "%.6g"); %d %i clamp to +-2147483647 and %o %u %x %X to [0, 4294967295]; substr() truncates its arguments and
// lengthens the result for a start < 1; `for (k in a)` visits keys in mawk's hash-table order (FNV-1a buckets,
// move-to-front on every lookup, int keys converted on demand); regular expressions are POSIX EREs where { } are
// literal characters, matched leftmost-longest. Numbers are formatted from their exact binary value (sbx_num.h).
// Declined: getline / print from or to commands, system(), rand(), the libm functions (exp log sin cos atan2,
// inexact ^), arrays past 768 elements, hex / inf / nan strings, numbers off the exact-parse fast path, RS other
// than newline or a single character, uninitialized variables used as arrays across function calls.
#pragma once
#include "sbx_num.h"

#define AW_MAXINT 2147483647.0
enum { AC_NONE = 0, AC_NUM, AC_STR, AC_SNUM, AC_MAYBE, AC_ARR };
struct AwArr;
struct AwCell { uint8_t t; double d; const uint8_t *s; uint32_t n; AwArr *a; };

// ------------------------------------------------------------------ arrays (mawk's dual hash table)
#define AY_INT 1
#define AY_STR 2
#define AY_SPLIT 4
#define AW_HSTART 64
#define AW_LISTLEN 12
struct AwNode { const uint8_t *ks; uint32_t kn; bool hass, hasi; int32_t ival; uint32_t hval; AwNode *sl, *il; AwCell c; };
struct AwArr { uint8_t type; uint32_t hmask, size; AwNode **st, **it; AwCell *split; uint32_t scap; };

struct AwVm;
SBX_HD static inline uint32_t aw_fnv(const uint8_t *s, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t k = 0; k < n; k++) { h ^= s[k]; h *= 16777619u; }
    return h;
}

// ------------------------------------------------------------------ program
enum {
    O_NOP = 0, O_PUSHN, O_PUSHS, O_PUSHV, O_PUSHL, O_FIELD, O_ARRGET, O_IN, O_DEL, O_DELALL, O_PUSHARR,
    O_SETV, O_SETL, O_SETF, O_SETA, O_INCV, O_INCL, O_INCF, O_INCA,
    O_ADD, O_SUB, O_MUL, O_DIV, O_MOD, O_POW, O_NEG, O_UPLUS, O_NOT,
    O_LT, O_LE, O_GT, O_GE, O_EQ, O_NE,
    O_MATCH, O_MATCHRE, O_CAT, O_SUBSEP,
    O_JMP, O_JZ, O_JNZ, O_POP, O_DUP, O_BOOL,
    O_CALLB, O_CALL, O_RET, O_RETV,
    O_PRINT, O_PRINTF, O_GETLINE,
    O_NEXT, O_NEXTFILE, O_EXIT, O_EXIT0,
    O_FORIN, O_FORNEXT, O_FOREND, O_END
};
struct AwIns { uint8_t op, b; uint16_t c; int32_t a; };

// builtins
enum { B_LENGTH = 0, B_SUBSTR, B_INDEX, B_SPLIT, B_SUB, B_GSUB, B_MATCH, B_SPRINTF, B_TOLOWER, B_TOUPPER, B_INT,
       B_SQRT, B_CLOSE, B_FFLUSH, B_LENGTHA, B_NBUILTIN };

// special variables (fixed indices)
enum { V_NR = 0, V_NF, V_FNR, V_FS, V_OFS, V_ORS, V_RS, V_FILENAME, V_SUBSEP, V_RSTART, V_RLENGTH, V_CONVFMT, V_OFMT,
       V_ENVIRON, V_ARGC, V_ARGV, V_NSPECIAL };

struct AwFunc { const uint8_t *name; uint32_t nlen; int nparam, pc; bool defined; };
struct AwRule { int kind; int pat, pat2, act; bool inrange; };      // kind: 0 always, 1 pattern, 2 range
struct AwRe { const uint8_t *src; uint32_t n; SbxRe *re; };

#define AW_MAXVARS 256
#define AW_MAXFUNCS 64
#define AW_MAXRULES 128
#define AW_STACK 1024
#define AW_CALLS 64

struct AwProg {
    AwIns *code; int nc, ccap;
    double *num; int nnum, numcap;
    SbxArg *str; int nstr, strcap;
    AwRe *re; int nre, recap;
    SbxArg vname[AW_MAXVARS]; bool varr[AW_MAXVARS]; int nvar;
    AwFunc fn[AW_MAXFUNCS]; int nfn;
    AwRule rule[AW_MAXRULES]; int nrule;
    int begin[16], nbegin, end[16], nend;
    bool uses_getline;
};

// ------------------------------------------------------------------ lexer
enum {
    K_EOF = 0, K_NL, K_LBRACE, K_RBRACE, K_LPAREN, K_RPAREN, K_LBRACK, K_RBRACK, K_SEMI, K_COMMA,
    K_NUM, K_STR, K_ERE, K_NAME, K_FUNCNAME, K_BUILTIN,
    K_BEGIN, K_END, K_FUNCTION, K_IF, K_ELSE, K_WHILE, K_FOR, K_DO, K_BREAK, K_CONTINUE, K_NEXT, K_NEXTFILE, K_EXIT,
    K_RETURN, K_DELETE, K_GETLINE, K_PRINT, K_PRINTF, K_IN,
    K_PLUS, K_MINUS, K_STAR, K_SLASH, K_PCT, K_POW, K_NOT, K_GT, K_LT, K_PIPE, K_QUEST, K_COLON, K_TILDE, K_NOMATCH,
    K_DOLLAR, K_ASSIGN, K_ADDA, K_SUBA, K_MULA, K_DIVA, K_MODA, K_POWA, K_EQ, K_LE, K_GE, K_NE, K_INC, K_DEC, K_AND,
    K_OR, K_APPEND
};

struct AwLex {
    SbxSh *S; AwProg *P; SbxArena *A;
    const uint8_t *s; uint32_t n, i;
    int tk; uint32_t ts, te; double num; const uint8_t *sv; uint32_t sn; int bi;
    int prev;
    bool have;
    const char *err;
    int depth;
    // function being compiled
    bool infunc; SbxArg loc[32]; int nloc;
    // loops: pending break / continue jumps
    int brk[128], nbrk, cont[128], ncont, loop_brk0[32], loop_cont0[32], nloop; bool loop_forin[32];
    // last lvalue fetch: kind 1 var 2 local 3 array 4 field; idx; pc of the fetch instruction
    int lv_kind, lv_idx, lv_pc;
    bool no_gt, no_in;
};

SBX_HD static inline void aw_err(AwLex *L, const char *e) { if (!L->err) L->err = e; }
// lexer position (lookahead and backtracking copy only this, not the whole AwLex: GPU stack)
struct AwSave { uint32_t i, ts, te, sn; int tk, bi, prev; double num; const uint8_t *sv; bool have; };
SBX_HD static inline void aw_save(const AwLex *L, AwSave *v) { v->i = L->i; v->ts = L->ts; v->te = L->te; v->sn = L->sn; v->tk = L->tk; v->bi = L->bi; v->prev = L->prev; v->num = L->num; v->sv = L->sv; v->have = L->have; }
SBX_HD static inline void aw_restore(AwLex *L, const AwSave *v) { L->i = v->i; L->ts = v->ts; L->te = v->te; L->sn = v->sn; L->tk = v->tk; L->bi = v->bi; L->prev = v->prev; L->num = v->num; L->sv = v->sv; L->have = v->have; }

SBX_HD static inline int aw_kw(const uint8_t *p, uint32_t n, int *bi) {
    static const char *kw[] = {"BEGIN", "END", "function", "func", "if", "else", "while", "for", "do", "break", "continue",
                               "next", "nextfile", "exit", "return", "delete", "getline", "print", "printf", "in"};
    static const int kv[] = {K_BEGIN, K_END, K_FUNCTION, K_FUNCTION, K_IF, K_ELSE, K_WHILE, K_FOR, K_DO, K_BREAK, K_CONTINUE,
                             K_NEXT, K_NEXTFILE, K_EXIT, K_RETURN, K_DELETE, K_GETLINE, K_PRINT, K_PRINTF, K_IN};
    for (unsigned k = 0; k < sizeof(kw) / sizeof(kw[0]); k++) if (sbx_eqs(p, n, kw[k])) return kv[k];
    static const char *bn[] = {"length", "substr", "index", "split", "sub", "gsub", "match", "sprintf", "tolower", "toupper",
                               "int", "sqrt", "close", "fflush"};
    for (unsigned k = 0; k < sizeof(bn) / sizeof(bn[0]); k++) if (sbx_eqs(p, n, bn[k])) { *bi = (int)k; return K_BUILTIN; }
    static const char *no[] = {"exp", "log", "sin", "cos", "atan2", "rand", "srand", "system"};
    for (unsigned k = 0; k < sizeof(no) / sizeof(no[0]); k++) if (sbx_eqs(p, n, no[k])) { *bi = -1; return K_BUILTIN; }
    return K_NAME;
}

// String literal body (between quotes) -> bytes (awk escapes; unknown escapes keep the backslash, like mawk).
SBX_HD static SBX_NOINLINE const char *aw_unescape_a(SbxArena *A, const uint8_t *p, uint32_t n, const uint8_t **out, uint32_t *on);
SBX_HD static inline bool aw_unescape(AwLex *L, const uint8_t *p, uint32_t n, const uint8_t **out, uint32_t *on) {
    const char *e = aw_unescape_a(L->A, p, n, out, on);
    if (e) { aw_err(L, e); return false; }
    return true;
}
SBX_HD static SBX_NOINLINE const char *aw_unescape_a(SbxArena *A, const uint8_t *p, uint32_t n, const uint8_t **out, uint32_t *on) {
    uint8_t *b = (uint8_t *)sbx_alloc(A, n + 1);
    if (!b) return "out of memory";
    uint32_t o = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = p[i];
        if (c != '\\' || i + 1 >= n) { b[o++] = c; continue; }
        uint8_t e = p[++i];
        switch (e) {
            case 'n': b[o++] = '\n'; break; case 't': b[o++] = '\t'; break; case 'r': b[o++] = '\r'; break;
            case 'a': b[o++] = 7; break; case 'b': b[o++] = 8; break; case 'f': b[o++] = 12; break; case 'v': b[o++] = 11; break;
            case '\\': b[o++] = '\\'; break; case '"': b[o++] = '"'; break;
            case '\n': break;
            default:
                if (e >= '0' && e <= '7') {
                    int v = e - '0', k = 1;
                    while (k < 3 && i + 1 < n && p[i + 1] >= '0' && p[i + 1] <= '7') { v = v * 8 + (p[++i] - '0'); k++; }
                    if (v == 0) return "NUL in a string";
                    b[o++] = (uint8_t)v;
                } else { b[o++] = '\\'; b[o++] = e; }
        }
    }
    *out = b; *on = o;
    return 0;
}

SBX_HD static SBX_NOINLINE int aw_lex(AwLex *L) {
    const uint8_t *s = L->s; uint32_t n = L->n;
    for (;;) {
        uint32_t i = L->i;
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) i++;
        if (i + 1 < n && s[i] == '\\' && s[i + 1] == '\n') { L->i = i + 2; continue; }
        if (i + 2 < n && s[i] == '\\' && s[i + 1] == '\r' && s[i + 2] == '\n') { L->i = i + 3; continue; }
        if (i < n && s[i] == '#') { while (i < n && s[i] != '\n') i++; }
        L->ts = i;
        if (i >= n) { L->i = i; return L->tk = K_EOF; }
        uint8_t c = s[i], nx = i + 1 < n ? s[i + 1] : 0;
        int t = -1; uint32_t len = 1;
        switch (c) {
            case '\n': t = K_NL; break;
            case '{': t = K_LBRACE; break; case '}': t = K_RBRACE; break;
            case '(': t = K_LPAREN; break; case ')': t = K_RPAREN; break;
            case '[': t = K_LBRACK; break; case ']': t = K_RBRACK; break;
            case ';': t = K_SEMI; break; case ',': t = K_COMMA; break;
            case '+': t = nx == '+' ? (len = 2, K_INC) : nx == '=' ? (len = 2, K_ADDA) : K_PLUS; break;
            case '-': t = nx == '-' ? (len = 2, K_DEC) : nx == '=' ? (len = 2, K_SUBA) : K_MINUS; break;
            case '*':
                if (nx == '*') { t = (i + 2 < n && s[i + 2] == '=') ? (len = 3, K_POWA) : (len = 2, K_POW); }
                else t = nx == '=' ? (len = 2, K_MULA) : K_STAR;
                break;
            case '%': t = nx == '=' ? (len = 2, K_MODA) : K_PCT; break;
            case '^': t = nx == '=' ? (len = 2, K_POWA) : K_POW; break;
            case '!': t = nx == '=' ? (len = 2, K_NE) : nx == '~' ? (len = 2, K_NOMATCH) : K_NOT; break;
            case '>': t = nx == '=' ? (len = 2, K_GE) : nx == '>' ? (len = 2, K_APPEND) : K_GT; break;
            case '<': t = nx == '=' ? (len = 2, K_LE) : K_LT; break;
            case '|': t = nx == '|' ? (len = 2, K_OR) : K_PIPE; break;
            case '&': if (nx == '&') { t = K_AND; len = 2; } break;
            case '?': t = K_QUEST; break; case ':': t = K_COLON; break;
            case '~': t = K_TILDE; break; case '$': t = K_DOLLAR; break;
            case '=': t = nx == '=' ? (len = 2, K_EQ) : K_ASSIGN; break;
        }
        if (c == '/') {
            // regex where an operand is expected, else division
            int p = L->prev;
            bool operand_end = p == K_NAME || p == K_NUM || p == K_STR || p == K_ERE || p == K_RPAREN || p == K_RBRACK ||
                               p == K_INC || p == K_DEC || p == K_DOLLAR || p == K_BUILTIN;
            if (operand_end) t = nx == '=' ? (len = 2, K_DIVA) : K_SLASH;
            else {
                uint32_t j = i + 1; bool br = false;
                while (j < n && (s[j] != '/' || br) && s[j] != '\n') {
                    if (s[j] == '\\' && j + 1 < n) { j += 2; continue; }
                    if (s[j] == '[' && !br) { br = true; if (j + 1 < n && s[j + 1] == '^') j++; if (j + 1 < n && s[j + 1] == ']') j++; }
                    else if (s[j] == ']' && br) br = false;
                    j++;
                }
                if (j >= n || s[j] != '/') { aw_err(L, "unterminated regex"); return L->tk = K_EOF; }
                L->sv = s + i + 1; L->sn = j - i - 1;
                L->i = j + 1; L->te = j + 1;
                L->prev = K_ERE;
                return L->tk = K_ERE;
            }
        }
        if (t >= 0) { L->i = i + len; L->te = i + len; L->prev = t; return L->tk = t; }
        if (c == '"') {
            uint32_t j = i + 1;
            while (j < n && s[j] != '"') { if (s[j] == '\\') j++; if (j < n && s[j] == '\n' && s[j - 1] != '\\') break; j++; }
            if (j >= n || s[j] != '"') { aw_err(L, "unterminated string"); return L->tk = K_EOF; }
            if (!aw_unescape(L, s + i + 1, j - i - 1, &L->sv, &L->sn)) return L->tk = K_EOF;
            L->i = j + 1; L->te = j + 1; L->prev = K_STR;
            return L->tk = K_STR;
        }
        if ((c >= '0' && c <= '9') || (c == '.' && nx >= '0' && nx <= '9')) {
            uint32_t j = i;
            while (j < n && s[j] >= '0' && s[j] <= '9') j++;
            if (j < n && s[j] == '.') { j++; while (j < n && s[j] >= '0' && s[j] <= '9') j++; }
            if (j < n && (s[j] == 'e' || s[j] == 'E')) {
                uint32_t k = j + 1;
                if (k < n && (s[k] == '+' || s[k] == '-')) k++;
                if (k < n && s[k] >= '0' && s[k] <= '9') { j = k; while (j < n && s[j] >= '0' && s[j] <= '9') j++; }
            }
            if (j < n && (s[j] == 'x' || s[j] == 'X') && j == i + 1 && s[i] == '0') { aw_err(L, "hex constant"); return L->tk = K_EOF; }
            if (!num_parse_fast(s + i, j - i, &L->num)) { aw_err(L, "number constant"); return L->tk = K_EOF; }
            L->i = j; L->te = j; L->prev = K_NUM;
            return L->tk = K_NUM;
        }
        if (sh_isname0(c)) {
            uint32_t j = i; while (j < n && sh_isname(s[j])) j++;
            int bi = 0;
            int k = aw_kw(s + i, j - i, &bi);
            L->sv = s + i; L->sn = j - i; L->bi = bi;
            if (k == K_NAME && j < n && s[j] == '(') k = K_FUNCNAME;
            L->i = j; L->te = j; L->prev = k;
            return L->tk = k;
        }
        aw_err(L, "awk syntax");
        return L->tk = K_EOF;
    }
}
SBX_HD static inline int aw_peek(AwLex *L) { if (!L->have) { aw_lex(L); L->have = true; } return L->tk; }
SBX_HD static inline void aw_take(AwLex *L) { L->have = false; }
SBX_HD static inline void aw_optnl(AwLex *L) { while (aw_peek(L) == K_NL) aw_take(L); }
SBX_HD static inline bool aw_expect(AwLex *L, int t) { if (aw_peek(L) != t) { aw_err(L, "awk syntax"); return false; } aw_take(L); return true; }

// ------------------------------------------------------------------ code generation
SBX_HD static inline int aw_emit(AwLex *L, int op, int32_t a = 0, int b = 0, int c = 0) {
    AwProg *P = L->P;
    if (P->nc >= P->ccap) { aw_err(L, "awk program too large"); return 0; }
    AwIns &I = P->code[P->nc]; I.op = (uint8_t)op; I.a = a; I.b = (uint8_t)b; I.c = (uint16_t)c;
    L->lv_kind = 0;
    return P->nc++;
}
SBX_HD static inline int aw_numc(AwLex *L, double d) {
    AwProg *P = L->P;
    for (int k = 0; k < P->nnum; k++) if (num_bits(P->num[k]) == num_bits(d)) return k;
    if (P->nnum >= P->numcap) { aw_err(L, "too many constants"); return 0; }
    P->num[P->nnum] = d; return P->nnum++;
}
SBX_HD static inline int aw_strc(AwLex *L, const uint8_t *p, uint32_t n) {
    AwProg *P = L->P;
    if (P->nstr >= P->strcap) { aw_err(L, "too many constants"); return 0; }
    P->str[P->nstr] = SbxArg{p, n}; return P->nstr++;
}
SBX_HD static inline int aw_rec(AwLex *L, const uint8_t *p, uint32_t n) {
    AwProg *P = L->P;
    if (P->nre >= P->recap) { aw_err(L, "too many regexes"); return 0; }
    P->re[P->nre].src = p; P->re[P->nre].n = n; P->re[P->nre].re = 0; return P->nre++;
}
SBX_HD static int aw_var(AwLex *L, const uint8_t *p, uint32_t n) {
    AwProg *P = L->P;
    for (int k = 0; k < P->nvar; k++) if (sbx_eq(P->vname[k].p, P->vname[k].n, p, n)) return k;
    if (P->nvar >= AW_MAXVARS) { aw_err(L, "too many variables"); return 0; }
    P->vname[P->nvar] = SbxArg{p, n}; P->varr[P->nvar] = false;
    return P->nvar++;
}
SBX_HD static inline int aw_local(AwLex *L, const uint8_t *p, uint32_t n) {
    if (!L->infunc) return -1;
    for (int k = 0; k < L->nloc; k++) if (sbx_eq(L->loc[k].p, L->loc[k].n, p, n)) return k;
    return -1;
}
SBX_HD static inline int aw_func(AwLex *L, const uint8_t *p, uint32_t n) {
    AwProg *P = L->P;
    for (int k = 0; k < P->nfn; k++) if (sbx_eq(P->fn[k].name, P->fn[k].nlen, p, n)) return k;
    if (P->nfn >= AW_MAXFUNCS) { aw_err(L, "too many functions"); return 0; }
    AwFunc &f = P->fn[P->nfn]; f.name = p; f.nlen = n; f.nparam = 0; f.pc = -1; f.defined = false;
    return P->nfn++;
}
// array reference operand: >= 0 global variable, < 0 local -1 - l
SBX_HD static inline int aw_arrref(AwLex *L, const uint8_t *p, uint32_t n) {
    int l = aw_local(L, p, n);
    if (l >= 0) return -1 - l;
    int v = aw_var(L, p, n);
    if (v < V_NSPECIAL && v != V_ENVIRON && v != V_ARGV) { aw_err(L, "special variable used as an array"); return 0; }
    L->P->varr[v] = true;
    return v;
}

SBX_HD static int aw_expr(AwLex *L);
SBX_HD static int aw_ternary(AwLex *L);
SBX_HD static int aw_binary(AwLex *L, int minp);

// Can token t start an operand (for concatenation)?
SBX_HD static inline bool aw_starts_operand(int t) {
    return t == K_NUM || t == K_STR || t == K_ERE || t == K_NAME || t == K_FUNCNAME || t == K_BUILTIN || t == K_DOLLAR ||
           t == K_NOT || t == K_LPAREN || t == K_MINUS || t == K_PLUS || t == K_INC || t == K_DEC;
}

// Convert the last lvalue fetch into an assignment / increment (returns false when it was not an lvalue).
SBX_HD static inline bool aw_lv_take(AwLex *L, int *kind, int *idx) {
    if (!L->lv_kind || L->lv_pc != L->P->nc - 1) return false;
    *kind = L->lv_kind; *idx = L->lv_idx;
    L->P->nc = L->lv_pc;          // drop the fetch (subscript / field index stays on the stack)
    L->lv_kind = 0;
    return true;
}

// function call arguments: returns the count
SBX_HD static SBX_NOINLINE int aw_args(AwLex *L, bool user) {
    int n = 0;
    aw_optnl(L);
    if (aw_peek(L) == K_RPAREN) { aw_take(L); return 0; }
    for (;;) {
        // a bare array name is passed by reference
        bool done = false;
        if (user && aw_peek(L) == K_NAME) {
            const uint8_t *p = L->sv; uint32_t pn = L->sn;
            AwSave save; aw_save(L, &save);
            aw_take(L);
            int t = aw_peek(L);
            if (t == K_COMMA || t == K_RPAREN) {
                int l = aw_local(L, p, pn);
                if (l >= 0) aw_emit(L, O_PUSHL, l);
                else { int v = aw_var(L, p, pn); if (L->P->varr[v]) aw_emit(L, O_PUSHARR, v); else aw_emit(L, O_PUSHV, v, 1); }
                done = true;
            } else aw_restore(L, &save);
        }
        if (!done) aw_expr(L);
        n++;
        aw_optnl(L);
        if (aw_peek(L) == K_COMMA) { aw_take(L); aw_optnl(L); continue; }
        if (!aw_expect(L, K_RPAREN)) return n;
        return n;
    }
}

SBX_HD static SBX_NOINLINE void aw_getline_tail(AwLex *L, int src) {
    // [lvalue] already emitted as a fetch or none; src 0: main input, 1: < file (expression follows)
    int kind = 0, idx = 0;
    if (L->lv_kind && L->lv_pc == L->P->nc - 1) aw_lv_take(L, &kind, &idx);
    if (src == 1) aw_binary(L, 9);           // the file name (no concatenation)
    aw_emit(L, O_GETLINE, idx, src, kind);
}

SBX_HD static SBX_NOINLINE void aw_primary(AwLex *L, bool post = true) {
    if (++L->depth > 60) { aw_err(L, "awk expression too deep"); return; }
    int t = aw_peek(L);
    switch (t) {
    case K_NUM: aw_take(L); aw_emit(L, O_PUSHN, aw_numc(L, L->num)); break;
    case K_STR: aw_take(L); aw_emit(L, O_PUSHS, aw_strc(L, L->sv, L->sn)); break;
    case K_ERE: {
        aw_take(L);
        // /re/ alone matches $0
        aw_emit(L, O_PUSHN, aw_numc(L, 0)); aw_emit(L, O_FIELD);
        aw_emit(L, O_MATCHRE, aw_rec(L, L->sv, L->sn), 0);
        break;
    }
    case K_LPAREN: {
        aw_take(L);
        bool sg = L->no_gt, si = L->no_in; L->no_gt = false; L->no_in = false;
        aw_expr(L);
        int n = 1;
        while (aw_peek(L) == K_COMMA) { aw_take(L); aw_optnl(L); aw_expr(L); n++; }
        L->no_gt = sg; L->no_in = si;
        if (!aw_expect(L, K_RPAREN)) break;
        if (n > 1) {
            // (i, j) in array
            if (aw_peek(L) != K_IN) { aw_err(L, "grouping list"); break; }
            aw_take(L);
            if (aw_peek(L) != K_NAME) { aw_err(L, "in needs an array"); break; }
            int a = aw_arrref(L, L->sv, L->sn); aw_take(L);
            aw_emit(L, O_SUBSEP, n);
            aw_emit(L, O_IN, a);
        }
        break;
    }
    case K_DOLLAR: {
        aw_take(L);
        // $ binds tighter than everything but grouping and ++ / --
        aw_primary(L, false);       // $i++ is ($i)++
        int pc = aw_emit(L, O_FIELD);
        L->lv_kind = 4; L->lv_idx = 0; L->lv_pc = pc;
        break;
    }
    case K_NOT: case K_MINUS: case K_PLUS: {
        aw_take(L);
        aw_binary(L, 9);             // unary binds below ^
        aw_emit(L, t == K_NOT ? O_NOT : t == K_MINUS ? O_NEG : O_UPLUS);
        break;
    }
    case K_INC: case K_DEC: {
        aw_take(L);
        aw_primary(L);
        int kind, idx;
        if (!aw_lv_take(L, &kind, &idx)) { aw_err(L, "++ needs a variable"); break; }
        aw_emit(L, kind == 1 ? O_INCV : kind == 2 ? O_INCL : kind == 3 ? O_INCA : O_INCF, idx, t == K_INC ? 1 : 2, 0);
        break;
    }
    case K_NAME: {
        const uint8_t *p = L->sv; uint32_t pn = L->sn;
        aw_take(L);
        if (aw_peek(L) == K_LBRACK) {
            aw_take(L);
            int a = aw_arrref(L, p, pn);
            bool sg = L->no_gt, si = L->no_in; L->no_gt = false; L->no_in = false;
            aw_expr(L); int n = 1;
            while (aw_peek(L) == K_COMMA) { aw_take(L); aw_optnl(L); aw_expr(L); n++; }
            L->no_gt = sg; L->no_in = si;
            if (!aw_expect(L, K_RBRACK)) break;
            if (n > 1) aw_emit(L, O_SUBSEP, n);
            int pc = aw_emit(L, O_ARRGET, a);
            L->lv_kind = 3; L->lv_idx = a; L->lv_pc = pc;
            break;
        }
        int l = aw_local(L, p, pn);
        if (l >= 0) { int pc = aw_emit(L, O_PUSHL, l); L->lv_kind = 2; L->lv_idx = l; L->lv_pc = pc; }
        else { int v = aw_var(L, p, pn); int pc = aw_emit(L, O_PUSHV, v); L->lv_kind = 1; L->lv_idx = v; L->lv_pc = pc; }
        break;
    }
    case K_FUNCNAME: {
        const uint8_t *p = L->sv; uint32_t pn = L->sn;
        aw_take(L);
        aw_take(L);     // '(' (the lexer saw it right after the name)
        L->have = false;
        if (L->tk != K_FUNCNAME) {}
        aw_expect(L, K_LPAREN);
        int f = aw_func(L, p, pn);
        int n = aw_args(L, true);
        aw_emit(L, O_CALL, f, 0, n);
        break;
    }
    case K_BUILTIN: {
        int bi = L->bi;
        aw_take(L);
        if (bi < 0) { aw_err(L, "awk builtin not on the GPU"); break; }
        if (bi == B_LENGTH && aw_peek(L) != K_LPAREN) {   // length without parentheses: length($0)
            aw_emit(L, O_PUSHN, aw_numc(L, 0)); aw_emit(L, O_FIELD);
            aw_emit(L, O_CALLB, B_LENGTH, 0, 1);
            break;
        }
        if (!aw_expect(L, K_LPAREN)) break;
        if (bi == B_LENGTH) {
            // length(array)?
            if (aw_peek(L) == K_NAME) {
                AwSave save; aw_save(L, &save);
                const uint8_t *p = L->sv; uint32_t pn = L->sn;
                aw_take(L);
                if (aw_peek(L) == K_RPAREN) {
                    int l = aw_local(L, p, pn), v = l < 0 ? aw_var(L, p, pn) : -1;
                    if (l < 0 && L->P->varr[v]) { aw_take(L); aw_emit(L, O_PUSHARR, v); aw_emit(L, O_CALLB, B_LENGTHA, 0, 1); break; }
                }
                aw_restore(L, &save);
            }
            if (aw_peek(L) == K_RPAREN) { aw_take(L); aw_emit(L, O_PUSHN, aw_numc(L, 0)); aw_emit(L, O_FIELD); aw_emit(L, O_CALLB, B_LENGTH, 0, 1); break; }
        }
        if (bi == B_SPLIT) {
            aw_expr(L);
            aw_expect(L, K_COMMA); aw_optnl(L);
            if (aw_peek(L) != K_NAME) { aw_err(L, "split needs an array"); break; }
            int a = aw_arrref(L, L->sv, L->sn); aw_take(L);
            if (a >= 0) aw_emit(L, O_PUSHARR, a); else aw_emit(L, O_PUSHL, -1 - a, 2);
            int n = 2;
            if (aw_peek(L) == K_COMMA) {
                aw_take(L); aw_optnl(L);
                if (aw_peek(L) == K_ERE) { aw_take(L); aw_emit(L, O_PUSHS, aw_rec(L, L->sv, L->sn), 1); }
                else aw_expr(L);
                n = 3;
            }
            aw_expect(L, K_RPAREN);
            aw_emit(L, O_CALLB, B_SPLIT, 0, n);
            break;
        }
        if (bi == B_SUB || bi == B_GSUB || bi == B_MATCH) {
            int n = 0;
            if (bi == B_MATCH) { aw_expr(L); n++; aw_expect(L, K_COMMA); aw_optnl(L); }
            if (aw_peek(L) == K_ERE) { aw_take(L); aw_emit(L, O_PUSHS, aw_rec(L, L->sv, L->sn), 1); }
            else aw_expr(L);
            n++;
            if (bi == B_MATCH) { aw_expect(L, K_RPAREN); aw_emit(L, O_CALLB, B_MATCH, 0, 2); break; }
            aw_expect(L, K_COMMA); aw_optnl(L);
            aw_expr(L); n++;
            int kind = 4, idx = 0;
            if (aw_peek(L) == K_COMMA) {
                aw_take(L); aw_optnl(L);
                aw_primary(L);
                if (!aw_lv_take(L, &kind, &idx)) { aw_err(L, "sub target must be a variable"); break; }
            } else { aw_emit(L, O_PUSHN, aw_numc(L, 0)); }   // $0
            aw_expect(L, K_RPAREN);
            aw_emit(L, O_CALLB, bi, kind, idx);
            break;
        }
        int n = aw_args(L, false);
        aw_emit(L, O_CALLB, bi, 0, n);
        break;
    }
    case K_GETLINE: {
        aw_take(L);
        int t2 = aw_peek(L);
        if (t2 == K_NAME || t2 == K_DOLLAR) aw_primary(L);
        else L->lv_kind = 0;
        if (aw_peek(L) == K_LT) { aw_take(L); aw_getline_tail(L, 1); }
        else aw_getline_tail(L, 0);
        break;
    }
    default:
        aw_err(L, "awk syntax");
    }
    // postfix ++ / --
    int t3 = aw_peek(L);
    if (post && (t3 == K_INC || t3 == K_DEC) && L->lv_kind && L->lv_pc == L->P->nc - 1) {
        aw_take(L);
        int kind, idx; aw_lv_take(L, &kind, &idx);
        aw_emit(L, kind == 1 ? O_INCV : kind == 2 ? O_INCL : kind == 3 ? O_INCA : O_INCF, idx, t3 == K_INC ? 1 : 2, 1);
    }
    L->depth--;
}

// precedence: 1 || 2 && 3 in 4 ~ !~ 5 comparison 6 concatenation 7 + - 8 * / % 9 unary 10 ^
SBX_HD static inline int aw_binprec(AwLex *L, int t) {
    switch (t) {
        case K_OR: return 1; case K_AND: return 2; case K_IN: return L->no_in ? 0 : 3;
        case K_TILDE: case K_NOMATCH: return 4;
        case K_LT: case K_LE: case K_NE: case K_EQ: case K_GE: return 5;
        case K_GT: return L->no_gt ? 0 : 5;
        case K_PLUS: case K_MINUS: return 7;
        case K_STAR: case K_SLASH: case K_PCT: return 8;
        case K_POW: return 10;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int aw_binary(AwLex *L, int minp) {
    if (++L->depth > 60 || sbx_stack_low(L->S->sp0, L->S->stack_room)) { aw_err(L, "awk expression too deep"); return 0; }
    if (minp <= 9) {
        int t = aw_peek(L);
        if (t == K_NOT || t == K_MINUS || t == K_PLUS) {
            aw_take(L);
            aw_binary(L, 9);        // ! - + bind below ^ only
            aw_emit(L, t == K_NOT ? O_NOT : t == K_MINUS ? O_NEG : O_UPLUS);
        } else aw_primary(L);
    } else aw_primary(L);
    for (;;) {
        if (L->err) break;
        int t = aw_peek(L);
        int p = aw_binprec(L, t);
        // concatenation (precedence 6): an operand follows directly
        if (!p && minp <= 6 && aw_starts_operand(t) && t != K_MINUS && t != K_PLUS && t != K_NOT) p = 6;
        if (!p || p < minp) break;
        if (p == 6 && !aw_binprec(L, t)) {
            aw_binary(L, 7);
            aw_emit(L, O_CAT);
            continue;
        }
        aw_take(L);
        if (t == K_AND || t == K_OR) {
            aw_optnl(L);
            aw_emit(L, O_BOOL);
            int j = aw_emit(L, t == K_AND ? O_JZ : O_JNZ, 0, 1);       // b = 1: keep the value on the stack
            aw_emit(L, O_POP);
            aw_binary(L, p + 1);
            aw_emit(L, O_BOOL);
            L->P->code[j].a = L->P->nc;
            continue;
        }
        if (t == K_IN) {
            if (aw_peek(L) != K_NAME) { aw_err(L, "in needs an array"); break; }
            int a = aw_arrref(L, L->sv, L->sn); aw_take(L);
            aw_emit(L, O_IN, a);
            continue;
        }
        if (t == K_TILDE || t == K_NOMATCH) {
            if (aw_peek(L) == K_ERE) { aw_take(L); aw_emit(L, O_MATCHRE, aw_rec(L, L->sv, L->sn), t == K_NOMATCH); }
            else { aw_binary(L, p + 1); aw_emit(L, O_MATCH, 0, t == K_NOMATCH); }
            continue;
        }
        if (p == 5) {
            aw_binary(L, p + 1);
            int op = t == K_LT ? O_LT : t == K_LE ? O_LE : t == K_GT ? O_GT : t == K_GE ? O_GE : t == K_EQ ? O_EQ : O_NE;
            aw_emit(L, op);
            if (aw_binprec(L, aw_peek(L)) == 5) { aw_err(L, "chained comparison"); break; }
            continue;
        }
        aw_binary(L, p == 10 ? 9 : p + 1);   // ^ is right associative (and its right operand may be unary)
        int op = t == K_PLUS ? O_ADD : t == K_MINUS ? O_SUB : t == K_STAR ? O_MUL : t == K_SLASH ? O_DIV : t == K_PCT ? O_MOD : O_POW;
        aw_emit(L, op);
    }
    L->depth--;
    return 0;
}

SBX_HD static SBX_NOINLINE int aw_ternary(AwLex *L) {
    aw_binary(L, 1);
    if (aw_peek(L) == K_QUEST) {
        aw_take(L); aw_optnl(L);
        int jf = aw_emit(L, O_JZ, 0);
        aw_expr(L);
        int je = aw_emit(L, O_JMP, 0);
        aw_optnl(L);
        aw_expect(L, K_COLON); aw_optnl(L);
        L->P->code[jf].a = L->P->nc;
        aw_expr(L);
        L->P->code[je].a = L->P->nc;
        L->lv_kind = 0;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int aw_expr(AwLex *L) {
    if (++L->depth > 60) { aw_err(L, "awk expression too deep"); return 0; }
    aw_ternary(L);
    int t = aw_peek(L);
    if (t == K_ASSIGN || t == K_ADDA || t == K_SUBA || t == K_MULA || t == K_DIVA || t == K_MODA || t == K_POWA) {
        int kind, idx;
        if (aw_lv_take(L, &kind, &idx)) {
            aw_take(L); aw_optnl(L);
            aw_expr(L);
            int b = t == K_ASSIGN ? 0 : t == K_ADDA ? O_ADD : t == K_SUBA ? O_SUB : t == K_MULA ? O_MUL : t == K_DIVA ? O_DIV : t == K_MODA ? O_MOD : O_POW;
            aw_emit(L, kind == 1 ? O_SETV : kind == 2 ? O_SETL : kind == 3 ? O_SETA : O_SETF, idx, b);
        } else if (t != K_ASSIGN || !L->no_gt) aw_err(L, "assignment to a non-variable");
    }
    L->depth--;
    return 0;
}

// ------------------------------------------------------------------ statements
SBX_HD static void aw_stmt(AwLex *L);
SBX_HD static inline void aw_simple_end(AwLex *L) {
    int t = aw_peek(L);
    if (t == K_SEMI || t == K_NL) { aw_take(L); return; }
    if (t == K_RBRACE || t == K_EOF) return;
    aw_err(L, "awk syntax");
}
SBX_HD static SBX_NOINLINE void aw_block(AwLex *L) {
    if (!aw_expect(L, K_LBRACE)) return;
    for (;;) {
        if (L->err) return;
        int t = aw_peek(L);
        if (t == K_NL || t == K_SEMI) { aw_take(L); continue; }
        if (t == K_RBRACE) { aw_take(L); return; }
        if (t == K_EOF) { aw_err(L, "unterminated block"); return; }
        aw_stmt(L);
    }
}
SBX_HD static inline void aw_loop_begin(AwLex *L, bool forin) {
    if (L->nloop >= 32) { aw_err(L, "loops nested too deep"); return; }
    L->loop_brk0[L->nloop] = L->nbrk; L->loop_cont0[L->nloop] = L->ncont; L->loop_forin[L->nloop] = forin; L->nloop++;
}
SBX_HD static inline void aw_loop_end(AwLex *L, int brk_target, int cont_target) {
    L->nloop--;
    for (int k = L->loop_brk0[L->nloop]; k < L->nbrk; k++) L->P->code[L->brk[k]].a = brk_target;
    for (int k = L->loop_cont0[L->nloop]; k < L->ncont; k++) L->P->code[L->cont[k]].a = cont_target;
    L->nbrk = L->loop_brk0[L->nloop]; L->ncont = L->loop_cont0[L->nloop];
}

SBX_HD static SBX_NOINLINE void aw_print(AwLex *L, bool pf) {
    aw_take(L);
    int n = 0;
    int t = aw_peek(L);
    bool term = t == K_SEMI || t == K_NL || t == K_RBRACE || t == K_EOF || t == K_GT || t == K_APPEND || t == K_PIPE;
    bool grouped = false;
    if (t == K_LPAREN) {
        // print (a, b) > f : the parenthesized list is the whole argument list when only a terminator follows it
        AwSave save; aw_save(L, &save);
        int dep = 0;
        aw_take(L);
        dep = 1;
        while (dep > 0) {
            int u = aw_peek(L);
            if (u == K_EOF) break;
            if (u == K_LPAREN) dep++;
            else if (u == K_RPAREN) dep--;
            aw_take(L);
        }
        int u = aw_peek(L);
        grouped = u == K_SEMI || u == K_NL || u == K_RBRACE || u == K_EOF || u == K_GT || u == K_APPEND || u == K_PIPE;
        const char *e = L->err;
        aw_restore(L, &save);
        if (e && !L->err) L->err = e;
    }
    if (grouped) {
        aw_take(L);
        bool sg = L->no_gt; L->no_gt = false;
        aw_optnl(L);
        aw_expr(L); n = 1;
        while (aw_peek(L) == K_COMMA) { aw_take(L); aw_optnl(L); aw_expr(L); n++; }
        aw_optnl(L);
        L->no_gt = sg;
        aw_expect(L, K_RPAREN);
    } else if (!term) {
        L->no_gt = true;
        aw_expr(L); n = 1;
        while (aw_peek(L) == K_COMMA) { aw_take(L); aw_optnl(L); aw_expr(L); n++; }
        L->no_gt = false;
    }
    if (n == 0) {
        if (pf) { aw_err(L, "printf without a format"); return; }
        aw_emit(L, O_PUSHN, aw_numc(L, 0)); aw_emit(L, O_FIELD); n = 1;
    }
    int redir = 0;
    t = aw_peek(L);
    if (t == K_GT || t == K_APPEND) {
        aw_take(L);
        redir = t == K_GT ? 1 : 2;
        aw_binary(L, 6);
    } else if (t == K_PIPE) { aw_err(L, "print to a command"); return; }
    aw_emit(L, pf ? O_PRINTF : O_PRINT, n, redir);
}

SBX_HD static SBX_NOINLINE void aw_stmt(AwLex *L) {
    if (++L->depth > 40 || sbx_stack_low(L->S->sp0, L->S->stack_room)) { aw_err(L, "awk statements nested too deep"); return; }
    AwProg *P = L->P;
    int t = aw_peek(L);
    switch (t) {
    case K_LBRACE: aw_block(L); break;
    case K_SEMI: aw_take(L); break;
    case K_IF: {
        aw_take(L);
        aw_expect(L, K_LPAREN); aw_expr(L); aw_expect(L, K_RPAREN); aw_optnl(L);
        int jz = aw_emit(L, O_JZ, 0);
        aw_stmt(L);
        // else (possibly after newlines / one ';')
        AwSave save; aw_save(L, &save);
        while (aw_peek(L) == K_NL || aw_peek(L) == K_SEMI) aw_take(L);
        if (aw_peek(L) == K_ELSE) {
            aw_take(L); aw_optnl(L);
            int je = aw_emit(L, O_JMP, 0);
            P->code[jz].a = P->nc;
            aw_stmt(L);
            P->code[je].a = P->nc;
        } else { aw_restore(L, &save); P->code[jz].a = P->nc; }
        break;
    }
    case K_WHILE: {
        aw_take(L);
        int top = P->nc;
        aw_expect(L, K_LPAREN); aw_expr(L); aw_expect(L, K_RPAREN);
        int jz = aw_emit(L, O_JZ, 0);
        aw_loop_begin(L, false);
        if (aw_peek(L) == K_SEMI) aw_take(L);
        else { aw_optnl(L); aw_stmt(L); }
        aw_emit(L, O_JMP, top);
        P->code[jz].a = P->nc;
        aw_loop_end(L, P->nc, top);
        break;
    }
    case K_DO: {
        aw_take(L); aw_optnl(L);
        int top = P->nc;
        aw_loop_begin(L, false);
        aw_stmt(L);
        while (aw_peek(L) == K_NL || aw_peek(L) == K_SEMI) aw_take(L);
        if (!aw_expect(L, K_WHILE)) break;
        int cond = P->nc;
        aw_expect(L, K_LPAREN); aw_expr(L); aw_expect(L, K_RPAREN);
        aw_emit(L, O_JNZ, top);
        aw_loop_end(L, P->nc, cond);
        aw_simple_end(L);
        break;
    }
    case K_FOR: {
        aw_take(L);
        aw_expect(L, K_LPAREN);
        // for (k in a)
        if (aw_peek(L) == K_NAME) {
            AwSave save; aw_save(L, &save);
            const uint8_t *vp = L->sv; uint32_t vn = L->sn;
            aw_take(L);
            if (aw_peek(L) == K_IN) {
                aw_take(L);
                if (aw_peek(L) == K_NAME) {
                    const uint8_t *ap = L->sv; uint32_t an = L->sn;
                    aw_take(L);
                    if (aw_peek(L) == K_RPAREN) {
                        aw_take(L); aw_optnl(L);
                        int a = aw_arrref(L, ap, an);
                        int l = aw_local(L, vp, vn);
                        int kind = l >= 0 ? 2 : 1, idx = l >= 0 ? l : aw_var(L, vp, vn);
                        aw_emit(L, O_FORIN, a);
                        int top = aw_emit(L, O_FORNEXT, 0, kind, idx);
                        aw_loop_begin(L, true);
                        aw_stmt(L);
                        aw_emit(L, O_JMP, top);
                        int end = aw_emit(L, O_FOREND);
                        P->code[top].a = end;
                        aw_loop_end(L, end, top);
                        break;
                    }
                }
            }
            aw_restore(L, &save);
        }
        if (aw_peek(L) != K_SEMI) { aw_expr(L); aw_emit(L, O_POP); }
        aw_expect(L, K_SEMI); aw_optnl(L);
        int top = P->nc, jz = -1;
        if (aw_peek(L) != K_SEMI) { aw_expr(L); jz = aw_emit(L, O_JZ, 0); }
        aw_expect(L, K_SEMI); aw_optnl(L);
        // the increment runs after the body: compile it now, move it after the body
        int inc0 = P->nc;
        if (aw_peek(L) != K_RPAREN) { aw_expr(L); aw_emit(L, O_POP); }
        int inc1 = P->nc;
        aw_expect(L, K_RPAREN);
        int ninc = inc1 - inc0;
        AwIns *tmp = (AwIns *)sbx_alloc(L->A, sizeof(AwIns) * (ninc + 1));
        if (!tmp) { aw_err(L, "out of memory"); break; }
        for (int k = 0; k < ninc; k++) tmp[k] = P->code[inc0 + k];
        P->nc = inc0;
        aw_loop_begin(L, false);
        if (aw_peek(L) == K_SEMI) aw_take(L);
        else { aw_optnl(L); aw_stmt(L); }
        int cont = P->nc;
        for (int k = 0; k < ninc; k++) {
            AwIns I = tmp[k];
            if (I.op == O_JMP || I.op == O_JZ || I.op == O_JNZ) I.a += cont - inc0;     // jumps inside the increment
            if (P->nc >= P->ccap) { aw_err(L, "awk program too large"); break; }
            P->code[P->nc++] = I;
        }
        aw_emit(L, O_JMP, top);
        if (jz >= 0) P->code[jz].a = P->nc;
        aw_loop_end(L, P->nc, cont);
        break;
    }
    case K_BREAK: case K_CONTINUE: {
        aw_take(L);
        if (!L->nloop) { aw_err(L, "break outside a loop"); break; }
        int j = aw_emit(L, O_JMP, 0);
        if (t == K_BREAK) { if (L->nbrk < 128) L->brk[L->nbrk++] = j; else aw_err(L, "too many breaks"); }
        else { if (L->ncont < 128) L->cont[L->ncont++] = j; else aw_err(L, "too many continues"); }
        aw_simple_end(L);
        break;
    }
    case K_NEXT: case K_NEXTFILE: aw_take(L); aw_emit(L, t == K_NEXT ? O_NEXT : O_NEXTFILE); aw_simple_end(L); break;
    case K_EXIT: case K_RETURN: {
        aw_take(L);
        int u = aw_peek(L);
        bool val = !(u == K_SEMI || u == K_NL || u == K_RBRACE || u == K_EOF);
        if (val) aw_expr(L);
        if (t == K_EXIT) aw_emit(L, val ? O_EXIT : O_EXIT0);
        else { if (!L->infunc) { aw_err(L, "return outside a function"); break; } aw_emit(L, val ? O_RETV : O_RET); }
        aw_simple_end(L);
        break;
    }
    case K_DELETE: {
        aw_take(L);
        if (aw_peek(L) != K_NAME) { aw_err(L, "delete needs an array"); break; }
        int a = aw_arrref(L, L->sv, L->sn); aw_take(L);
        if (aw_peek(L) == K_LBRACK) {
            aw_take(L);
            aw_expr(L); int n = 1;
            while (aw_peek(L) == K_COMMA) { aw_take(L); aw_expr(L); n++; }
            aw_expect(L, K_RBRACK);
            if (n > 1) aw_emit(L, O_SUBSEP, n);
            aw_emit(L, O_DEL, a);
        } else aw_emit(L, O_DELALL, a);
        aw_simple_end(L);
        break;
    }
    case K_PRINT: case K_PRINTF: aw_print(L, t == K_PRINTF); aw_simple_end(L); break;
    default:
        aw_expr(L);
        aw_emit(L, O_POP);
        aw_simple_end(L);
    }
    L->depth--;
}

// program := item*   item := BEGIN block | END block | function | pattern [, pattern] [block] | block
SBX_HD static SBX_NOINLINE bool aw_compile(SbxSh *S, const uint8_t *src, uint32_t n, AwProg *P, const char **why) {
    SbxArena *A = S->C->A;
    P->ccap = (int)(n * 2 + 64); P->numcap = (int)(n / 2 + 16); P->strcap = (int)(n / 2 + 16); P->recap = (int)(n / 2 + 16);
    P->code = (AwIns *)sbx_alloc(A, sizeof(AwIns) * (uint64_t)P->ccap);
    P->num = (double *)sbx_alloc(A, sizeof(double) * (uint64_t)P->numcap);
    P->str = (SbxArg *)sbx_alloc(A, sizeof(SbxArg) * (uint64_t)P->strcap);
    P->re = (AwRe *)sbx_alloc(A, sizeof(AwRe) * (uint64_t)P->recap);
    AwLex *L = (AwLex *)sbx_alloc(A, sizeof(AwLex));
    if (!P->code || !P->num || !P->str || !P->re || !L) { *why = "out of memory"; return false; }
    P->nc = P->nnum = P->nstr = P->nre = P->nvar = P->nfn = P->nrule = P->nbegin = P->nend = 0;
    memset(L, 0, sizeof(AwLex));
    L->S = S; L->P = P; L->A = A; L->s = src; L->n = n; L->prev = K_NL;
    static const char *sv[] = {"NR", "NF", "FNR", "FS", "OFS", "ORS", "RS", "FILENAME", "SUBSEP", "RSTART", "RLENGTH",
                               "CONVFMT", "OFMT", "ENVIRON", "ARGC", "ARGV"};
    for (int k = 0; k < V_NSPECIAL; k++) aw_var(L, (const uint8_t *)sv[k], sbx_strlen(sv[k]));
    P->varr[V_ENVIRON] = P->varr[V_ARGV] = true;
    for (;;) {
        if (L->err) break;
        int t = aw_peek(L);
        if (t == K_NL || t == K_SEMI) { aw_take(L); continue; }
        if (t == K_EOF) break;
        if (t == K_BEGIN || t == K_END) {
            aw_take(L);
            aw_optnl(L);
            int pc = P->nc;
            aw_block(L);
            aw_emit(L, O_END);
            L->prev = K_NL;
            if (t == K_BEGIN) { if (P->nbegin >= 16) { aw_err(L, "too many BEGIN"); break; } P->begin[P->nbegin++] = pc; }
            else { if (P->nend >= 16) { aw_err(L, "too many END"); break; } P->end[P->nend++] = pc; }
            continue;
        }
        if (t == K_FUNCTION) {
            aw_take(L);
            int u = aw_peek(L);
            if (u != K_NAME && u != K_FUNCNAME) { aw_err(L, "function name"); break; }
            int f = aw_func(L, L->sv, L->sn);
            if (P->fn[f].defined) { aw_err(L, "function defined twice"); break; }
            aw_take(L);
            aw_expect(L, K_LPAREN);
            L->infunc = true; L->nloc = 0;
            while (aw_peek(L) == K_NAME) {
                if (L->nloc >= 32) { aw_err(L, "too many parameters"); break; }
                L->loc[L->nloc++] = SbxArg{L->sv, L->sn};
                aw_take(L); aw_optnl(L);
                if (aw_peek(L) == K_COMMA) { aw_take(L); aw_optnl(L); }
            }
            aw_expect(L, K_RPAREN); aw_optnl(L);
            P->fn[f].pc = P->nc; P->fn[f].nparam = L->nloc; P->fn[f].defined = true;
            aw_block(L);
            aw_emit(L, O_RET);
            L->infunc = false; L->nloc = 0;
            continue;
        }
        if (P->nrule >= AW_MAXRULES) { aw_err(L, "too many rules"); break; }
        AwRule &R = P->rule[P->nrule++];
        R.kind = 0; R.pat = R.pat2 = R.act = -1; R.inrange = false;
        if (t != K_LBRACE) {
            R.kind = 1; R.pat = P->nc;
            aw_expr(L); aw_emit(L, O_RETV);
            if (aw_peek(L) == K_COMMA) {
                aw_take(L); aw_optnl(L);
                R.kind = 2; R.pat2 = P->nc;
                aw_expr(L); aw_emit(L, O_RETV);
            }
        }
        if (aw_peek(L) == K_LBRACE) { R.act = P->nc; aw_block(L); aw_emit(L, O_END); continue; }
        if (R.kind == 0) { aw_err(L, "awk syntax"); break; }
        int u = aw_peek(L);
        if (!(u == K_NL || u == K_SEMI || u == K_EOF)) { aw_err(L, "awk syntax"); break; }
    }
    for (int k = 0; k < P->nfn && !L->err; k++) if (!P->fn[k].defined) aw_err(L, "call of an undefined function");
    if (L->err) { *why = L->err; return false; }
    return true;
}

// ------------------------------------------------------------------ runtime
struct AwIt { SbxArg *k; int n, i; };
struct AwFrame { int ret, lbase, nloc, itd; };
struct AwOut { SbxArg name; SbxBuf b; bool app, open; };
struct AwInF { SbxArg name; const uint8_t *d; uint32_t n, pos; bool open; };
struct AwRc { SbxArg src; SbxRe *re; };

struct AwVm {
    SbxSh *S; SbxArena *A; AwProg *P; SbxIO *io;
    AwCell *g;
    AwCell *st; int sp;
    AwFrame call[AW_CALLS]; int ncall;
    AwCell *loc; int nloc;
    AwIt it[64]; int nit;
    // record
    const uint8_t *rec; uint32_t nrec; AwCell *fld; int nf, fcap; bool split, dirty;
    // main input
    int argc; SbxArg *argv; int ai;
    const uint8_t *in; uint32_t nin, ipos; bool in_open, in_done, used_stdin;
    // output
    SbxBuf out; bool out_err;
    AwOut of[8]; int nof;
    AwInF inf[8]; int ninf;
    AwRc rc[8]; int nrc, rcnext;
    int exit_code; bool exiting, in_end;
    const char *why;
    uint8_t *scratch;
    uint64_t steps;
    SbxArg fatal_open;              // a main input that does not exist: mawk's fatal "cannot open" (bi_awk reports it)
};

#define AW_FAIL(V, w) do { if (!(V)->why) (V)->why = (w); } while (0)

SBX_HD static inline AwCell aw_num(double d) { AwCell c; c.t = AC_NUM; c.d = d; c.s = 0; c.n = 0; c.a = 0; return c; }
SBX_HD static inline AwCell aw_str(const uint8_t *s, uint32_t n) { AwCell c; c.t = AC_STR; c.d = 0; c.s = s; c.n = n; c.a = 0; return c; }
SBX_HD static inline AwCell aw_none() { AwCell c; c.t = AC_NONE; c.d = 0; c.s = (const uint8_t *)""; c.n = 0; c.a = 0; return c; }

SBX_HD static inline bool aw_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v' || c == '\n'; }
// Value of a string's numeric prefix (glibc strtod). Exact fast path only: hex / inf / nan prefixes and long
// mantissas decline.
SBX_HD static SBX_NOINLINE bool aw_strval(AwVm *V, const uint8_t *s, uint32_t n, double *out) {
    uint32_t i = 0;
    while (i < n && aw_space(s[i])) i++;
    uint32_t b = i;
    if (i < n && (s[i] == '+' || s[i] == '-')) i++;
    if (i < n && ((s[i] | 32) == 'i' || (s[i] | 32) == 'n')) {
        bool inf = i + 2 < n && (s[i] | 32) == 'i' && (s[i + 1] | 32) == 'n' && (s[i + 2] | 32) == 'f';
        bool nan = i + 2 < n && (s[i] | 32) == 'n' && (s[i + 1] | 32) == 'a' && (s[i + 2] | 32) == 'n';
        if (inf || nan) { AW_FAIL(V, "awk: inf / nan as a number"); return false; }
        *out = 0; return true;
    }
    if (i + 1 < n && s[i] == '0' && (s[i + 1] | 32) == 'x') { AW_FAIL(V, "awk: hex string as a number"); return false; }
    uint32_t e = i; bool dig = false;
    while (e < n && s[e] >= '0' && s[e] <= '9') { e++; dig = true; }
    if (e < n && s[e] == '.') { e++; while (e < n && s[e] >= '0' && s[e] <= '9') { e++; dig = true; } }
    if (!dig) { *out = 0; return true; }
    if (e < n && (s[e] | 32) == 'e') {
        uint32_t k = e + 1;
        if (k < n && (s[k] == '+' || s[k] == '-')) k++;
        if (k < n && s[k] >= '0' && s[k] <= '9') { e = k; while (e < n && s[e] >= '0' && s[e] <= '9') e++; }
    }
    if (!num_parse_fast(s + b, e - b, out)) { AW_FAIL(V, "awk: number off the exact fast path"); return false; }
    return true;
}

// MAYBE (field / getline / split / -v) -> SNUM or STR, like mawk's check_strnum: after trimming blanks the text
// must start with a digit, sign or '.', end with a digit or '.', and strtod must consume all of it.
SBX_HD static inline bool aw_classify(AwVm *V, AwCell *c) {
    if (c->t != AC_MAYBE) return true;
    c->t = AC_STR; c->d = 0;
    const uint8_t *s = c->s; uint32_t n = c->n, i = 0;
    while (i < n && aw_space(s[i])) i++;
    while (n > i && aw_space(s[n - 1])) n--;
    if (i >= n) return true;
    uint8_t l = s[n - 1], f = s[i];
    if (!((l >= '0' && l <= '9') || l == '.')) return true;
    if (!((f >= '0' && f <= '9') || f == '+' || f == '-' || f == '.')) return true;
    // a full decimal number? (hex like 0x10 would be one for strtod)
    uint32_t k = i;
    if (s[k] == '+' || s[k] == '-') k++;
    if (k + 1 < n && s[k] == '0' && (s[k + 1] | 32) == 'x') { AW_FAIL(V, "awk: hex string"); return false; }
    uint32_t e = k; bool dig = false;
    while (e < n && s[e] >= '0' && s[e] <= '9') { e++; dig = true; }
    if (e < n && s[e] == '.') { e++; while (e < n && s[e] >= '0' && s[e] <= '9') { e++; dig = true; } }
    if (dig && e < n && (s[e] | 32) == 'e') {
        uint32_t q = e + 1;
        if (q < n && (s[q] == '+' || s[q] == '-')) q++;
        if (q < n && s[q] >= '0' && s[q] <= '9') { e = q; while (e < n && s[e] >= '0' && s[e] <= '9') e++; }
    }
    if (!dig || e != n) return true;
    double d;
    if (!num_parse_fast(s + i, n - i, &d)) { AW_FAIL(V, "awk: number off the exact fast path"); return false; }
    c->t = AC_SNUM; c->d = d;
    return true;
}
SBX_HD static inline double aw_tonum(AwVm *V, AwCell *c) {
    switch (c->t) {
        case AC_NONE: return 0;
        case AC_NUM: case AC_SNUM: return c->d;
        case AC_MAYBE: if (!aw_classify(V, c)) return 0; if (c->t == AC_SNUM) return c->d;
        // fallthrough
        case AC_STR: { double d; if (!aw_strval(V, c->s, c->n, &d)) return 0; return d; }
    }
    AW_FAIL(V, "awk: array used as a number");
    return 0;
}

// number -> string: integers within +-Max_Int as such, else with fmt (CONVFMT / OFMT)
SBX_HD static SBX_NOINLINE bool aw_fmt1(AwVm *V, SbxBuf *o, const uint8_t *fmt, uint32_t fn, double d);
SBX_HD static SBX_NOINLINE SbxArg aw_numstr(AwVm *V, double d, int which) {
    uint8_t *b = (uint8_t *)sbx_alloc(V->A, 64);
    if (!b) { AW_FAIL(V, "out of memory"); return SbxArg{(const uint8_t *)"", 0}; }
    if (d >= -AW_MAXINT && d <= AW_MAXINT && d == (double)(int64_t)d) {
        uint32_t k; sh_utoa((int64_t)d, b, &k);
        return SbxArg{b, k};
    }
    AwCell &f = V->g[which];
    if (f.t == AC_NUM) { AW_FAIL(V, "awk: numeric CONVFMT"); return SbxArg{b, 0}; }
    SbxBuf o; o.p = (uint8_t *)sbx_alloc(V->A, 512); o.n = 0; o.cap = 512; o.trunc = 0;
    if (!o.p || !aw_fmt1(V, &o, f.s, f.n, d)) { AW_FAIL(V, "awk: number format"); return SbxArg{b, 0}; }
    return SbxArg{o.p, o.n};
}
SBX_HD static inline SbxArg aw_tostr(AwVm *V, AwCell *c, int which = V_CONVFMT) {
    if (c->t == AC_NUM) return aw_numstr(V, c->d, which);
    if (c->t == AC_ARR) { AW_FAIL(V, "awk: array used as a string"); return SbxArg{(const uint8_t *)"", 0}; }
    return SbxArg{c->s ? c->s : (const uint8_t *)"", c->n};
}

// ------------------------------------------------------------------ arrays
SBX_HD static inline AwArr *aw_arr_new(AwVm *V) {
    AwArr *A = (AwArr *)sbx_alloc(V->A, sizeof(AwArr));
    if (!A) { AW_FAIL(V, "out of memory"); return 0; }
    A->type = 0; A->hmask = AW_HSTART - 1; A->size = 0; A->st = A->it = 0; A->split = 0; A->scap = 0;
    return A;
}
SBX_HD static inline bool aw_tables(AwVm *V, AwArr *A) {
    if (A->st) return true;
    A->st = (AwNode **)sbx_alloc(V->A, sizeof(AwNode *) * AW_HSTART);
    A->it = (AwNode **)sbx_alloc(V->A, sizeof(AwNode *) * AW_HSTART);
    if (!A->st || !A->it) { AW_FAIL(V, "out of memory"); return false; }
    for (int k = 0; k < AW_HSTART; k++) A->st[k] = A->it[k] = 0;
    A->hmask = AW_HSTART - 1;
    return true;
}
SBX_HD static inline AwNode *aw_node(AwVm *V) {
    AwNode *p = (AwNode *)sbx_alloc(V->A, sizeof(AwNode));
    if (!p) { AW_FAIL(V, "out of memory"); return 0; }
    p->ks = 0; p->kn = 0; p->hass = p->hasi = false; p->ival = 0; p->hval = 0; p->sl = p->il = 0; p->c = aw_none();
    return p;
}
SBX_HD static inline bool aw_grow(AwVm *V, AwArr *A) {
    if (++A->size > (A->hmask + 1) * AW_LISTLEN) { AW_FAIL(V, "awk: array larger than mawk's first hash table"); return false; }
    return true;
}
SBX_HD static SBX_NOINLINE void aw_split_to_table(AwVm *V, AwArr *A) {
    AwCell *cells = A->split; uint32_t n = A->size;
    A->split = 0; A->st = 0; A->it = 0;
    if (!aw_tables(V, A)) return;
    if (n > (A->hmask + 1) * AW_LISTLEN) { AW_FAIL(V, "awk: array larger than mawk's first hash table"); return; }
    for (uint32_t i = 0, j = 1; i < n; i++) {
        AwNode *p = aw_node(V); if (!p) return;
        p->hasi = true; p->ival = (int32_t)(i + 1); p->c = cells[i];
        p->il = A->it[j]; A->it[j] = p;
        j = (j + 1) & A->hmask;
    }
    A->type = AY_INT;
}
SBX_HD static inline void aw_itos(int32_t v, uint8_t *b, uint32_t *n) { sh_utoa(v, b, n); }
SBX_HD static SBX_NOINLINE void aw_add_strings(AwVm *V, AwArr *A) {
    if (A->type == 0) { aw_tables(V, A); A->type = AY_STR; return; }
    if (A->type == AY_SPLIT) aw_split_to_table(V, A);
    for (uint32_t i = 0; i <= A->hmask; i++) {
        for (AwNode *p = A->it[i]; p; p = p->il) {
            uint8_t *b = (uint8_t *)sbx_alloc(V->A, 16); uint32_t n;
            if (!b) { AW_FAIL(V, "out of memory"); return; }
            aw_itos(p->ival, b, &n);
            p->ks = b; p->kn = n; p->hass = true; p->hval = aw_fnv(b, n);
            uint32_t h = p->hval & A->hmask;
            p->sl = A->st[h]; A->st[h] = p;
        }
    }
    A->type |= AY_STR;
}
SBX_HD static SBX_NOINLINE AwNode *aw_find_s(AwVm *V, AwArr *A, const uint8_t *s, uint32_t n, bool create) {
    if (!(A->type & AY_STR)) aw_add_strings(V, A);
    if (V->why) return 0;
    uint32_t hv = aw_fnv(s, n), h = hv & A->hmask;
    AwNode *p = A->st[h], *q = 0;
    while (p) {
        if (p->hval == hv && sbx_eq(p->ks, p->kn, s, n)) {
            if (!q) return p;
            q->sl = p->sl;          // move to the front
            p->sl = A->st[h]; A->st[h] = p;
            return p;
        }
        q = p; p = p->sl;
    }
    if (!create) return 0;
    p = aw_node(V); if (!p) return 0;
    uint8_t *k = (uint8_t *)sbx_alloc(V->A, n + 1);
    if (!k) { AW_FAIL(V, "out of memory"); return 0; }
    for (uint32_t i = 0; i < n; i++) k[i] = s[i];
    p->ks = k; p->kn = n; p->hass = true; p->hval = hv;
    if (!aw_grow(V, A)) return 0;
    p->sl = A->st[h]; A->st[h] = p;
    return p;
}
SBX_HD static SBX_NOINLINE AwCell *aw_find_i(AwVm *V, AwArr *A, int32_t iv, bool create) {
    if (A->type == AY_SPLIT) {
        if (iv >= 1 && (uint32_t)iv <= A->size) return &A->split[iv - 1];
        if (!create) return 0;
        aw_split_to_table(V, A);
        if (V->why) return 0;
    }
    if (A->type == 0) { if (!create) return 0; if (!aw_tables(V, A)) return 0; A->type = AY_INT; }
    uint32_t h = (uint32_t)iv & A->hmask;
    AwNode *p = A->it[h], *q = 0;
    while (p) {
        if (p->ival == iv) {
            if (!q) return &p->c;
            q->il = p->il; p->il = A->it[h]; A->it[h] = p;
            return &p->c;
        }
        q = p; p = p->il;
    }
    if (A->type & AY_STR) {
        uint8_t b[16]; uint32_t n; aw_itos(iv, b, &n);
        p = aw_find_s(V, A, b, n, create);
        if (!p) return 0;
        p->ival = iv; p->hasi = true;
    } else {
        if (!create) return 0;
        p = aw_node(V); if (!p) return 0;
        p->ival = iv; p->hasi = true;
        if (!aw_grow(V, A)) return 0;
        A->type |= AY_INT;
    }
    p->il = A->it[h]; A->it[h] = p;
    return &p->c;
}
SBX_HD static SBX_NOINLINE AwCell *aw_elem(AwVm *V, AwArr *A, AwCell *key, bool create) {
    if (!A) return 0;
    if (A->size == 0 && !create && A->type != AY_SPLIT) return 0;
    if (key->t == AC_NUM) {
        double d = key->d;
        if (d >= -AW_MAXINT && d <= AW_MAXINT && d == (double)(int32_t)d) return aw_find_i(V, A, (int32_t)d, create);
        SbxArg s = aw_numstr(V, d, V_CONVFMT);
        AwNode *p = aw_find_s(V, A, s.p, s.n, create);
        return p ? &p->c : 0;
    }
    SbxArg s = key->t == AC_NONE ? SbxArg{(const uint8_t *)"", 0} : aw_tostr(V, key);
    AwNode *p = aw_find_s(V, A, s.p, s.n, create);
    return p ? &p->c : 0;
}
SBX_HD static SBX_NOINLINE void aw_clear(AwArr *A) { A->type = 0; A->size = 0; A->st = A->it = 0; A->split = 0; A->hmask = AW_HSTART - 1; }
SBX_HD static SBX_NOINLINE void aw_delete(AwVm *V, AwArr *A, AwCell *key) {
    if (!A || A->size == 0) return;
    AwNode *p = 0;
    if (key->t == AC_NUM && key->d >= -AW_MAXINT && key->d <= AW_MAXINT && key->d == (double)(int32_t)key->d) {
        int32_t iv = (int32_t)key->d;
        if (A->type == AY_SPLIT) { if (iv >= 1 && (uint32_t)iv <= A->size) aw_split_to_table(V, A); else return; }
        // find (moves to the front of the ilist)
        if (!aw_find_i(V, A, iv, false)) return;
        p = A->it[(uint32_t)iv & A->hmask];
    } else {
        SbxArg s = key->t == AC_NUM ? aw_numstr(V, key->d, V_CONVFMT) : key->t == AC_NONE ? SbxArg{(const uint8_t *)"", 0} : aw_tostr(V, key);
        p = aw_find_s(V, A, s.p, s.n, false);
        if (!p) return;
    }
    // unlink from both lists
    if (p->hass) {
        uint32_t h = p->hval & A->hmask; AwNode **pp = &A->st[h];
        while (*pp && *pp != p) pp = &(*pp)->sl;
        if (*pp) *pp = p->sl;
    }
    if (p->hasi) {
        uint32_t h = (uint32_t)p->ival & A->hmask; AwNode **pp = &A->it[h];
        while (*pp && *pp != p) pp = &(*pp)->il;
        if (*pp) *pp = p->il;
    }
    if (--A->size == 0) aw_clear(A);
}
// keys in mawk's for-in order
SBX_HD static SBX_NOINLINE bool aw_keys(AwVm *V, AwArr *A, SbxArg **out, int *n) {
    *n = 0; *out = 0;
    if (!A || A->size == 0) return true;
    if (!(A->type & AY_STR)) aw_add_strings(V, A);
    if (V->why) return false;
    SbxArg *k = (SbxArg *)sbx_alloc(V->A, sizeof(SbxArg) * A->size);
    if (!k) { AW_FAIL(V, "out of memory"); return false; }
    int m = 0;
    for (uint32_t i = 0; i <= A->hmask; i++) for (AwNode *p = A->st[i]; p; p = p->sl) if (m < (int)A->size) k[m++] = SbxArg{p->ks, p->kn};
    *out = k; *n = m;
    return true;
}

// ------------------------------------------------------------------ regular expressions
// mawk ERE -> sbx_re syntax: { } are literal, \/ is /, C escapes become bytes; other escapes keep their meaning
// only for regex operators (else declined).
SBX_HD static SBX_NOINLINE SbxRe *aw_re_compile(AwVm *V, const uint8_t *p, uint32_t n) {
    uint8_t *t = (uint8_t *)sbx_alloc(V->A, 4 * n + 8);
    SbxRe *R = (SbxRe *)sbx_alloc(V->A, sizeof(SbxRe));
    if (!t || !R) { AW_FAIL(V, "out of memory"); return 0; }
    uint32_t o = 0; bool br = false;
    auto lit = [&](uint8_t c) {
        bool meta = c == '.' || c == '[' || c == ']' || c == '(' || c == ')' || c == '*' || c == '+' || c == '?' ||
                    c == '{' || c == '}' || c == '|' || c == '^' || c == '$' || c == '\\';
        if (br) { if (c == '\\' || c == ']' || c == '[' || c == '^' || c == '-') t[o++] = '\\'; t[o++] = c; return; }
        if (meta) t[o++] = '\\';
        t[o++] = c;
    };
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = p[i];
        if (c == '\\' && i + 1 < n) {
            uint8_t e = p[++i];
            switch (e) {
                case 'n': lit('\n'); continue; case 't': lit('\t'); continue; case 'r': lit('\r'); continue;
                case 'f': lit(12); continue; case 'v': lit(11); continue; case 'a': lit(7); continue; case 'b': lit(8); continue;
                case '/': case '"': lit(e); continue;
                case '\\': case '.': case '[': case ']': case '(': case ')': case '*': case '+': case '?': case '{': case '}':
                case '|': case '^': case '$': case '-': lit(e); continue;
            }
            if (e >= '0' && e <= '7') {
                int v = e - '0', k = 1;
                while (k < 3 && i + 1 < n && p[i + 1] >= '0' && p[i + 1] <= '7') { v = v * 8 + (p[++i] - '0'); k++; }
                if (!v) { AW_FAIL(V, "awk: NUL in a regex"); return 0; }
                lit((uint8_t)v); continue;
            }
            AW_FAIL(V, "awk: regex escape"); return 0;
        }
        if (br) {
            if (c == ']' ) { br = false; t[o++] = ']'; continue; }
            if (c == '[' && i + 1 < n && p[i + 1] == ':') {
                uint32_t e = i + 2; while (e + 1 < n && !(p[e] == ':' && p[e + 1] == ']')) e++;
                if (e + 1 >= n) { AW_FAIL(V, "awk: bracket"); return 0; }
                for (uint32_t k = i; k <= e + 1; k++) t[o++] = p[k];
                i = e + 1; continue;
            }
            if (c == '-' || c == '^') { t[o++] = c; continue; }
            lit(c); continue;
        }
        if (c == '[') {
            br = true; t[o++] = '[';
            if (i + 1 < n && p[i + 1] == '^') { t[o++] = '^'; i++; }
            if (i + 1 < n && p[i + 1] == ']') { t[o++] = '\\'; t[o++] = ']'; i++; }
            continue;
        }
        if (c == '{' || c == '}') { t[o++] = '\\'; t[o++] = c; continue; }
        t[o++] = c;
    }
    if (br) { AW_FAIL(V, "awk: unterminated bracket"); return 0; }
    if (!sbx_re_compile(R, t, (int)o, true, false, false, false)) { AW_FAIL(V, "awk: regex not supported"); return 0; }
    R->dotall = true;
    return R;
}
SBX_HD static SBX_NOINLINE SbxRe *aw_re_dyn(AwVm *V, AwCell *c) {
    if (c->t == AC_NUM && c->n == 0xFFFFFFFFu) {}
    SbxArg s = aw_tostr(V, c);
    for (int k = 0; k < V->nrc; k++) if (sbx_eq(V->rc[k].src.p, V->rc[k].src.n, s.p, s.n)) return V->rc[k].re;
    SbxRe *R = aw_re_compile(V, s.p, s.n);
    if (!R) return 0;
    int slot = V->nrc < 8 ? V->nrc++ : (V->rcnext++ & 7);
    V->rc[slot].src = s; V->rc[slot].re = R;
    return R;
}
// cell holding a regex constant: AC_STR with a == (AwArr *)-1 and d = index (O_PUSHS b=1)
SBX_HD static inline SbxRe *aw_re_of(AwVm *V, AwCell *c) {
    if (c->t == AC_STR && c->a == (AwArr *)1) {
        AwRe &r = V->P->re[(int)c->d];
        if (!r.re) r.re = aw_re_compile(V, r.src, r.n);
        return r.re;
    }
    return aw_re_dyn(V, c);
}
SBX_HD static inline bool aw_search(AwVm *V, SbxRe *R, const uint8_t *s, uint32_t n, int from, int *ms, int *me) {
    bool m = sbx_re_search(R, s, (int)n, from, ms, me, V->S->C->re_scratch, true);
    if (R->over) AW_FAIL(V, "awk: regex budget");
    return m;
}

// ------------------------------------------------------------------ fields
SBX_HD static SBX_NOINLINE bool aw_setrec(AwVm *V, const uint8_t *s, uint32_t n) {
    V->rec = s; V->nrec = n; V->split = false; V->dirty = false;
    return true;
}
SBX_HD static SBX_NOINLINE bool aw_dosplit(AwVm *V) {
    if (V->split) return true;
    V->split = true; V->nf = 0;
    AwCell &fs = V->g[V_FS];
    SbxArg f = aw_tostr(V, &fs);
    const uint8_t *s = V->rec; uint32_t n = V->nrec;
    auto add = [&](uint32_t a, uint32_t b) -> bool {
        if (V->nf >= V->fcap) {
            int nc = V->fcap ? V->fcap * 2 : 64;
            if (nc > 32768) { AW_FAIL(V, "awk: too many fields"); return false; }
            AwCell *x = (AwCell *)sbx_alloc(V->A, sizeof(AwCell) * nc);
            if (!x) { AW_FAIL(V, "out of memory"); return false; }
            for (int k = 0; k < V->nf; k++) x[k] = V->fld[k];
            V->fld = x; V->fcap = nc;
        }
        AwCell c; c.t = AC_MAYBE; c.d = 0; c.s = s + a; c.n = b - a; c.a = 0;
        V->fld[V->nf++] = c;
        return true;
    };
    if (n == 0) return true;
    if (f.n == 1 && f.p[0] == ' ') {
        uint32_t i = 0;
        for (;;) {
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) i++;
            if (i >= n) break;
            uint32_t b = i; while (i < n && !(s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) i++;
            if (!add(b, i)) return false;
        }
        return true;
    }
    if (f.n == 1) {          // one character other than space: literal
        uint32_t b = 0;
        for (uint32_t i = 0; i < n; i++) if (s[i] == f.p[0]) { if (!add(b, i)) return false; b = i + 1; }
        return add(b, n);
    }
    if (f.n == 0) { AW_FAIL(V, "awk: empty FS"); return false; }
    // a regex FS
    SbxRe *R = aw_re_dyn(V, &fs);
    if (!R) return false;
    uint32_t b = 0; int from = 0;
    for (;;) {
        int ms, me;
        if (!aw_search(V, R, s, n, from, &ms, &me)) break;
        if (me == ms) { AW_FAIL(V, "awk: FS matching the empty string"); return false; }
        if (!add(b, (uint32_t)ms)) return false;
        b = (uint32_t)me; from = me;
    }
    if (V->why) return false;
    return add(b, n);
}
// rebuild $0 from the fields with OFS
SBX_HD static SBX_NOINLINE bool aw_rebuild(AwVm *V) {
    if (!V->dirty) return true;
    SbxArg ofs = aw_tostr(V, &V->g[V_OFS]);
    uint64_t L = 0;
    SbxArg *fs = (SbxArg *)sbx_alloc(V->A, sizeof(SbxArg) * (V->nf + 1));
    if (!fs) { AW_FAIL(V, "out of memory"); return false; }
    for (int k = 0; k < V->nf; k++) { fs[k] = aw_tostr(V, &V->fld[k], V_CONVFMT); L += fs[k].n + ofs.n; }
    uint8_t *b = (uint8_t *)sbx_alloc(V->A, L + 1); uint32_t o = 0;
    if (!b) { AW_FAIL(V, "out of memory"); return false; }
    for (int k = 0; k < V->nf; k++) {
        if (k) for (uint32_t q = 0; q < ofs.n; q++) b[o++] = ofs.p[q];
        for (uint32_t q = 0; q < fs[k].n; q++) b[o++] = fs[k].p[q];
    }
    V->rec = b; V->nrec = o; V->dirty = false;
    return true;
}
SBX_HD static SBX_NOINLINE AwCell aw_getfield(AwVm *V, double d) {
    if (d < 0 || d > 32767) { AW_FAIL(V, "awk: field index"); return aw_none(); }
    int i = (int)d;
    if (i == 0) {
        if (!aw_rebuild(V)) return aw_none();
        AwCell c; c.t = AC_MAYBE; c.d = 0; c.s = V->rec; c.n = V->nrec; c.a = 0;
        return c;
    }
    if (!aw_dosplit(V)) return aw_none();
    if (i > V->nf) { AwCell c; c.t = AC_MAYBE; c.d = 0; c.s = (const uint8_t *)""; c.n = 0; c.a = 0; return c; }   // like mawk: "" (not uninitialized)
    return V->fld[i - 1];
}
SBX_HD static SBX_NOINLINE bool aw_setfield(AwVm *V, double d, AwCell v) {
    if (d < 0 || d > 32767) { AW_FAIL(V, "awk: field index"); return false; }
    int i = (int)d;
    if (v.t == AC_NONE) v = aw_str((const uint8_t *)"", 0);
    if (i == 0) {
        SbxArg s = aw_tostr(V, &v);
        return aw_setrec(V, s.p, s.n);
    }
    if (!aw_dosplit(V)) return false;
    while (V->nf < i) {
        if (V->nf >= V->fcap) {
            int nc = V->fcap ? V->fcap * 2 : 64;
            AwCell *x = (AwCell *)sbx_alloc(V->A, sizeof(AwCell) * nc);
            if (!x) { AW_FAIL(V, "out of memory"); return false; }
            for (int k = 0; k < V->nf; k++) x[k] = V->fld[k];
            V->fld = x; V->fcap = nc;
        }
        V->fld[V->nf++] = aw_str((const uint8_t *)"", 0);
    }
    if (v.t == AC_MAYBE) aw_classify(V, &v);
    V->fld[i - 1] = v;
    V->dirty = true;
    return true;
}
SBX_HD static SBX_NOINLINE bool aw_setnf(AwVm *V, double d) {
    if (!aw_dosplit(V)) return false;
    if (d < 0 || d > 32767) { AW_FAIL(V, "awk: NF value"); return false; }
    int n = (int)d;
    if (n > V->nf) { if (!aw_setfield(V, n, aw_str((const uint8_t *)"", 0))) return false; }
    V->nf = n; V->dirty = true;
    return true;
}

// ------------------------------------------------------------------ printf
// One conversion spec at fmt[*i] == '%' (after it): parses flags/width/precision; * takes from args.
SBX_HD static SBX_NOINLINE bool aw_format(AwVm *V, SbxBuf *o, const uint8_t *fmt, uint32_t fn, AwCell *args, int na) {
    int ai = 0;
    for (uint32_t i = 0; i < fn; i++) {
        uint8_t c = fmt[i];
        if (c != '%') { sb_c(o, (char)c); continue; }
        if (i + 1 < fn && fmt[i + 1] == '%') { sb_c(o, '%'); i++; continue; }
        NumSpec f; f.left = f.plus = f.space = f.alt = f.zero = false; f.width = 0; f.prec = -1;
        uint32_t j = i + 1;
        for (; j < fn; j++) {
            uint8_t x = fmt[j];
            if (x == '-') f.left = true; else if (x == '+') f.plus = true; else if (x == ' ') f.space = true;
            else if (x == '#') f.alt = true; else if (x == '0') f.zero = true; else break;
        }
        if (j < fn && fmt[j] == '*') {
            if (ai >= na) { AW_FAIL(V, "awk: printf: missing argument"); return false; }
            double w = aw_tonum(V, &args[ai++]);
            int iw = (int)w; if (iw < 0) { f.left = true; iw = -iw; } f.width = iw; j++;
        } else while (j < fn && fmt[j] >= '0' && fmt[j] <= '9') { f.width = f.width * 10 + (fmt[j] - '0'); if (f.width > 100000) { AW_FAIL(V, "awk: printf width"); return false; } j++; }
        if (j < fn && fmt[j] == '.') {
            j++; f.prec = 0;
            if (j < fn && fmt[j] == '*') {
                if (ai >= na) { AW_FAIL(V, "awk: printf: missing argument"); return false; }
                double p = aw_tonum(V, &args[ai++]); f.prec = p < 0 ? -1 : (int)p; j++;
            } else while (j < fn && fmt[j] >= '0' && fmt[j] <= '9') { f.prec = f.prec * 10 + (fmt[j] - '0'); if (f.prec > 1000) { AW_FAIL(V, "awk: printf precision"); return false; } j++; }
        }
        while (j < fn && (fmt[j] == 'l' || fmt[j] == 'h' || fmt[j] == 'q' || fmt[j] == 'L')) { AW_FAIL(V, "awk: printf length modifier"); return false; }
        if (j >= fn) { AW_FAIL(V, "awk: bad printf format"); return false; }
        uint8_t cv = fmt[j];
        f.conv = (char)cv;
        i = j;
        if (ai >= na) { AW_FAIL(V, "awk: printf: missing argument"); return false; }
        AwCell *a = &args[ai++];
        switch (cv) {
        case 'd': case 'i': {
            double d = aw_tonum(V, a);
            if (d != d) { AW_FAIL(V, "awk: nan"); return false; }
            int64_t v = d >= AW_MAXINT ? 2147483647 : d > -AW_MAXINT ? (int64_t)d : -2147483647;
            num_putint(o, f, v < 0, v < 0 ? (uint64_t)(-v) : (uint64_t)v, 10, false);
            break;
        }
        case 'o': case 'x': case 'X': case 'u': {
            double d = aw_tonum(V, a);
            if (d != d) { AW_FAIL(V, "awk: nan"); return false; }
            uint64_t v = d >= 4294967295.0 ? 4294967295ull : d > 0 ? (uint64_t)d : 0;
            NumSpec g = f; g.plus = g.space = false;
            num_putint(o, g, false, v, cv == 'o' ? 8 : cv == 'u' ? 10 : 16, cv == 'X');
            break;
        }
        case 'c': {
            uint8_t ch;
            if (a->t == AC_NUM) { double d = a->d; int64_t v = d >= AW_MAXINT ? 2147483647 : d > -AW_MAXINT ? (int64_t)d : -2147483647; ch = (uint8_t)v; }
            else { if (a->t == AC_MAYBE) aw_classify(V, a); SbxArg s = aw_tostr(V, a); ch = s.n ? s.p[0] : 0; }
            NumSpec g = f; g.zero = false; g.plus = g.space = false;
            num_emit(o, g, false, &ch, f.prec == 0 ? 0 : 1);       // mawk: %.0c prints only the padding
            break;
        }
        case 's': {
            SbxArg s = aw_tostr(V, a);
            uint32_t L = f.prec >= 0 && (uint32_t)f.prec < s.n ? (uint32_t)f.prec : s.n;
            NumSpec g = f; g.zero = false; g.plus = g.space = false;
            num_emit(o, g, false, s.p, (int)L);
            break;
        }
        case 'e': case 'E': case 'f': case 'F': case 'g': case 'G': {
            double d = aw_tonum(V, a);
            if (!num_fmt_double(o, f, d, V->scratch)) { AW_FAIL(V, "awk: float format"); return false; }
            break;
        }
        default: AW_FAIL(V, "awk: printf conversion"); return false;
        }
    }
    if (ai < na) {}       // extra arguments are ignored
    return !V->why;
}
// number with a CONVFMT / OFMT style format: text, one %[flags][width][.prec](e|f|g|E|F|G|d|i) conversion, text.
// Formats directly (not through aw_format: this runs inside aw_format's %s, keep the GPU stack shallow).
SBX_HD static SBX_NOINLINE bool aw_fmt1(AwVm *V, SbxBuf *o, const uint8_t *fmt, uint32_t fn, double d) {
    uint32_t k = 0;
    for (; k < fn; k++) {
        if (fmt[k] != '%') { sb_c(o, (char)fmt[k]); continue; }
        if (k + 1 < fn && fmt[k + 1] == '%') { sb_c(o, '%'); k++; continue; }
        break;
    }
    if (k >= fn) return false;
    NumSpec f; f.left = f.plus = f.space = f.alt = f.zero = false; f.width = 0; f.prec = -1;
    uint32_t j = k + 1;
    for (; j < fn; j++) { uint8_t x = fmt[j]; if (x == '-') f.left = true; else if (x == '+') f.plus = true; else if (x == ' ') f.space = true; else if (x == '#') f.alt = true; else if (x == '0') f.zero = true; else break; }
    while (j < fn && fmt[j] >= '0' && fmt[j] <= '9') { f.width = f.width * 10 + (fmt[j] - '0'); if (f.width > 1000) return false; j++; }
    if (j < fn && fmt[j] == '.') { j++; f.prec = 0; while (j < fn && fmt[j] >= '0' && fmt[j] <= '9') { f.prec = f.prec * 10 + (fmt[j] - '0'); if (f.prec > 300) return false; j++; } }
    if (j >= fn) return false;
    uint8_t cv = fmt[j]; f.conv = (char)cv;
    if (cv == 'd' || cv == 'i') {
        int64_t v = d >= AW_MAXINT ? 2147483647 : d > -AW_MAXINT ? (int64_t)d : -2147483647;
        num_putint(o, f, v < 0, v < 0 ? (uint64_t)(-v) : (uint64_t)v, 10, false);
    } else if (cv == 'e' || cv == 'E' || cv == 'f' || cv == 'F' || cv == 'g' || cv == 'G') {
        if (!num_fmt_double(o, f, d, V->scratch)) return false;
    } else return false;
    for (j++; j < fn; j++) {
        if (fmt[j] == '%') { if (j + 1 < fn && fmt[j + 1] == '%') { sb_c(o, '%'); j++; continue; } return false; }
        sb_c(o, (char)fmt[j]);
    }
    return true;
}

// ------------------------------------------------------------------ output
SBX_HD static SBX_NOINLINE SbxBuf *aw_outfile(AwVm *V, AwCell *name, int redir) {
    SbxArg nm = aw_tostr(V, name);
    if (sbx_eqs(nm.p, nm.n, "/dev/stdout") || sbx_eqs(nm.p, nm.n, "-")) return &V->out;
    if (sbx_eqs(nm.p, nm.n, "/dev/stderr")) { V->out_err = true; return V->io->err; }
    for (int k = 0; k < V->nof; k++) if (V->of[k].open && sbx_eq(V->of[k].name.p, V->of[k].name.n, nm.p, nm.n)) return &V->of[k].b;
    if (V->nof >= 8) { AW_FAIL(V, "awk: too many output files"); return 0; }
    AwOut &f = V->of[V->nof++];
    uint8_t *cp = (uint8_t *)sbx_alloc(V->A, nm.n + 1);
    f.b.p = (uint8_t *)sbx_alloc(V->A, SBX_PIPE_CAP); f.b.n = 0; f.b.cap = SBX_PIPE_CAP; f.b.trunc = 0;
    if (!cp || !f.b.p) { AW_FAIL(V, "out of memory"); return 0; }
    for (uint32_t k = 0; k < nm.n; k++) cp[k] = nm.p[k];
    f.name = SbxArg{cp, nm.n}; f.app = redir == 2; f.open = true;
    // truncate now (like fopen "w")
    uint8_t *rel = sbx_tmp(V->A, SBX_PATH_MAX);
    int r = sbx_path_norm(V->S->cwd, V->S->ncwd, cp, nm.n, rel);
    if (r <= 0) { AW_FAIL(V, "awk: output file outside the workspace"); return 0; }
    int ex = sbx_vfs_lookup(V->S->C->V, rel, (uint32_t)r);
    if (ex >= 0 && (V->S->C->V->ino[ex].flags & SBX_I_DIR)) { AW_FAIL(V, "awk: output to a directory"); return 0; }
    uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
    if (pl > 0 && sbx_vfs_lookup(V->S->C->V, rel, pl - 1) < 0) { AW_FAIL(V, "awk: output directory missing"); return 0; }
    if (!f.app || ex < 0) { if (sbx_vfs_write(V->S->C->V, rel, (uint32_t)r, (const uint8_t *)"", 0) < 0) { AW_FAIL(V, "workspace full"); return 0; } }
    return &f.b;
}
SBX_HD static SBX_NOINLINE bool aw_flushfile(AwVm *V, AwOut *f) {
    if (f->b.trunc) { AW_FAIL(V, "awk: output file larger than the GPU buffer"); return false; }
    if (!f->b.n) return true;
    uint8_t *rel = sbx_tmp(V->A, SBX_PATH_MAX);
    int r = sbx_path_norm(V->S->cwd, V->S->ncwd, f->name.p, f->name.n, rel);
    if (r <= 0) return false;
    SbxVfs *FS = V->S->C->V;
    int ex = sbx_vfs_lookup(FS, rel, (uint32_t)r);
    uint32_t old = ex >= 0 ? FS->ino[ex].size : 0;
    uint8_t *b = (uint8_t *)sbx_alloc(V->A, (uint64_t)old + f->b.n + 1);
    if (!b) { AW_FAIL(V, "out of memory"); return false; }
    if (ex >= 0) { const uint8_t *d = sbx_vfs_data(FS, ex); for (uint32_t z = 0; z < old; z++) b[z] = d[z]; }
    for (uint32_t z = 0; z < f->b.n; z++) b[old + z] = f->b.p[z];
    if (sbx_vfs_write(FS, rel, (uint32_t)r, b, old + f->b.n) < 0) { AW_FAIL(V, "workspace full"); return false; }
    f->b.n = 0;
    return true;
}
SBX_HD static SBX_NOINLINE bool aw_flush_all(AwVm *V) {
    for (int k = 0; k < V->nof; k++) if (V->of[k].open && !aw_flushfile(V, &V->of[k])) return false;
    return true;
}
SBX_HD static inline bool aw_stdout_check(AwVm *V) {
    // mawk buffers stdout and writes stderr at once: with both in use, the order is only known while stdout
    // stays inside one buffer (written at exit)
    if (V->out_err && V->out.n > 4096) { AW_FAIL(V, "awk: stdout and stderr interleaving"); return false; }
    if (V->out.trunc) { AW_FAIL(V, "awk: output larger than the GPU buffer"); return false; }
    return true;
}

// ------------------------------------------------------------------ input
// Next record from s[pos, n) with RS (newline or one character). false at the end.
SBX_HD static inline bool aw_nextrec(AwVm *V, const uint8_t *s, uint32_t n, uint32_t *pos, const uint8_t **r, uint32_t *rn) {
    if (*pos >= n) return false;
    SbxArg rs = aw_tostr(V, &V->g[V_RS]);
    if (rs.n != 1) { AW_FAIL(V, "awk: RS other than one character"); return false; }
    uint8_t sep = rs.p[0];
    uint32_t e = *pos; while (e < n && s[e] != sep) e++;
    *r = s + *pos; *rn = e - *pos;
    *pos = e < n ? e + 1 : e;
    return true;
}
SBX_HD static SBX_NOINLINE bool aw_assign_arg(AwVm *V, const SbxArg &a);
// open the next main input (file operands, assignments, or stdin). false: no more input.
SBX_HD static SBX_NOINLINE bool aw_open_next(AwVm *V) {
    while (V->ai < V->argc) {
        SbxArg a = V->argv[V->ai++];
        // var=value operands
        uint32_t e = 0; while (e < a.n && sh_isname(a.p[e]) && (e || sh_isname0(a.p[e]))) e++;
        if (e > 0 && e < a.n && a.p[e] == '=') { if (!aw_assign_arg(V, a)) return false; continue; }
        if (a.n == 0) continue;
        const uint8_t *d; uint32_t n;
        if (sbx_eqs(a.p, a.n, "-") || sbx_eqs(a.p, a.n, "/dev/stdin")) {
            if (V->used_stdin) { d = (const uint8_t *)""; n = 0; }
            else { d = V->io->in; n = V->io->nin; V->used_stdin = true; V->io->took = 1; }
        } else {
            SbxIO eio = *V->io;
            uint8_t eb0[8]; SbxBuf eb{eb0, 0, 0, 0};             // sh_readfile's own message is not mawk's
            eio.err = &eb;
            if (!sh_readfile(V->S, &eio, "awk", a, &d, &n)) {
                if (V->S->unsup) { AW_FAIL(V, "awk: file outside the workspace"); return false; }
                uint8_t *rel = sbx_tmp(V->A, SBX_PATH_MAX);
                int r = sbx_path_norm(V->S->cwd, V->S->ncwd, a.p, a.n, rel);
                if (r > 0 && sbx_vfs_lookup(V->S->C->V, rel, (uint32_t)r) == -1) { V->fatal_open = a; AW_FAIL(V, "awk: cannot open (fatal)"); return false; }
                if (V->S->gpu_only) { V->fatal_open = a; AW_FAIL(V, "awk: cannot open (fatal)"); return false; }
                AW_FAIL(V, "awk: unreadable input file"); return false;
            }
        }
        V->in = d; V->nin = n; V->ipos = 0; V->in_open = true;
        V->g[V_FILENAME] = aw_str(a.p, a.n);
        V->g[V_FNR] = aw_num(0);
        return true;
    }
    if (!V->used_stdin && !V->in_done) {
        bool any_file = false;
        for (int k = 0; k < V->argc; k++) {
            SbxArg a = V->argv[k];
            uint32_t e = 0; while (e < a.n && sh_isname(a.p[e]) && (e || sh_isname0(a.p[e]))) e++;
            if (!(e > 0 && e < a.n && a.p[e] == '=')) any_file = true;
        }
        if (!any_file) {
            V->used_stdin = true; V->io->took = 1;
            V->in = V->io->in; V->nin = V->io->nin; V->ipos = 0; V->in_open = true;
            V->g[V_FNR] = aw_num(0);
            return true;
        }
    }
    V->in_done = true;
    return false;
}
// next main record into rec (does not touch $0 / NR: the caller decides)
SBX_HD static SBX_NOINLINE int aw_read_main(AwVm *V, const uint8_t **r, uint32_t *rn) {
    for (;;) {
        if (V->why) return -1;
        if (!V->in_open) { if (!aw_open_next(V)) return V->why ? -1 : 0; }
        if (aw_nextrec(V, V->in, V->nin, &V->ipos, r, rn)) return 1;
        if (V->why) return -1;
        V->in_open = false;
    }
}

// ------------------------------------------------------------------ the machine
SBX_HD static inline bool aw_truth(AwVm *V, AwCell *c) {
    switch (c->t) {
        case AC_NONE: return false;
        case AC_NUM: return c->d != 0;
        case AC_MAYBE: aw_classify(V, c); return c->t == AC_SNUM ? c->d != 0 : c->n > 0;
        case AC_SNUM: return c->d != 0;
        case AC_STR: return c->n > 0;
    }
    return true;
}
SBX_HD static SBX_NOINLINE int aw_cmp(AwVm *V, AwCell *a, AwCell *b) {
    aw_classify(V, a); aw_classify(V, b);
    bool na = a->t == AC_NUM || a->t == AC_SNUM || a->t == AC_NONE, nb = b->t == AC_NUM || b->t == AC_SNUM || b->t == AC_NONE;
    if (na && nb) {
        if (a->t == AC_NONE && b->t == AC_NONE) return 0;
        double x = a->t == AC_NONE ? 0 : a->d, y = b->t == AC_NONE ? 0 : b->d;
        return x < y ? -1 : x > y ? 1 : 0;
    }
    SbxArg s = a->t == AC_NONE ? SbxArg{(const uint8_t *)"", 0} : aw_tostr(V, a);
    SbxArg t = b->t == AC_NONE ? SbxArg{(const uint8_t *)"", 0} : aw_tostr(V, b);
    return sbx_cmp(s.p, s.n, t.p, t.n);
}
SBX_HD static SBX_NOINLINE double aw_arith(AwVm *V, int op, double x, double y) {
    switch (op) {
        case O_ADD: return NUM_ADD(x, y);
        case O_SUB: return NUM_SUB(x, y);
        case O_MUL: return NUM_MUL(x, y);
        case O_DIV: if (y == 0) { AW_FAIL(V, "awk: division by zero"); return 0; } return NUM_DIV(x, y);
        case O_MOD: if (y == 0) { AW_FAIL(V, "awk: division by zero in %"); return 0; } return fmod(x, y);
        case O_POW: {
            // exact results only (mawk uses libm pow)
            if (y != (double)(int64_t)y || y < 0 || y > 1024) { if (y == 0) return 1; AW_FAIL(V, "awk: inexact ^"); return 0; }
            double r = 1, b = x; int64_t k = (int64_t)y;
            while (k > 0) {
                if (k & 1) { double p = NUM_MUL(r, b); if (fma(r, b, -p) != 0 || !num_finite(p)) { AW_FAIL(V, "awk: inexact ^"); return 0; } r = p; }
                k >>= 1;
                if (k) { double p = NUM_MUL(b, b); if (fma(b, b, -p) != 0 || !num_finite(p)) { AW_FAIL(V, "awk: inexact ^"); return 0; } b = p; }
            }
            return r;
        }
    }
    return 0;
}
SBX_HD static inline AwArr *aw_arr(AwVm *V, int a, AwFrame *fr) {
    AwCell *c = a >= 0 ? &V->g[a] : &V->loc[fr->lbase + (-1 - a)];
    if (a == V_ENVIRON || a == V_ARGV) { AW_FAIL(V, "awk: ENVIRON / ARGV"); return 0; }
    if (c->t == AC_ARR) return c->a;
    if (c->t != AC_NONE) { AW_FAIL(V, "awk: scalar used as an array"); return 0; }
    AwArr *A = aw_arr_new(V);
    if (!A) return 0;
    c->t = AC_ARR; c->a = A;
    return A;
}
SBX_HD static inline AwCell aw_copy(AwVm *V, AwCell c) {
    (void)V;
    if (c.t == AC_ARR) return c;
    return c;
}
SBX_HD static SBX_NOINLINE AwCell aw_cat(AwVm *V, AwCell *a, AwCell *b) {
    SbxArg s = aw_tostr(V, a), t = aw_tostr(V, b);
    uint8_t *p = (uint8_t *)sbx_alloc(V->A, (uint64_t)s.n + t.n + 1);
    if (!p) { AW_FAIL(V, "out of memory"); return aw_none(); }
    for (uint32_t k = 0; k < s.n; k++) p[k] = s.p[k];
    for (uint32_t k = 0; k < t.n; k++) p[s.n + k] = t.p[k];
    return aw_str(p, s.n + t.n);
}
SBX_HD static SBX_NOINLINE bool aw_assign_arg(AwVm *V, const SbxArg &a) {
    uint32_t e = 0; while (e < a.n && a.p[e] != '=') e++;
    const uint8_t *v; uint32_t vn;
    if (aw_unescape_a(V->A, a.p + e + 1, a.n - e - 1, &v, &vn)) { AW_FAIL(V, "awk: assignment value"); return false; }
    int idx = -1;
    for (int k = 0; k < V->P->nvar; k++) if (sbx_eq(V->P->vname[k].p, V->P->vname[k].n, a.p, e)) idx = k;
    if (idx < 0) return true;           // a variable the program never uses
    if (idx == V_NF || idx == V_NR || idx == V_FNR || V->P->varr[idx]) { AW_FAIL(V, "awk: assignment to a special variable"); return false; }
    AwCell c; c.t = AC_MAYBE; c.d = 0; c.s = v; c.n = vn; c.a = 0;
    V->g[idx] = c;
    return true;
}

// substitution (sub / gsub) on string s with regex R and replacement rep: result into *out, returns the count
SBX_HD static SBX_NOINLINE int aw_subst(AwVm *V, SbxRe *R, SbxArg rep, SbxArg s, bool global, SbxArg *out) {
    SbxBuf o; o.cap = s.n * 2 + rep.n * 4 + 256; o.p = (uint8_t *)sbx_alloc(V->A, o.cap); o.n = 0; o.trunc = 0;
    if (!o.p) { AW_FAIL(V, "out of memory"); return 0; }
    int cnt = 0; uint32_t i = 0; int last = -1;
    while (i <= s.n) {
        int ms, me;
        if (!aw_search(V, R, s.p, s.n, (int)i, &ms, &me)) break;
        if (me == ms && ms == last) {
            if ((uint32_t)ms < s.n) { for (uint32_t k = i; k <= (uint32_t)ms; k++) sb_c(&o, (char)s.p[k]); }
            else for (uint32_t k = i; k < (uint32_t)ms; k++) sb_c(&o, (char)s.p[k]);
            i = (uint32_t)ms + 1;
            continue;
        }
        for (uint32_t k = i; k < (uint32_t)ms; k++) sb_c(&o, (char)s.p[k]);
        for (uint32_t k = 0; k < rep.n; k++) {
            uint8_t c = rep.p[k];
            if (c == '\\' && k + 1 < rep.n && (rep.p[k + 1] == '&' || rep.p[k + 1] == '\\')) { sb_c(&o, (char)rep.p[++k]); continue; }
            if (c == '&') { sb_put(&o, s.p + ms, (uint32_t)(me - ms)); continue; }
            sb_c(&o, (char)c);
        }
        cnt++;
        last = me;
        if (me == ms) { if ((uint32_t)ms < s.n) sb_c(&o, (char)s.p[ms]); i = (uint32_t)ms + 1; }
        else i = (uint32_t)me;
        if (!global) break;
        if (o.n > (64u << 20)) { AW_FAIL(V, "awk: gsub result too large"); return 0; }
    }
    if (V->why) return 0;
    if (o.trunc) {
        // grow and redo
        AW_FAIL(V, "awk: gsub result too large"); return 0;
    }
    for (uint32_t k = i; k < s.n; k++) sb_c(&o, (char)s.p[k]);
    if (o.trunc) { AW_FAIL(V, "awk: gsub result too large"); return 0; }
    *out = SbxArg{o.p, o.n};
    return cnt;
}

// split(s, A, sep) -> count; the array becomes a mawk "split" array
SBX_HD static SBX_NOINLINE int aw_split(AwVm *V, SbxArg s, AwArr *A, AwCell *sep) {
    aw_clear(A);
    SbxArg *pieces = (SbxArg *)sbx_alloc(V->A, sizeof(SbxArg) * (s.n + 2)); int np = 0;
    if (!pieces) { AW_FAIL(V, "out of memory"); return 0; }
    bool isre = sep && sep->t == AC_STR && sep->a == (AwArr *)1;
    SbxArg f = isre ? SbxArg{(const uint8_t *)"", 0} : sep ? aw_tostr(V, sep) : aw_tostr(V, &V->g[V_FS]);
    if (s.n == 0) { A->type = AY_SPLIT; A->size = 0; return 0; }
    if (!isre && f.n == 1 && f.p[0] == ' ') {
        uint32_t i = 0;
        for (;;) {
            while (i < s.n && (s.p[i] == ' ' || s.p[i] == '\t' || s.p[i] == '\n')) i++;
            if (i >= s.n) break;
            uint32_t b = i; while (i < s.n && !(s.p[i] == ' ' || s.p[i] == '\t' || s.p[i] == '\n')) i++;
            pieces[np++] = SbxArg{s.p + b, i - b};
        }
    } else if (!isre && f.n == 1) {
        uint32_t b = 0;
        for (uint32_t i = 0; i < s.n; i++) if (s.p[i] == f.p[0]) { pieces[np++] = SbxArg{s.p + b, i - b}; b = i + 1; }
        pieces[np++] = SbxArg{s.p + b, s.n - b};
    } else {
        if (!isre && f.n == 0) { AW_FAIL(V, "awk: split with an empty separator"); return 0; }
        SbxRe *R = isre ? aw_re_of(V, sep) : aw_re_dyn(V, sep ? sep : &V->g[V_FS]);
        if (!R) return 0;
        uint32_t b = 0; int from = 0;
        for (;;) {
            int ms, me;
            if (!aw_search(V, R, s.p, s.n, from, &ms, &me)) break;
            if (me == ms) { AW_FAIL(V, "awk: split regex matching the empty string"); return 0; }
            pieces[np++] = SbxArg{s.p + b, (uint32_t)ms - b};
            b = (uint32_t)me; from = me;
        }
        if (V->why) return 0;
        pieces[np++] = SbxArg{s.p + b, s.n - b};
    }
    if ((uint32_t)np > (AW_HSTART) * AW_LISTLEN) { AW_FAIL(V, "awk: split into more than 768 elements"); return 0; }
    A->split = (AwCell *)sbx_alloc(V->A, sizeof(AwCell) * (np + 1));
    if (!A->split) { AW_FAIL(V, "out of memory"); return 0; }
    for (int k = 0; k < np; k++) { AwCell c; c.t = AC_MAYBE; c.d = 0; c.s = pieces[k].p; c.n = pieces[k].n; c.a = 0; A->split[k] = c; }
    A->type = AY_SPLIT; A->size = (uint32_t)np;
    return np;
}

// mawk 1.3.4-20200120 substr: arguments truncated; a start below 1 lengthens the result (as observed)
SBX_HD static inline SbxArg aw_substr(SbxArg s, double b, double l, bool has_l) {
    double tb = b >= 0 ? (double)(int64_t)b : -(double)(int64_t)(-b);
    if (tb > 2147483647.0) tb = 2147483647.0; if (tb < -2147483647.0) tb = -2147483647.0;
    int64_t B = (int64_t)tb;
    int64_t start, cnt;
    if (!has_l) { start = B < 1 ? 1 : B; cnt = (int64_t)s.n - start + 1; }
    else {
        double tl = l >= 0 ? (double)(int64_t)(l > 4e18 ? 4e18 : l) : -(double)(int64_t)(-l > 4e18 ? 4e18 : -l);
        int64_t Lt = (int64_t)tl;
        if (B < 1) { start = 1; cnt = Lt - B; } else { start = B; cnt = Lt; }
    }
    if (start > (int64_t)s.n || cnt <= 0) return SbxArg{s.p, 0};
    if (start + cnt - 1 > (int64_t)s.n) cnt = (int64_t)s.n - start + 1;
    return SbxArg{s.p + start - 1, (uint32_t)cnt};
}

SBX_HD static SBX_NOINLINE bool aw_callb(AwVm *V, const AwIns I, AwFrame *frp) {
    auto fr = [&]() -> AwFrame * { return frp; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
            int id = I.a, na = I.c;
            AwCell *a = &V->st[V->sp - (id == B_SUB || id == B_GSUB ? 0 : na)];
            AwCell r = aw_none();
            switch (id) {
            case B_LENGTH: { SbxArg s = aw_tostr(V, &a[0]); r = aw_num(s.n); break; }
            case B_LENGTHA: r = aw_num(a[0].t == AC_ARR ? a[0].a->size : 0); break;
            case B_SUBSTR: {
                if (na < 2 || na > 3) { AW_FAIL(V, "awk: substr arguments"); return false; }
                SbxArg s = aw_tostr(V, &a[0]);
                SbxArg t = aw_substr(s, aw_tonum(V, &a[1]), na == 3 ? aw_tonum(V, &a[2]) : 0, na == 3);
                r = aw_str(t.p, t.n); break;
            }
            case B_INDEX: {
                if (na != 2) { AW_FAIL(V, "awk: index arguments"); return false; }
                SbxArg s = aw_tostr(V, &a[0]), t = aw_tostr(V, &a[1]);
                int pos = 0;
                if (t.n == 0) pos = 1;      // mawk: index(s, "") is 1 (observed)
                else for (uint32_t k = 0; k + t.n <= s.n; k++) if (sbx_eq(s.p + k, t.n, t.p, t.n)) { pos = (int)k + 1; break; }
                r = aw_num(pos); break;
            }
            case B_SPLIT: {
                SbxArg s = aw_tostr(V, &a[0]);
                if (a[1].t != AC_ARR) { AW_FAIL(V, "awk: split target"); return false; }
                r = aw_num(aw_split(V, s, a[1].a, na == 3 ? &a[2] : 0));
                break;
            }
            case B_MATCH: {
                SbxArg s = aw_tostr(V, &a[0]);
                SbxRe *R = aw_re_of(V, &a[1]);
                if (!R) return false;
                int ms, me;
                if (aw_search(V, R, s.p, s.n, 0, &ms, &me)) { V->g[V_RSTART] = aw_num(ms + 1); V->g[V_RLENGTH] = aw_num(me - ms); }
                else { V->g[V_RSTART] = aw_num(0); V->g[V_RLENGTH] = aw_num(-1); }
                r = V->g[V_RSTART]; break;
            }
            case B_SPRINTF: {
                if (na < 1) { AW_FAIL(V, "awk: sprintf arguments"); return false; }
                SbxArg f = aw_tostr(V, &a[0]);
                SbxBuf o; o.cap = 4096 + f.n * 4; o.p = (uint8_t *)sbx_alloc(V->A, o.cap); o.n = 0; o.trunc = 0;
                if (!o.p) { AW_FAIL(V, "out of memory"); return false; }
                if (!aw_format(V, &o, f.p, f.n, a + 1, na - 1)) return false;
                if (o.trunc) { AW_FAIL(V, "awk: sprintf result too long"); return false; }
                r = aw_str(o.p, o.n); break;
            }
            case B_TOLOWER: case B_TOUPPER: {
                SbxArg s = aw_tostr(V, &a[0]);
                uint8_t *b = (uint8_t *)sbx_alloc(V->A, s.n + 1);
                if (!b) { AW_FAIL(V, "out of memory"); return false; }
                for (uint32_t k = 0; k < s.n; k++) { uint8_t c = s.p[k]; if (id == B_TOLOWER && c >= 'A' && c <= 'Z') c += 32; if (id == B_TOUPPER && c >= 'a' && c <= 'z') c -= 32; b[k] = c; }
                r = aw_str(b, s.n); break;
            }
            case B_INT: { double d = aw_tonum(V, &a[0]); r = aw_num(d >= 0 ? (d < 9.2e18 ? (double)(int64_t)d : d) : (d > -9.2e18 ? -(double)(int64_t)(-d) : d)); break; }
            case B_SQRT: { double d = aw_tonum(V, &a[0]); if (d < 0) { AW_FAIL(V, "awk: sqrt of a negative"); return false; } r = aw_num(sqrt(d)); break; }
            case B_CLOSE: {
                SbxArg nm = aw_tostr(V, &a[0]); int res = -1;
                for (int k = 0; k < V->nof; k++) if (V->of[k].open && sbx_eq(V->of[k].name.p, V->of[k].name.n, nm.p, nm.n)) { if (!aw_flushfile(V, &V->of[k])) return false; V->of[k].open = false; res = 0; }
                for (int k = 0; k < V->ninf; k++) if (V->inf[k].open && sbx_eq(V->inf[k].name.p, V->inf[k].name.n, nm.p, nm.n)) { V->inf[k].open = false; res = 0; }
                r = aw_num(res); break;
            }
            case B_FFLUSH: {
                if (na > 0) { AW_FAIL(V, "awk: fflush(file)"); return false; }
                if (!aw_stdout_check(V)) return false;
                sb_put(V->io->out, V->out.p, V->out.n); V->out.n = 0;
                r = aw_num(0); break;
            }
            case B_SUB: case B_GSUB: {
                // stack: re, repl, [key | field index]; I.b = target kind, I.c = index
                int kind = I.b, idx = I.c;
                AwCell key; double fidx = 0;
                if (kind == 3 || kind == 4) { key = pop(); fidx = kind == 4 ? aw_tonum(V, &key) : 0; }
                AwCell rep = pop(), re = pop();
                SbxRe *R = aw_re_of(V, &re);
                if (!R) return false;
                SbxArg rs = aw_tostr(V, &rep);
                AwCell *dst = 0; AwCell cur;
                if (kind == 4) cur = aw_getfield(V, fidx);
                else if (kind == 1) { dst = &V->g[idx]; cur = *dst; }
                else if (kind == 2) { dst = &V->loc[fr()->lbase + idx]; cur = *dst; }
                else { AwArr *A = aw_arr(V, idx, fr()); if (!A) return false; dst = aw_elem(V, A, &key, true); if (!dst) return false; cur = *dst; }
                if (kind == 1 && idx == V_NF) { AW_FAIL(V, "awk: sub on NF"); return false; }
                SbxArg s = aw_tostr(V, &cur), res;
                int cnt = aw_subst(V, R, rs, s, id == B_GSUB, &res);
                if (V->why) return false;
                if (cnt > 0) {
                    AwCell nv = aw_str(res.p, res.n);
                    if (kind == 4) { if (!aw_setfield(V, fidx, nv)) return false; }
                    else *dst = nv;
                }
                push(aw_num(cnt));
                return true;
            }
            default: AW_FAIL(V, "awk builtin"); return false;
            }
            V->sp -= na;
            push(r);
            return true;
}

SBX_HD static SBX_NOINLINE bool aw_getline(AwVm *V, const AwIns I, AwFrame *frp) {
    auto fr = [&]() -> AwFrame * { return frp; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
            int src = I.b, kind = I.c, idx = I.a;
            AwCell fname; if (src == 1) fname = pop();
            AwCell key; double fidx = 0;
            if (kind == 3 || kind == 4) { key = pop(); fidx = kind == 4 ? aw_tonum(V, &key) : 0; }
            const uint8_t *r; uint32_t rn; int got;
            if (src == 0) {
                got = aw_read_main(V, &r, &rn);
                if (got < 0) return false;
            } else {
                SbxArg nm = aw_tostr(V, &fname);
                AwInF *f = 0;
                for (int k = 0; k < V->ninf; k++) if (V->inf[k].open && sbx_eq(V->inf[k].name.p, V->inf[k].name.n, nm.p, nm.n)) f = &V->inf[k];
                if (!f) {
                    if (V->ninf >= 8) { AW_FAIL(V, "awk: too many getline files"); return false; }
                    if (sbx_eqs(nm.p, nm.n, "-") || sbx_eqs(nm.p, nm.n, "/dev/stdin")) { AW_FAIL(V, "awk: getline < stdin"); return false; }
                    if (!aw_flush_all(V)) return false;
                    uint8_t *rel = sbx_tmp(V->A, SBX_PATH_MAX);
                    int rr = sbx_path_norm(V->S->cwd, V->S->ncwd, nm.p, nm.n, rel);
                    if (rr < 0) { AW_FAIL(V, "awk: getline file outside the workspace"); return false; }
                    int ix = rr == 0 ? -2 : sbx_vfs_lookup(V->S->C->V, rel, (uint32_t)rr);
                    if (ix == -1) { push(aw_num(-1)); return true; }
                    if (ix == -2 || (V->S->C->V->ino[ix].flags & SBX_I_DIR)) { AW_FAIL(V, "awk: getline from a directory"); return false; }
                    f = &V->inf[V->ninf++];
                    f->name = nm; f->d = sbx_vfs_data(V->S->C->V, ix); f->n = V->S->C->V->ino[ix].size; f->pos = 0; f->open = true;
                }
                got = aw_nextrec(V, f->d, f->n, &f->pos, &r, &rn) ? 1 : 0;
                if (V->why) return false;
            }
            if (got == 1) {
                AwCell c; c.t = AC_MAYBE; c.d = 0; c.s = r; c.n = rn; c.a = 0;
                if (kind == 0) aw_setrec(V, r, rn);
                else if (kind == 1) { if (idx == V_NF) { AW_FAIL(V, "awk: getline NF"); return false; } V->g[idx] = c; }
                else if (kind == 2) V->loc[fr()->lbase + idx] = c;
                else if (kind == 3) { AwArr *A = aw_arr(V, idx, fr()); if (!A) return false; AwCell *e = aw_elem(V, A, &key, true); if (!e) return false; *e = c; }
                else if (!aw_setfield(V, fidx, c)) return false;
                if (src == 0) {
                    V->g[V_NR] = aw_num(NUM_ADD(aw_tonum(V, &V->g[V_NR]), 1.0));
                    V->g[V_FNR] = aw_num(NUM_ADD(aw_tonum(V, &V->g[V_FNR]), 1.0));
                }
            }
            push(aw_num(got));
            return true;
}

SBX_HD static SBX_NOINLINE bool aw_print_op(AwVm *V, const AwIns I) {
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
            int n = I.a;
            SbxBuf *o = &V->out;
            if (I.b) { AwCell t = pop(); o = aw_outfile(V, &t, I.b); if (!o) return false; }
            AwCell *a = &V->st[V->sp - n];
            if (I.op == O_PRINT) {
                SbxArg ofs = aw_tostr(V, &V->g[V_OFS]), ors = aw_tostr(V, &V->g[V_ORS]);
                for (int k = 0; k < n; k++) {
                    if (k) sb_put(o, ofs.p, ofs.n);
                    SbxArg s = a[k].t == AC_NUM ? aw_numstr(V, a[k].d, V_OFMT) : aw_tostr(V, &a[k]);
                    sb_put(o, s.p, s.n);
                }
                sb_put(o, ors.p, ors.n);
            } else {
                SbxArg f = aw_tostr(V, &a[0]);
                if (!aw_format(V, o, f.p, f.n, a + 1, n - 1)) return false;
            }
            V->sp -= n;
            if (o == &V->out && !aw_stdout_check(V)) return false;
            return true;
}

SBX_HD static SBX_NOINLINE int aw_op_set(AwVm *V, const AwIns I, AwFrame *frp, int pc) {
    AwProg *P = V->P; (void)P;
    auto fr = [&]() -> AwFrame * { return frp; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
    switch (I.op) {
        case O_SETV: case O_SETL: case O_SETA: case O_SETF: {
            AwCell v = pop();
            if (v.t == AC_ARR) { AW_FAIL(V, "awk: array assignment"); return -1; }
            AwCell *dst = 0; AwCell key; double fidx = 0;
            if (I.op == O_SETV) {
                if (I.a == V_ENVIRON || I.a == V_ARGV || I.a == V_ARGC) { AW_FAIL(V, "awk: ENVIRON / ARGV"); return -1; }
                dst = &V->g[I.a];
            } else if (I.op == O_SETL) dst = &V->loc[fr()->lbase + I.a];
            else if (I.op == O_SETA) { key = pop(); AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1; dst = aw_elem(V, A, &key, true); if (!dst) return -1; }
            else { AwCell k = pop(); fidx = aw_tonum(V, &k); }
            if (I.b) {
                double cur;
                if (I.op == O_SETF) { AwCell c = aw_getfield(V, fidx); cur = aw_tonum(V, &c); }
                else if (I.op == O_SETV && I.a == V_NF) { if (!aw_dosplit(V)) return -1; cur = V->nf; }
                else cur = aw_tonum(V, dst);
                v = aw_num(aw_arith(V, I.b, cur, aw_tonum(V, &v)));
            }
            if (v.t == AC_MAYBE) aw_classify(V, &v);
            if (I.op == O_SETF) { if (!aw_setfield(V, fidx, v)) return -1; }
            else if (I.op == O_SETV && I.a == V_NF) { if (!aw_setnf(V, aw_tonum(V, &v))) return -1; v = aw_num(V->nf); }
            else {
                if (dst->t == AC_ARR) { AW_FAIL(V, "awk: assignment to an array"); return -1; }
                *dst = v;
            }
            push(v); break;
        }
        case O_INCV: case O_INCL: case O_INCA: case O_INCF: {
            AwCell *dst = 0; double fidx = 0; AwCell key;
            if (I.op == O_INCV) dst = &V->g[I.a];
            else if (I.op == O_INCL) dst = &V->loc[fr()->lbase + I.a];
            else if (I.op == O_INCA) { key = pop(); AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1; dst = aw_elem(V, A, &key, true); if (!dst) return -1; }
            else { AwCell k = pop(); fidx = aw_tonum(V, &k); }
            double cur;
            if (I.op == O_INCF) { AwCell c = aw_getfield(V, fidx); cur = aw_tonum(V, &c); }
            else if (I.op == O_INCV && I.a == V_NF) { if (!aw_dosplit(V)) return -1; cur = V->nf; }
            else { if (dst->t == AC_ARR) { AW_FAIL(V, "awk: ++ on an array"); return -1; } cur = aw_tonum(V, dst); }
            double nv = I.b == 1 ? NUM_ADD(cur, 1.0) : NUM_SUB(cur, 1.0);
            if (I.op == O_INCF) { if (!aw_setfield(V, fidx, aw_num(nv))) return -1; }
            else if (I.op == O_INCV && I.a == V_NF) { if (!aw_setnf(V, nv)) return -1; }
            else *dst = aw_num(nv);
            push(aw_num(I.c ? cur : nv)); break;
        }
    }
    return pc;
}
SBX_HD static SBX_NOINLINE int aw_op_arith(AwVm *V, const AwIns I, AwFrame *frp, int pc) {
    AwProg *P = V->P; (void)P;
    auto fr = [&]() -> AwFrame * { return frp; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
    switch (I.op) {
        case O_ADD: case O_SUB: case O_MUL: case O_DIV: case O_MOD: case O_POW: {
            AwCell b = pop(), a = pop();
            double x = aw_tonum(V, &a), y = aw_tonum(V, &b);
            push(aw_num(aw_arith(V, I.op, x, y))); break;
        }
        case O_NEG: { AwCell a = pop(); push(aw_num(-aw_tonum(V, &a))); break; }
        case O_UPLUS: { AwCell a = pop(); push(aw_num(aw_tonum(V, &a))); break; }
        case O_NOT: { AwCell a = pop(); push(aw_num(aw_truth(V, &a) ? 0 : 1)); break; }
        case O_LT: case O_LE: case O_GT: case O_GE: case O_EQ: case O_NE: {
            AwCell b = pop(), a = pop();
            int c = aw_cmp(V, &a, &b);
            bool r = I.op == O_LT ? c < 0 : I.op == O_LE ? c <= 0 : I.op == O_GT ? c > 0 : I.op == O_GE ? c >= 0 : I.op == O_EQ ? c == 0 : c != 0;
            push(aw_num(r)); break;
        }
        case O_CAT: { AwCell b = pop(), a = pop(); push(aw_cat(V, &a, &b)); break; }
        case O_SUBSEP: {
            int n = I.a;
            AwCell acc = V->st[V->sp - n];
            AwCell sep = V->g[V_SUBSEP];
            for (int k = 1; k < n; k++) { AwCell t = aw_cat(V, &acc, &sep); acc = aw_cat(V, &t, &V->st[V->sp - n + k]); }
            V->sp -= n;
            AwCell r = aw_str(aw_tostr(V, &acc).p, aw_tostr(V, &acc).n);
            push(r); break;
        }
        case O_BOOL: { AwCell *c = &V->st[V->sp - 1]; *c = aw_num(aw_truth(V, c) ? 1 : 0); break; }
    }
    return pc;
}
SBX_HD static SBX_NOINLINE int aw_op_arr(AwVm *V, const AwIns I, AwFrame *frp, int pc) {
    AwProg *P = V->P; (void)P;
    auto fr = [&]() -> AwFrame * { return frp; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
    switch (I.op) {
        case O_PUSHARR: { AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1; AwCell c = aw_none(); c.t = AC_ARR; c.a = A; push(c); break; }
        case O_FIELD: { AwCell k = pop(); double d = aw_tonum(V, &k); push(aw_getfield(V, d)); break; }
        case O_ARRGET: {
            AwCell k = pop(); AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1;
            AwCell *e = aw_elem(V, A, &k, true); if (!e) { AW_FAIL(V, "awk: array"); return -1; }
            push(*e); break;
        }
        case O_IN: {
            AwCell k = pop(); AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1;
            AwCell *e = aw_elem(V, A, &k, false);
            push(aw_num(e ? 1 : 0)); break;
        }
        case O_DEL: { AwCell k = pop(); AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1; aw_delete(V, A, &k); break; }
        case O_DELALL: { AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1; aw_clear(A); break; }
        case O_FORIN: {
            AwArr *A = aw_arr(V, I.a, fr()); if (!A) return -1;
            if (V->nit >= 64) { AW_FAIL(V, "awk: for-in nesting"); return -1; }
            AwIt &it = V->it[V->nit++];
            if (!aw_keys(V, A, &it.k, &it.n)) return -1;
            it.i = 0;
            break;
        }
        case O_FORNEXT: {
            AwIt &it = V->it[V->nit - 1];
            if (it.i >= it.n) { pc = I.a; break; }
            SbxArg k = it.k[it.i++];
            AwCell c = aw_str(k.p, k.n);
            if (I.b == 1) { if (I.c < V_NSPECIAL) { AW_FAIL(V, "awk: for-in over a special variable"); return -1; } V->g[I.c] = c; }
            else V->loc[fr()->lbase + I.c] = c;
            break;
        }
    }
    return pc;
}
SBX_HD static SBX_NOINLINE int aw_op_match(AwVm *V, const AwIns I, AwFrame *frp, int pc) {
    AwProg *P = V->P; (void)P;
    auto fr = [&]() -> AwFrame * { return frp; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
    switch (I.op) {
        case O_MATCH: case O_MATCHRE: {
            SbxRe *R;
            if (I.op == O_MATCHRE) { AwRe &r = P->re[I.a]; if (!r.re) r.re = aw_re_compile(V, r.src, r.n); R = r.re; }
            else { AwCell re = pop(); R = aw_re_of(V, &re); }
            AwCell s = pop();
            if (!R) return -1;
            SbxArg t = aw_tostr(V, &s);
            int ms, me;
            bool m = aw_search(V, R, t.p, t.n, 0, &ms, &me);
            push(aw_num(m != (I.b != 0))); break;
        }
    }
    return pc;
}

enum { AR_END = 0, AR_NEXT, AR_NEXTFILE, AR_EXIT, AR_ERR, AR_VAL };

// Run code from pc until the block ends (O_END / O_RETV at depth 0), next, exit, or an error.
SBX_HD static SBX_NOINLINE int aw_run(AwVm *V, int pc, AwCell *val) {
    AwProg *P = V->P;
    int base_call = V->ncall;
    AwFrame top; top.ret = -1; top.lbase = V->nloc; top.nloc = 0; top.itd = V->nit;
    int base_sp = V->sp;
    auto fr = [&]() -> AwFrame * { return V->ncall > base_call ? &V->call[V->ncall - 1] : &top; };
    auto push = [&](AwCell c) -> bool { if (V->sp >= AW_STACK) { AW_FAIL(V, "awk: stack overflow"); return false; } V->st[V->sp++] = c; return true; };
    auto pop = [&]() -> AwCell { return V->st[--V->sp]; };
    for (;;) {
        if (V->why) return AR_ERR;
        if (++V->steps > 50000000ull && !(V->S->gpu_only && V->S->dl)) { AW_FAIL(V, "awk: step budget"); return AR_ERR; }
        if ((V->steps & 1023) == 0 && sh_late(V->S)) { V->S->late = true; AW_FAIL(V, "time limit"); return AR_ERR; }
        const AwIns I = P->code[pc++];
        switch (I.op) {
        case O_NOP: break;
        case O_PUSHN: push(aw_num(P->num[I.a])); break;
        case O_PUSHS: {
            AwCell c = aw_str(P->str[I.a].p, P->str[I.a].n);
            if (I.b == 1) { c.a = (AwArr *)1; c.d = I.a; c.s = P->re[I.a].src; c.n = P->re[I.a].n; }
            push(c); break;
        }
        case O_PUSHV: {
            if (I.a == V_NF) { if (!aw_dosplit(V)) return AR_ERR; push(aw_num(V->nf)); break; }
            if (I.a == V_ENVIRON || I.a == V_ARGV || I.a == V_ARGC) { AW_FAIL(V, "awk: ENVIRON / ARGV / ARGC"); return AR_ERR; }
            AwCell c = V->g[I.a];
            if (c.t == AC_ARR && I.b != 1) { AW_FAIL(V, "awk: array used as a scalar"); return AR_ERR; }
            push(c); break;
        }
        case O_PUSHL: {
            AwCell *c = &V->loc[fr()->lbase + I.a];
            if (I.b == 2 && c->t == AC_NONE) { AwArr *A = aw_arr_new(V); if (!A) return AR_ERR; c->t = AC_ARR; c->a = A; }
            push(*c); break;
        }
        case O_JMP: pc = I.a; break;
        case O_JZ: case O_JNZ: {
            bool t = aw_truth(V, &V->st[V->sp - 1]);
            if (I.b == 1) { if (t == (I.op == O_JNZ)) pc = I.a; break; }   // && ||: keep the value
            V->sp--;
            if (t == (I.op == O_JNZ)) pc = I.a;
            break;
        }
        case O_POP: V->sp--; break;
        case O_DUP: push(V->st[V->sp - 1]); break;
        case O_CALL: {
            AwFunc &f = P->fn[I.a];
            int na = I.c;
            if (na > f.nparam) { AW_FAIL(V, "awk: too many arguments"); return AR_ERR; }
            if (V->ncall >= AW_CALLS) { AW_FAIL(V, "awk: function calls too deep"); return AR_ERR; }
            if (V->nloc + f.nparam > 4096) { AW_FAIL(V, "awk: locals"); return AR_ERR; }
            AwFrame &F = V->call[V->ncall++];
            F.ret = pc; F.lbase = V->nloc; F.nloc = f.nparam; F.itd = V->nit;
            for (int k = 0; k < f.nparam; k++) {
                AwCell c = k < na ? V->st[V->sp - na + k] : aw_none();
                if (c.t == AC_MAYBE) {}       // keeps its maybe-number type
                V->loc[V->nloc + k] = c;
            }
            V->sp -= na;
            V->nloc += f.nparam;
            pc = f.pc;
            break;
        }
        case O_RET: case O_RETV: {
            AwCell r = I.op == O_RETV ? pop() : aw_none();
            if (V->ncall == base_call) {        // a pattern block's value
                if (val) *val = r;
                V->sp = base_sp;
                return AR_VAL;
            }
            AwFrame &F = V->call[--V->ncall];
            V->nloc = F.lbase; V->nit = F.itd;
            pc = F.ret;
            if (r.t == AC_ARR) { AW_FAIL(V, "awk: returning an array"); return AR_ERR; }
            push(r);
            break;
        }
        case O_CALLB: if (!aw_callb(V, I, fr())) return AR_ERR; break;
        case O_PRINT: case O_PRINTF: if (!aw_print_op(V, I)) return AR_ERR; break;
        case O_GETLINE: if (!aw_getline(V, I, fr())) return AR_ERR; break;
        case O_NEXT: case O_NEXTFILE:
            if (V->ncall > base_call || V->in_end) { AW_FAIL(V, "awk: next in a function / END"); return AR_ERR; }
            V->sp = base_sp; V->nit = top.itd;
            return I.op == O_NEXT ? AR_NEXT : AR_NEXTFILE;
        case O_EXIT: case O_EXIT0: {
            if (I.op == O_EXIT) { AwCell c = pop(); double d = aw_tonum(V, &c); V->exit_code = (int)(int64_t)d & 255; }
            V->sp = base_sp; V->ncall = base_call; V->nloc = top.lbase; V->nit = top.itd;
            return AR_EXIT;
        }
        case O_FOREND: V->nit--; break;
        case O_END:
            V->sp = base_sp;
            return AR_END;
        case O_SETV: case O_SETL: case O_SETA: case O_SETF: case O_INCV: case O_INCL: case O_INCA: case O_INCF: pc = aw_op_set(V, I, fr(), pc); if (pc < 0) return AR_ERR; break;
        case O_ADD: case O_SUB: case O_MUL: case O_DIV: case O_MOD: case O_POW: case O_NEG: case O_UPLUS: case O_NOT: case O_LT: case O_LE: case O_GT: case O_GE: case O_EQ: case O_NE: case O_CAT: case O_SUBSEP: case O_BOOL: pc = aw_op_arith(V, I, fr(), pc); if (pc < 0) return AR_ERR; break;
        case O_PUSHARR: case O_FIELD: case O_ARRGET: case O_IN: case O_DEL: case O_DELALL: case O_FORIN: case O_FORNEXT: pc = aw_op_arr(V, I, fr(), pc); if (pc < 0) return AR_ERR; break;
        case O_MATCH: case O_MATCHRE: pc = aw_op_match(V, I, fr(), pc); if (pc < 0) return AR_ERR; break;
        default: AW_FAIL(V, "awk opcode"); return AR_ERR;
        }
    }
}

// ------------------------------------------------------------------ awk [-F fs] [-v var=val] [-f file] 'program' [file | var=val]...
SBX_HD SBX_EXT SBX_NOINLINE int bi_awk(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SbxArena *A = S->C->A;
    int i = 1;
    const uint8_t *fs = 0; uint32_t nfs = 0;
    SbxArg *vas = (SbxArg *)sbx_alloc(A, sizeof(SbxArg) * 16); int nva = 0;
    if (!vas) return SBX_UNSUPPORTED;
    const uint8_t *prog = 0; uint32_t nprog = 0;
    for (; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n < 2 || a.p[0] != '-') break;
        if (sbx_eqs(a.p, a.n, "--")) { i++; break; }
        if (a.p[1] == 'F') {
            if (a.n > 2) { fs = a.p + 2; nfs = a.n - 2; }
            else if (i + 1 < argc) { fs = av[i + 1].p; nfs = av[i + 1].n; i++; }
            else { S->why = "awk -F"; return SBX_UNSUPPORTED; }
            continue;
        }
        if (a.p[1] == 'v') {
            SbxArg v = a.n > 2 ? SbxArg{a.p + 2, a.n - 2} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
            if (!v.p || nva >= 16) { S->why = "awk -v"; return SBX_UNSUPPORTED; }
            uint32_t e = 0; while (e < v.n && sh_isname(v.p[e]) && (e || sh_isname0(v.p[e]))) e++;
            if (e == 0 || e >= v.n || v.p[e] != '=') { S->why = "awk -v form"; return SBX_UNSUPPORTED; }
            vas[nva++] = v;
            continue;
        }
        if (a.p[1] == 'f') {
            // -f FILE (several: their texts joined by newlines); - and /dev/stdin read the program from stdin
            SbxArg f = a.n > 2 ? SbxArg{a.p + 2, a.n - 2} : (i + 1 < argc ? av[++i] : SbxArg{0, 0});
            if (!f.p) { S->why = "awk -f"; return SBX_UNSUPPORTED; }
            const uint8_t *d; uint32_t n;
            if (sbx_eqs(f.p, f.n, "-") || sbx_eqs(f.p, f.n, "/dev/stdin")) { d = io->in; n = io->nin; io->took = 1; }
            else if (sbx_eqs(f.p, f.n, "/dev/null")) { d = (const uint8_t *)""; n = 0; }
            else {
                uint8_t *rel = sbx_tmp(A, SBX_PATH_MAX);
                int r = sbx_path_norm(S->cwd, S->ncwd, f.p, f.n, rel);
                if (r < 0) { S->why = "awk -f outside the workspace"; return SBX_UNSUPPORTED; }
                int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
                if (idx == -1) { sb_s(io->err, "awk: cannot open "); sb_put(io->err, f.p, f.n); sb_s(io->err, " (No such file or directory)\n"); return 2; }
                if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { S->why = "awk -f of a directory"; return SBX_UNSUPPORTED; }
                d = sbx_vfs_data(S->C->V, idx); n = S->C->V->ino[idx].size;
            }
            if (!prog) { prog = d; nprog = n; }
            else {
                uint8_t *j = (uint8_t *)sbx_alloc(A, (uint64_t)nprog + n + 2);
                if (!j) { S->why = "out of memory"; return SBX_UNSUPPORTED; }
                for (uint32_t k = 0; k < nprog; k++) j[k] = prog[k];
                j[nprog] = '\n';
                for (uint32_t k = 0; k < n; k++) j[nprog + 1 + k] = d[k];
                prog = j; nprog = nprog + 1 + n;
            }
            continue;
        }
        S->why = "awk option"; return SBX_UNSUPPORTED;
    }
    if (!prog) {
        if (i >= argc) { S->why = "awk usage"; return SBX_UNSUPPORTED; }
        prog = av[i].p; nprog = av[i].n; i++;
    }
    AwProg *P = (AwProg *)sbx_alloc(A, sizeof(AwProg));
    AwVm *V = (AwVm *)sbx_alloc(A, sizeof(AwVm));
    if (!P || !V) { S->why = "out of memory"; return SBX_UNSUPPORTED; }
    const char *why = 0;
    if (!aw_compile(S, prog, nprog, P, &why)) {
        if (why && sbx_eqs((const uint8_t *)why, sbx_strlen(why), "call of an undefined function")) {
            // mawk: every function never defined, last referenced first, at the line after the program's end; status 2
            uint32_t line = 2; for (uint32_t k = 0; k < nprog; k++) if (prog[k] == '\n') line++;
            const char *pfx = sbx_eqs(av[0].p, av[0].n, "mawk") ? "mawk: line " : "awk: line ";
            for (int k = P->nfn - 1; k >= 0; k--) if (!P->fn[k].defined) {
                sb_s(io->err, pfx); sb_u(io->err, line); sb_s(io->err, ": function "); sb_put(io->err, P->fn[k].name, P->fn[k].nlen); sb_s(io->err, " never defined\n");
            }
            return 2;
        }
        S->why = why ? why : "awk program"; return SBX_UNSUPPORTED;
    }
    memset(V, 0, sizeof(AwVm));
    V->S = S; V->A = A; V->P = P; V->io = io;
    V->g = (AwCell *)sbx_alloc(A, sizeof(AwCell) * (P->nvar + 1));
    V->st = (AwCell *)sbx_alloc(A, sizeof(AwCell) * AW_STACK);
    V->loc = (AwCell *)sbx_alloc(A, sizeof(AwCell) * 4096);
    V->scratch = (uint8_t *)sbx_alloc(A, sizeof(NumDec) + 2 * sizeof(NumBig) + 1024);
    V->out.p = (uint8_t *)sbx_alloc(A, SBX_PIPE_CAP); V->out.n = 0; V->out.cap = SBX_PIPE_CAP; V->out.trunc = 0;
    if (!V->g || !V->st || !V->loc || !V->scratch || !V->out.p) { S->why = "out of memory"; return SBX_UNSUPPORTED; }
    for (int k = 0; k < P->nvar; k++) V->g[k] = aw_none();
    V->g[V_NR] = aw_num(0); V->g[V_FNR] = aw_num(0);
    V->g[V_FS] = aw_str((const uint8_t *)" ", 1); V->g[V_OFS] = aw_str((const uint8_t *)" ", 1);
    V->g[V_ORS] = aw_str((const uint8_t *)"\n", 1); V->g[V_RS] = aw_str((const uint8_t *)"\n", 1);
    V->g[V_SUBSEP] = aw_str((const uint8_t *)"\034", 1); V->g[V_RSTART] = aw_num(0); V->g[V_RLENGTH] = aw_num(-1);
    V->g[V_CONVFMT] = aw_str((const uint8_t *)"%.6g", 4); V->g[V_OFMT] = aw_str((const uint8_t *)"%.6g", 4);
    V->g[V_FILENAME] = aw_str((const uint8_t *)"", 0);
    V->rec = (const uint8_t *)""; V->nrec = 0; V->split = false;
    V->argc = argc - i; V->argv = av + i;
    if (fs) {
        if (nfs == 1 && fs[0] == 't') { S->why = "awk -F t"; return SBX_UNSUPPORTED; }
        const uint8_t *f; uint32_t fn;
        if (aw_unescape_a(A, fs, nfs, &f, &fn)) { S->why = "awk -F"; return SBX_UNSUPPORTED; }
        V->g[V_FS] = aw_str(f, fn);
    }
    for (int k = 0; k < nva; k++) if (!aw_assign_arg(V, vas[k])) { S->why = V->why; return SBX_UNSUPPORTED; }
    int r = AR_END;
    for (int k = 0; k < P->nbegin && r != AR_EXIT; k++) {
        r = aw_run(V, P->begin[k], 0);
        if (r == AR_ERR) { S->why = V->why ? V->why : "awk"; return SBX_UNSUPPORTED; }
        if (r == AR_NEXT || r == AR_NEXTFILE) { S->why = "awk: next in BEGIN"; return SBX_UNSUPPORTED; }
    }
    if (r != AR_EXIT && (P->nrule || P->nend)) {
        for (;;) {
            const uint8_t *rec; uint32_t rn;
            int g = aw_read_main(V, &rec, &rn);
            if (g < 0 && V->fatal_open.p) {      // mawk: "cannot open" ends the run (status 2, no END); stdout follows
                sb_s(io->err, sbx_eqs(av[0].p, av[0].n, "mawk") ? "mawk: cannot open " : "awk: cannot open ");
                sb_put(io->err, V->fatal_open.p, V->fatal_open.n); sb_s(io->err, " (No such file or directory)\n");
                V->why = 0;
                if (!aw_flush_all(V) || !aw_stdout_check(V)) { S->why = V->why ? V->why : "awk output"; return SBX_UNSUPPORTED; }
                if (io->out == io->err && V->out.n > 4096) { S->why = "awk: error and output order"; return SBX_UNSUPPORTED; }
                sb_put(io->out, V->out.p, V->out.n);
                if (V->used_stdin) io->took = 1;
                return 2;
            }
            if (g < 0) { S->why = V->why ? V->why : "awk input"; return SBX_UNSUPPORTED; }
            if (g == 0) break;
            aw_setrec(V, rec, rn);
            V->g[V_NR] = aw_num(NUM_ADD(aw_tonum(V, &V->g[V_NR]), 1.0));
            V->g[V_FNR] = aw_num(NUM_ADD(aw_tonum(V, &V->g[V_FNR]), 1.0));
            bool stop = false;
            for (int k = 0; k < P->nrule && !stop; k++) {
                AwRule &R = P->rule[k];
                bool hit = true;
                if (R.kind == 1) {
                    AwCell v; int q = aw_run(V, R.pat, &v);
                    if (q == AR_ERR) { S->why = V->why ? V->why : "awk"; return SBX_UNSUPPORTED; }
                    if (q == AR_EXIT) { r = AR_EXIT; stop = true; break; }
                    hit = aw_truth(V, &v);
                } else if (R.kind == 2) {
                    AwCell v;
                    if (!R.inrange) {
                        int q = aw_run(V, R.pat, &v);
                        if (q == AR_ERR) { S->why = V->why ? V->why : "awk"; return SBX_UNSUPPORTED; }
                        hit = aw_truth(V, &v);
                        if (hit) R.inrange = true;
                    }
                    if (R.inrange) {
                        int q = aw_run(V, R.pat2, &v);
                        if (q == AR_ERR) { S->why = V->why ? V->why : "awk"; return SBX_UNSUPPORTED; }
                        if (aw_truth(V, &v)) R.inrange = false;
                        hit = true;
                    }
                }
                if (!hit) continue;
                if (R.act < 0) {
                    if (!aw_rebuild(V)) { S->why = V->why; return SBX_UNSUPPORTED; }
                    SbxArg ors = aw_tostr(V, &V->g[V_ORS]);
                    sb_put(&V->out, V->rec, V->nrec); sb_put(&V->out, ors.p, ors.n);
                    if (!aw_stdout_check(V)) { S->why = V->why; return SBX_UNSUPPORTED; }
                    continue;
                }
                int q = aw_run(V, R.act, 0);
                if (q == AR_ERR) { S->why = V->why ? V->why : "awk"; return SBX_UNSUPPORTED; }
                if (q == AR_NEXT) break;
                if (q == AR_NEXTFILE) { V->in_open = false; break; }
                if (q == AR_EXIT) { r = AR_EXIT; stop = true; }
            }
            if (stop) break;
        }
    }
    // END runs after exit in BEGIN or a rule too (an exit inside END stops it)
    V->in_end = true;
    for (int k = 0; k < P->nend; k++) {
        int q = aw_run(V, P->end[k], 0);
        if (q == AR_ERR) { S->why = V->why ? V->why : "awk"; return SBX_UNSUPPORTED; }
        if (q == AR_EXIT) break;
    }
    if (!aw_flush_all(V) || !aw_stdout_check(V)) { S->why = V->why; return SBX_UNSUPPORTED; }
    if (V->why) { S->why = V->why; return SBX_UNSUPPORTED; }
    sb_put(io->out, V->out.p, V->out.n);
    if (V->used_stdin) io->took = 1;
    return V->exit_code;
}
