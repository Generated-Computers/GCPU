// sbx_sh_lang.h - the GPU shell's language: lexer and parser (to an AST in the arena), word expansion,
// arithmetic and [[ ]] (see sbx_sh.h). Anything outside the implemented subset makes the parser or the expander
// fail with S->why set; the caller then declines the whole command (SBX_UNSUPPORTED).
#pragma once

enum { N_LIST = 1, N_PIPE, N_SIMPLE, N_IF, N_FOR, N_FORA, N_WHILE, N_CASE, N_CITEM, N_GROUP, N_SUB, N_FUNC, N_ARITH,
       N_COND };
#define W_OP 1u                 // an operator inside [[ ]]
#define W_ARR 2u                // NAME=( ... ): the word holds "NAME=" and the array body follows in arr
#define W_HD 4u                 // a heredoc body (quotes are not special)
struct ShWord { const uint8_t *p; uint32_t n; uint32_t f; const uint8_t *arr; uint32_t narr; };
// op: '>' 'a'(>>) '<' 'h'(<<, body in t) 'H'(<<<) 'd'(n>&m, n<&m) 'b'(&>) 'B'(&>>) 'P'(< <(command in t))
struct ShRedir { int fd; char op; bool quoted; ShWord t; };
// kind, conn (to the previous list item: 0 ; / newline, 'A' &&, 'O' ||), neg (! pipeline), term (case item ;; ;& ;;&)
// tim: `time` (1) / `time -p` (2) before the pipeline
struct ShNode { uint8_t kind, conn, neg, term, tim; int line; int a, b, c, next; int w0, nw, r0, nr; };
struct ShAst {
    const uint8_t *src; uint32_t n; int line0;
    ShNode *nd; int nn, ncap;
    ShWord *w; int nw, wcap;
    ShRedir *r; int nr, rcap;
    int root;
};

// ------------------------------------------------------------------ lexer
SBX_HD static inline bool sh_wordch(uint8_t c) {
    return !(c == ' ' || c == '\t' || c == '\n' || c == ';' || c == '|' || c == '&' || c == '<' || c == '>' ||
             c == '(' || c == ')');
}

// Scan one word from i: quotes, $'..', $( ) $(( )) ${ } and `..` (nested, with an explicit stack) are part of it.
// Returns its end; *bad on an unterminated construct. With closer != 0, i is just inside a construct whose closer
// that is (')' for $(, '}' / 'Q' for ${ unquoted / quoted, '`'): returns the index just after its end.
SBX_HD static SBX_NOINLINE uint32_t sh_scan_from(const uint8_t *s, uint32_t n, uint32_t i, uint8_t closer, bool *bad) {
    uint8_t st[24]; int d = 0;      // closers: ')' $( or ( inside it, '}' ${ unquoted, 'Q' ${ inside "..", '"', '`'
    if (closer) st[d++] = closer;
    while (i < n) {
        if (closer && d == 0) return i;
        uint8_t c = s[i], top = d ? st[d - 1] : 0;
        uint8_t nx = i + 1 < n ? s[i + 1] : 0;
        if (top == '"') {
            if (c == '\\') { i += 2; continue; }
            if (c == '"') { d--; i++; continue; }
            if (c == '`') { if (d >= 24) { *bad = true; return n; } st[d++] = '`'; i++; continue; }
            if (c == '$' && (nx == '(' || nx == '{')) { if (d >= 24) { *bad = true; return n; } st[d++] = nx == '(' ? ')' : 'Q'; i += 2; continue; }
            i++; continue;
        }
        if (top == '`') {
            if (c == '\\') { i += 2; continue; }
            if (c == '`') { d--; i++; continue; }
            i++; continue;
        }
        if (top == 0 && !sh_wordch(c)) break;
        if (c == '\\') { i += 2; continue; }
        if (c == '\'' && top != 'Q') { i++; while (i < n && s[i] != '\'') i++; if (i >= n) { *bad = true; return n; } i++; continue; }
        if (c == '$' && nx == '\'' && top != 'Q') {
            i += 2; while (i < n && s[i] != '\'') { if (s[i] == '\\') i++; i++; }
            if (i >= n) { *bad = true; return n; }
            i++; continue;
        }
        if (d >= 23) { *bad = true; return n; }
        if (c == '"') { st[d++] = '"'; i++; continue; }
        if (c == '`') { st[d++] = '`'; i++; continue; }
        if (c == '$' && nx == '(') { st[d++] = ')'; i += 2; continue; }
        if (c == '$' && nx == '{') { st[d++] = top == '"' ? 'Q' : '}'; i += 2; continue; }
        if (top == ')') {
            if (c == '#' && i > 0 && (s[i - 1] == ' ' || s[i - 1] == '\t' || s[i - 1] == '\n')) { while (i < n && s[i] != '\n') i++; continue; }
            if (c == '(') st[d++] = ')'; else if (c == ')') d--;
            i++; continue;
        }
        if ((top == '}' || top == 'Q') && c == '}') { d--; i++; continue; }
        i++;
    }
    if (closer && d == 0 && i <= n) return i;
    if (d) *bad = true;
    return i > n ? n : i;
}
SBX_HD static inline uint32_t sh_scan_word(const uint8_t *s, uint32_t n, uint32_t i, bool *bad) { return sh_scan_from(s, n, i, 0, bad); }

enum { T_EOF = 0, T_WORD, T_NL, T_SEMI, T_DSEMI, T_SEMIAND, T_DSEMIAND, T_AMP, T_AND, T_OR, T_PIPE, T_LP, T_RP, T_REDIR };

struct ShLex {
    SbxSh *S; ShAst *T; const uint8_t *s; uint32_t n, i;
    int tk; uint32_t ts, te; int tr;          // lookahead token: kind, span, redirection index
    bool have;
    int pend[16]; int npend;                  // heredocs waiting for their body (after the next newline)
    uint32_t lpos; int lline;                 // line counting cursor
    int depth;
    const char *err;
};

SBX_HD static inline int sh_line_at(ShLex *L, uint32_t pos) {
    if (pos < L->lpos) { L->lpos = 0; L->lline = 0; }
    while (L->lpos < pos && L->lpos < L->n) { if (L->s[L->lpos] == '\n') L->lline++; L->lpos++; }
    return L->lline;
}

SBX_HD static inline int sh_new_word(ShLex *L, const uint8_t *p, uint32_t n, uint32_t f) {
    ShAst *T = L->T;
    if (T->nw >= T->wcap) { L->err = "script too large"; return -1; }
    ShWord &w = T->w[T->nw]; w.p = p; w.n = n; w.f = f; w.arr = 0; w.narr = 0;
    return T->nw++;
}

// Read heredoc bodies after a newline at L->i.
SBX_HD static SBX_NOINLINE bool sh_read_heredocs(ShLex *L) {
    const uint8_t *s = L->s; uint32_t n = L->n, i = L->i;
    for (int h = 0; h < L->npend; h++) {
        ShRedir *R = &L->T->r[L->pend[h]];
        const uint8_t *delim = R->t.p; uint32_t dl = R->t.n;
        bool strip = R->fd == -2;
        uint8_t *body = (uint8_t *)sbx_alloc(L->S->C->A, n - i + 1);
        if (!body) { L->err = "out of memory"; return false; }
        uint32_t bo = 0;
        for (;;) {
            if (i >= n) { L->err = "unterminated heredoc"; return false; }
            uint32_t e = i; while (e < n && s[e] != '\n') e++;
            uint32_t ls = i;
            if (strip) while (ls < e && s[ls] == '\t') ls++;
            if (sbx_eq(s + ls, e - ls, delim, dl)) { i = e < n ? e + 1 : e; break; }
            for (uint32_t k = ls; k < e; k++) body[bo++] = s[k];
            if (e < n) body[bo++] = '\n';
            i = e < n ? e + 1 : e;
        }
        R->t.p = body; R->t.n = bo; R->fd = 0;
    }
    L->npend = 0; L->i = i;
    return true;
}

// Lex the next token into L->tk (with one token of lookahead: sh_peek / sh_next).
SBX_HD static SBX_NOINLINE int sh_lex(ShLex *L) {
    const uint8_t *s = L->s; uint32_t n = L->n;
    for (;;) {
        uint32_t i = L->i;
        while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
        if (i + 1 < n && s[i] == '\\' && s[i + 1] == '\n') { L->i = i + 2; continue; }
        if (i < n && s[i] == '#') { while (i < n && s[i] != '\n') i++; }
        L->i = i; L->ts = i;
        if (i >= n) { if (L->npend) { L->err = "unterminated heredoc"; } L->te = i; return L->tk = T_EOF; }
        uint8_t c = s[i], nx = i + 1 < n ? s[i + 1] : 0, n2 = i + 2 < n ? s[i + 2] : 0;
        if (c == '\n') { L->i = i + 1; L->te = i + 1; if (L->npend && !sh_read_heredocs(L)) return L->tk = T_EOF; return L->tk = T_NL; }
        if (c == ';') {
            if (nx == ';') { if (n2 == '&') { L->i = i + 3; return L->tk = T_DSEMIAND; } L->i = i + 2; return L->tk = T_DSEMI; }
            if (nx == '&') { L->i = i + 2; return L->tk = T_SEMIAND; }
            L->i = i + 1; return L->tk = T_SEMI;
        }
        if (c == '|') {
            if (nx == '|') { L->i = i + 2; return L->tk = T_OR; }
            if (nx == '&') { L->err = "|&"; return L->tk = T_EOF; }
            L->i = i + 1; return L->tk = T_PIPE;
        }
        if (c == '(') { L->i = i + 1; return L->tk = T_LP; }
        if (c == ')') { L->i = i + 1; return L->tk = T_RP; }
        // redirections: [n]> [n]>> [n]>| [n]< [n]<< [n]<<- [n]<<< [n]>&m [n]<&m &> &>>
        uint32_t j = i; int fd = -1;
        while (j < n && s[j] >= '0' && s[j] <= '9') j++;
        if (j > i && j < n && (s[j] == '<' || s[j] == '>') && j - i < 5) { fd = 0; for (uint32_t k = i; k < j; k++) fd = fd * 10 + (s[k] - '0'); }
        else j = i;
        bool amp = s[j] == '&' && j + 1 < n && s[j + 1] == '>';
        if (j == i && s[i] == '<' && i + 1 < n && s[i + 1] == '(') {
            // <(command) as a word: its output becomes a /dev/fd/N file for the command
            bool bad = false; uint32_t e = sh_scan_from(s, n, i + 2, ')', &bad);
            if (bad || e > n || (e < n && sh_wordch(s[e]))) { L->err = "process substitution"; return L->tk = T_EOF; }
            L->i = e; L->te = e;
            return L->tk = T_WORD;
        }
        if ((s[j] == '<' || s[j] == '>') && j + 1 < n && s[j + 1] == '(') { L->err = "process substitution"; return L->tk = T_EOF; }
        if (c == '&' && !amp) {
            if (nx == '&') { L->i = i + 2; return L->tk = T_AND; }
            L->i = i + 1; return L->tk = T_AMP;
        }
        if (amp || s[j] == '<' || s[j] == '>') {
            ShAst *T = L->T;
            if (T->nr >= T->rcap) { L->err = "too many redirections"; return L->tk = T_EOF; }
            ShRedir *R = &T->r[T->nr]; R->quoted = false; R->t.f = 0; R->t.arr = 0; R->t.narr = 0;
            if (amp) {
                j += 2; R->fd = 1; R->op = 'b';
                if (j < n && s[j] == '>') { R->op = 'B'; j++; }
            } else if (s[j] == '>') {
                R->fd = fd < 0 ? 1 : fd;
                if (j + 1 < n && s[j + 1] == '>') { R->op = 'a'; j += 2; }
                else if (j + 1 < n && s[j + 1] == '&') { R->op = 'd'; j += 2; }
                else if (j + 1 < n && s[j + 1] == '|') { R->op = '>'; j += 2; }
                else { R->op = '>'; j++; }
            } else {
                R->fd = fd < 0 ? 0 : fd;
                if (j + 2 < n && s[j + 1] == '<' && s[j + 2] == '<') { R->op = 'H'; j += 3; }
                else if (j + 1 < n && s[j + 1] == '<') {
                    R->op = 'h'; j += 2;
                    bool strip = false;
                    if (j < n && s[j] == '-') { strip = true; j++; }
                    while (j < n && (s[j] == ' ' || s[j] == '\t')) j++;
                    bool bad = false; uint32_t e = sh_scan_word(s, n, j, &bad);
                    if (bad || e == j) { L->err = "heredoc delimiter"; return L->tk = T_EOF; }
                    // delimiter: quote removal; any quoting makes the body literal
                    bool q = false;
                    uint8_t *dl = (uint8_t *)sbx_alloc(L->S->C->A, e - j + 1); uint32_t o = 0;
                    if (!dl) { L->err = "out of memory"; return L->tk = T_EOF; }
                    for (uint32_t k = j; k < e; k++) {
                        if (s[k] == '\'' || s[k] == '"') { q = true; continue; }
                        if (s[k] == '\\' && k + 1 < e) { q = true; dl[o++] = s[++k]; continue; }
                        if (s[k] == '$' || s[k] == '`') { L->err = "heredoc delimiter"; return L->tk = T_EOF; }
                        dl[o++] = s[k];
                    }
                    R->t.p = dl; R->t.n = o; R->quoted = q; R->fd = strip ? -2 : -1;
                    if (L->npend >= 16) { L->err = "too many heredocs"; return L->tk = T_EOF; }
                    L->pend[L->npend++] = T->nr;
                    L->tr = T->nr++; L->i = e; L->te = e;
                    return L->tk = T_REDIR;
                } else if (j + 1 < n && s[j + 1] == '&') { R->op = 'd'; j += 2; }
                else if (j + 1 < n && s[j + 1] == '>') { L->err = "<>"; return L->tk = T_EOF; }
                else { R->op = '<'; j++; }
            }
            while (j < n && (s[j] == ' ' || s[j] == '\t')) j++;
            if (R->op == '<' && j + 1 < n && s[j] == '<' && s[j + 1] == '(') {
                // < <(command): process substitution as stdin
                bool bad = false; uint32_t e = sh_scan_from(s, n, j + 2, ')', &bad);
                if (bad || e > n) { L->err = "process substitution"; return L->tk = T_EOF; }
                R->op = 'P'; R->t.p = s + j + 2; R->t.n = e - 1 - (j + 2);
                L->tr = T->nr++; L->i = e; L->te = e;
                return L->tk = T_REDIR;
            }
            bool bad = false; uint32_t e = sh_scan_word(s, n, j, &bad);
            if (bad || e == j) { L->err = j < n && (s[j] == '(' || s[j] == '<' || s[j] == '>') ? "process substitution" : "redirection target"; return L->tk = T_EOF; }
            R->t.p = s + j; R->t.n = e - j;
            if (R->op == 'd') {           // n>&m, n<&m, >&- : m must be a digit or '-'
                bool ok = true; for (uint32_t k = j; k < e; k++) if (!((s[k] >= '0' && s[k] <= '9') || s[k] == '-')) ok = false;
                if (!ok) { if (fd < 0 && s[i] == '>') { R->op = 'b'; R->fd = 1; } else { L->err = ">&word"; return L->tk = T_EOF; } }
            }
            L->tr = T->nr++; L->i = e; L->te = e;
            return L->tk = T_REDIR;
        }
        bool bad = false;
        uint32_t e = sh_scan_word(s, n, i, &bad);
        if (bad) { L->err = "unterminated quote or substitution"; return L->tk = T_EOF; }
        if (e == i) { L->err = "syntax"; return L->tk = T_EOF; }
        L->i = e; L->te = e;
        return L->tk = T_WORD;
    }
}
SBX_HD static inline int sh_peek(ShLex *L) { if (!L->have) { sh_lex(L); L->have = true; } return L->tk; }
SBX_HD static inline void sh_take(ShLex *L) { L->have = false; }
SBX_HD static inline bool sh_tok_is(ShLex *L, const char *kw) {
    return sh_peek(L) == T_WORD && sbx_eqs(L->s + L->ts, L->te - L->ts, kw);
}
SBX_HD static inline void sh_skip_nl(ShLex *L) { while (sh_peek(L) == T_NL) sh_take(L); }

SBX_HD static inline int sh_new_node(ShLex *L, int kind, uint32_t pos) {
    ShAst *T = L->T;
    if (T->nn >= T->ncap) { L->err = "script too large"; return -1; }
    ShNode &x = T->nd[T->nn];
    x.kind = (uint8_t)kind; x.conn = 0; x.neg = 0; x.term = 0; x.tim = 0; x.line = sh_line_at(L, pos);
    x.a = x.b = x.c = x.next = -1; x.w0 = T->nw; x.nw = 0; x.r0 = T->nr; x.nr = 0;
    return T->nn++;
}

// A reserved word that ends a compound list
SBX_HD static inline bool sh_list_end(ShLex *L) {
    int t = sh_peek(L);
    if (t == T_EOF || t == T_RP || t == T_DSEMI || t == T_SEMIAND || t == T_DSEMIAND) return true;
    if (t != T_WORD) return false;
    static const char *kw[] = {"then", "else", "elif", "fi", "do", "done", "esac", "}"};
    for (unsigned k = 0; k < sizeof(kw) / sizeof(kw[0]); k++) if (sh_tok_is(L, kw[k])) return true;
    return false;
}

SBX_HD static int sh_parse_list(ShLex *L);
SBX_HD static int sh_parse_command(ShLex *L);

SBX_HD static SBX_NOINLINE bool sh_expect(ShLex *L, const char *kw) {
    sh_skip_nl(L);
    if (!sh_tok_is(L, kw)) { if (!L->err) L->err = "syntax"; return false; }
    sh_take(L);
    return true;
}

// pipeline := [!] command (| command)*
SBX_HD static SBX_NOINLINE int sh_parse_pipeline(ShLex *L) {
    bool neg = false; uint8_t tim = 0;
    if (sh_tok_is(L, "time")) {           // time [-p] pipeline (the report: sbx_tools2b.h sh_time_report)
        sh_take(L); tim = 1;
        if (sh_tok_is(L, "-p")) { sh_take(L); tim = 2; }
        if (sh_list_end(L) || sh_peek(L) != T_WORD && sh_peek(L) != T_LP) { L->err = "time without a command"; return -1; }
    }
    if (sh_tok_is(L, "!")) { neg = true; sh_take(L); }
    int first = sh_parse_command(L);
    if (first < 0) return -1;
    if (sh_peek(L) != T_PIPE) { L->T->nd[first].neg = neg; L->T->nd[first].tim = tim; return first; }
    int p = sh_new_node(L, N_PIPE, L->ts);
    if (p < 0) return -1;
    ShAst *T = L->T;
    T->nd[p].a = first; T->nd[p].line = T->nd[first].line; T->nd[p].neg = neg; T->nd[p].tim = tim;
    int last = first;
    while (sh_peek(L) == T_PIPE) {
        sh_take(L); sh_skip_nl(L);
        int c = sh_parse_command(L);
        if (c < 0) return -1;
        T->nd[last].next = c; last = c;
    }
    return p;
}

// list := and_or ((; | newline) and_or)*   and_or := pipeline ((&& | ||) newlines pipeline)*
SBX_HD static SBX_NOINLINE int sh_parse_list(ShLex *L) {
    if (++L->depth > 16 || sbx_stack_low(L->S->sp0, L->S->stack_room)) { L->err = "nesting too deep"; return -1; }
    int lst = sh_new_node(L, N_LIST, L->i);
    if (lst < 0) return -1;
    ShAst *T = L->T;
    int last = -1;
    uint8_t conn = 0;
    sh_skip_nl(L);
    for (;;) {
        if (L->err) return -1;
        if (sh_list_end(L)) { if (conn) { L->err = "syntax"; return -1; } break; }
        int it = sh_parse_pipeline(L);
        if (it < 0) return -1;
        T->nd[it].conn = conn;
        if (last < 0) T->nd[lst].a = it; else T->nd[last].next = it;
        last = it; conn = 0;
        int t = sh_peek(L);
        if (t == T_AND || t == T_OR) { conn = t == T_AND ? 'A' : 'O'; sh_take(L); sh_skip_nl(L); continue; }
        if (t == T_SEMI || t == T_NL) { sh_take(L); sh_skip_nl(L); continue; }
        if (t == T_AMP) { L->err = "background job"; return -1; }
        break;
    }
    L->depth--;
    return lst;
}

// trailing redirections of a compound command
SBX_HD static inline bool sh_parse_redirs(ShLex *L, int node) {
    ShNode &x = L->T->nd[node];
    x.r0 = L->T->nr; x.nr = 0;
    while (sh_peek(L) == T_REDIR) { sh_take(L); x.nr++; }
    return !L->err;
}

// [[ ... ]]: words and operators up to ]]
SBX_HD static SBX_NOINLINE int sh_parse_cond(ShLex *L, uint32_t pos) {
    int nd = sh_new_node(L, N_COND, pos);
    if (nd < 0) return -1;
    const uint8_t *s = L->s; uint32_t n = L->n, i = L->i;
    ShAst *T = L->T;
    T->nd[nd].w0 = T->nw;
    for (;;) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || (s[i] == '\\' && i + 1 < n && s[i + 1] == '\n'))) i += s[i] == '\\' ? 2 : 1;
        if (i >= n || s[i] == '\n') { L->err = "[[ across lines"; return -1; }
        if (s[i] == ']' && i + 1 < n && s[i + 1] == ']' && (i + 2 >= n || !sh_wordch(s[i + 2]) || s[i + 2] == ' ')) { i += 2; break; }
        uint32_t e;
        if (T->nd[nd].nw > 0 && !(T->w[T->nw - 1].f & W_OP) && sbx_eqs(T->w[T->nw - 1].p, T->w[T->nw - 1].n, "=~")) {
            // the regex after =~ is one word in which ( ) | are ordinary (bash); whitespace only inside parentheses
            uint32_t st = i; int depth = 0;
            while (i < n) {
                uint8_t c = s[i];
                if (c == '(') { depth++; i++; continue; }
                if (c == ')') { if (depth == 0) break; depth--; i++; continue; }
                if (c == '|') { i++; continue; }
                if ((c == ' ' || c == '\t') && depth > 0) { i++; continue; }
                if (c == ' ' || c == '\t' || c == '\n' || c == ';' || c == '&') break;
                if (c == '<' || c == '>') { L->err = "[[ syntax"; return -1; }
                bool bad = false; uint32_t e2 = sh_scan_word(s, n, i, &bad);
                if (bad) { L->err = "[[ syntax"; return -1; }
                if (e2 == i) { i++; continue; }
                i = e2;
            }
            if (depth || i == st) { L->err = "[[ =~ regex word"; return -1; }
            if (sh_new_word(L, s + st, i - st, 0) < 0) return -1;
            T->nd[nd].nw++;
            continue;
        }
        if ((s[i] == '&' && i + 1 < n && s[i + 1] == '&') || (s[i] == '|' && i + 1 < n && s[i + 1] == '|')) e = i + 2;
        else if (s[i] == '(' || s[i] == ')' || s[i] == '<' || s[i] == '>') e = i + 1;
        else if (s[i] == ';' || s[i] == '&' || s[i] == '|') { L->err = "[[ syntax"; return -1; }
        else {
            bool bad = false; e = sh_scan_word(s, n, i, &bad);
            if (bad || e == i) { L->err = "[[ syntax"; return -1; }
            if (sh_new_word(L, s + i, e - i, 0) < 0) return -1;
            T->nd[nd].nw++; i = e;
            continue;
        }
        if (sh_new_word(L, s + i, e - i, W_OP) < 0) return -1;
        T->nd[nd].nw++; i = e;
    }
    L->i = i; L->have = false;
    return nd;
}

SBX_HD static SBX_NOINLINE int sh_parse_compound(ShLex *L) {
    ShAst *T = L->T;
    uint32_t pos = L->ts;
    if (sh_tok_is(L, "if")) {
        sh_take(L);
        int nd = sh_new_node(L, N_IF, pos), cur = nd;
        if (nd < 0) return -1;
        for (;;) {
            int c = sh_parse_list(L); if (c < 0) return -1;
            if (!sh_expect(L, "then")) return -1;
            int b = sh_parse_list(L); if (b < 0) return -1;
            T->nd[cur].a = c; T->nd[cur].b = b;
            sh_skip_nl(L);
            if (sh_tok_is(L, "elif")) { uint32_t p2 = L->ts; sh_take(L); int e = sh_new_node(L, N_IF, p2); if (e < 0) return -1; T->nd[cur].c = e; cur = e; continue; }
            if (sh_tok_is(L, "else")) { sh_take(L); int e = sh_parse_list(L); if (e < 0) return -1; T->nd[cur].c = e; }
            if (!sh_expect(L, "fi")) return -1;
            break;
        }
        return nd;
    }
    if (sh_tok_is(L, "while") || sh_tok_is(L, "until")) {
        bool until = L->s[L->ts] == 'u';
        sh_take(L);
        int nd = sh_new_node(L, N_WHILE, pos);
        if (nd < 0) return -1;
        T->nd[nd].term = until;
        int c = sh_parse_list(L); if (c < 0) return -1;
        if (!sh_expect(L, "do")) return -1;
        int b = sh_parse_list(L); if (b < 0) return -1;
        if (!sh_expect(L, "done")) return -1;
        T->nd[nd].a = c; T->nd[nd].b = b;
        return nd;
    }
    if (sh_tok_is(L, "for")) {
        sh_take(L);
        // for (( e1; e2; e3 ))
        uint32_t i = L->i; while (i < L->n && (L->s[i] == ' ' || L->s[i] == '\t')) i++;
        if (i + 1 < L->n && L->s[i] == '(' && L->s[i + 1] == '(') {
            int nd = sh_new_node(L, N_FORA, pos);
            if (nd < 0) return -1;
            uint32_t b = i + 2, k = b; int dep = 0; int semis = 0; uint32_t cut[3]; cut[0] = b;
            for (; k + 1 < L->n; k++) {
                uint8_t c = L->s[k];
                if (c == '(') dep++;
                else if (c == ')') { if (dep == 0 && L->s[k + 1] == ')') break; dep--; }
                else if (c == ';' && dep == 0) { if (semis >= 2) { L->err = "for (("; return -1; } cut[++semis] = k + 1; }
            }
            if (k + 1 >= L->n || semis != 2) { L->err = "for (("; return -1; }
            T->nd[nd].w0 = T->nw;
            if (sh_new_word(L, L->s + cut[0], cut[1] - 1 - cut[0], 0) < 0 || sh_new_word(L, L->s + cut[1], cut[2] - 1 - cut[1], 0) < 0 ||
                sh_new_word(L, L->s + cut[2], k - cut[2], 0) < 0) return -1;
            T->nd[nd].nw = 3;
            L->i = k + 2; L->have = false;
            if (sh_peek(L) == T_SEMI) sh_take(L);
            if (!sh_expect(L, "do")) return -1;
            int body = sh_parse_list(L); if (body < 0) return -1;
            if (!sh_expect(L, "done")) return -1;
            T->nd[nd].a = body;
            return nd;
        }
        int nd = sh_new_node(L, N_FOR, pos);
        if (nd < 0) return -1;
        if (sh_peek(L) != T_WORD) { L->err = "for syntax"; return -1; }
        for (uint32_t k = L->ts; k < L->te; k++) if (!sh_isname(L->s[k]) || (k == L->ts && !sh_isname0(L->s[k]))) { L->err = "for variable"; return -1; }
        T->nd[nd].w0 = T->nw;
        if (sh_new_word(L, L->s + L->ts, L->te - L->ts, 0) < 0) return -1;
        sh_take(L);
        T->nd[nd].nw = 1; T->nd[nd].term = 0;     // term = 1: has an "in" list
        sh_skip_nl(L);
        if (sh_tok_is(L, "in")) {
            sh_take(L); T->nd[nd].term = 1;
            while (sh_peek(L) == T_WORD) {
                if (sh_new_word(L, L->s + L->ts, L->te - L->ts, 0) < 0) return -1;
                T->nd[nd].nw++; sh_take(L);
            }
            if (sh_peek(L) != T_SEMI && sh_peek(L) != T_NL) { L->err = "for syntax"; return -1; }
            sh_take(L);
        } else if (sh_peek(L) == T_SEMI) sh_take(L);
        if (!sh_expect(L, "do")) return -1;
        int body = sh_parse_list(L); if (body < 0) return -1;
        if (!sh_expect(L, "done")) return -1;
        T->nd[nd].a = body;
        return nd;
    }
    if (sh_tok_is(L, "case")) {
        sh_take(L);
        int nd = sh_new_node(L, N_CASE, pos);
        if (nd < 0) return -1;
        if (sh_peek(L) != T_WORD) { L->err = "case syntax"; return -1; }
        T->nd[nd].w0 = T->nw;
        if (sh_new_word(L, L->s + L->ts, L->te - L->ts, 0) < 0) return -1;
        T->nd[nd].nw = 1; sh_take(L);
        if (!sh_expect(L, "in")) return -1;
        int last = -1;
        for (;;) {
            sh_skip_nl(L);
            if (sh_tok_is(L, "esac")) { sh_take(L); break; }
            int it = sh_new_node(L, N_CITEM, L->ts);
            if (it < 0) return -1;
            if (sh_peek(L) == T_LP) sh_take(L);
            T->nd[it].w0 = T->nw;
            for (;;) {
                if (sh_peek(L) != T_WORD) { L->err = "case pattern"; return -1; }
                if (sh_new_word(L, L->s + L->ts, L->te - L->ts, 0) < 0) return -1;
                T->nd[it].nw++; sh_take(L);
                if (sh_peek(L) == T_PIPE) { sh_take(L); continue; }
                if (sh_peek(L) == T_RP) { sh_take(L); break; }
                L->err = "case pattern"; return -1;
            }
            int body = sh_parse_list(L); if (body < 0) return -1;
            T->nd[it].a = body;
            int t = sh_peek(L);
            if (t == T_DSEMI) { T->nd[it].term = 0; sh_take(L); }
            else if (t == T_SEMIAND) { T->nd[it].term = 1; sh_take(L); }
            else if (t == T_DSEMIAND) { T->nd[it].term = 2; sh_take(L); }
            else if (!sh_tok_is(L, "esac")) { L->err = "case syntax"; return -1; }
            if (last < 0) T->nd[nd].a = it; else T->nd[last].next = it;
            last = it;
        }
        return nd;
    }
    if (sh_tok_is(L, "{")) {
        sh_take(L);
        int nd = sh_new_node(L, N_GROUP, pos);
        if (nd < 0) return -1;
        int b = sh_parse_list(L); if (b < 0) return -1;
        if (!sh_expect(L, "}")) return -1;
        T->nd[nd].a = b;
        return nd;
    }
    if (sh_tok_is(L, "[[")) { sh_take(L); return sh_parse_cond(L, pos); }
    if (sh_peek(L) == T_LP) {
        // (( arithmetic )) or ( subshell )
        if (L->i < L->n && L->s[L->i] == '(') {
            uint32_t b = L->i + 1, k = b; int dep = 0;
            for (; k + 1 < L->n; k++) {
                uint8_t c = L->s[k];
                if (c == '(') dep++;
                else if (c == ')') { if (dep == 0 && L->s[k + 1] == ')') break; dep--; }
            }
            if (k + 1 >= L->n) { L->err = "(("; return -1; }
            int nd = sh_new_node(L, N_ARITH, pos);
            if (nd < 0) return -1;
            T->nd[nd].w0 = T->nw;
            if (sh_new_word(L, L->s + b, k - b, 0) < 0) return -1;
            T->nd[nd].nw = 1;
            L->i = k + 2; L->have = false;
            return nd;
        }
        sh_take(L);
        int nd = sh_new_node(L, N_SUB, pos);
        if (nd < 0) return -1;
        int b = sh_parse_list(L); if (b < 0) return -1;
        if (sh_peek(L) != T_RP) { L->err = "subshell syntax"; return -1; }
        sh_take(L);
        T->nd[nd].a = b;
        return nd;
    }
    return -2;     // not a compound command
}

SBX_HD static SBX_NOINLINE int sh_parse_command(ShLex *L) {
    ShAst *T = L->T;
    if (L->err) return -1;
    int t = sh_peek(L);
    uint32_t pos = L->ts;
    if (t == T_WORD) {
        static const char *bad[] = {"select", "coproc", "time", "then", "else", "elif", "fi", "do", "done", "esac", "}", "in", "]]"};
        for (unsigned k = 0; k < sizeof(bad) / sizeof(bad[0]); k++) if (sh_tok_is(L, bad[k])) { L->err = "syntax"; return -1; }
        // function NAME [()] compound   |   NAME () compound
        bool kwf = sh_tok_is(L, "function");
        uint32_t ns = L->ts, ne = L->te;
        if (kwf) { sh_take(L); if (sh_peek(L) != T_WORD) { L->err = "function syntax"; return -1; } ns = L->ts; ne = L->te; }
        uint32_t j = kwf ? L->te : ne;
        while (j < L->n && (L->s[j] == ' ' || L->s[j] == '\t')) j++;
        bool parens = j + 1 < L->n && L->s[j] == '(';
        for (uint32_t k = ns; k < ne && parens; k++) if (L->s[k] == '=' || L->s[k] == '$' || L->s[k] == '\'' || L->s[k] == '"') parens = false;
        if (parens) { uint32_t k = j + 1; while (k < L->n && (L->s[k] == ' ' || L->s[k] == '\t')) k++; parens = k < L->n && L->s[k] == ')'; if (parens) j = k + 1; }
        if (kwf || parens) {
            for (uint32_t k = ns; k < ne; k++) if (!(sh_isname(L->s[k]) || L->s[k] == '-' || L->s[k] == '.' || L->s[k] == ':')) { L->err = "function name"; return -1; }
            int nd = sh_new_node(L, N_FUNC, pos);
            if (nd < 0) return -1;
            T->nd[nd].w0 = T->nw;
            if (sh_new_word(L, L->s + ns, ne - ns, 0) < 0) return -1;
            T->nd[nd].nw = 1;
            L->i = parens ? j : ne; L->have = false;
            sh_skip_nl(L);
            int b = sh_parse_compound(L);
            if (b < 0) { if (b == -2) L->err = "function body"; return -1; }
            if (!sh_parse_redirs(L, b)) return -1;
            T->nd[nd].a = b;
            return nd;
        }
    }
    if (t == T_WORD || t == T_LP) {
        int c = sh_parse_compound(L);
        if (c == -1) return -1;
        if (c >= 0) { if (!sh_parse_redirs(L, c)) return -1; return c; }
    }
    // simple command: words and redirections
    int nd = sh_new_node(L, N_SIMPLE, pos);
    if (nd < 0) return -1;
    ShNode *x = &T->nd[nd];
    int w0 = T->nw, nw = 0, r0 = -1, nr = 0;
    bool assign_phase = true; int decl = 0;   // decl: 1 the command is declare / local / typeset / readonly / export
    for (;;) {
        t = sh_peek(L);
        if (t == T_REDIR) {
            if (r0 < 0) r0 = L->tr;
            if (L->tr != r0 + nr) { L->err = "redirections"; return -1; }   // (words are stored contiguously; redirs too)
            nr++; sh_take(L); continue;
        }
        if (t != T_WORD) break;
        const uint8_t *ws = L->s + L->ts; uint32_t wl = L->te - L->ts;
        uint32_t f = 0; const uint8_t *arr = 0; uint32_t narr = 0;
        if (assign_phase || decl == 1) {
            uint32_t e = 0;
            while (e < wl && sh_isname(ws[e]) && (e || sh_isname0(ws[e]))) e++;
            bool is_asg = e > 0 && ((e < wl && ws[e] == '=') || (e + 1 < wl && ws[e] == '+' && ws[e + 1] == '=') || (e < wl && ws[e] == '['));
            if (is_asg && ws[wl - 1] == '=' && L->te < L->n && L->s[L->te] == '(') {   // (declare NAME=( ...): run as declare NAME; NAME=( ... ))
                // NAME=( words ): find the matching ')'
                uint32_t k = L->te + 1; int dep = 0;
                for (; k < L->n; k++) {
                    uint8_t c = L->s[k];
                    if (c == '\\') { k++; continue; }
                    if (c == '\'' || c == '"') { uint8_t q = c; k++; while (k < L->n && L->s[k] != q) { if (q == '"' && L->s[k] == '\\') k++; k++; } continue; }
                    if (c == '(') dep++;
                    else if (c == ')') { if (dep == 0) break; dep--; }
                }
                if (k >= L->n) { L->err = "array syntax"; return -1; }
                f = W_ARR; arr = L->s + L->te + 1; narr = k - L->te - 1;
                L->i = k + 1; L->have = false;
                int wi = sh_new_word(L, ws, wl, f);
                if (wi < 0) return -1;
                T->w[wi].arr = arr; T->w[wi].narr = narr; nw++;
                continue;
            }
            if (!is_asg && assign_phase) {
                assign_phase = false;
                decl = (sbx_eqs(ws, wl, "declare") || sbx_eqs(ws, wl, "local") || sbx_eqs(ws, wl, "typeset") ||
                        sbx_eqs(ws, wl, "readonly") || sbx_eqs(ws, wl, "export")) ? 1 : 2;
            }
        }
        if (sh_new_word(L, ws, wl, f) < 0) return -1;
        nw++; sh_take(L);
    }
    if (L->err) return -1;
    if (nw == 0 && nr == 0) { L->err = "syntax"; return -1; }
    // redirection entries were appended as they were lexed; words too: both ranges are contiguous unless a
    // heredoc body or nested parse interleaved (checked above)
    x = &T->nd[nd];
    x->w0 = w0; x->nw = nw; x->r0 = r0 < 0 ? T->nr : r0; x->nr = nr;
    return nd;
}

// Parse a whole program text into a new AST (arena). Returns false with S->why set.
SBX_HD static SBX_NOINLINE bool sh_parse(SbxSh *S, const uint8_t *src, uint32_t n, int line0, ShAst *T) {
    SbxArena *A = S->C->A;
    T->src = src; T->n = n; T->line0 = line0;
    T->ncap = (int)(n / 2 + 32); T->wcap = (int)(n / 2 + 32); T->rcap = (int)(n / 3 + 16);
    T->nd = (ShNode *)sbx_alloc(A, sizeof(ShNode) * (uint64_t)T->ncap);
    T->w = (ShWord *)sbx_alloc(A, sizeof(ShWord) * (uint64_t)T->wcap);
    T->r = (ShRedir *)sbx_alloc(A, sizeof(ShRedir) * (uint64_t)T->rcap);
    T->nn = T->nw = T->nr = 0; T->root = -1;
    if (!T->nd || !T->w || !T->r) { S->why = "out of memory"; return false; }
    ShLex *L = (ShLex *)sbx_alloc(A, sizeof(ShLex));
    if (!L) { S->why = "out of memory"; return false; }
    memset(L, 0, sizeof(ShLex));
    L->S = S; L->T = T; L->s = src; L->n = n;
    int root = sh_parse_list(L);
    if (root < 0 || L->err || sh_peek(L) != T_EOF || L->err) { S->why = L->err ? L->err : "syntax"; return false; }
    T->root = root;
    return true;
}

// ------------------------------------------------------------------ shell patterns
// Match s against a shell pattern (* ? [...] with ! ^ negation, ranges and [:class:], \ escapes). *unsure is
// set when the answer would depend on multibyte characters (UTF-8 locale) the byte matcher does not model.
SBX_HD static inline bool sh_class(const uint8_t *nm, uint32_t n, uint8_t c, bool *ok) {
    *ok = true;
    if (sbx_eqs(nm, n, "alpha")) return (c | 32) >= 'a' && (c | 32) <= 'z';
    if (sbx_eqs(nm, n, "digit")) return c >= '0' && c <= '9';
    if (sbx_eqs(nm, n, "alnum")) return ((c | 32) >= 'a' && (c | 32) <= 'z') || (c >= '0' && c <= '9');
    if (sbx_eqs(nm, n, "upper")) return c >= 'A' && c <= 'Z';
    if (sbx_eqs(nm, n, "lower")) return c >= 'a' && c <= 'z';
    if (sbx_eqs(nm, n, "space")) return c == ' ' || (c >= 9 && c <= 13);
    if (sbx_eqs(nm, n, "blank")) return c == ' ' || c == '\t';
    if (sbx_eqs(nm, n, "punct")) return c > 32 && c < 127 && !(((c | 32) >= 'a' && (c | 32) <= 'z') || (c >= '0' && c <= '9'));
    if (sbx_eqs(nm, n, "xdigit")) return (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'f');
    if (sbx_eqs(nm, n, "print")) return c >= 32 && c < 127;
    if (sbx_eqs(nm, n, "graph")) return c > 32 && c < 127;
    if (sbx_eqs(nm, n, "cntrl")) return c < 32 || c == 127;
    *ok = false;
    return false;
}
// One bracket expression at p[pi] == '['. Returns the index after it (or -1: not a valid bracket = literal '[').
SBX_HD static inline int sh_bracket(const uint8_t *p, int np, int pi, uint8_t c, bool *match, bool *unsure) {
    int j = pi + 1; bool neg = false, ok = false;
    if (j < np && (p[j] == '!' || p[j] == '^')) { neg = true; j++; }
    bool first = true;
    while (j < np && (p[j] != ']' || first)) {
        first = false;
        if (p[j] == '[' && j + 1 < np && p[j + 1] == ':') {
            int e = j + 2; while (e + 1 < np && !(p[e] == ':' && p[e + 1] == ']')) e++;
            if (e + 1 >= np) return -1;
            bool known; bool r = sh_class(p + j + 2, (uint32_t)(e - j - 2), c, &known);
            if (!known) { *unsure = true; return -1; }
            if (r) ok = true;
            j = e + 2; continue;
        }
        if (p[j] == '[' && j + 1 < np && (p[j + 1] == '.' || p[j + 1] == '=')) { *unsure = true; return -1; }
        uint8_t lo = p[j];
        if (lo == '\\' && j + 1 < np) lo = p[++j];
        uint8_t hi = lo;
        if (j + 2 < np && p[j + 1] == '-' && p[j + 2] != ']') {
            hi = p[j + 2]; j += 3;
            if (hi == '\\' && j < np) hi = p[j++];
            if (lo >= 0x80 || hi >= 0x80 || ((lo | 32) >= 'a' && (lo | 32) <= 'z') != ((hi | 32) >= 'a' && (hi | 32) <= 'z')) *unsure = true;
        } else j++;
        if (lo >= 0x80) *unsure = true;
        if (c >= lo && c <= hi) ok = true;
    }
    if (j >= np) return -1;
    *match = ok != neg;
    return j + 1;
}
SBX_HD static SBX_NOINLINE bool sh_pmatch(const uint8_t *p, int np, const uint8_t *s, int ns, bool *unsure) {
    int pi = 0, si = 0, star_p = -1, star_s = 0;
    uint64_t work = 0;
    for (int k = 0; k < ns; k++) if (s[k] >= 0x80) {          // '?' and brackets see characters, not bytes
        for (int q = 0; q < np; q++) if (p[q] == '?' || p[q] == '[') { *unsure = true; break; }
        break;
    }
    while (si < ns) {
        if (++work > SBX_MATCH_WORK) { *unsure = true; return false; }
        if (pi < np) {
            uint8_t c = p[pi];
            if (c == '*') { star_p = pi++; star_s = si; continue; }
            if (c == '?') { pi++; si++; continue; }
            if (c == '[') {
                bool m = false;
                int e = sh_bracket(p, np, pi, s[si], &m, unsure);
                if (e >= 0) { if (m) { pi = e; si++; continue; } }
                else if (s[si] == '[') { pi++; si++; continue; }
            } else {
                if (c == '\\' && pi + 1 < np) c = p[++pi];
                if (c == s[si]) { pi++; si++; continue; }
            }
        }
        if (star_p >= 0) { pi = star_p + 1; si = ++star_s; continue; }
        return false;
    }
    while (pi < np && p[pi] == '*') pi++;
    return pi == np;
}

// ------------------------------------------------------------------ expansion buffer
// q per byte: 0 unquoted literal, 1 quoted, 2 unquoted expansion result (IFS split + glob), 3 a "$@" field break,
// 4 a zero-width mark of a quoted (possibly empty) part
struct ShXB { uint8_t *b, *q; uint32_t n, cap; bool at_empty; };
SBX_HD static SBX_NOINLINE bool xb_grow(SbxSh *S, ShXB *X, uint32_t add) {
    if (X->n + add <= X->cap) return true;
    uint64_t nc = X->cap ? X->cap : 256;
    while (nc < (uint64_t)X->n + add) nc *= 2;
    if (nc > (64u << 20)) { S->unsup = true; S->why = "expansion too large"; return false; }
    uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, nc), *q = (uint8_t *)sbx_alloc(S->C->A, nc);
    if (!b || !q) { S->unsup = true; S->why = "out of memory"; return false; }
    for (uint32_t k = 0; k < X->n; k++) { b[k] = X->b[k]; q[k] = X->q[k]; }
    X->b = b; X->q = q; X->cap = (uint32_t)nc;
    return true;
}
SBX_HD static inline bool xb_put(SbxSh *S, ShXB *X, const uint8_t *p, uint32_t n, uint8_t q) {
    if (!xb_grow(S, X, n)) return false;
    for (uint32_t k = 0; k < n; k++) { X->b[X->n] = p[k]; X->q[X->n++] = q; }
    return true;
}
SBX_HD static inline bool xb_c(SbxSh *S, ShXB *X, uint8_t c, uint8_t q) { return xb_put(S, X, &c, 1, q); }

// Results of the command substitutions of one word, consumed in order by the expander.
struct ShCs { SbxArg r[16]; int n, i; };


// Value of a variable reference (NAME, NAME[i], positional or special). *set = false when unset.
SBX_HD static SBX_NOINLINE bool sh_value(SbxSh *S, const uint8_t *nm, uint32_t n, const uint8_t *sub, uint32_t nsub, bool hassub,
                                         SbxArg *v, bool *set, uint8_t *tmp);
SBX_HD static int sh_arith(SbxSh *S, const uint8_t *s, uint32_t n, int64_t *out, int depth);

SBX_HD static inline const uint8_t *sh_ifs(SbxSh *S, uint32_t *n) {
    const ShVar *v = sh_getvar(S, (const uint8_t *)"IFS", 3);
    if (!v) { *n = 3; return (const uint8_t *)" \t\n"; }
    *n = v->vlen; return v->val;
}

// Bash's own variables the GPU shell does not model: reading one (unset here, set in bash) declines.
SBX_HD SBX_EXT SBX_NOINLINE bool sh_pipestatus_sync(SbxSh *S);   // sbx_tools2.h
SBX_HD static inline bool sh_unmodeled(const uint8_t *nm, uint32_t n) {
    static const char *v[] = {"BASH", "BASHOPTS", "BASHPID", "BASH_ALIASES", "BASH_ARGC", "BASH_ARGV", "BASH_ARGV0",
        "BASH_CMDS", "BASH_COMMAND", "BASH_EXECUTION_STRING", "BASH_LINENO", "BASH_REMATCH", "BASH_SOURCE",
        "BASH_SUBSHELL", "BASH_VERSINFO", "DIRSTACK", "EPOCHREALTIME", "EPOCHSECONDS", "FUNCNAME", "GROUPS", "HISTCMD",
        "HISTFILE", "HISTFILESIZE", "HISTSIZE", "HOSTTYPE", "MACHTYPE", "MAILCHECK", "OPTERR", "PIPESTATUS", "PPID",
        "PS1", "PS2", "PS4", "RANDOM", "SECONDS", "SHELL", "SHELLOPTS", "SRANDOM", "TERM", "COLUMNS", "LINES",
        "OLDPWD", "_", "COMP_WORDBREAKS", "BASH_COMPAT", "TMOUT", "IGNOREEOF"};
    for (unsigned k = 0; k < sizeof(v) / sizeof(v[0]); k++) if (sbx_eqs(nm, n, v[k])) return true;
    return false;
}

SBX_HD static SBX_NOINLINE bool sh_value(SbxSh *S, const uint8_t *nm, uint32_t n, const uint8_t *sub, uint32_t nsub, bool hassub,
                                         SbxArg *v, bool *set, uint8_t *tmp) {
    *set = false; v->p = (const uint8_t *)""; v->n = 0;
    if (n == 1 && nm[0] == '?') { uint32_t k; sh_utoa(S->status, tmp, &k); v->p = tmp; v->n = k; *set = true; return true; }
    if (n == 1 && nm[0] == '#') { uint32_t k; sh_utoa(S->npos, tmp, &k); v->p = tmp; v->n = k; *set = true; return true; }
    if (n == 1 && nm[0] == '$' && S->gpu_only) { uint32_t k; sh_utoa(100, tmp, &k); v->p = tmp; v->n = k; *set = true; return true; }   // GPU-only: the shell's pid
    if (n == 1 && (nm[0] == '$' || nm[0] == '!' || nm[0] == '-')) { S->why = "$$ $! $-"; return false; }
    if (S->gpu_only && sbx_eqs(nm, n, "RANDOM")) {      // GPU-only: bash's 0..32767 (no reference to match)
        S->rng = S->rng * 6364136223846793005ull + 1442695040888963407ull;
        uint32_t k; sh_utoa((int64_t)((S->rng >> 33) & 32767), tmp, &k); v->p = tmp; v->n = k; *set = true; return true;
    }
    if (nm[0] >= '0' && nm[0] <= '9') {
        long i = 0; for (uint32_t k = 0; k < n; k++) i = i * 10 + (nm[k] - '0');
        if (i == 0) { *v = S->arg0; *set = true; return true; }
        if (i <= S->npos) { *v = S->pos[i - 1]; *set = true; }
        return true;
    }
    if (sbx_eqs(nm, n, "BASH_SOURCE")) {
        if (S->cmode || !S->srcname) { S->why = "BASH_SOURCE outside a script"; return false; }
        if (hassub && !(nsub == 1 && sub[0] == '0')) { S->why = "BASH_SOURCE[i]"; return false; }
        v->p = S->srcname; v->n = S->nsrcname; *set = true; return true;
    }
    if (sbx_eqs(nm, n, "LINENO")) { uint32_t k; sh_utoa(S->lineno, tmp, &k); v->p = tmp; v->n = k; *set = true; return true; }
    if (sbx_eqs(nm, n, "PIPESTATUS") && !sh_pipestatus_sync(S)) return false;
    const ShVar *x = sh_getvar(S, nm, n);
    if (!x) {
        if (sh_unmodeled(nm, n)) { S->why = "bash variable not modeled"; return false; }
        return true;
    }
    if (x->flags & SHV_ASSOC) {
        if (sh_assoc_get(x->val, x->vlen, hassub ? sub : (const uint8_t *)"", hassub ? nsub : 0, v)) *set = true;
        return true;
    }
    if (x->flags & SHV_ARRAY) {
        long idx = 0;
        if (hassub) {
            int64_t iv; if (sh_arith(S, sub, nsub, &iv, 0) < 0) return false;
            idx = (long)iv;
            if (idx < 0) { long L = sh_arr_len(x->val, x->vlen); idx += L; if (idx < 0) { S->why = "bad array subscript"; return false; } }
        }
        if (sh_arr_get(x->val, x->vlen, idx, v)) *set = true;
        return true;
    }
    if (hassub) {
        int64_t iv; if (sh_arith(S, sub, nsub, &iv, 0) < 0) return false;
        if (iv != 0 && iv != -1) return true;
    }
    v->p = x->val; v->n = x->vlen; *set = true;
    return true;
}

SBX_HD static int sh_xpart(SbxSh *S, ShXB *X, const uint8_t *s, uint32_t n, bool quoted, bool hd, ShCs *cs, int depth);

// Append a value: quoted -> q 1, else q 2 (split / glob later).
SBX_HD static inline bool sh_xval(SbxSh *S, ShXB *X, const uint8_t *p, uint32_t n, bool quoted) {
    return xb_put(S, X, p, n, quoted ? 1 : 2);
}

// Pattern text for ${x#p} etc.: expand p; quoted bytes that are pattern-special get a backslash.
SBX_HD static SBX_NOINLINE bool sh_xpattern(SbxSh *S, const uint8_t *s, uint32_t n, bool quoted, ShCs *cs, int depth, SbxArg *out) {
    ShXB P; P.b = P.q = 0; P.n = P.cap = 0; P.at_empty = false;
    if (sh_xpart(S, &P, s, n, quoted, false, cs, depth + 1) < 0) return false;
    uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, 2ull * P.n + 1);
    if (!b) { S->why = "out of memory"; return false; }
    uint32_t o = 0;
    for (uint32_t k = 0; k < P.n; k++) {
        uint8_t c = P.b[k], q = P.q[k];
        if (q >= 3) continue;
        if (q == 1 && (c == '*' || c == '?' || c == '[' || c == ']' || c == '\\')) b[o++] = '\\';
        b[o++] = c;
    }
    out->p = b; out->n = o;
    return true;
}

// ${x#p} ${x%p} ${x/p/r} ${x:o:l} ${x^^} ...: the operators that do not recurse into word expansion (a separate
// function keeps sh_brace_param's frame small: it is on the ${..} recursion path)
SBX_HD static SBX_NOINLINE int sh_param_op(SbxSh *S, ShXB *X, const SbxArg v, uint8_t op, const uint8_t *s, uint32_t k, uint32_t close,
                                         const uint8_t *w, uint32_t wn, bool quoted, ShCs *cs, int depth) {
    if (op == '#' || op == '%') {
        bool longest = k + 1 < close && s[k + 1] == op;
        if (longest) { w++; wn--; }
        SbxArg pat;
        if (!sh_xpattern(S, w, wn, false, cs, depth, &pat)) return -1;      // a pattern even inside "..."
        bool unsure = false; uint32_t cut_s = 0, cut_e = v.n;      // result = v[cut_s, cut_e)
        if (op == '#') {
            for (uint32_t L = 0; L <= v.n; L++) {
                uint32_t len = longest ? v.n - L : L;
                if (sh_pmatch(pat.p, (int)pat.n, v.p, (int)len, &unsure)) { cut_s = len; break; }
            }
        } else {
            for (uint32_t L = 0; L <= v.n; L++) {
                uint32_t st = longest ? L : v.n - L;
                if (sh_pmatch(pat.p, (int)pat.n, v.p + st, (int)(v.n - st), &unsure)) { cut_e = st; break; }
            }
        }
        if (unsure) { S->why = "pattern on multibyte text"; return -1; }
        if (!sh_xval(S, X, v.p + cut_s, cut_e - cut_s, quoted)) return -1;
        return 1;
    }
    if (op == '/') {
        int mode = 0;     // 0 first, 1 all, 2 prefix, 3 suffix
        if (wn && w[0] == '/') { mode = 1; w++; wn--; } else if (wn && w[0] == '#') { mode = 2; w++; wn--; } else if (wn && w[0] == '%') { mode = 3; w++; wn--; }
        // split pattern / replacement at the first unquoted, unescaped '/'
        uint32_t sl = 0; uint8_t qq = 0;
        for (; sl < wn; sl++) {
            uint8_t c = w[sl];
            if (qq) { if (c == qq) qq = 0; else if (c == '\\' && qq == '"') sl++; continue; }
            if (c == '\\') { sl++; continue; }
            if (c == '\'' || c == '"') { qq = c; continue; }
            if (c == '$' && sl + 1 < wn && w[sl + 1] == '{') { bool b2 = false; sl = sh_scan_from(w, wn, sl + 2, '}', &b2) - 1; continue; }
            if (c == '/') break;
        }
        SbxArg pat, rep{(const uint8_t *)"", 0};
        if (!sh_xpattern(S, w, sl, false, cs, depth, &pat)) return -1;
        if (sl < wn) {
            ShXB R; R.b = R.q = 0; R.n = R.cap = 0; R.at_empty = false;
            if (sh_xpart(S, &R, w + sl + 1, wn - sl - 1, true, false, cs, depth + 1) < 0) return -1;
            uint8_t *rb = (uint8_t *)sbx_alloc(S->C->A, R.n + 1); uint32_t o = 0;
            if (!rb) return -1;
            for (uint32_t q = 0; q < R.n; q++) if (R.q[q] < 3) rb[o++] = R.b[q];
            rep.p = rb; rep.n = o;
        }
        bool unsure = false;
        if (pat.n == 0) { if (!sh_xval(S, X, v.p, v.n, quoted)) return -1; return 1; }
        uint32_t a = 0;
        while (a <= v.n) {
            bool done = false;
            if (mode == 2 && a > 0) break;
            // longest match starting at a
            for (uint32_t e = v.n + 1; e-- > a;) {
                if (mode == 3 && e != v.n) break;
                if (sh_pmatch(pat.p, (int)pat.n, v.p + a, (int)(e - a), &unsure)) {
                    if (!sh_xval(S, X, rep.p, rep.n, quoted)) return -1;
                    if (e == a) { if (a < v.n && !sh_xval(S, X, v.p + a, 1, quoted)) return -1; a++; }
                    else a = e;
                    done = true;
                    break;
                }
            }
            if (done && mode != 1) { if (a <= v.n && !sh_xval(S, X, v.p + a, v.n - a, quoted)) return -1; a = v.n + 1; break; }
            if (!done) { if (a < v.n && !sh_xval(S, X, v.p + a, 1, quoted)) return -1; a++; }
            if (a == v.n && mode != 2) { /* try the empty match at the end once */ if (mode == 3 || mode == 0 || mode == 1) { bool m = sh_pmatch(pat.p, (int)pat.n, v.p + a, 0, &unsure); if (m && mode == 3) { if (!sh_xval(S, X, rep.p, rep.n, quoted)) return -1; } break; } }
        }
        if (unsure) { S->why = "pattern on multibyte text"; return -1; }
        return 1;
    }
    if (op == ':') {
        // ${x:off} ${x:off:len} (arithmetic); bytes == characters only for ASCII values
        for (uint32_t q = 0; q < v.n; q++) if (v.p[q] >= 0x80) { S->why = "substring of multibyte text"; return -1; }
        uint32_t c2 = 0; int dep = 0;
        for (; c2 < wn; c2++) { if (w[c2] == '(') dep++; else if (w[c2] == ')') dep--; else if (w[c2] == ':' && dep == 0) break; if (w[c2] == '?') { S->why = "${x:a?b:c}"; return -1; } }
        int64_t off, len = (int64_t)v.n;
        if (sh_arith(S, w, c2, &off, 0) < 0) return -1;
        if (c2 < wn && sh_arith(S, w + c2 + 1, wn - c2 - 1, &len, 0) < 0) return -1;
        int64_t L = v.n;
        if (off < 0) off += L;
        if (off < 0 || off > L) { return 1; }
        if (len < 0) { len = L + len - off; if (len < 0) { S->why = "substring expression < 0"; return -1; } }
        if (off + len > L) len = L - off;
        if (!sh_xval(S, X, v.p + off, (uint32_t)len, quoted)) return -1;
        return 1;
    }
    if (op == '^' || op == ',') {
        bool all2 = k + 1 < close && s[k + 1] == op;
        if (k + 1 + all2 != close) { S->why = "${x^pat}"; return -1; }
        uint32_t o0 = X->n;
        if (!sh_xval(S, X, v.p, v.n, quoted)) return -1;
        for (uint32_t q = o0; q < X->n; q++) {
            uint8_t c = X->b[q];
            if (c >= 0x80) { S->why = "case conversion of multibyte text"; return -1; }
            if (op == '^' && c >= 'a' && c <= 'z') X->b[q] = c - 32;
            if (op == ',' && c >= 'A' && c <= 'Z') X->b[q] = c + 32;
            if (!all2) break;
        }
        return 1;
    }
    S->why = "${...} operator";
    return -1;
}

// ${ ... } starting at s[i] == '$', s[i + 1] == '{'. Returns the bytes consumed or -1.
SBX_HD static SBX_NOINLINE int sh_brace_param(SbxSh *S, ShXB *X, const uint8_t *s, uint32_t n, uint32_t i, bool quoted, ShCs *cs, int depth) {
    if (depth > 4) { S->why = "nested ${...} too deep"; return -1; }
    bool bad = false;
    uint32_t end = sh_scan_from(s, n, i + 2, quoted ? 'Q' : '}', &bad);     // just after the closing '}'
    if (bad || end > n || end < i + 3) { S->why = "${...}"; return -1; }
    uint32_t k = i + 2, close = end - 1;
    bool len_op = false, keys_op = false;
    if (s[k] == '!') { keys_op = true; k++; }
    else if (s[k] == '#' && k + 1 < close) len_op = true, k++;
    // name
    uint32_t ns = k;
    if (k < close && (s[k] == '@' || s[k] == '*' || s[k] == '#' || s[k] == '?' || s[k] == '$' || s[k] == '!' || s[k] == '-')) k++;
    else if (k < close && s[k] >= '0' && s[k] <= '9') { while (k < close && s[k] >= '0' && s[k] <= '9') k++; }
    else { while (k < close && sh_isname(s[k])) k++; if (k == ns || !sh_isname0(s[ns])) { S->why = "${...} name"; return -1; } }
    const uint8_t *nm = s + ns; uint32_t nn = k - ns;
    const uint8_t *sub = 0; uint32_t nsub = 0; bool hassub = false, all = false;
    if (k < close && s[k] == '[') {
        uint32_t e = k + 1; int dep = 0;
        while (e < close && !(s[e] == ']' && dep == 0)) { if (s[e] == '[') dep++; else if (s[e] == ']') dep--; e++; }
        if (e >= close) { S->why = "${x[...]}"; return -1; }
        sub = s + k + 1; nsub = e - k - 1; hassub = true;
        if (nsub == 1 && (sub[0] == '@' || sub[0] == '*')) all = true;
        k = e + 1;
    }
    if (keys_op && (!all || k != close)) { S->why = "${!...}"; return -1; }
    if (hassub && !all) {
        const ShVar *xa = sh_getvar(S, nm, nn);
        if (xa && (xa->flags & SHV_ASSOC)) {
            ShXB kx{};
            if (sh_xpart(S, &kx, sub, nsub, false, false, cs, depth + 1) < 0) return -1;
            sub = kx.b ? kx.b : (const uint8_t *)""; nsub = kx.n;
        }
    }
    bool is_at = nn == 1 && (nm[0] == '@' || nm[0] == '*');
    uint8_t tmp[24];
    // the list for ${arr[@]} / ${@}
    if (len_op) {
        if (k != close) { S->why = "${#...}"; return -1; }
        int64_t L = 0;
        if (is_at) L = S->npos;
        else if (all) { const ShVar *x = sh_getvar(S, nm, nn); L = x ? ((x->flags & SHV_ARRAY) ? sh_arr_len(x->val, x->vlen) : (x->flags & SHV_ASSOC) ? sh_assoc_len(x->val, x->vlen) : 1) : 0; }
        else {
            SbxArg v; bool set;
            if (!sh_value(S, nm, nn, sub, nsub, hassub, &v, &set, tmp)) return -1;
            if (!set && S->o.u) { S->why = "set -u: unbound variable"; return -1; }
            for (uint32_t q = 0; q < v.n; q++) if ((v.p[q] & 0xC0) != 0x80) L++;      // characters (UTF-8)
        }
        uint32_t ln; sh_utoa(L, tmp, &ln);
        if (!sh_xval(S, X, tmp, ln, quoted)) return -1;
        return (int)(end - i);
    }
    if (is_at || all) {
        // ${@:off[:len]} / ${a[@]:off[:len]}: a slice of the elements
        bool slice = k < close && s[k] == ':' && !(k + 1 < close && (s[k + 1] == '-' || s[k + 1] == '=' || s[k + 1] == '+' || s[k + 1] == '?'));
        if (k < close && (s[k] == '+' || s[k] == '-')) {
            // ${a[@]+word} / ${@-word}: set = at least one element (quoted and empty: no word at all, like "$@")
            int64_t cnt = 0;
            if (is_at) cnt = S->npos;
            else { const ShVar *x = sh_getvar(S, nm, nn); cnt = x ? ((x->flags & SHV_ARRAY) ? sh_arr_len(x->val, x->vlen) : (x->flags & SHV_ASSOC) ? sh_assoc_len(x->val, x->vlen) : 1) : 0;
                   if (!x && sh_unmodeled(nm, nn)) { S->why = "bash variable not modeled"; return -1; } }
            if (s[k] == '+') {
                if (!cnt) { if (quoted) X->at_empty = true; return (int)(end - i); }
                if (quoted && !xb_c(S, X, 0, 4)) return -1;
                if (sh_xpart(S, X, s + k + 1, close - k - 1, quoted, false, cs, depth + 1) < 0) return -1;
                return (int)(end - i);
            }
            if (!cnt) {
                if (quoted && !xb_c(S, X, 0, 4)) return -1;
                if (sh_xpart(S, X, s + k + 1, close - k - 1, quoted, false, cs, depth + 1) < 0) return -1;
                return (int)(end - i);
            }
            k = close;                                    // set: the elements, as ${a[@]}
        }
        if (k != close && !slice) { S->why = "${@...} operator"; return -1; }
        int64_t soff = 0, slen = -1;
        if (slice) {
            uint32_t c2 = k + 1; int dep = 0;
            for (; c2 < close; c2++) { if (s[c2] == '(') dep++; else if (s[c2] == ')') dep--; else if (s[c2] == ':' && dep == 0) break; if (s[c2] == '?' || s[c2] == '$' || s[c2] == '`') { S->why = "${@:...} form"; return -1; } }
            if (sh_arith(S, s + k + 1, c2 - k - 1, &soff, 0) < 0) return -1;
            if (c2 < close) { if (sh_arith(S, s + c2 + 1, close - c2 - 1, &slen, 0) < 0) return -1; if (slen < 0) { S->why = "${@:o:negative}"; return -1; } }
            if (is_at && soff <= 0) { S->why = "${@:0} ($0) / negative offset"; return -1; }
        }
        // elements
        SbxArg *el = 0; int ne = 0;
        if (is_at) { el = S->pos; ne = S->npos; }
        else {
            if (sbx_eqs(nm, nn, "PIPESTATUS") && !sh_pipestatus_sync(S)) return -1;
            const ShVar *x = sh_getvar(S, nm, nn);
            if (x && (x->flags & SHV_ASSOC)) {
                ne = sh_assoc_elems(S, x->val, x->vlen, keys_op, &el);
                if (ne < 0) return -1;
            } else if (x && (x->flags & SHV_ARRAY)) {
                ne = (int)sh_arr_len(x->val, x->vlen);
                el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (ne + 1));
                if (!el) return -1;
                if (keys_op) {
                    for (int q = 0; q < ne; q++) {
                        uint8_t *ib = (uint8_t *)sbx_alloc(S->C->A, 24);
                        if (!ib) return -1;
                        uint32_t iln; sh_utoa(q, ib, &iln);
                        el[q] = SbxArg{ib, iln};
                    }
                } else {
                    for (int q = 0; q < ne; q++) sh_arr_get(x->val, x->vlen, q, &el[q]);
                }
            } else if (x) {
                el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg)); if (!el) return -1;
                if (keys_op) el[0] = SbxArg{(const uint8_t *)"0", 1};
                else el[0] = SbxArg{x->val, x->vlen};
                ne = 1;
            }
            else if (sh_unmodeled(nm, nn)) { S->why = "bash variable not modeled"; return -1; }
        }
        if (slice) {
            int64_t o = is_at ? soff - 1 : soff;
            if (o < 0) { o += ne; if (o < 0) { ne = 0; o = 0; } }
            if (o > ne) o = ne;
            int64_t m = ne - o; if (slen >= 0 && slen < m) m = slen;
            el += o; ne = (int)m;
        }
        bool star = (is_at && nm[0] == '*') || (all && sub[0] == '*');
        if (quoted && !star) {
            if (ne == 0) X->at_empty = true;
            for (int q = 0; q < ne; q++) { if (q && !xb_c(S, X, 0, 3)) return -1; if (!xb_put(S, X, el[q].p, el[q].n, 1)) return -1; }
            return (int)(end - i);
        }
        uint32_t ni; const uint8_t *ifs = sh_ifs(S, &ni);
        if (!quoted && !(ni == 3 && ifs[0] == ' ')) { S->why = "unquoted $@ with IFS"; return -1; }
        for (int q = 0; q < ne; q++) {
            if (q && ni) { if (!xb_c(S, X, quoted ? ifs[0] : ' ', quoted ? 1 : 2)) return -1; }
            if (!sh_xval(S, X, el[q].p, el[q].n, quoted)) return -1;
        }
        return (int)(end - i);
    }
    SbxArg v; bool set;
    if (!sh_value(S, nm, nn, sub, nsub, hassub, &v, &set, tmp)) return -1;
    if (k == close) {
        if (!set && S->o.u) { S->why = "set -u: unbound variable"; return -1; }
        if (!sh_xval(S, X, v.p, v.n, quoted)) return -1;
        return (int)(end - i);
    }
    uint8_t op = s[k]; bool colon = false;
    if (op == ':' && k + 1 < close && (s[k + 1] == '-' || s[k + 1] == '=' || s[k + 1] == '+' || s[k + 1] == '?')) { colon = true; op = s[++k]; }
    const uint8_t *w = s + k + 1; uint32_t wn = close - k - 1;
    if (op == '-' || op == '=' || op == '+' || op == '?') {
        bool use_word = (op == '+') ? (set && !(colon && v.n == 0)) : (!set || (colon && v.n == 0));
        if (op == '?' && use_word) { S->why = "${x?}"; return -1; }
        if (!use_word) {
            if (op == '+') return (int)(end - i);
            if (!set && S->o.u) { S->why = "set -u: unbound variable"; return -1; }
            if (!sh_xval(S, X, v.p, v.n, quoted)) return -1;
            return (int)(end - i);
        }
        if (op == '=') {
            if (nm[0] >= '0' && nm[0] <= '9') { S->why = "${1=...}"; return -1; }
            if (hassub) { S->why = "${a[i]=...}"; return -1; }
            ShXB W; W.b = W.q = 0; W.n = W.cap = 0; W.at_empty = false;
            if (sh_xpart(S, &W, w, wn, quoted, false, cs, depth + 1) < 0) return -1;
            uint8_t *val = (uint8_t *)sbx_alloc(S->C->A, W.n + 1); uint32_t o = 0;
            if (!val) return -1;
            for (uint32_t q = 0; q < W.n; q++) if (W.q[q] < 3) val[o++] = W.b[q];
            if (!sh_setvar(S, nm, nn, val, o)) return -1;
            if (!sh_xval(S, X, val, o, quoted)) return -1;
            return (int)(end - i);
        }
        if (quoted && !xb_c(S, X, 0, 4)) return -1;
        if (sh_xpart(S, X, w, wn, quoted, false, cs, depth + 1) < 0) return -1;
        return (int)(end - i);
    }
    if (!set && S->o.u) { S->why = "set -u: unbound variable"; return -1; }
    if (sh_param_op(S, X, v, op, s, k, close, w, wn, quoted, cs, depth) < 0) return -1;
    return (int)(end - i);
}

// $... at s[i]. Returns the bytes consumed or -1.
SBX_HD static SBX_NOINLINE int sh_dollar(SbxSh *S, ShXB *X, const uint8_t *s, uint32_t n, uint32_t i, bool quoted, ShCs *cs, int depth) {
    uint32_t j = i + 1;
    uint8_t c = j < n ? s[j] : 0;
    uint8_t tmp[24];
    if (c == '(') {
        bool bad = false;
        if (j + 1 < n && s[j + 1] == '(') {
            // $(( arithmetic ))
            uint32_t end = sh_scan_from(s, n, j + 1, ')', &bad);    // just after the closing "))"
            if (bad || end > n || end < j + 4 || s[end - 1] != ')' || s[end - 2] != ')') { S->why = "$(( ))"; return -1; }
            const uint8_t *e = s + j + 2; uint32_t en = end - 2 - (j + 2);
            for (uint32_t q = 0; q < en; q++) if (e[q] == '`' || (e[q] == '$' && q + 1 < en && e[q + 1] == '(' && !(q + 2 < en && e[q + 2] == '('))) { S->why = "command substitution in $(( ))"; return -1; }
            ShXB A; A.b = A.q = 0; A.n = A.cap = 0; A.at_empty = false;
            if (sh_xpart(S, &A, e, en, true, false, cs, depth + 1) < 0) return -1;
            int64_t v;
            if (sh_arith(S, A.b ? A.b : (const uint8_t *)"", A.n, &v, 0) < 0) return -1;
            uint32_t ln; sh_utoa(v, tmp, &ln);
            if (!sh_xval(S, X, tmp, ln, quoted)) return -1;
            return (int)(end - i);
        }
        uint32_t end = sh_scan_from(s, n, j + 1, ')', &bad);
        if (bad) { S->why = "$( )"; return -1; }
        if (!cs || cs->i >= cs->n) { S->why = "command substitution here"; return -1; }
        SbxArg r = cs->r[cs->i++];
        if (quoted && !xb_c(S, X, 0, 4)) return -1;
        if (!sh_xval(S, X, r.p, r.n, quoted)) return -1;
        return (int)(end - i);
    }
    if (c == '{') return sh_brace_param(S, X, s, n, i, quoted, cs, depth);
    const uint8_t *nm = s + j; uint32_t nn = 0;
    if (sh_isname0(c)) { while (j + nn < n && sh_isname(s[j + nn])) nn++; }
    else if ((c >= '0' && c <= '9') || c == '?' || c == '#' || c == '$' || c == '!' || c == '-') nn = 1;
    else if (c == '@' || c == '*') {
        // reuse the ${@} path
        uint8_t b[4] = {'$', '{', c, '}'};
        int r = sh_brace_param(S, X, b, 4, 0, quoted, cs, depth);
        return r < 0 ? -1 : 2;
    } else {
        if (!xb_c(S, X, '$', quoted ? 1 : 0)) return -1;
        return 1;
    }
    SbxArg v; bool set;
    if (!sh_value(S, nm, nn, 0, 0, false, &v, &set, tmp)) return -1;
    if (!set && S->o.u) { S->why = "set -u: unbound variable"; return -1; }
    if (!sh_xval(S, X, v.p, v.n, quoted)) return -1;
    return (int)(1 + nn);
}

// $'...' body (after the opening quote) into X as quoted bytes; returns the index after the closing quote.
SBX_HD static SBX_NOINLINE int sh_ansi(SbxSh *S, ShXB *X, const uint8_t *s, uint32_t n, uint32_t i) {
    while (i < n && s[i] != '\'') {
        uint8_t c = s[i];
        if (c != '\\' || i + 1 >= n) { if (!xb_c(S, X, c, 1)) return -1; i++; continue; }
        uint8_t e = s[i + 1]; i += 2;
        uint8_t o = e;
        switch (e) {
            case 'n': o = '\n'; break; case 't': o = '\t'; break; case 'r': o = '\r'; break; case 'a': o = 7; break;
            case 'b': o = 8; break; case 'e': case 'E': o = 27; break; case 'f': o = 12; break; case 'v': o = 11; break;
            case '\\': case '\'': case '"': case '?': o = e; break;
            case 'x': {
                int v = 0, k = 0;
                while (k < 2 && i < n && ((s[i] >= '0' && s[i] <= '9') || ((s[i] | 32) >= 'a' && (s[i] | 32) <= 'f'))) { v = v * 16 + (s[i] <= '9' ? s[i] - '0' : (s[i] | 32) - 'a' + 10); i++; k++; }
                if (!k) { if (!xb_c(S, X, '\\', 1) || !xb_c(S, X, 'x', 1)) return -1; continue; }
                o = (uint8_t)v; break;
            }
            case '0': case '1': case '2': case '3': case '4': case '5': case '6': case '7': {
                int v = e - '0', k = 1;
                while (k < 3 && i < n && s[i] >= '0' && s[i] <= '7') { v = v * 8 + (s[i] - '0'); i++; k++; }
                o = (uint8_t)v; break;
            }
            case 'c': case 'u': case 'U': S->why = "$'\\c \\u'"; return -1;
            default: if (!xb_c(S, X, '\\', 1)) return -1; o = e;
        }
        if (o == 0) {                    // bash: the string ends at a NUL; the rest of this $'...' is dropped
            while (i < n && s[i] != '\'') i += (s[i] == '\\' && i + 1 < n) ? 2 : 1;
            if (i >= n) { S->why = "unterminated $'"; return -1; }
            return (int)(i + 1);
        }
        if (!xb_c(S, X, o, 1)) return -1;
    }
    return (int)(i + 1);
}

// Expand s into X (no splitting yet). quoted: inside "..." (or a quoted ${..} operand); hd: heredoc body.
SBX_HD static SBX_NOINLINE int sh_xpart(SbxSh *S, ShXB *X, const uint8_t *s, uint32_t n, bool quoted, bool hd, ShCs *cs, int depth) {
    if (depth > 4 || sbx_stack_low(S->sp0, S->stack_room)) { S->why = "expansion nesting"; return -1; }
    uint32_t i = 0;
    bool dq = false;                 // inside "..." of this text
    while (i < n) {
        uint8_t c = s[i];
        bool inq = quoted || dq || hd;
        if (c == '\\') {
            if (i + 1 >= n) { if (!xb_c(S, X, '\\', inq ? 1 : 0)) return -1; i++; continue; }
            uint8_t e = s[i + 1];
            if (e == '\n') { i += 2; continue; }
            if (inq && !(e == '$' || e == '`' || e == '\\' || (e == '"' && !hd))) { if (!xb_c(S, X, '\\', 1)) return -1; i++; continue; }
            if (!xb_c(S, X, e, 1)) return -1;
            i += 2; continue;
        }
        if (c == '$') {
            if (!inq && i + 1 < n && s[i + 1] == '\'') {
                if (!xb_c(S, X, 0, 4)) return -1;
                int r = sh_ansi(S, X, s, n, i + 2); if (r < 0) return -1; i = (uint32_t)r; continue;
            }
            if (!inq && i + 1 < n && s[i + 1] == '"') { i++; continue; }      // $"..." (no translation): like "..."
            int r = sh_dollar(S, X, s, n, i, inq, cs, depth);
            if (r < 0) return -1;
            i += (uint32_t)r; continue;
        }
        if (c == '`') {
            uint32_t e = i + 1; while (e < n && s[e] != '`') { if (s[e] == '\\') e++; e++; }
            if (e >= n) { S->why = "unterminated `"; return -1; }
            if (!cs || cs->i >= cs->n) { S->why = "command substitution here"; return -1; }
            SbxArg r = cs->r[cs->i++];
            if (inq && !xb_c(S, X, 0, 4)) return -1;
            if (!sh_xval(S, X, r.p, r.n, inq)) return -1;
            i = e + 1; continue;
        }
        if (hd) { if (!xb_c(S, X, c, 1)) return -1; i++; continue; }
        if (c == '"') { dq = !dq; if (!xb_c(S, X, 0, 4)) return -1; i++; continue; }
        if (c == '\'' && !inq) {
            if (!xb_c(S, X, 0, 4)) return -1;
            uint32_t e = i + 1; while (e < n && s[e] != '\'') e++;
            if (!xb_put(S, X, s + i + 1, e - i - 1, 1)) return -1;
            i = e + 1; continue;
        }
        if (!xb_c(S, X, c, inq ? 1 : 0)) return -1;
        i++;
    }
    if (dq) { S->why = "unterminated \""; return -1; }
    return 0;
}

// Glob one field (bytes w, quote flags q: 1 = quoted). Returns matches appended (0: no glob characters or no match).
SBX_HD static SBX_NOINLINE int sh_glob(SbxSh *S, const uint8_t *w, const uint8_t *q, uint32_t n, SbxArg *args, int cap, int *na, bool *globbed) {
    SbxCtx *C = S->C;
    *globbed = false;
    bool glob = false;
    for (uint32_t k = 0; k < n && !glob; k++) {
        if (q[k] == 1) continue;
        if (w[k] == '*' || w[k] == '?') glob = true;
        else if (w[k] == '[') { for (uint32_t j = k + 1; j < n; j++) if (w[j] == ']' && q[j] != 1) { glob = true; break; } }   // bash: '[' needs a ']'
    }
    if (!glob || S->o.noglob) return 0;
    // pattern with quoted metacharacters escaped
    uint8_t *pat = (uint8_t *)sbx_alloc(C->A, 2 * n + 2);
    if (!pat) return -1;
    uint32_t np = 0;
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = w[k];
        if ((c == '*' || c == '?' || c == '[' || c == ']' || c == '\\') && q[k] == 1) pat[np++] = '\\';
        pat[np++] = c;
    }
    // a '[' without a closing ']' in its segment is literal: then bash matches nothing special -> keep simple
    // base directory: /workspace/..., /tmp/... or the cwd
    uint8_t *base = sbx_tmp(C->A, SBX_PATH_MAX); uint32_t nb = 0;
    const uint8_t *pp = pat; uint32_t npp = np;
    const char *disp = 0;
    if (np && pat[0] == '/') {
        if (np > SBX_ROOT_LEN && sbx_eq(pat, SBX_ROOT_LEN, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN) && pat[SBX_ROOT_LEN] == '/') {
            pp = pat + SBX_ROOT_LEN + 1; npp = np - SBX_ROOT_LEN - 1; disp = SBX_ROOT "/";
        } else if (np > 5 && sbx_eq(pat, 5, (const uint8_t *)"/tmp/", 5)) {
            base[0] = SBX_TMP_MARK; base[1] = 't'; base[2] = 'm'; base[3] = 'p'; nb = 4;
            pp = pat + 5; npp = np - 5; disp = "/tmp/";
        } else if (np > 5 && (sbx_eq(pat, 5, (const uint8_t *)"/usr/", 5) || sbx_eq(pat, 5, (const uint8_t *)"/bin/", 5))) {
            // the read-only system namespace (sbx_sysns.h): /usr/... and /bin/... (= /usr/bin/...)
            const bool bin = pat[1] == 'b';
            base[0] = SBX_SYS_MARK; base[1] = 'u'; base[2] = 's'; base[3] = 'r'; nb = 4;
            if (bin) { base[4] = '/'; base[5] = 'b'; base[6] = 'i'; base[7] = 'n'; nb = 8; }
            pp = pat + 5; npp = np - 5; disp = bin ? "/bin/" : "/usr/";
        } else if (S->gpu_only) return 0;          // GPU-only: nothing to match outside the system's directories
        else { S->unsup = true; S->why = "glob outside the workspace"; return -1; }
    } else {
        if (S->ncwd && S->cwd[0] == SBX_ROOTDIR_MARK) { S->unsup = true; S->why = "glob relative to /"; return -1; }
        for (uint32_t k = 0; k < S->ncwd; k++) base[nb++] = S->cwd[k];
    }
    bool dot_slash = false;
    while (npp >= 2 && pp[0] == '.' && pp[1] == '/') { pp += 2; npp -= 2; dot_slash = true; }
    bool dir_only = npp > 1 && pp[npp - 1] == '/';
    if (dir_only) npp--;
    // segments: no '.', '..', '**', empty, or a leading-dot glob (bash 5.0 lists . and .. for .*)
    int nseg = 1;
    for (uint32_t k = 0, s0 = 0; k <= npp; k++) {
        if (k < npp && pp[k] != '/') continue;
        uint32_t L = k - s0;
        const uint8_t *g = pp + s0;
        if (L == 0 || (L == 1 && g[0] == '.') || (L == 2 && g[0] == '.' && g[1] == '.')) { S->unsup = true; S->why = "glob path form"; return -1; }
        bool has = false; for (uint32_t t = 0; t < L; t++) if (g[t] == '*' || g[t] == '?' || g[t] == '[') has = true;
        if (has && g[0] == '.') {      // bash 5.0 lists . and .. for patterns that match them
            bool u2 = false;
            if (sh_pmatch(g, (int)L, (const uint8_t *)".", 1, &u2) || sh_pmatch(g, (int)L, (const uint8_t *)"..", 2, &u2)) { S->unsup = true; S->why = "glob .*"; return -1; }
        }
        for (uint32_t t = 0; t + 1 < L; t++) if (g[t] == '*' && g[t + 1] == '*') { S->unsup = true; S->why = "glob **"; return -1; }
        if (k < npp) nseg++;
        s0 = k + 1;
    }
    SbxVfs *V = C->V;
    int *idx = (int *)sbx_alloc(C->A, 4ull * (V->n_ino + 1));
    if (!idx) return -1;
    int m = 0;
    bool unsure = false;
    for (uint32_t k = 0; k < V->n_ino; k++) {
        if (!sbx_vfs_under(V, (int)k, base, nb, false)) continue;
        const SbxInode &I = V->ino[k];
        if (dir_only && !(I.flags & SBX_I_DIR)) continue;
        const uint8_t *path = V->paths + I.path_off + (nb ? nb + 1 : 0);
        uint32_t pl = I.path_len - (nb ? nb + 1 : 0);
        // segment-wise match
        uint32_t a = 0, b = 0; bool ok = true; int segs = 0;
        while (ok) {
            uint32_t ae = a; while (ae < npp && pp[ae] != '/') ae++;
            uint32_t be = b; while (be < pl && path[be] != '/') be++;
            if (be > b && path[b] == '.' && pp[a] != '.' && !(pp[a] == '\\' && a + 1 < npp && pp[a + 1] == '.')) { ok = false; break; }
            if (!sh_pmatch(pp + a, (int)(ae - a), path + b, (int)(be - b), &unsure)) { ok = false; break; }
            segs++;
            bool pe = ae >= npp, se = be >= pl;
            if (pe || se) { ok = pe && se; break; }
            a = ae + 1; b = be + 1;
        }
        if (ok && segs == nseg) idx[m++] = (int)k;
    }
    if (unsure) { S->unsup = true; S->why = "glob on multibyte names"; return -1; }
    sbx_sort(idx, m, [&](int a, int b) {
        return sbx_cmp(V->paths + V->ino[a].path_off, V->ino[a].path_len, V->paths + V->ino[b].path_off, V->ino[b].path_len) < 0;
    });
    *globbed = true;
    for (int k = 0; k < m; k++) {
        if (*na >= cap) { S->unsup = true; S->why = "too many glob matches"; return -1; }
        const SbxInode &I = V->ino[idx[k]];
        uint32_t st = nb ? nb + 1 : 0;
        uint32_t dl = disp ? sbx_strlen(disp) : (dot_slash ? 2 : 0);
        uint32_t L = dl + I.path_len - st + (dir_only ? 1 : 0);
        uint8_t *f = (uint8_t *)sbx_alloc(C->A, L + 1);
        if (!f) return -1;
        uint32_t o = 0;
        if (disp) { for (uint32_t t = 0; t < dl; t++) f[o++] = (uint8_t)disp[t]; }
        else if (dot_slash) { f[o++] = '.'; f[o++] = '/'; }
        for (uint32_t t = st; t < I.path_len; t++) f[o++] = V->paths[I.path_off + t];
        if (dir_only) f[o++] = '/';
        args[(*na)++] = SbxArg{f, o};
    }
    return m;
}

enum { EX_FIELDS = 0, EX_STR, EX_PAT, EX_HD, EX_RE };   // EX_RE: [[ =~ ]] regex (quoted ERE specials escaped)

// Expand one word. EX_FIELDS: split + glob into 0..n fields; EX_STR: one string (assignments, case subject,
// [[ ]] operands, here-strings); EX_PAT: one pattern (quoted metacharacters escaped); EX_HD: a heredoc body.
// Returns 0, or -1 (S->why set: decline).
SBX_HD static SBX_NOINLINE int sh_xword(SbxSh *S, const uint8_t *s, uint32_t n, int mode, ShCs *cs, SbxArg *out, int cap, int *nout) {
    ShXB X; X.b = X.q = 0; X.n = X.cap = 0; X.at_empty = false;
    uint32_t i0 = 0;
    // tilde: ~ and ~/... at the start (assignment values: also handled by the caller)
    if (mode != EX_HD && n >= 1 && s[0] == '~' && (n == 1 || s[1] == '/' || (mode == EX_STR && s[1] == ':'))) {
        const ShVar *h = sh_getvar(S, (const uint8_t *)"HOME", 4);
        if (!h) { S->why = "~ without HOME"; return -1; }
        if (!xb_put(S, &X, h->val, h->vlen, 1)) return -1;
        i0 = 1;
    } else if (mode != EX_HD && n >= 2 && s[0] == '~' && sh_isname0(s[1])) { S->why = "~user"; return -1; }
    if (sh_xpart(S, &X, s + i0, n - i0, false, mode == EX_HD, cs, 0) < 0) return -1;
    if (mode != EX_FIELDS) {
        uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, 2ull * X.n + 1);
        if (!b) { S->why = "out of memory"; return -1; }
        uint32_t o = 0;
        for (uint32_t k = 0; k < X.n; k++) {
            uint8_t c = X.b[k], q = X.q[k];
            if (q == 4) continue;
            if (q == 3) { b[o++] = ' '; continue; }
            if (mode == EX_PAT && q == 1 && (c == '*' || c == '?' || c == '[' || c == ']' || c == '\\')) b[o++] = '\\';
            if (mode == EX_RE && q == 1 && (c == '.' || c == '[' || c == ']' || c == '(' || c == ')' || c == '*' || c == '+' || c == '?' ||
                                            c == '{' || c == '}' || c == '|' || c == '^' || c == '$' || c == '\\')) b[o++] = '\\';
            b[o++] = c;
        }
        if (*nout >= cap) { S->why = "too many words"; return -1; }
        out[(*nout)++] = SbxArg{b, o};
        return 0;
    }
    // IFS field splitting of q == 2 bytes, "$@" breaks (q 3); then globbing per field
    uint32_t ni; const uint8_t *ifs = sh_ifs(S, &ni);
    uint8_t *fb = (uint8_t *)sbx_alloc(S->C->A, X.n + 1), *fq = (uint8_t *)sbx_alloc(S->C->A, X.n + 1);
    if (!fb || !fq) { S->why = "out of memory"; return -1; }
    uint32_t fl = 0; bool have = false;
    auto is_ifs = [&](uint8_t c) { for (uint32_t t = 0; t < ni; t++) if (ifs[t] == c) return true; return false; };
    auto is_ws = [&](uint8_t c) { return c == ' ' || c == '\t' || c == '\n'; };
    auto emit = [&]() -> bool {
        bool globbed = false;
        int g = sh_glob(S, fb, fq, fl, out, cap, nout, &globbed);
        if (g < 0) return false;
        if (!globbed || (g == 0 && !S->o.nullglob)) {
            if (globbed && g == 0) { /* no match: the word itself */ }
            if (*nout >= cap) { S->why = "too many words"; return false; }
            uint8_t *f = (uint8_t *)sbx_alloc(S->C->A, fl + 1);
            if (!f) return false;
            for (uint32_t t = 0; t < fl; t++) f[t] = fb[t];
            out[(*nout)++] = SbxArg{f, fl};
        }
        fl = 0; have = false;
        return true;
    };
    uint32_t k = 0;
    while (k < X.n) {
        uint8_t c = X.b[k], q = X.q[k];
        if (q == 4) { have = true; k++; continue; }
        if (q == 3) { if (!emit()) return -1; have = true; k++; continue; }     // "$@": the next field exists
        if (q == 2 && ni && is_ifs(c)) {
            uint32_t e = k;
            while (e < X.n && X.q[e] == 2 && is_ifs(X.b[e]) && is_ws(X.b[e])) e++;
            bool nonws = e < X.n && X.q[e] == 2 && is_ifs(X.b[e]) && !is_ws(X.b[e]);
            if (nonws) { e++; while (e < X.n && X.q[e] == 2 && is_ifs(X.b[e]) && is_ws(X.b[e])) e++; }
            if (fl || have || nonws) { if (!emit()) return -1; }
            k = e;
            continue;
        }
        fb[fl] = c; fq[fl] = q; fl++; have = true; k++;
    }
    if (fl || have) {
        bool only_marks = true;
        for (uint32_t t = 0; t < X.n; t++) if (X.q[t] != 4) only_marks = false;
        if (!(X.at_empty && fl == 0 && only_marks) && !emit()) return -1;
    }
    return 0;
}

// ------------------------------------------------------------------ arithmetic (bash $(( )), (( )), let)
// intmax_t arithmetic with C semantics; any error (division by 0, bad number, syntax) declines instead of
// reproducing bash's message.
struct ShAr { SbxSh *S; const uint8_t *s; uint32_t n, i; int depth, vdepth; bool noeval, err; };
SBX_HD static inline void ar_ws(ShAr *A) { while (A->i < A->n && (A->s[A->i] == ' ' || A->s[A->i] == '\t' || A->s[A->i] == '\n')) A->i++; }
SBX_HD static inline bool ar_is(ShAr *A, const char *op) {
    ar_ws(A);
    uint32_t k = 0; while (op[k]) { if (A->i + k >= A->n || A->s[A->i + k] != (uint8_t)op[k]) return false; k++; }
    return true;
}
SBX_HD static inline void ar_fail(ShAr *A, const char *why) { if (!A->err) { A->err = true; if (!A->S->why) A->S->why = why; } }
SBX_HD static int64_t ar_assign(ShAr *A);
SBX_HD static int sh_arith(SbxSh *S, const uint8_t *s, uint32_t n, int64_t *out, int depth);

// Parse an integer constant (bash rules). false: not a valid number.
SBX_HD static inline bool ar_number(const uint8_t *s, uint32_t n, int64_t *v) {
    if (!n) return false;
    uint64_t x = 0; uint32_t i = 0; int base = 10;
    if (n > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { base = 16; i = 2; }
    else if (n > 1 && s[0] == '0') { base = 8; i = 1; }
    else {
        uint32_t h = 0; while (h < n && s[h] >= '0' && s[h] <= '9') h++;
        if (h < n && s[h] == '#' && h > 0) {
            base = 0; for (uint32_t k = 0; k < h; k++) base = base * 10 + (s[k] - '0');
            if (base < 2 || base > 64) return false;
            i = h + 1;
            if (i >= n) return false;
        }
    }
    for (; i < n; i++) {
        uint8_t c = s[i]; int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'Z') d = base <= 36 ? c - 'A' + 10 : c - 'A' + 36;
        else if (c == '@') d = 62; else if (c == '_') d = 63;
        else return false;
        if (d >= base) return false;
        x = x * (uint64_t)base + (uint64_t)d;
    }
    *v = (int64_t)x;
    return true;
}

SBX_HD static SBX_NOINLINE bool ar_store(ShAr *A, const uint8_t *nm, uint32_t nn, int64_t v) {
    if (A->noeval) return true;
    uint8_t t[24]; uint32_t k; sh_utoa(v, t, &k);
    const ShVar *x = sh_getvar(A->S, nm, nn);
    if (x && (x->flags & SHV_ANY_ARR)) { ar_fail(A, "arithmetic on an array"); return false; }
    if (!sh_setvar(A->S, nm, nn, t, k)) { ar_fail(A, "shell heap"); return false; }
    return true;
}
SBX_HD static SBX_NOINLINE int64_t ar_varval(ShAr *A, const uint8_t *nm, uint32_t nn) {
    const ShVar *x = sh_getvar(A->S, nm, nn);
    if (!x) {
        if (sh_unmodeled(nm, nn) || sbx_eqs(nm, nn, "LINENO")) { ar_fail(A, "bash variable not modeled"); return 0; }
        if (A->S->o.u) { ar_fail(A, "set -u: unbound variable"); return 0; }
        return 0;
    }
    if (x->flags & SHV_ASSOC) { SbxArg e; if (!sh_assoc_get(x->val, x->vlen, (const uint8_t *)"", 0, &e)) return 0; int64_t v; if (sh_arith(A->S, e.p, e.n, &v, A->vdepth + 1) < 0) { A->err = true; return 0; } return v; }
    if (x->flags & SHV_ARRAY) { SbxArg e; if (!sh_arr_get(x->val, x->vlen, 0, &e)) return 0; int64_t v; if (sh_arith(A->S, e.p, e.n, &v, A->vdepth + 1) < 0) { A->err = true; return 0; } return v; }
    if (x->vlen == 0) return 0;
    int64_t v;
    if (sh_arith(A->S, x->val, x->vlen, &v, A->vdepth + 1) < 0) { A->err = true; return 0; }
    return v;
}
// NAME[EXPR] in arithmetic, read only (an assignment to an element declines)
SBX_HD static SBX_NOINLINE int64_t ar_elem(ShAr *A, const uint8_t *nm, uint32_t nn) {
    uint32_t b = A->i + 1, k = b; int dep = 0;
    for (; k < A->n; k++) { if (A->s[k] == '[') dep++; else if (A->s[k] == ']') { if (!dep) break; dep--; } }
    if (k >= A->n) { ar_fail(A, "arithmetic syntax"); return 0; }
    A->i = k + 1;
    ar_ws(A);
    if (A->i < A->n) {
        uint8_t c = A->s[A->i], d = A->i + 1 < A->n ? A->s[A->i + 1] : 0;
        if ((c == '=' && d != '=') || ((c == '+' || c == '-') && d == c) ||
            ((c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '&' || c == '|' || c == '^') && d == '=') ||
            ((c == '<' || c == '>') && d == c && A->i + 2 < A->n && A->s[A->i + 2] == '=')) { ar_fail(A, "arithmetic: array element assignment"); return 0; }
    }
    if (A->noeval) return 0;
    const ShVar *x = sh_getvar(A->S, nm, nn);
    if (!x) { if (A->S->o.u) { ar_fail(A, "set -u: unbound variable"); return 0; } return 0; }
    SbxArg e;
    if (x->flags & SHV_ASSOC) {
        if (!sh_assoc_get(x->val, x->vlen, A->s + b, k - b, &e)) return 0;
    } else {
        int64_t ix;
        if (sh_arith(A->S, A->s + b, k - b, &ix, A->vdepth + 1) < 0) { A->err = true; return 0; }
        if (x->flags & SHV_ARRAY) {
            if (ix < 0) { long L = sh_arr_len(x->val, x->vlen); ix += L; if (ix < 0) { ar_fail(A, "bad array subscript"); return 0; } }
            if (!sh_arr_get(x->val, x->vlen, ix, &e)) return 0;
        } else { if (ix != 0 && ix != -1) return 0; e = SbxArg{x->val, x->vlen}; }
    }
    if (!e.n) return 0;
    int64_t v;
    if (sh_arith(A->S, e.p, e.n, &v, A->vdepth + 1) < 0) { A->err = true; return 0; }
    return v;
}
SBX_HD static SBX_NOINLINE int64_t ar_primary(ShAr *A) {
    ar_ws(A);
    if (A->i >= A->n) { ar_fail(A, "arithmetic syntax"); return 0; }
    uint8_t c = A->s[A->i];
    if (c == '(') {
        A->i++;
        int64_t v = ar_assign(A);
        while (!A->err && ar_is(A, ",")) { A->i++; v = ar_assign(A); }
        if (!ar_is(A, ")")) { ar_fail(A, "arithmetic syntax"); return 0; }
        A->i++;
        return v;
    }
    if (c >= '0' && c <= '9') {
        uint32_t e = A->i; while (e < A->n && (sh_isname(A->s[e]) || A->s[e] == '#' || A->s[e] == '@')) e++;
        int64_t v;
        if (!ar_number(A->s + A->i, e - A->i, &v)) { ar_fail(A, "arithmetic: bad number"); return 0; }
        A->i = e;
        return v;
    }
    if (sh_isname0(c)) {
        uint32_t e = A->i; while (e < A->n && sh_isname(A->s[e])) e++;
        const uint8_t *nm = A->s + A->i; uint32_t nn = e - A->i;
        A->i = e;
        ar_ws(A);
        if (A->i < A->n && A->s[A->i] == '[') return ar_elem(A, nm, nn);   // a[i] (read only)
        if (ar_is(A, "++") || ar_is(A, "--")) {
            bool inc = A->s[A->i] == '+'; A->i += 2;
            int64_t v = ar_varval(A, nm, nn);
            ar_store(A, nm, nn, inc ? (int64_t)((uint64_t)v + 1) : (int64_t)((uint64_t)v - 1));
            return v;
        }
        return ar_varval(A, nm, nn);
    }
    ar_fail(A, "arithmetic syntax");
    return 0;
}
SBX_HD static SBX_NOINLINE int64_t ar_unary(ShAr *A) {
    if (++A->depth > 40 || sbx_stack_low(A->S->sp0, A->S->stack_room)) { ar_fail(A, "arithmetic nesting"); return 0; }
    int64_t r;
    ar_ws(A);
    if (ar_is(A, "++") || ar_is(A, "--")) {
        bool inc = A->s[A->i] == '+'; A->i += 2; ar_ws(A);
        uint32_t e = A->i; while (e < A->n && sh_isname(A->s[e])) e++;
        if (e == A->i || !sh_isname0(A->s[A->i])) { ar_fail(A, "arithmetic: ++ needs a variable"); A->depth--; return 0; }
        const uint8_t *nm = A->s + A->i; uint32_t nn = e - A->i; A->i = e;
        int64_t v = ar_varval(A, nm, nn);
        v = inc ? (int64_t)((uint64_t)v + 1) : (int64_t)((uint64_t)v - 1);
        ar_store(A, nm, nn, v);
        r = v;
    } else if (A->i < A->n && (A->s[A->i] == '-' || A->s[A->i] == '+' || A->s[A->i] == '!' || A->s[A->i] == '~')) {
        uint8_t op = A->s[A->i++];
        int64_t v = ar_unary(A);
        r = op == '-' ? (int64_t)(0 - (uint64_t)v) : op == '+' ? v : op == '!' ? (int64_t)(v == 0) : ~v;
    } else r = ar_primary(A);
    A->depth--;
    return r;
}
SBX_HD static inline int ar_binop(ShAr *A, int *len) {
    ar_ws(A);
    if (A->i >= A->n) return 0;
    const uint8_t *s = A->s + A->i; uint32_t m = A->n - A->i;
    uint8_t c = s[0], d = m > 1 ? s[1] : 0, e = m > 2 ? s[2] : 0;
    *len = 2;
    if (c == '|' && d == '|') return 1;
    if (c == '&' && d == '&') return 2;
    if (c == '=' && d == '=') return 6;
    if (c == '!' && d == '=') return 6;
    if (c == '<' && d == '=') return 7;
    if (c == '>' && d == '=') return 7;
    if (c == '<' && d == '<') return e == '=' ? 0 : 8;
    if (c == '>' && d == '>') return e == '=' ? 0 : 8;
    if (c == '*' && d == '*') return e == '=' ? 0 : 11;
    *len = 1;
    if (d == '=') return 0;                     // compound assignment: not a binary operator here
    if (c == '|') return 3;
    if (c == '^') return 4;
    if (c == '&') return 5;
    if (c == '<' || c == '>') return 7;
    if (c == '+' || c == '-') return (d == c) ? 0 : 9;
    if (c == '*' || c == '/' || c == '%') return 10;
    return 0;
}
SBX_HD static SBX_NOINLINE int64_t ar_bin(ShAr *A, int minp) {
    if (++A->depth > 40) { ar_fail(A, "arithmetic nesting"); return 0; }
    int64_t l = ar_unary(A);
    for (;;) {
        if (A->err) break;
        int len; int p = ar_binop(A, &len);
        if (!p || p < minp) break;
        uint8_t c = A->s[A->i], d = A->s[A->i + (len > 1 ? 1 : 0)];
        A->i += len;
        if (p == 1 || p == 2) {         // short circuit
            bool save = A->noeval;
            if ((p == 2 && !l) || (p == 1 && l)) A->noeval = true;
            int64_t r = ar_bin(A, p + 1);
            A->noeval = save;
            l = p == 2 ? (l && r) : (l || r);
            continue;
        }
        int64_t r = ar_bin(A, p == 11 ? p : p + 1);
        if (A->err) break;
        uint64_t ul = (uint64_t)l, ur = (uint64_t)r;
        switch (p) {
            case 3: l = l | r; break;
            case 4: l = l ^ r; break;
            case 5: l = l & r; break;
            case 6: l = c == '=' ? l == r : l != r; break;
            case 7: if (len == 2) l = c == '<' ? l <= r : l >= r; else l = c == '<' ? l < r : l > r; break;
            case 8: if (r < 0 || r > 63) { ar_fail(A, "arithmetic: shift count"); break; } l = c == '<' ? (int64_t)(ul << r) : (l >> r); break;
            case 9: l = c == '+' ? (int64_t)(ul + ur) : (int64_t)(ul - ur); break;
            case 10:
                if (c == '*') { l = (int64_t)(ul * ur); break; }
                if (r == 0) { if (!A->noeval) ar_fail(A, "arithmetic: division by 0"); l = 0; break; }
                if (r == -1 && l == INT64_MIN) { ar_fail(A, "arithmetic overflow"); break; }
                l = c == '/' ? l / r : l % r; break;
            case 11: {
                if (r < 0) { ar_fail(A, "arithmetic: negative exponent"); break; }
                uint64_t res = 1, b = ul; int64_t k = r;
                while (k > 0) { if (k & 1) res *= b; b *= b; k >>= 1; }
                l = (int64_t)res; break;
            }
        }
        (void)d;
    }
    A->depth--;
    return l;
}
SBX_HD static SBX_NOINLINE int64_t ar_assign(ShAr *A) {
    if (++A->depth > 40) { ar_fail(A, "arithmetic nesting"); return 0; }
    ar_ws(A);
    // NAME op= expr
    uint32_t save = A->i;
    if (A->i < A->n && sh_isname0(A->s[A->i])) {
        uint32_t e = A->i; while (e < A->n && sh_isname(A->s[e])) e++;
        uint32_t k = e; while (k < A->n && (A->s[k] == ' ' || A->s[k] == '\t')) k++;
        const uint8_t *s = A->s; uint32_t n = A->n;
        int op = 0, ol = 0;      // op: '=' or the operator char(s)
        if (k < n && s[k] == '=' && !(k + 1 < n && s[k + 1] == '=')) { op = '='; ol = 1; }
        else if (k + 1 < n && s[k + 1] == '=' && (s[k] == '+' || s[k] == '-' || s[k] == '*' || s[k] == '/' || s[k] == '%' || s[k] == '&' || s[k] == '^' || s[k] == '|')) { op = s[k]; ol = 2; }
        else if (k + 2 < n && s[k + 2] == '=' && ((s[k] == '<' && s[k + 1] == '<') || (s[k] == '>' && s[k + 1] == '>'))) { op = s[k] == '<' ? 'L' : 'R'; ol = 3; }
        if (op) {
            const uint8_t *nm = s + A->i; uint32_t nn = e - A->i;
            A->i = k + ol;
            int64_t r = ar_assign(A);
            if (A->err) { A->depth--; return 0; }
            int64_t v = r;
            if (op != '=') {
                int64_t l = ar_varval(A, nm, nn);
                uint64_t ul = (uint64_t)l, ur = (uint64_t)r;
                switch (op) {
                    case '+': v = (int64_t)(ul + ur); break; case '-': v = (int64_t)(ul - ur); break; case '*': v = (int64_t)(ul * ur); break;
                    case '/': case '%': if (r == 0 || (r == -1 && l == INT64_MIN)) { ar_fail(A, "arithmetic: division by 0"); A->depth--; return 0; } v = op == '/' ? l / r : l % r; break;
                    case '&': v = l & r; break; case '^': v = l ^ r; break; case '|': v = l | r; break;
                    case 'L': case 'R': if (r < 0 || r > 63) { ar_fail(A, "arithmetic: shift count"); A->depth--; return 0; } v = op == 'L' ? (int64_t)(ul << r) : l >> r; break;
                }
            }
            ar_store(A, nm, nn, v);
            A->depth--;
            return v;
        }
    }
    A->i = save;
    int64_t c = ar_bin(A, 1);
    if (!A->err && ar_is(A, "?")) {
        A->i++;
        bool sv = A->noeval;
        if (!c) A->noeval = true;
        int64_t a = ar_assign(A);
        A->noeval = sv;
        if (!ar_is(A, ":")) { ar_fail(A, "arithmetic syntax"); A->depth--; return 0; }
        A->i++;
        if (c) A->noeval = true;
        int64_t b = ar_assign(A);
        A->noeval = sv;
        c = c ? a : b;
    }
    A->depth--;
    return c;
}
// Arithmetic text that still holds $name / ${...} (array subscripts, ${x:o:l} operands): bash expands those first
SBX_HD static SBX_NOINLINE int sh_arith_expand(SbxSh *S, const uint8_t *s, uint32_t n, const uint8_t **o, uint32_t *on) {
    for (uint32_t k = 0; k + 1 < n; k++) if ((s[k] == '$' && s[k + 1] == '(') || s[k] == '`') { S->why = "command substitution in arithmetic"; return -1; }
    ShXB X; X.b = X.q = 0; X.n = X.cap = 0; X.at_empty = false;
    if (sh_xpart(S, &X, s, n, true, false, 0, 0) < 0) return -1;
    uint8_t *b = (uint8_t *)sbx_alloc(S->C->A, X.n + 1); uint32_t m = 0;
    if (!b) { S->why = "out of memory"; return -1; }
    for (uint32_t k = 0; k < X.n; k++) if (X.q[k] < 3) b[m++] = X.b[k];
    for (uint32_t k = 0; k < m; k++) if (b[k] == '$') { S->why = "arithmetic syntax"; return -1; }
    *o = b; *on = m;
    return 0;
}
SBX_HD static SBX_NOINLINE int sh_arith(SbxSh *S, const uint8_t *s, uint32_t n, int64_t *out, int depth) {
    if (depth > 4 || sbx_stack_low(S->sp0, S->stack_room)) { S->why = "arithmetic recursion"; return -1; }
    for (uint32_t k = 0; k < n; k++) if (s[k] == '$' || s[k] == '`') { if (sh_arith_expand(S, s, n, &s, &n) < 0) return -1; break; }
    ShAr A; A.S = S; A.s = s; A.n = n; A.i = 0; A.depth = 0; A.vdepth = depth; A.noeval = false; A.err = false;
    ar_ws(&A);
    if (A.i >= n) { *out = 0; return 0; }
    int64_t v = ar_assign(&A);
    while (!A.err && ar_is(&A, ",")) { A.i++; v = ar_assign(&A); }
    ar_ws(&A);
    if (A.err || A.i != n) { if (!S->why) S->why = "arithmetic syntax"; return -1; }
    *out = v;
    return 0;
}

// ------------------------------------------------------------------ [[ ]]
struct ShCond { SbxSh *S; const ShWord *w; int n, i; ShCs *cs; bool err, noeval, xneg; int depth; };   // xneg: set -x shows "! "
SBX_HD static inline bool cd_op(ShCond *K, const char *op) { return K->i < K->n && (K->w[K->i].f & W_OP) && sbx_eqs(K->w[K->i].p, K->w[K->i].n, op); }
SBX_HD static inline bool cd_word(ShCond *K, int k, int mode, SbxArg *out) {
    int na = 0;
    if (K->noeval) { out->p = (const uint8_t *)""; out->n = 0; return true; }
    if (sh_xword(K->S, K->w[k].p, K->w[k].n, mode, &K->cs[k], out, 1, &na) < 0 || na != 1) { K->err = true; return false; }
    return true;
}
SBX_HD static SBX_NOINLINE bool sh_file_test(SbxSh *S, uint8_t c, const SbxArg &a, bool *res) {
    uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    if (a.n == 0) { *res = false; return true; }
    int pr = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
    if (pr < 0) { if (sbx_eqs(a.p, a.n, "/dev/null")) { *res = c == 'e' || c == 'r' || c == 'w' || c == 'c'; return c == 'e' || c == 'r' || c == 'w' || c == 'f' || c == 'd' || c == 's' || c == 'c'; } if (S->gpu_only) { bool root = a.n && a.p[0] == '/'; for (uint32_t k = 0; k < a.n && root; k++) if (a.p[k] != '/') root = false; *res = root && (c == 'e' || c == 'a' || c == 'd' || c == 'r' || c == 'x' || c == 's'); return true; }   // GPU-only: nothing else exists
        S->why = "test on a path outside the workspace"; return false; }
    int idx = pr == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)pr);
    bool ex = idx != -1, dir = idx == -2 || (idx >= 0 && (S->C->V->ino[idx].flags & SBX_I_DIR));
    switch (c) {
        case 'e': case 'a': *res = ex; return true;
        case 'r': case 'w': *res = ex; return true;
        case 'f': *res = ex && !dir; return true;
        case 'd': *res = dir; return true;
        case 's': *res = ex && (dir || S->C->V->ino[idx].size > 0); return true;
        case 'x': *res = dir || (idx >= 0 && (S->C->V->ino[idx].mode & 0111)); return true;
        case 'L': case 'h': case 'p': case 'S': case 'b': case 'c': *res = false; return true;
    }
    S->why = "test operator";
    return false;
}
SBX_HD static bool cd_or(ShCond *K);
SBX_HD SBX_EXT SBX_NOINLINE int sh_regex_match(SbxSh *S, const SbxArg &s, const SbxArg &re);   // sbx_tools2.h: [[ =~ ]]
SBX_HD SBX_EXT SBX_NOINLINE void sh_xt_cond(SbxSh *S, const SbxArg *a, const uint8_t *op, uint32_t nop, const SbxArg *b, bool neg);   // sbx_tools2b.h: set -x
SBX_HD static SBX_NOINLINE bool cd_prim(ShCond *K) {
    if (++K->depth > 12 || K->i >= K->n || sbx_stack_low(K->S->sp0, K->S->stack_room)) { if (K->depth > 12 || K->i < K->n) K->S->why = "[[ ]] nesting"; K->err = true; return false; }
    bool r = false;
    if (cd_op(K, "(")) {
        K->i++;
        bool sv = K->xneg; K->xneg = false;          // bash's trace: no "! " for the primaries in ! ( ... )
        r = cd_or(K);
        K->xneg = sv;
        if (!cd_op(K, ")")) { K->err = true; return false; }
        K->i++;
    } else if (!(K->w[K->i].f & W_OP) && sbx_eqs(K->w[K->i].p, K->w[K->i].n, "!")) {
        K->i++; bool sv = K->xneg; K->xneg = true; r = !cd_prim(K); K->xneg = sv;
    } else {
        const ShWord &w = K->w[K->i];
        bool unary = !(w.f & W_OP) && w.n == 2 && w.p[0] == '-' && K->i + 1 < K->n &&
                     !(K->i + 2 < K->n && !(K->w[K->i + 2].f & W_OP) && (K->w[K->i + 2].p[0] == '=' || K->w[K->i + 2].p[0] == '!' || K->w[K->i + 2].p[0] == '-'));
        if (unary && !(K->w[K->i + 1].f & W_OP)) {
            uint8_t c = w.p[1];
            SbxArg a;
            if (!cd_word(K, K->i + 1, EX_STR, &a)) return false;
            if (c == 'z') r = a.n == 0;
            else if (c == 'n') r = a.n != 0;
            else if (c == 't' && !K->noeval) { long fd; if (!sh_num(a, &fd)) { K->S->why = "[[ -t ]] of a non-number"; K->err = true; return false; } r = false; }
            else if (c == 't') r = false;
            else if (c == 'v' && a.n && sh_isname0(a.p[0])) { bool ok = true; for (uint32_t z = 0; z < a.n; z++) if (!sh_isname(a.p[z])) ok = false; if (!ok) { K->S->why = "[[ -v ]] form"; K->err = true; return false; } r = sh_getvar(K->S, a.p, a.n) != 0; }
            else if (c == 'v' || c == 'o' || c == 't' || c == 'R' || c == 'N' || c == 'O' || c == 'G' || c == 'u' || c == 'g' || c == 'k') { K->S->why = "[[ -v/-o/-t ]]"; K->err = true; return false; }
            else if (!K->noeval && !sh_file_test(K->S, c, a, &r)) { K->err = true; return false; }
            if (K->S->o.x && !K->noeval) sh_xt_cond(K->S, 0, w.p, w.n, &a, K->xneg);
            K->i += 2;
        } else {
            SbxArg a;
            if (w.f & W_OP) { K->err = true; return false; }
            int li = K->i++;
            if (K->i < K->n && !(K->w[K->i].f & W_OP && (cd_op(K, "&&") || cd_op(K, "||") || cd_op(K, ")")))) {
                const ShWord &op = K->w[K->i];
                bool isop = op.f & W_OP;
                if (K->i + 1 >= K->n) { K->err = true; return false; }
                int ri = K->i + 1;
                if (!cd_word(K, li, EX_STR, &a)) return false;
                if (isop && (sbx_eqs(op.p, op.n, "<") || sbx_eqs(op.p, op.n, ">"))) {
                    SbxArg b; if (!cd_word(K, ri, EX_STR, &b)) return false;
                    int c = sbx_cmp(a.p, a.n, b.p, b.n);
                    r = op.p[0] == '<' ? c < 0 : c > 0;
                } else if (!isop && (sbx_eqs(op.p, op.n, "==") || sbx_eqs(op.p, op.n, "=") || sbx_eqs(op.p, op.n, "!="))) {
                    SbxArg b; if (!cd_word(K, ri, EX_PAT, &b)) return false;
                    bool unsure = false;
                    r = sh_pmatch(b.p, (int)b.n, a.p, (int)a.n, &unsure);
                    if (unsure) { K->S->why = "pattern on multibyte text"; K->err = true; return false; }
                    if (op.p[0] == '!') r = !r;
                } else if (!isop && op.n == 3 && op.p[0] == '-') {
                    SbxArg b; if (!cd_word(K, ri, EX_STR, &b)) return false;
                    int64_t x, y;
                    if (K->noeval) x = y = 0;
                    else if (sh_arith(K->S, a.p, a.n, &x, 0) < 0 || sh_arith(K->S, b.p, b.n, &y, 0) < 0) { K->err = true; return false; }
                    if (sbx_eqs(op.p, op.n, "-eq")) r = x == y; else if (sbx_eqs(op.p, op.n, "-ne")) r = x != y;
                    else if (sbx_eqs(op.p, op.n, "-lt")) r = x < y; else if (sbx_eqs(op.p, op.n, "-le")) r = x <= y;
                    else if (sbx_eqs(op.p, op.n, "-gt")) r = x > y; else if (sbx_eqs(op.p, op.n, "-ge")) r = x >= y;
                    else { K->S->why = "[[ operator ]]"; K->err = true; return false; }
                } else if (!isop && sbx_eqs(op.p, op.n, "=~")) {
                    SbxArg b; if (!cd_word(K, ri, EX_RE, &b)) return false;
                    if (!K->noeval) {
                        int m = sh_regex_match(K->S, a, b);
                        if (m < 0 || m == 2) { if (!K->S->why) K->S->why = "[[ =~ ]] regex"; K->err = true; return false; }
                        r = m == 0;
                    }
                } else { K->S->why = "[[ operator ]]"; K->err = true; return false; }
                if (K->S->o.x && !K->noeval) {
                    SbxArg b2; bool pat = !isop && (op.p[0] == '=' || op.p[0] == '!') && !sbx_eqs(op.p, op.n, "=~");
                    if (!cd_word(K, ri, pat ? EX_PAT : EX_STR, &b2)) return false;
                    sh_xt_cond(K->S, &a, op.p, op.n, &b2, K->xneg);
                }
                K->i = ri + 1;
            } else {
                if (!cd_word(K, li, EX_STR, &a)) return false;
                if (K->S->o.x) { K->S->why = "set -x of [[ WORD ]]"; K->err = true; return false; }
                r = a.n != 0;
            }
        }
    }
    K->depth--;
    return r;
}
SBX_HD static SBX_NOINLINE bool cd_and(ShCond *K) {
    bool r = cd_prim(K);
    while (!K->err && cd_op(K, "&&")) { K->i++; bool sv = K->noeval; if (!r) K->noeval = true; bool b = cd_prim(K); K->noeval = sv; r = r && b; }
    return r;
}
SBX_HD static SBX_NOINLINE bool cd_or(ShCond *K) {
    bool r = cd_and(K);
    while (!K->err && cd_op(K, "||")) { K->i++; bool sv = K->noeval; if (r) K->noeval = true; bool b = cd_and(K); K->noeval = sv; r = r || b; }
    return r;
}
