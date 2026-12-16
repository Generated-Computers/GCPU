// sbx_sed.h - GNU sed 4.7 on the GPU workspace (host- and device-compilable). Included by sbx_tools2.h.
//
// Options: -n -e -f -E -r -s -i[SUF] -z -u -l N, --quiet --silent --expression= --file= --regexp-extended
// --separate --in-place[=SUF] --null-data --line-length= --unbuffered --. Addresses: N, $, /re/ \cREc (I flag),
// first~step, 0,/re/, addr,+N, addr,~N, !. Commands: { } = a i c d D g G h H l n N p P q Q r R s t T b : w W x y z
// F #. s flags: g p N i I w FILE; replacement & \1..\9 \n \t \L \U \l \u \E. Regexes are POSIX (leftmost-
// longest, '.' matches a newline of the pattern space); submatches come from a backtracking walk of the
// Pike program pinned to the POSIX match span (sbx_re.h RI_SAVE).
// Declined: e, the M flag, back-references inside a regex, w to a path outside the workspace, parse errors
// (GNU's "char N" messages are not modeled), output order details past 4 KiB of buffered stdout.
#pragma once

#define SD_MAXCMD 256
#define SD_MAXW 8

struct SdBuf { uint8_t *p; uint32_t n, cap; };
struct SdAddr { uint8_t kind; long a, b; SbxRe *re; };   // kind: 0 none, 1 line, 2 $, 3 re, 4 first~step, 5 +N, 6 ~N, 7 line 0
struct SdCmd {
    SdAddr a1, a2; bool neg; uint8_t op;
    bool in_range; long rend;            // active range (rend: last line of a numeric / +N end)
    SbxRe *re; const uint8_t *rep; uint32_t nrep; bool g, p, icase; long nth; int wf;   // s (wf: w file index or -1)
    const uint8_t *txt; uint32_t ntxt;   // a i c text (with its final newline) / r R w W file name / label
    int jump;                            // b t T: command index; {: index of its }
    long num;                            // q Q exit code, l width (-1: default)
    uint8_t *ymap;                       // y
};
struct SdW { const uint8_t *name; uint32_t nn; SdBuf b; int kind; };   // kind: 0 file, 1 stdout, 2 stderr
struct SdRpos { const uint8_t *name; uint32_t nn; uint32_t pos; };
struct SdState {
    SdCmd cmd[SD_MAXCMD]; int nc;
    SdW w[SD_MAXW]; int nw;
    SdRpos rp[SD_MAXW]; int nrp;
    SdBuf ps, hs, out, app, tmp, cvis, cstk;
    SbxRe *last_re;
    bool quiet, ext, sep, inplace, zero; long lwidth;
    const uint8_t *suffix; uint32_t nsuffix;
    uint8_t delim;
    const char *perr; uint32_t perr_at;          // a compile error GNU sed reports (char perr_at of the joined script)
    uint32_t estart[8]; int ne; bool efile;      // where each -e expression starts; a -f script (not emulated)
    bool miss_nl;                        // the last write to stdout lacked its delimiter
    int32_t *caps;                       // 20 capture slots
};

SBX_HD static inline bool sd_grow(SbxSh *S, SdBuf *b, uint64_t need) {
    if (need <= b->cap) return true;
    if (need > (64u << 20)) { S->why = "sed: buffer too large"; return false; }
    uint64_t c = b->cap ? b->cap : 256; while (c < need) c *= 2;
    uint8_t *p = (uint8_t *)sbx_alloc(S->C->A, c);
    if (!p) { S->why = "sed: out of memory"; return false; }
    for (uint32_t k = 0; k < b->n; k++) p[k] = b->p[k];
    b->p = p; b->cap = (uint32_t)c;
    return true;
}
SBX_HD static inline bool sd_put(SbxSh *S, SdBuf *b, const uint8_t *s, uint32_t n) {
    if (!sd_grow(S, b, (uint64_t)b->n + n)) return false;
    for (uint32_t k = 0; k < n; k++) b->p[b->n + k] = s[k];
    b->n += n;
    return true;
}
SBX_HD static inline bool sd_c(SbxSh *S, SdBuf *b, uint8_t c) { return sd_put(S, b, &c, 1); }

// Convert a sed regex: \n -> newline, \t -> tab (also inside brackets, like GNU's match_slash / convert),
// \DELIM -> DELIM. false: a back-reference (\1..\9) inside the regex.
SBX_HD static inline bool sd_re_text(const uint8_t *p, uint32_t n, uint8_t d, uint8_t *o, uint32_t *on) {
    uint32_t k = 0, m = 0;
    while (k < n) {
        if (p[k] == '\\' && k + 1 < n) {
            uint8_t e = p[k + 1];
            if (e == d && d != '\n') { o[m++] = d; k += 2; continue; }
            if (e == 'n') { o[m++] = '\n'; k += 2; continue; }
            if (e == 't') { o[m++] = '\t'; k += 2; continue; }
            if (e >= '1' && e <= '9') return false;
            o[m++] = p[k]; o[m++] = e; k += 2; continue;
        }
        o[m++] = p[k++];
    }
    *on = m;
    return true;
}

// Submatches of a match [ms, me) of R (compiled with caps) in s[0, n): a backtracking walk of the program that
// only accepts a path ending at me (BitState: each (pc, pos) is visited once, so the walk is linear).
SBX_HD static SBX_NOINLINE bool sd_caps(SbxSh *S, SdBuf *cvis, SdBuf *cstk, SbxRe *R, const uint8_t *s, int n, int ms, int me, int32_t *caps) {
    for (int k = 0; k < 20; k++) caps[k] = -1;
    caps[0] = ms; caps[1] = me;
    if (R->is_lit || R->ngroups == 0) return true;
    const int NI = R->ni, W = me - ms + 1;
    const uint64_t bits = (uint64_t)NI * (uint64_t)W;
    if (bits > (8ull << 20)) { S->why = "sed: submatch search too large"; return false; }
    const uint64_t vw = (bits + 31) / 32, scap = bits + 64 < (1u << 18) ? bits + 64 : (1u << 18);
    if (!sd_grow(S, cvis, vw * 4) || !sd_grow(S, cstk, scap * 12)) return false;
    uint32_t *vis = (uint32_t *)cvis->p; int32_t *stk = (int32_t *)cstk->p;
    for (uint64_t k = 0; k < (bits + 31) / 32; k++) vis[k] = 0;
    int32_t cap[20]; for (int k = 0; k < 20; k++) cap[k] = -1;
    uint32_t sp = 0;
    // job: (pc, pos, -1) run; (slot, oldval, -2) restore
    stk[0] = 0; stk[1] = ms; stk[2] = -1; sp = 1;
    while (sp) {
        sp--;
        int32_t a = stk[3 * sp], b = stk[3 * sp + 1], t = stk[3 * sp + 2];
        if (t == -2) { cap[a] = b; continue; }
        int pc = a, pos = b;
        for (;;) {
            uint64_t bi = (uint64_t)pc * W + (uint64_t)(pos - ms);
            if (vis[bi >> 5] >> (bi & 31) & 1) break;
            vis[bi >> 5] |= 1u << (bi & 31);
            const SbxReInst &I = R->prog[pc];
            bool go = false;
            switch (I.op) {
            case RI_CHAR: go = pos < me && (R->icase ? sbx_lower(s[pos]) : s[pos]) == (uint8_t)I.x; if (go) { pc++; pos++; } break;
            case RI_ANY: go = pos < me && (s[pos] != '\n' || R->dotall); if (go) { pc++; pos++; } break;
            case RI_CLS: go = pos < me && ((R->cls[I.x][s[pos] >> 5] >> (s[pos] & 31)) & 1); if (go) { pc++; pos++; } break;
            case RI_JMP: pc = I.x; go = true; break;
            case RI_SPLIT:
                if (sp + 1 >= scap) { S->why = "sed: submatch search too large"; return false; }
                stk[3 * sp] = I.y; stk[3 * sp + 1] = pos; stk[3 * sp + 2] = -1; sp++;
                pc = I.x; go = true; break;
            case RI_SAVE:
                if (sp + 1 >= scap) { S->why = "sed: submatch search too large"; return false; }
                if (I.x < 20) { stk[3 * sp] = I.x; stk[3 * sp + 1] = cap[I.x]; stk[3 * sp + 2] = -2; sp++; cap[I.x] = pos; }
                pc++; go = true; break;
            case RI_BOL: go = pos == 0; if (go) pc++; break;
            case RI_EOL: go = pos == n; if (go) pc++; break;
            case RI_WB: case RI_NWB: case RI_BOW: case RI_EOW: {
                bool x = pos > 0 && sbx_isword(s[pos - 1]), y = pos < n && sbx_isword(s[pos]);
                go = I.op == RI_BOW ? (!x && y) : I.op == RI_EOW ? (x && !y) : ((x != y) == (I.op == RI_WB));
                if (go) pc++;
                break;
            }
            case RI_MATCH:
                if (pos == me) { for (int k = 2; k < 20; k++) caps[k] = cap[k]; return true; }
                break;
            }
            if (!go) break;
        }
    }
    return true;   // not reached for a real match; groups stay unset
}

// GNU sed's `l`: escapes, octal for other bytes, lines wrapped at width-1 with a trailing backslash.
SBX_HD static inline bool sd_list(SbxSh *S, SdBuf *o, const uint8_t *p, uint32_t n, long width, uint8_t delim) {
    long col = 0;
    for (uint32_t k = 0; k < n; k++) {
        uint8_t c = p[k], ob[5]; int w = 0;
        const char *esc = c == '\\' ? "\\\\" : c == '\a' ? "\\a" : c == '\b' ? "\\b" : c == '\f' ? "\\f" : c == '\n' ? "\\n" :
                          c == '\r' ? "\\r" : c == '\t' ? "\\t" : c == '\v' ? "\\v" : 0;
        if (esc) { ob[0] = esc[0]; ob[1] = esc[1]; w = 2; }
        else if (c < 32 || c >= 127) { ob[0] = '\\'; ob[1] = (uint8_t)('0' + (c >> 6)); ob[2] = (uint8_t)('0' + ((c >> 3) & 7)); ob[3] = (uint8_t)('0' + (c & 7)); w = 4; }
        else { ob[0] = c; w = 1; }
        if (width > 0 && col + w > width - 1) { if (!sd_put(S, o, (const uint8_t *)"\\\n", 2)) return false; col = 0; }
        if (!sd_put(S, o, ob, (uint32_t)w)) return false;
        col += w;
    }
    return sd_c(S, o, '$') && sd_c(S, o, delim);
}

// Parse the script (all -e / -f pieces joined by newlines). false: decline (S->why set).
SBX_HD static SBX_NOINLINE bool sd_parse(SbxSh *S, SdState *X, const uint8_t *p, uint32_t n) {
    uint32_t i = 0;
    int *bstack = (int *)sbx_alloc(S->C->A, sizeof(int) * 64); int nb = 0;   // arena: small GPU stack frames
    if (!bstack) { S->why = "sed: out of memory"; return false; }
    // labels: resolved after parsing (b/t/T store the label in txt)
    auto ws = [&]() { while (i < n && (p[i] == ' ' || p[i] == '\t')) i++; };
    auto fail = [&](const char *w) { if (!S->why) S->why = w; return false; };
    auto num = [&](long *v) -> bool {
        if (i >= n || p[i] < '0' || p[i] > '9') return false;
        long x = 0; while (i < n && p[i] >= '0' && p[i] <= '9') { x = x > 99999999999L ? x : x * 10 + (p[i] - '0'); i++; }
        *v = x; return true;
    };
    auto scan = [&](uint8_t d, uint32_t *st, uint32_t *len) -> bool {   // at the char after the opening delimiter
        *st = i;
        while (i < n && p[i] != d) {
            if (p[i] == '\\' && i + 1 < n) i++;
            else if (p[i] == '\n' && d != '\n') return false;
            i++;
        }
        if (i >= n) return false;
        *len = i - *st; i++;
        return true;
    };
    auto compile = [&](uint32_t st, uint32_t len, uint8_t d, bool ic, SbxRe **out) -> bool {
        if (len == 0) { if (ic) { S->why = "sed: empty regex with I"; return false; } *out = 0; return true; }   // the last regex used
        uint8_t *t = (uint8_t *)sbx_alloc(S->C->A, len + 1); uint32_t tn = 0;
        if (!t) return false;
        if (!sd_re_text(p + st, len, d, t, &tn)) { S->why = "sed back-reference in a regex"; return false; }
        SbxRe *R = (SbxRe *)sbx_alloc(S->C->A, sizeof(SbxRe));
        if (!R || !sbx_re_compile(R, t, (int)tn, X->ext, ic, false, true, true)) { S->why = "sed regex not compiled on the GPU"; return false; }
        R->dotall = true;
        *out = R;
        return true;
    };
    auto regex = [&](uint8_t d, SbxRe **out) -> bool {   // an address regex and its I / M flags
        uint32_t st, len;
        if (!scan(d, &st, &len)) return false;
        bool ic = false;
        for (;;) {
            if (i < n && p[i] == 'I') { ic = true; i++; continue; }
            if (i < n && p[i] == 'M') { S->why = "sed M flag"; return false; }
            break;
        }
        return compile(st, len, d, ic, out);
    };
    auto addr = [&](SdAddr &A, bool second) -> bool {
        A.kind = 0; A.re = 0;
        if (i >= n) return true;
        if (p[i] >= '0' && p[i] <= '9') {
            long v; num(&v);
            if (!second && i < n && p[i] == '~') { i++; long st = 0; if (!num(&st)) st = 0; A.kind = 4; A.a = v; A.b = st; return true; }
            A.kind = v == 0 && !second ? 7 : 1; A.a = v; return true;
        }
        if (p[i] == '$') { i++; A.kind = 2; return true; }
        if (second && (p[i] == '+' || p[i] == '~')) {
            uint8_t c = p[i++]; long v;
            if (!num(&v)) return fail("sed address");
            A.kind = c == '+' ? 5 : 6; A.a = v; return true;
        }
        if (p[i] == '/' || p[i] == '\\') {
            uint8_t d = '/';
            if (p[i] == '\\') { if (i + 1 >= n) return fail("sed address"); d = p[i + 1]; i += 2; } else i++;
            if (!regex(d, &A.re)) return fail("sed regex");
            A.kind = 3; return true;
        }
        return true;
    };
    auto text_to_eol = [&](const uint8_t **tp, uint32_t *tn) {   // file names, labels: to the end of the line
        ws(); uint32_t st = i; while (i < n && p[i] != '\n') i++;
        *tp = p + st; *tn = i - st;
    };
    while (i < n) {
        while (i < n && (p[i] == ' ' || p[i] == '\t' || p[i] == '\n' || p[i] == ';')) i++;
        if (i >= n) break;
        if (p[i] == '#') { while (i < n && p[i] != '\n') i++; continue; }
        if (X->nc >= SD_MAXCMD) return fail("sed script too long");
        SdCmd &C = X->cmd[X->nc];
        C.neg = false; C.in_range = false; C.rend = 0; C.re = 0; C.rep = 0; C.nrep = 0; C.g = C.p = C.icase = false; C.nth = 1;
        C.wf = -1; C.txt = 0; C.ntxt = 0; C.jump = -1; C.num = -1; C.ymap = 0;
        if (!addr(C.a1, false)) return fail("sed address");
        C.a2.kind = 0; C.a2.re = 0;
        if (C.a1.kind && i < n && p[i] == ',') { i++; ws(); if (!addr(C.a2, true) || !C.a2.kind) return fail("sed address"); }
        if (C.a1.kind == 7 && C.a2.kind != 3) return fail("sed address 0");
        ws();
        while (i < n && p[i] == '!') { C.neg = true; i++; ws(); }
        if (i >= n) return fail("sed missing command");
        C.op = p[i++];
        bool needs_end = true;
        switch (C.op) {
        case '{': if (nb >= 64) return fail("sed nesting"); bstack[nb++] = X->nc; needs_end = false; break;
        case '}':
            if (C.a1.kind || C.neg || nb == 0) return fail("sed unexpected }");
            X->cmd[bstack[--nb]].jump = X->nc;
            break;
        case '=': case 'd': case 'D': case 'g': case 'G': case 'h': case 'H': case 'n': case 'N': case 'p': case 'P':
        case 'x': case 'z': case 'F':
            break;
        case 'q': case 'Q': ws(); { long v; if (num(&v)) C.num = v; else C.num = 0; } break;
        case 'l': case 'L': if (C.op == 'L') return fail("sed L"); ws(); { long v; if (num(&v)) C.num = v; } break;
        case 'a': case 'i': case 'c': {
            if (C.a2.kind && C.op == 'i') {}
            ws();
            uint8_t *t = (uint8_t *)sbx_alloc(S->C->A, n - i + 2); uint32_t tn = 0;
            if (!t) return fail("sed: out of memory");
            if (i < n && p[i] == '\\') {
                i++;
                if (i < n && p[i] == '\n') i++;            // a\ NEWLINE text, a\text: leading whitespace kept
            }
            // text: to the end of the line; backslash-newline continues; backslash-char gives the char
            while (i < n && p[i] != '\n') {
                if (p[i] == '\\' && i + 1 < n) { i++; t[tn++] = p[i++]; continue; }
                if (p[i] == '\\') { i++; continue; }
                t[tn++] = p[i++];
            }
            if (tn) t[tn++] = '\n';
            C.txt = t; C.ntxt = tn;
            needs_end = false;
            break;
        }
        case ':': {
            if (C.a1.kind) return fail("sed : with an address");
            ws(); uint32_t st = i; while (i < n && p[i] != '\n' && p[i] != ';' && p[i] != ' ' && p[i] != '\t') i++;
            if (i == st) return fail("sed label");
            C.txt = p + st; C.ntxt = i - st;
            break;
        }
        case 'b': case 't': case 'T': {
            ws(); uint32_t st = i; while (i < n && p[i] != '\n' && p[i] != ';' && p[i] != ' ' && p[i] != '\t' && p[i] != '}') i++;
            C.txt = p + st; C.ntxt = i - st;
            break;
        }
        case 'r': case 'R': case 'w': case 'W': {
            text_to_eol(&C.txt, &C.ntxt);
            if (!C.ntxt) return fail("sed missing file name");
            needs_end = false;
            if (C.op == 'w' || C.op == 'W') {
                int f = -1;
                for (int k = 0; k < X->nw; k++) if (sbx_eq(X->w[k].name, X->w[k].nn, C.txt, C.ntxt)) f = k;
                if (f < 0) {
                    if (X->nw >= SD_MAXW) return fail("sed: too many w files");
                    f = X->nw++; SdW &W = X->w[f]; W.name = C.txt; W.nn = C.ntxt; W.b.p = 0; W.b.n = W.b.cap = 0;
                    W.kind = sbx_eqs(C.txt, C.ntxt, "/dev/stdout") ? 1 : sbx_eqs(C.txt, C.ntxt, "/dev/stderr") ? 2 : 0;
                }
                C.wf = f;
            }
            break;
        }
        case 's': {
            if (i >= n || p[i] == '\n' || p[i] == '\\') return fail("sed s delimiter");
            uint8_t d = p[i++];
            uint32_t rst, rlen;
            if (!scan(d, &rst, &rlen)) { if (i >= n) { X->perr = "unterminated `s' command"; X->perr_at = n; } return fail("sed unterminated s"); }
            uint32_t rs = i;
            while (i < n && p[i] != d) { if (p[i] == '\\' && i + 1 < n) i++; i++; }
            if (i >= n) { X->perr = "unterminated `s' command"; X->perr_at = n; return fail("sed unterminated s"); }
            C.rep = p + rs; C.nrep = i - rs; i++;
            for (;;) {
                if (i >= n) break;
                uint8_t f = p[i];
                if (f == 'g') { C.g = true; i++; }
                else if (f == 'p') { C.p = true; i++; }
                else if (f == 'i' || f == 'I') { C.icase = true; i++; }
                else if (f >= '0' && f <= '9') { long v; num(&v); if (v == 0) return fail("sed s number"); C.nth = v; }
                else if (f == 'm' || f == 'M') return fail("sed M flag");
                else if (f == 'e') return fail("sed s///e");
                else if (f == 'w') {
                    i++;
                    const uint8_t *fn; uint32_t fnn; text_to_eol(&fn, &fnn);
                    if (!fnn) return fail("sed missing file name");
                    int fi = -1;
                    for (int k = 0; k < X->nw; k++) if (sbx_eq(X->w[k].name, X->w[k].nn, fn, fnn)) fi = k;
                    if (fi < 0) {
                        if (X->nw >= SD_MAXW) return fail("sed: too many w files");
                        fi = X->nw++; SdW &W = X->w[fi]; W.name = fn; W.nn = fnn; W.b.p = 0; W.b.n = W.b.cap = 0;
                        W.kind = sbx_eqs(fn, fnn, "/dev/stdout") ? 1 : sbx_eqs(fn, fnn, "/dev/stderr") ? 2 : 0;
                    }
                    C.wf = fi; needs_end = false;
                    break;
                }
                else break;
            }
            if (!compile(rst, rlen, d, C.icase, &C.re)) { if (!S->why) S->why = "sed s regex"; return false; }
            if (C.re && C.re->ngroups > 9) return fail("sed: too many groups");
            for (uint32_t z = 0; z + 1 < C.nrep; z++) if (C.rep[z] == '\\') {
                uint8_t e = C.rep[z + 1];
                if (e >= '1' && e <= '9') { int g = e - '0'; SbxRe *R = C.re; if (R && !R->is_lit && g > R->ngroups) return fail("sed: invalid reference"); if (R && R->is_lit) return fail("sed: invalid reference"); }
                z++;
            }
            break;
        }
        case 'y': {
            if (i >= n || p[i] == '\n' || p[i] == '\\') return fail("sed y delimiter");
            uint8_t d = p[i++];
            uint8_t *src = (uint8_t *)sbx_alloc(S->C->A, 512), *dst = src ? src + 256 : 0; int ns = 0, nd = 0;
            if (!src) return fail("sed: out of memory");
            for (int part = 0; part < 2; part++) {
                uint8_t *o = part ? dst : src; int &no = part ? nd : ns;
                while (i < n && p[i] != d) {
                    uint8_t c = p[i];
                    if (c == '\\' && i + 1 < n) { uint8_t e = p[i + 1]; c = e == 'n' ? '\n' : e == 't' ? '\t' : e == '\\' ? '\\' : e == d ? d : 0; if (!c) return fail("sed y escape"); i += 2; }
                    else i++;
                    if (no >= 256) return fail("sed y too long");
                    o[no++] = c;
                }
                if (i >= n) return fail("sed unterminated y");
                i++;
            }
            if (ns != nd) return fail("sed y lengths");
            C.ymap = (uint8_t *)sbx_alloc(S->C->A, 256);
            if (!C.ymap) return fail("sed: out of memory");
            for (int k = 0; k < 256; k++) C.ymap[k] = (uint8_t)k;
            for (int k = 0; k < ns; k++) C.ymap[src[k]] = dst[k];
            break;
        }
        case 'e': return fail("sed e");
        case 'v': break;
        default: return fail("sed command");
        }
        X->nc++;
        if (needs_end) {
            ws();
            if (i < n && !(p[i] == ';' || p[i] == '\n' || p[i] == '}' || p[i] == '#')) {
                X->perr = C.op == 's' ? "unknown option to `s'" : "extra characters after command"; X->perr_at = i + 1;
                return fail("sed extra characters");
            }
        }
    }
    if (nb) return fail("sed unmatched {");
    // labels
    for (int c = 0; c < X->nc; c++) {
        SdCmd &C = X->cmd[c];
        if (C.op != 'b' && C.op != 't' && C.op != 'T') continue;
        if (!C.ntxt) { C.jump = X->nc; continue; }
        int t = -1;
        for (int k = 0; k < X->nc; k++) if (X->cmd[k].op == ':' && sbx_eq(X->cmd[k].txt, X->cmd[k].ntxt, C.txt, C.ntxt)) { t = k; break; }
        if (t < 0) return fail("sed: can't find label");
        C.jump = t;
    }
    return true;
}

// s///: returns 1 replaced, 0 not, -1 decline
SBX_HD static SBX_NOINLINE int sd_subst(SbxSh *S, SdState *X, SdCmd &C, SbxRe *R) {
    const uint8_t *ps = X->ps.p; const int pn = (int)X->ps.n;
    SdBuf &o = X->tmp; o.n = 0;
    int from = 0, prev_end = -1; long occ = 0; bool did = false;
    int ms, me;
    uint32_t copied = 0;
    while (from <= pn && sbx_re_search(R, ps, pn, from, &ms, &me, S->C->re_scratch, true)) {
        if (ms == me && ms == prev_end) {               // no empty match right after the previous match
            if (ms >= pn) break;
            from = ms + 1; continue;
        }
        occ++;
        if (occ >= C.nth) {
            if (!sd_put(S, &o, ps + copied, (uint32_t)ms - copied)) return -1;
            int32_t *cp = X->caps;
            bool needc = false;
            for (uint32_t z = 0; z + 1 < C.nrep; z++) if (C.rep[z] == '\\' && C.rep[z + 1] >= '1' && C.rep[z + 1] <= '9') needc = true;
            if (needc) { if (!sd_caps(S, &X->cvis, &X->cstk, R, ps, pn, ms, me, cp)) return -1; }
            else { cp[0] = ms; cp[1] = me; }
            int cmode = 0, one = 0;                      // \L \U (1 lower, 2 upper), \l \u (one char)
            auto emit = [&](uint8_t ch) -> bool {
                if (one == 1) { ch = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch; one = 0; }
                else if (one == 2) { ch = (ch >= 'a' && ch <= 'z') ? ch - 32 : ch; one = 0; }
                else if (cmode == 1) ch = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch;
                else if (cmode == 2) ch = (ch >= 'a' && ch <= 'z') ? ch - 32 : ch;
                return sd_c(S, &o, ch);
            };
            for (uint32_t z = 0; z < C.nrep; z++) {
                uint8_t ch = C.rep[z];
                if (ch == '&') { for (int q = ms; q < me; q++) if (!emit(ps[q])) return -1; continue; }
                if (ch == '\\' && z + 1 < C.nrep) {
                    uint8_t e = C.rep[++z];
                    if (e >= '0' && e <= '9') { int g = e - '0'; if (cp[2 * g] >= 0) for (int q = cp[2 * g]; q < cp[2 * g + 1]; q++) if (!emit(ps[q])) return -1; continue; }
                    if (e == 'L') { cmode = 1; one = 0; continue; }
                    if (e == 'U') { cmode = 2; one = 0; continue; }
                    if (e == 'E') { cmode = 0; one = 0; continue; }
                    if (e == 'l') { one = 1; continue; }
                    if (e == 'u') { one = 2; continue; }
                    if (e == 'n') { if (!emit('\n')) return -1; continue; }
                    if (e == 't') { if (!emit('\t')) return -1; continue; }
                    if (e == 'r') { if (!emit('\r')) return -1; continue; }
                    if (e == 'a') { if (!emit('\a')) return -1; continue; }
                    if (e == 'f') { if (!emit('\f')) return -1; continue; }
                    if (e == 'v') { if (!emit('\v')) return -1; continue; }
                    if (e == 'c' || e == 'd' || e == 'o' || e == 'x') { S->why = "sed replacement escape"; return -1; }
                    if (!emit(e)) return -1;
                    continue;
                }
                if (!emit(ch)) return -1;
            }
            copied = (uint32_t)me;
            did = true;
            if (!C.g) { prev_end = me; break; }
        }
        prev_end = me;
        if (me == ms) { if (ms >= pn) break; from = ms + 1; }
        else from = me;
    }
    if (R->over) { S->why = "sed: regex budget"; return -1; }
    if (!did) return 0;
    if (!sd_put(S, &o, ps + copied, (uint32_t)pn - copied)) return -1;
    SdBuf t = X->ps; X->ps = X->tmp; X->tmp = t;
    return 1;
}

SBX_HD static SBX_NOINLINE int sbx_sed_main(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SdState *X = (SdState *)sbx_alloc(S->C->A, sizeof(SdState));
    if (!X) return SBX_UNSUPPORTED;
    X->nc = 0; X->nw = 0; X->nrp = 0; X->last_re = 0;
    X->ps = X->hs = X->out = X->app = X->tmp = X->cvis = X->cstk = SdBuf{0, 0, 0};
    X->quiet = X->ext = X->sep = X->inplace = X->zero = false; X->lwidth = 70; X->suffix = 0; X->nsuffix = 0;
    X->miss_nl = false; X->perr = 0; X->perr_at = 0; X->ne = 0; X->efile = false;
    X->caps = (int32_t *)sbx_alloc(S->C->A, 20 * 4);
    SdBuf script = {0, 0, 0};
    int files[64], nf = 0; bool have_script = false, opts_done = false;
    auto add_script = [&](const uint8_t *p, uint32_t n) -> bool {
        if (have_script && !sd_c(S, &script, '\n')) return false;
        have_script = true;
        if (X->ne < 8) X->estart[X->ne] = script.n;
        X->ne++;
        return sd_put(S, &script, p, n);
    };
    auto script_file = [&](const SbxArg &f) -> int {
        X->efile = true;
        const uint8_t *d; uint32_t n;
        if (sbx_eqs(f.p, f.n, "-")) { d = io->in; n = io->nin; io->took = 1; }
        else if (sbx_eqs(f.p, f.n, "/dev/null")) { d = (const uint8_t *)""; n = 0; }
        else {
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sh_path(S, f, rel);
            if (r < 0) return -1;
            int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
            if (idx < 0 || (S->C->V->ino[idx].flags & SBX_I_DIR)) {
                sb_s(io->err, "sed: couldn't open file "); sb_put(io->err, f.p, f.n);
                sb_s(io->err, idx == -1 ? ": No such file or directory\n" : ": Is a directory\n");
                return 1;
            }
            d = sbx_vfs_data(S->C->V, idx); n = S->C->V->ino[idx].size;
        }
        if (n && d[n - 1] == '\n') n--;
        return add_script(d, n) ? 0 : -1;
    };
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (!opts_done && a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "--")) { opts_done = true; continue; }
            if (a.p[1] == '-') {
                uint32_t e = 2; while (e < a.n && a.p[e] != '=') e++;
                const uint8_t *nm = a.p + 2; uint32_t nn = e - 2;
                bool hasv = e < a.n; SbxArg v = hasv ? SbxArg{a.p + e + 1, a.n - e - 1} : SbxArg{0, 0};
                auto lo = [&](const char *s) { return sbx_eqs(nm, nn, s); };
                if (lo("quiet") || lo("silent")) X->quiet = true;
                else if (lo("regexp-extended")) X->ext = true;
                else if (lo("separate")) X->sep = true;
                else if (lo("null-data") || lo("zero-terminated")) X->zero = true;
                else if (lo("unbuffered")) {}
                else if (lo("in-place")) { X->inplace = true; X->sep = true; if (hasv) { X->suffix = v.p; X->nsuffix = v.n; } }
                else if (lo("expression") || lo("file") || lo("line-length")) {
                    if (!hasv) { if (i + 1 >= argc) { S->why = "sed option"; return SBX_UNSUPPORTED; } v = av[++i]; }
                    if (lo("expression")) { if (!add_script(v.p, v.n)) return SBX_UNSUPPORTED; }
                    else if (lo("file")) { int r = script_file(v); if (r < 0) return SBX_UNSUPPORTED; if (r > 0) return 1; }
                    else { long w; if (!sh_num(v, &w) || w < 0) { S->why = "sed -l"; return SBX_UNSUPPORTED; } X->lwidth = w; }
                }
                else { S->why = "sed option"; return SBX_UNSUPPORTED; }
                continue;
            }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 'n') X->quiet = true;
                else if (c == 'E' || c == 'r') X->ext = true;
                else if (c == 's') X->sep = true;
                else if (c == 'z') X->zero = true;
                else if (c == 'u') {}
                else if (c == 'i') { X->inplace = true; X->sep = true; if (k + 1 < a.n) { X->suffix = a.p + k + 1; X->nsuffix = a.n - k - 1; } k = a.n; }
                else if (c == 'e' || c == 'f' || c == 'l') {
                    SbxArg v;
                    if (k + 1 < a.n) v = SbxArg{a.p + k + 1, a.n - k - 1};
                    else if (i + 1 < argc) v = av[++i];
                    else { S->why = "sed option argument"; return SBX_UNSUPPORTED; }
                    k = a.n;
                    if (c == 'e') { if (!add_script(v.p, v.n)) return SBX_UNSUPPORTED; }
                    else if (c == 'f') { int r = script_file(v); if (r < 0) return SBX_UNSUPPORTED; if (r > 0) return 1; }
                    else { long w; if (!sh_num(v, &w) || w < 0) { S->why = "sed -l"; return SBX_UNSUPPORTED; } X->lwidth = w; }
                }
                else { S->why = "sed option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (!have_script) { if (!add_script(a.p, a.n)) return SBX_UNSUPPORTED; continue; }
        if (nf >= 64) { S->why = "sed: too many files"; return SBX_UNSUPPORTED; }
        files[nf++] = i;
    }
    if (!have_script) {
        sb_s(io->err, "Usage: sed [OPTION]... {script-only-if-no-other-script} [input-file]...\n\n");
        S->why = "sed usage text"; return SBX_UNSUPPORTED;
    }
    if (X->suffix && X->nsuffix) for (uint32_t k = 0; k < X->nsuffix; k++) if (X->suffix[k] == '*' || X->suffix[k] == '/') { S->why = "sed -i suffix"; return SBX_UNSUPPORTED; }
    if (script.n >= 2 && script.p[0] == '#' && script.p[1] == 'n' && (script.n == 2 || script.p[2] == '\n')) X->quiet = true;
    if (!sd_parse(S, X, script.p, script.n)) {
        if (X->perr && !X->efile && X->ne >= 1 && X->ne <= 8 && X->perr_at) {
            // GNU sed: "sed: -e expression #K, char N: MSG" (N counted in that expression), exit 1
            int k = X->ne - 1; while (k > 0 && X->estart[k] >= X->perr_at) k--;
            S->why = 0;
            sb_s(io->err, "sed: -e expression #"); sb_u(io->err, (uint64_t)k + 1); sb_s(io->err, ", char ");
            sb_u(io->err, X->perr_at - X->estart[k]); sb_s(io->err, ": "); sb_s(io->err, X->perr); sb_c(io->err, '\n');
            return 1;
        }
        if (!S->why) S->why = "sed script"; return SBX_UNSUPPORTED;
    }
    for (int c = 0; c < X->nc; c++) {          // w files outside the workspace (except /dev/stdout, /dev/stderr)
        if (c < X->nw && X->w[c].kind == 0) {
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sbx_path_norm(S->cwd, S->ncwd, X->w[c].name, X->w[c].nn, rel);
            if (r <= 0) { S->why = "sed w outside the workspace"; return SBX_UNSUPPORTED; }
        }
    }
    if (X->inplace && nf == 0) { sb_s(io->err, "sed: no input files\n"); return 1; }
    X->delim = X->zero ? 0 : '\n';
    const uint8_t D = X->delim;

    // ---- input: sources in order; with -s / -i each file is its own stream
    struct Src { const uint8_t *d; uint32_t n; int arg; bool ok; };
    Src *src = (Src *)sbx_alloc(S->C->A, sizeof(Src) * (nf ? nf : 1));
    if (!src) return SBX_UNSUPPORTED;
    int nsrc = nf ? nf : 1;
    int status = 0;
    SbxBuf *errb = io->err;
    bool err_written = false;
    const uint64_t err0 = errb->n;
    // GNU sed opens each file when the stream reaches it: messages for missing files come in stream order, but
    // its stdout is block-buffered, so they precede the (buffered) output.
    for (int f = 0; f < nsrc; f++) {
        src[f].arg = nf ? files[f] : -1; src[f].ok = true; src[f].d = 0; src[f].n = 0;
        if (!nf || sbx_eqs(av[files[f]].p, av[files[f]].n, "-")) {
            if (X->inplace) { sb_s(errb, "sed: couldn't edit -: not a regular file\n"); src[f].ok = false; status = 4; err_written = true; continue; }
            src[f].d = io->in; src[f].n = io->nin; io->took = 1; continue;
        }
        const SbxArg &a = av[files[f]];
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
        if (r < 0 && !sbx_eqs(a.p, a.n, "/dev/null")) { S->why = "path outside workspace"; return SBX_UNSUPPORTED; }
        if (sbx_eqs(a.p, a.n, "/dev/null")) { src[f].d = (const uint8_t *)""; src[f].n = 0; if (X->inplace) { sb_s(errb, "sed: couldn't edit /dev/null: not a regular file\n"); src[f].ok = false; status = 4; err_written = true; } continue; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx == -1) { sb_s(errb, "sed: can't read "); sb_put(errb, a.p, a.n); sb_s(errb, ": No such file or directory\n"); src[f].ok = false; status = 2; err_written = true; continue; }
        if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) {
            if (X->inplace) { sb_s(errb, "sed: couldn't edit "); sb_put(errb, a.p, a.n); sb_s(errb, ": not a regular file\n"); status = 4; }
            else { sb_s(errb, "sed: read error on "); sb_put(errb, a.p, a.n); sb_s(errb, ": Is a directory\n"); status = 2; }
            src[f].ok = false; err_written = true; continue;
        }
        src[f].d = sbx_vfs_data(S->C->V, idx); src[f].n = S->C->V->ino[idx].size;
    }
    (void)err0;
    if (X->inplace && status == 4) { S->why = "sed -i on a non-regular file"; return SBX_UNSUPPORTED; }

    // stream position
    int cf = 0; uint32_t cpos = 0;
    auto skip_empty = [&](int f0, int lim) { int f = f0; while (f < lim && (!src[f].ok || src[f].n == 0)) f++; return f; };
    int qexit = -1; bool quit = false;
    SdBuf *out = &X->out;
    for (int k = 0; k < X->nw; k++) X->w[k].b.n = 0;

    // a whole stream group: [g0, g1) of sources
    int g0 = 0;
    while (g0 < nsrc && !quit) {
        int g1 = X->sep ? g0 + 1 : nsrc;
        SdBuf fileout = {0, 0, 0};
        SdBuf *o = X->inplace ? &fileout : out;
        bool *missp = &X->miss_nl; bool file_miss = false;
        if (X->inplace) missp = &file_miss;
        cf = skip_empty(g0, g1); cpos = 0;
        long ln = 0;
        for (int c = 0; c < X->nc; c++) X->cmd[c].in_range = false;
        // read the next line into dst (append: N). false at the end of the stream.
        bool chomped = true;
        auto at_end = [&]() { return skip_empty(cf, g1) >= g1; };
        auto read_line = [&](SdBuf *dst, bool append) -> int {
            cf = skip_empty(cf, g1);
            if (cf < g1 && cpos >= src[cf].n) { cf = skip_empty(cf + 1, g1); cpos = 0; }
            if (cf >= g1) return 0;
            const uint8_t *d = src[cf].d; uint32_t n = src[cf].n;
            uint32_t e = cpos; while (e < n && d[e] != D) e++;
            if (append) { if (!sd_c(S, dst, '\n')) return -1; } else dst->n = 0;
            if (!sd_put(S, dst, d + cpos, e - cpos)) return -1;
            chomped = e < n;
            cpos = e < n ? e + 1 : e;
            if (cpos >= n) { cf = skip_empty(cf + 1, g1); cpos = 0; }
            ln++;
            return 1;
        };
        auto wr = [&](SdBuf *ob, bool *miss, const uint8_t *p, uint32_t n, bool delim) -> bool {
            if (*miss) { if (!sd_c(S, ob, D)) return false; *miss = false; }
            if (!sd_put(S, ob, p, n)) return false;
            if (delim) return sd_c(S, ob, D);
            return true;
        };
        auto out_ps = [&](SdBuf *ob, bool *miss, const uint8_t *p, uint32_t n) -> bool {   // a pattern-space line
            if (!wr(ob, miss, p, n, chomped)) return false;
            if (!chomped) *miss = true;
            return true;
        };
        auto wfile = [&](int fi, const uint8_t *p, uint32_t n) -> bool {
            SdW &W = X->w[fi];
            if (W.kind == 1) return out_ps(o == out ? out : out, &X->miss_nl, p, n);
            if (W.kind == 2) { sb_put(errb, p, n); if (chomped) sb_c(errb, (char)D); err_written = true; return true; }
            if (!sd_put(S, &W.b, p, n)) return false;
            return sd_c(S, &W.b, D);
        };
        auto dump_append = [&]() -> bool {
            if (!X->app.n) return true;
            bool ok = wr(o, missp, X->app.p, X->app.n, false);
            X->app.n = 0;
            return ok;
        };
        bool reuse = false;            // D: restart the cycle without reading
        int r;
        for (;;) {
            if (!reuse) {
                r = read_line(&X->ps, false);
                if (r < 0) return SBX_UNSUPPORTED;
                if (r == 0) break;
            }
            reuse = false;
            bool tflag = false, deleted = false, autoprint = true, endcyc = false;
            int pc = 0, guard = 0;
            while (pc < X->nc && !endcyc) {
                if (++guard > 4000000 && !(S->gpu_only && S->dl)) { S->why = "sed: step budget"; return SBX_UNSUPPORTED; }
                if ((guard & 1023) == 0 && sh_late(S)) { S->late = true; return SBX_UNSUPPORTED; }
                SdCmd &C = X->cmd[pc];
                // address match
                bool sel = true;
                if (C.op == ':' || C.op == '}') { pc++; continue; }
                if (C.a1.kind) {
                    auto hit = [&](SdAddr &A) -> int {     // 1 yes, 0 no, -1 decline
                        switch (A.kind) {
                        case 1: return ln == A.a;
                        case 2: return at_end() ? 1 : 0;
                        case 4: return A.b <= 0 ? ln == A.a : (ln >= A.a && (ln - A.a) % A.b == 0);
                        case 7: return 0;
                        case 3: {
                            SbxRe *R = A.re ? A.re : X->last_re;
                            if (!R) { S->why = "sed: no previous regex"; return -1; }
                            if (A.re) X->last_re = A.re;
                            int ms, me;
                            bool m = sbx_re_search(R, X->ps.p, (int)X->ps.n, 0, &ms, &me, S->C->re_scratch, true);
                            if (R->over) { S->why = "sed: regex budget"; return -1; }
                            return m;
                        }
                        }
                        return 1;
                    };
                    if (!C.a2.kind) { int h = hit(C.a1); if (h < 0) return SBX_UNSUPPORTED; sel = h; }
                    else if (!C.in_range) {
                        int h = C.a1.kind == 7 ? (ln == 1) : hit(C.a1);
                        if (h < 0) return SBX_UNSUPPORTED;
                        sel = h;
                        if (sel) {
                            C.in_range = true;
                            if (C.a1.kind == 7) {                // 0,/re/: the end may match on this very line
                                int h2 = hit(C.a2); if (h2 < 0) return SBX_UNSUPPORTED;
                                if (h2) C.in_range = false;
                            } else if (C.a2.kind == 1) { if (C.a2.a <= ln) C.in_range = false; }
                            else if (C.a2.kind == 5) { C.rend = ln + C.a2.a; if (C.a2.a == 0) C.in_range = false; }
                            else if (C.a2.kind == 6) { if (C.a2.a <= 0 || ln % C.a2.a == 0) C.in_range = false; }
                            else if (C.a2.kind == 2) { if (at_end()) C.in_range = false; }
                        }
                    } else {
                        sel = true;
                        if (C.a2.kind == 1) { if (ln >= C.a2.a) C.in_range = false; }
                        else if (C.a2.kind == 5) { if (ln >= C.rend) C.in_range = false; }
                        else if (C.a2.kind == 6) { if (ln % C.a2.a == 0) C.in_range = false; }
                        else if (C.a2.kind == 2) { if (at_end()) C.in_range = false; }
                        else { int h2 = hit(C.a2); if (h2 < 0) return SBX_UNSUPPORTED; if (h2) C.in_range = false; }
                    }
                }
                if (sel == C.neg) {
                    if (C.op == '{') { pc = C.jump + 1; continue; }
                    pc++; continue;
                }
                switch (C.op) {
                case '{': break;
                case '=': { if (*missp) { sd_c(S, o, D); *missp = false; } uint8_t t[24]; uint32_t tn; sh_utoa(ln, t, &tn); if (!sd_put(S, o, t, tn) || !sd_c(S, o, '\n')) return SBX_UNSUPPORTED; break; }
                case 'a': if (!sd_put(S, &X->app, C.txt, C.ntxt)) return SBX_UNSUPPORTED; break;
                case 'i': if (!wr(o, missp, C.txt, C.ntxt, false)) return SBX_UNSUPPORTED; break;
                case 'c':
                    // in a range: the text at the range's end only (with !, on every line)
                    if (!C.a2.kind || C.neg || !C.in_range) { if (!wr(o, missp, C.txt, C.ntxt, false)) return SBX_UNSUPPORTED; }
                    deleted = true; endcyc = true; autoprint = false;
                    break;
                case 'd': deleted = true; endcyc = true; autoprint = false; break;
                case 'D': {
                    uint32_t k = 0; while (k < X->ps.n && X->ps.p[k] != '\n') k++;
                    if (k >= X->ps.n) { deleted = true; endcyc = true; autoprint = false; break; }
                    uint32_t m = X->ps.n - k - 1;
                    for (uint32_t z = 0; z < m; z++) X->ps.p[z] = X->ps.p[k + 1 + z];
                    X->ps.n = m;
                    endcyc = true; autoprint = false; reuse = true;
                    break;
                }
                case 'g': X->ps.n = 0; if (!sd_put(S, &X->ps, X->hs.p, X->hs.n)) return SBX_UNSUPPORTED; break;
                case 'G': if (!sd_c(S, &X->ps, '\n') || !sd_put(S, &X->ps, X->hs.p, X->hs.n)) return SBX_UNSUPPORTED; break;
                case 'h': X->hs.n = 0; if (!sd_put(S, &X->hs, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED; break;
                case 'H': if (!sd_c(S, &X->hs, '\n') || !sd_put(S, &X->hs, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED; break;
                case 'x': { SdBuf t = X->ps; X->ps = X->hs; X->hs = t; break; }
                case 'z': X->ps.n = 0; break;
                case 'l': {
                    if (*missp) { sd_c(S, o, D); *missp = false; }
                    long w = C.num >= 0 ? C.num : X->lwidth;
                    // width 1 (l 1, -l 1): a break before every character, as GNU does
                    if (!sd_list(S, o, X->ps.p, X->ps.n, w, D)) return SBX_UNSUPPORTED;
                    break;
                }
                case 'n':
                    if (at_end()) { endcyc = true; break; }
                    if (!X->quiet && !out_ps(o, missp, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED;
                    if (!dump_append()) return SBX_UNSUPPORTED;
                    if (read_line(&X->ps, false) < 0) return SBX_UNSUPPORTED;
                    break;
                case 'N':
                    if (at_end()) { endcyc = true; break; }
                    if (!dump_append()) return SBX_UNSUPPORTED;
                    if (read_line(&X->ps, true) < 0) return SBX_UNSUPPORTED;
                    break;
                case 'p': if (!out_ps(o, missp, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED; break;
                case 'P': {
                    uint32_t k = 0; while (k < X->ps.n && X->ps.p[k] != '\n') k++;
                    if (k < X->ps.n) { if (!wr(o, missp, X->ps.p, k, true)) return SBX_UNSUPPORTED; }
                    else if (!out_ps(o, missp, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED;
                    break;
                }
                case 'q': qexit = (int)C.num; endcyc = true; quit = true; break;
                case 'Q': qexit = (int)C.num; endcyc = true; quit = true; autoprint = false; X->app.n = 0; break;
                case 'r': case 'R': {
                    const SbxArg fa{C.txt, C.ntxt};
                    const uint8_t *d = 0; uint32_t dn = 0;
                    if (sbx_eqs(C.txt, C.ntxt, "/dev/stdin") || sbx_eqs(C.txt, C.ntxt, "-")) { d = io->in; dn = io->nin; io->took = 1; }
                    else {
                        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
                        int rr = sbx_path_norm(S->cwd, S->ncwd, fa.p, fa.n, rel);
                        if (rr < 0) { S->why = "sed r outside the workspace"; return SBX_UNSUPPORTED; }
                        int idx = rr == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)rr);
                        if (idx >= 0 && !(S->C->V->ino[idx].flags & SBX_I_DIR)) { d = sbx_vfs_data(S->C->V, idx); dn = S->C->V->ino[idx].size; }
                    }
                    if (!d || !dn) break;                          // a missing file reads as empty
                    if (C.op == 'r') {
                        if (!sd_put(S, &X->app, d, dn)) return SBX_UNSUPPORTED;
                        if (d[dn - 1] != D) { S->why = "sed r of a file without a final newline"; return SBX_UNSUPPORTED; }
                    } else {
                        int q = -1;
                        for (int k = 0; k < X->nrp; k++) if (sbx_eq(X->rp[k].name, X->rp[k].nn, C.txt, C.ntxt)) q = k;
                        if (q < 0) { if (X->nrp >= SD_MAXW) return SBX_UNSUPPORTED; q = X->nrp++; X->rp[q].name = C.txt; X->rp[q].nn = C.ntxt; X->rp[q].pos = 0; }
                        uint32_t s0 = X->rp[q].pos; if (s0 >= dn) break;
                        uint32_t e = s0; while (e < dn && d[e] != D) e++;
                        if (!sd_put(S, &X->app, d + s0, e - s0) || !sd_c(S, &X->app, D)) return SBX_UNSUPPORTED;
                        X->rp[q].pos = e < dn ? e + 1 : e;
                    }
                    break;
                }
                case 'w': if (!wfile(C.wf, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED; break;
                case 'W': {
                    uint32_t k = 0; while (k < X->ps.n && X->ps.p[k] != '\n') k++;
                    if (!wfile(C.wf, X->ps.p, k)) return SBX_UNSUPPORTED;
                    break;
                }
                case 'F': {
                    if (*missp) { sd_c(S, o, D); *missp = false; }
                    int f = cf < nsrc ? cf : nsrc - 1;
                    // the file of the current line: the stream may already point at the next one
                    (void)f;
                    S->why = "sed F"; return SBX_UNSUPPORTED;
                }
                case 's': {
                    SbxRe *R = C.re ? C.re : X->last_re;
                    if (!R) { S->why = "sed: no previous regex"; return SBX_UNSUPPORTED; }
                    if (C.re) X->last_re = C.re;
                    if (!R->caps) {
                        for (uint32_t z = 0; z + 1 < C.nrep; z++) if (C.rep[z] == '\\' && C.rep[z + 1] >= '1' && C.rep[z + 1] <= '9') { S->why = "sed: reference to an empty regex"; return SBX_UNSUPPORTED; }
                    }
                    int rr = sd_subst(S, X, C, R);
                    if (rr < 0) return SBX_UNSUPPORTED;
                    if (rr) {
                        tflag = true;
                        if (C.p && !out_ps(o, missp, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED;
                        if (C.wf >= 0 && !wfile(C.wf, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED;
                    }
                    break;
                }
                case 'y': for (uint32_t k = 0; k < X->ps.n; k++) X->ps.p[k] = C.ymap[X->ps.p[k]]; break;
                case 'b': pc = C.jump; continue;
                case 't': if (tflag) { tflag = false; pc = C.jump; continue; } break;
                case 'T': if (!tflag) { pc = C.jump; continue; } tflag = false; break;
                case 'v': break;
                }
                pc++;
            }
            (void)deleted;
            if (autoprint && !X->quiet) { if (!out_ps(o, missp, X->ps.p, X->ps.n)) return SBX_UNSUPPORTED; }
            if (!dump_append()) return SBX_UNSUPPORTED;
            if (quit) break;
        }
        if (X->inplace) {
            const SbxArg &a = av[src[g0].arg];
            if (src[g0].ok) {
                uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
                int rr = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
                if (rr <= 0) return SBX_UNSUPPORTED;
                if (X->nsuffix) {
                    uint8_t *rb = sbx_tmp(S->C->A, SBX_PATH_MAX);
                    if ((uint32_t)rr + X->nsuffix >= SBX_PATH_MAX) return SBX_UNSUPPORTED;
                    for (int k = 0; k < rr; k++) rb[k] = rel[k];
                    for (uint32_t k = 0; k < X->nsuffix; k++) rb[rr + k] = X->suffix[k];
                    if (sbx_vfs_write(S->C->V, rb, (uint32_t)rr + X->nsuffix, src[g0].d, src[g0].n) < 0) return SBX_UNSUPPORTED;
                }
                int ix = sbx_vfs_write(S->C->V, rel, (uint32_t)rr, fileout.p ? fileout.p : (const uint8_t *)"", fileout.n);
                if (ix < 0) return SBX_UNSUPPORTED;
            }
        }
        g0 = g1;
    }
    // w files (created even when nothing was written)
    for (int k = 0; k < X->nw; k++) {
        SdW &W = X->w[k];
        if (W.kind) continue;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int rr = sbx_path_norm(S->cwd, S->ncwd, W.name, W.nn, rel);
        if (rr <= 0) return SBX_UNSUPPORTED;
        if (sbx_vfs_write(S->C->V, rel, (uint32_t)rr, W.b.p ? W.b.p : (const uint8_t *)"", W.b.n) < 0) return SBX_UNSUPPORTED;
    }
    if (err_written && io->out == io->err && out->n > 4096) { S->why = "sed: error and output order"; return SBX_UNSUPPORTED; }
    if (out->n) sb_put(io->out, out->p, out->n);
    if (qexit >= 0) return qexit & 255;
    return status;
}
