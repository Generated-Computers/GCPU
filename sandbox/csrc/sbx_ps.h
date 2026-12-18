// sbx_ps.h - a PowerShell subset executed on the GPU workspace (host- and device-compilable).
//
// Same rule as the GPU shell: run what is implemented, return SBX_UNSUPPORTED for anything else (script blocks
// other than simple Where-Object filters, subexpressions, functions, native programs, .NET calls, ...).
// Semantics follow PowerShell 7 on a FileSystem provider rooted at /workspace (backslashes are accepted as path
// separators, as pwsh does on Unix). Output uses the default views, calibrated on recorded PowerShell sessions:
//   Get-ChildItem:  "    Directory: P", blank, "Mode  LastWriteTime  Length Name" table (7 / 26 / 14 widths)
//   Select-Object:  auto-sized table (numbers right-aligned), -ExpandProperty: raw values
//   errors:         "Cmdlet: message" (concise view); the call's exit status is 1 if any error was written.
// Leading/trailing blank lines of the whole output are trimmed (as agent harnesses do).
#pragma once
#include "sbx_sh_exec.h"

enum { PV_STR, PV_NUM, PV_BOOL, PV_ITEM, PV_MATCH, PV_PATHINFO, PV_MEASURE };
enum { PP_NAME, PP_FULLNAME, PP_LENGTH, PP_LASTWRITE, PP_EXT, PP_BASENAME, PP_ISDIR, PP_MODE, PP_DIRNAME, PP_LINE,
       PP_LINENUM, PP_PATH, PP_FILENAME, PP_COUNT, PP_NONE };

struct PsVal {
    uint8_t kind; bool b;
    int64_t num;
    const uint8_t *s; uint32_t n;          // string; match: Line
    int idx;                               // item: inode (-2 = workspace root)
    uint32_t line;                         // match: line number
    const uint8_t *path; uint32_t np;      // match: display path; pathinfo: path
};
struct PsStream { PsVal *v; int n, cap; int props[8]; int nprops; };   // nprops > 0: a Select-Object projection

struct PsArg { const uint8_t *p; uint32_t n; bool param; bool sb; };   // param: "-Name" (p excludes '-'); sb: {script}
struct PsCmd { int a0, na; char sep; int redir_out; uint32_t ro_off, ro_len; bool ro_app; int r2; };  // r2: 0 keep, 1 null, 2 -> stdout

struct SbxPs {
    SbxCtx *C;
    uint8_t cwd[SBX_PATH_MAX]; uint32_t ncwd;
    bool silent;                           // $ErrorActionPreference = 'SilentlyContinue'
    bool err;                              // an error record was written
    const char *why;
    SbxVar var[16]; int nvar;
    // parse
    PsArg arg[512]; int narg;
    PsCmd cmd[96]; int ncmd;
};

// ------------------------------------------------------------------ small helpers
SBX_HD static inline bool ps_ieq(const uint8_t *a, uint32_t na, const char *b) {
    uint32_t nb = sbx_strlen(b);
    if (na != nb) return false;
    for (uint32_t k = 0; k < na; k++) if (sbx_lower(a[k]) != sbx_lower((uint8_t)b[k])) return false;
    return true;
}
// parameter name match: exact or unique prefix of `full` (PowerShell allows abbreviations)
SBX_HD static inline bool ps_pmatch(const PsArg &a, const char *full) {
    uint32_t nf = sbx_strlen(full);
    if (!a.param || a.n == 0 || a.n > nf) return false;
    for (uint32_t k = 0; k < a.n; k++) if (sbx_lower(a.p[k]) != sbx_lower((uint8_t)full[k])) return false;
    return true;
}
SBX_HD static inline bool ps_push(SbxPs *P, PsStream *s, const PsVal &v) {
    if (s->n >= s->cap) {
        int nc = s->cap ? 2 * s->cap : 64;
        PsVal *nv = (PsVal *)sbx_alloc(P->C->A, sizeof(PsVal) * nc);
        if (!nv) return false;
        for (int k = 0; k < s->n; k++) nv[k] = s->v[k];
        s->v = nv; s->cap = nc;
    }
    s->v[s->n++] = v;
    return true;
}
SBX_HD static inline PsVal ps_str(const uint8_t *p, uint32_t n) { PsVal v; memset(&v, 0, sizeof(v)); v.kind = PV_STR; v.s = p; v.n = n; v.idx = -1; return v; }
SBX_HD static inline PsVal ps_item(int idx) { PsVal v; memset(&v, 0, sizeof(v)); v.kind = PV_ITEM; v.idx = idx; return v; }

SBX_HD static inline void ps_error(SbxPs *P, const char *cmdlet, const char *a, const uint8_t *x, uint32_t nx, const char *b, bool silent) {
    if (silent || P->silent) return;
    SbxBuf *o = P->C->out;
    sb_s(o, cmdlet); sb_s(o, ": "); sb_s(o, a); if (x) sb_put(o, x, nx); sb_s(o, b); sb_c(o, '\n');
    P->err = true;
}

// workspace path of a PowerShell path argument: backslashes are separators; ~ is home (/workspace)
SBX_HD static inline int ps_path(SbxPs *P, const uint8_t *p, uint32_t n, uint8_t *rel) {
    uint8_t *t = (uint8_t *)sbx_alloc(P->C->A, (uint64_t)n + SBX_ROOT_LEN + 2);
    if (!t) return -1;
    uint32_t o = 0;
    if (n && p[0] == '~') { for (uint32_t k = 0; k < SBX_ROOT_LEN; k++) t[o++] = SBX_ROOT[k]; p++; n--; }
    for (uint32_t k = 0; k < n; k++) t[o++] = p[k] == '\\' ? '/' : p[k];
    return sbx_path_norm(P->cwd, P->ncwd, t, o, rel);
}
SBX_HD static inline bool ps_has_wild(const uint8_t *p, uint32_t n) {
    for (uint32_t k = 0; k < n; k++) if (p[k] == '*' || p[k] == '?' || p[k] == '[') return true;
    return false;
}

// ------------------------------------------------------------------ properties
SBX_HD static inline int ps_prop_id(const uint8_t *p, uint32_t n) {
    static const char *names[] = {"Name", "FullName", "Length", "LastWriteTime", "Extension", "BaseName", "PSIsContainer",
                                  "Mode", "DirectoryName", "Line", "LineNumber", "Path", "Filename", "Count"};
    for (int k = 0; k < 14; k++) if (ps_ieq(p, n, names[k])) return k;
    return PP_NONE;
}
SBX_HD static inline const char *ps_prop_name(int id) {
    static const char *names[] = {"Name", "FullName", "Length", "LastWriteTime", "Extension", "BaseName", "PSIsContainer",
                                  "Mode", "DirectoryName", "Line", "LineNumber", "Path", "Filename", "Count"};
    return id < 14 ? names[id] : "";
}
SBX_HD static inline bool ps_isdir(SbxPs *P, const PsVal &v) { return v.idx == -2 || (v.idx >= 0 && (P->C->V->ino[v.idx].flags & SBX_I_DIR)); }
SBX_HD static inline void ps_item_name(SbxPs *P, const PsVal &v, const uint8_t **p, uint32_t *n) {
    if (v.idx < 0) { *p = (const uint8_t *)"workspace"; *n = 9; return; }
    const SbxInode &I = P->C->V->ino[v.idx];
    const uint8_t *pp = P->C->V->paths + I.path_off; uint32_t b = I.path_len;
    while (b > 0 && pp[b - 1] != '/') b--;
    *p = pp + b; *n = I.path_len - b;
}
// a property value as display text (numbers in decimal); returns false if the object has no such property
SBX_HD static inline bool ps_prop(SbxPs *P, const PsVal &v, int id, SbxBuf *o, bool *numeric) {
    *numeric = false;
    if (v.kind == PV_ITEM) {
        const uint8_t *nm; uint32_t nn; ps_item_name(P, v, &nm, &nn);
        bool dir = ps_isdir(P, v);
        switch (id) {
        case PP_NAME: sb_put(o, nm, nn); return true;
        case PP_FULLNAME:
            if (v.idx < 0) sb_s(o, SBX_ROOT); else sb_abspath(o, P->C->V, v.idx);
            return true;
        case PP_LENGTH: if (dir) return true; *numeric = true; sb_u(o, P->C->V->ino[v.idx].size); return true;
        case PP_LASTWRITE: sb_s(o, "01-01-2026 12:00:00 AM"); return true;
        case PP_EXT: case PP_BASENAME: {
            uint32_t d = nn; while (d > 0 && nm[d - 1] != '.') d--;
            if (dir || d <= 1) { if (id == PP_BASENAME) sb_put(o, nm, nn); return true; }
            if (id == PP_EXT) sb_put(o, nm + d - 1, nn - d + 1); else sb_put(o, nm, d - 1);
            return true;
        }
        case PP_ISDIR: sb_s(o, dir ? "True" : "False"); return true;
        case PP_MODE: sb_s(o, dir ? "d----" : "-a---"); return true;
        case PP_DIRNAME: {
            if (v.idx < 0) return true;
            const SbxInode &I = P->C->V->ino[v.idx];
            uint32_t b = I.path_len; while (b > 0 && P->C->V->paths[I.path_off + b - 1] != '/') b--;
            sb_relpath(o, P->C->V->paths + I.path_off, b ? b - 1 : 0);
            return true;
        }
        }
        return false;
    }
    if (v.kind == PV_MATCH) {
        switch (id) {
        case PP_LINE: sb_put(o, v.s, v.n); return true;
        case PP_LINENUM: *numeric = true; sb_u(o, v.line); return true;
        case PP_PATH: sb_put(o, v.path, v.np); return true;
        case PP_FILENAME: { uint32_t b = v.np; while (b > 0 && v.path[b - 1] != '/') b--; sb_put(o, v.path + b, v.np - b); return true; }
        }
        return false;
    }
    if (v.kind == PV_STR && id == PP_LENGTH) { *numeric = true; uint32_t c = 0; for (uint32_t k = 0; k < v.n; k++) c += (v.s[k] & 0xC0) != 0x80; sb_u(o, c); return true; }
    if (v.kind == PV_MEASURE && id == PP_COUNT) { *numeric = true; sb_i(o, v.num); return true; }
    if (v.kind == PV_PATHINFO && id == PP_PATH) { sb_put(o, v.path, v.np); return true; }
    return false;
}

// ------------------------------------------------------------------ parsing
SBX_HD static inline bool ps_wordch(uint8_t c) {
    return !(c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ';' || c == '|' || c == '&' || c == '(' || c == ')' ||
             c == '{' || c == '}' || c == ',' || c == '>' || c == '<');
}

// Expand a double-quoted string body: `x escapes, $var, ${var}, $env:X (empty), $null. $(..) is unsupported.
SBX_HD static inline int ps_expand_dq(SbxPs *P, const uint8_t *s, uint32_t n, uint8_t *out) {
    uint32_t o = 0;
    for (uint32_t i = 0; i < n;) {
        uint8_t c = s[i];
        if (c == '`' && i + 1 < n) {
            uint8_t e = s[i + 1];
            out[o++] = e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == '0' ? 0 : e;
            i += 2; continue;
        }
        if (c == '"' && i + 1 < n && s[i + 1] == '"') { out[o++] = '"'; i += 2; continue; }
        if (c == '$' && i + 1 < n) {
            if (s[i + 1] == '(') return -1;
            uint32_t j = i + 1, a, b;
            if (s[j] == '{') { a = j + 1; while (j < n && s[j] != '}') j++; b = j; j++; }
            else { a = j; while (j < n && (((s[j] | 0x20) >= 'a' && (s[j] | 0x20) <= 'z') || (s[j] >= '0' && s[j] <= '9') || s[j] == '_' || s[j] == ':')) j++; b = j; }
            if (b == a) { out[o++] = '$'; i++; continue; }
            for (int k = 0; k < P->nvar; k++) if (sbx_eq(P->var[k].name, P->var[k].nlen, s + a, b - a)) { for (uint32_t q = 0; q < P->var[k].vlen; q++) out[o++] = P->var[k].val[q]; }
            i = j; continue;
        }
        out[o++] = c; i++;
    }
    return (int)o;
}

SBX_HD static inline const SbxVar *ps_var(SbxPs *P, const uint8_t *n, uint32_t len) {
    for (int k = 0; k < P->nvar; k++) {
        const SbxVar &v = P->var[k];
        if (v.nlen != len) continue;
        bool eq = true; for (uint32_t q = 0; q < len && eq; q++) eq = sbx_lower(v.name[q]) == sbx_lower(n[q]);
        if (eq) return &v;
    }
    return 0;
}

// One value token at s[i]: a quoted string, a bare word or $var. Appends to the arg list.
SBX_HD static inline int ps_value(SbxPs *P, const uint8_t *s, uint32_t n, uint32_t *ip) {
    uint32_t i = *ip;
    uint64_t vmax = 0, ndollar = 0;
    for (int k = 0; k < P->nvar; k++) if (P->var[k].vlen > vmax) vmax = P->var[k].vlen;
    for (uint32_t k = i; k < n; k++) ndollar += s[k] == '$';
    uint8_t *buf = (uint8_t *)sbx_alloc(P->C->A, (uint64_t)(n - i) + 16 + ndollar * vmax);
    if (!buf) { P->why = "out of memory"; return -1; }
    uint32_t o = 0;
    bool any = false;
    while (i < n && ps_wordch(s[i])) {
        uint8_t c = s[i];
        if (c == '\'') {
            i++;
            while (i < n) { if (s[i] == '\'') { if (i + 1 < n && s[i + 1] == '\'') { buf[o++] = '\''; i += 2; continue; } break; } buf[o++] = s[i++]; }
            if (i >= n) { P->why = "unterminated string"; return -1; }
            i++; any = true; continue;
        }
        if (c == '"') {
            uint32_t a = ++i;
            while (i < n && !(s[i] == '"' && !(i + 1 < n && s[i + 1] == '"'))) { if (s[i] == '`' || (s[i] == '"' && s[i + 1] == '"')) i++; i++; }
            if (i >= n) { P->why = "unterminated string"; return -1; }
            int m = ps_expand_dq(P, s + a, i - a, buf + o);
            if (m < 0) { P->why = "subexpression"; return -1; }
            o += (uint32_t)m; i++; any = true; continue;
        }
        if (c == '$' && o == 0 && !any) {
            uint32_t a = i + 1, j = a;
            while (j < n && (((s[j] | 0x20) >= 'a' && (s[j] | 0x20) <= 'z') || (s[j] >= '0' && s[j] <= '9') || s[j] == '_' || s[j] == ':')) j++;
            if (j < n && (s[j] == '(' || s[j] == '.' || s[j] == '[')) { P->why = "expression"; return -1; }
            if (ps_ieq(s + a, j - a, "null")) { i = j; any = true; continue; }
            if (ps_ieq(s + a, j - a, "true") || ps_ieq(s + a, j - a, "false")) { for (uint32_t q = a; q < j; q++) buf[o++] = s[q]; i = j; any = true; continue; }
            const SbxVar *v = ps_var(P, s + a, j - a);
            if (!v) { P->why = "unknown variable"; return -1; }
            for (uint32_t q = 0; q < v->vlen; q++) buf[o++] = v->val[q];
            i = j; any = true; continue;
        }
        if (c == '`' && i + 1 < n) { buf[o++] = s[i + 1]; i += 2; continue; }
        if (c == '@' || c == '[' ) { P->why = "expression"; return -1; }
        buf[o++] = c; i++; any = true;
    }
    if (P->narg >= 512) return -1;
    P->arg[P->narg++] = PsArg{buf, o, false, false};
    *ip = i;
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_parse(SbxPs *P, const uint8_t *s, uint32_t n) {
    P->narg = P->ncmd = 0;
    uint32_t i = 0;
    PsCmd *cur = 0;
    auto endcmd = [&](char sep) { if (cur) { cur->sep = sep; cur = 0; } };
    while (i < n) {
        uint8_t c = s[i];
        if (c == ' ' || c == '\t' || c == '\r') { i++; continue; }
        if (c == '`' && i + 1 < n && (s[i + 1] == '\n' || s[i + 1] == '\r')) { i += 2; continue; }
        if (c == '#') { while (i < n && s[i] != '\n') i++; continue; }
        if (c == '<' && i + 1 < n && s[i + 1] == '#') { P->why = "block comment"; return SBX_UNSUPPORTED; }
        if (c == '\n' || c == ';') { endcmd(';'); i++; continue; }
        if (c == '|') {
            if (i + 1 < n && s[i + 1] == '|') { endcmd('O'); i += 2; continue; }
            if (!cur) { P->why = "syntax"; return SBX_UNSUPPORTED; }
            endcmd('|'); i++; continue;
        }
        if (c == '&') {
            if (i + 1 < n && s[i + 1] == '&') { endcmd('A'); i += 2; continue; }
            P->why = "call operator"; return SBX_UNSUPPORTED;
        }
        if (c == '(' || c == ')' || c == '}') { P->why = "subexpression"; return SBX_UNSUPPORTED; }
        // redirections: >, >>, 2>&1, 2>$null, *>
        {
            uint32_t j = i; int fd = 1;
            if ((c == '2' || c == '*' || c == '1') && i + 1 < n && s[i + 1] == '>' && (i == 0 || s[i - 1] == ' ' || s[i - 1] == '\t')) { fd = c == '2' ? 2 : c == '*' ? 3 : 1; j = i + 1; }
            if (s[j] == '>' && (j == i || fd != 1 || c == '1')) {
                if (!cur) { P->why = "syntax"; return SBX_UNSUPPORTED; }
                bool app = j + 1 < n && s[j + 1] == '>';
                j += app ? 2 : 1;
                if (j < n && s[j] == '&' && j + 1 < n && s[j + 1] == '1') { if (fd == 2) cur->r2 = 2; j += 2; i = j; continue; }
                while (j < n && (s[j] == ' ' || s[j] == '\t')) j++;
                if (j + 5 <= n && ps_ieq(s + j, 5, "$null")) { if (fd == 2) cur->r2 = 1; else if (fd == 3) { cur->r2 = 1; cur->redir_out = 2; } else cur->redir_out = 2; i = j + 5; continue; }
                int na0 = P->narg;
                if (ps_value(P, s, n, &j) < 0) return SBX_UNSUPPORTED;
                if (fd == 2) { P->why = "stderr to file"; return SBX_UNSUPPORTED; }
                cur->redir_out = 1; cur->ro_off = (uint32_t)(P->arg[na0].p - s); cur->ro_len = P->arg[na0].n; cur->ro_app = app;
                // keep the expanded target as a pseudo-arg outside the command's range
                cur->ro_off = (uint32_t)na0; P->narg = na0 + 1;
                if (fd == 3) cur->r2 = 2;
                i = j; continue;
            }
        }
        if (!cur) {
            if (P->ncmd >= 96) return SBX_UNSUPPORTED;
            cur = &P->cmd[P->ncmd++];
            cur->a0 = P->narg; cur->na = 0; cur->sep = 0; cur->redir_out = 0; cur->r2 = 0; cur->ro_off = 0; cur->ro_len = 0; cur->ro_app = false;
            // assignment: $name = value
            if (c == '$') {
                uint32_t a = i + 1, j = a;
                while (j < n && (((s[j] | 0x20) >= 'a' && (s[j] | 0x20) <= 'z') || (s[j] >= '0' && s[j] <= '9') || s[j] == '_')) j++;
                uint32_t k = j; while (k < n && (s[k] == ' ' || s[k] == '\t')) k++;
                if (k < n && s[k] == '=' && !(k + 1 < n && s[k + 1] == '=')) {
                    k++; while (k < n && (s[k] == ' ' || s[k] == '\t')) k++;
                    int na0 = P->narg;
                    if (ps_value(P, s, n, &k) < 0) return SBX_UNSUPPORTED;
                    if (k < n && !(s[k] == '\n' || s[k] == ';' || s[k] == ' ' || s[k] == '\r')) { P->why = "expression"; return SBX_UNSUPPORTED; }
                    // encode as a pseudo command "=", name, value
                    if (P->narg + 2 > 512) return SBX_UNSUPPORTED;
                    PsArg val = P->arg[na0];
                    // literal assignment: bind now, so later words of the script expand it (parse-time expansion)
                    if (j - a <= 31) {
                        SbxVar *x = 0;
                        for (int q = 0; q < P->nvar; q++) if (sbx_eq(P->var[q].name, P->var[q].nlen, s + a, j - a)) x = &P->var[q];
                        if (!x && P->nvar < 16) { x = &P->var[P->nvar++]; for (uint32_t q = 0; q < j - a; q++) x->name[q] = s[a + q]; x->nlen = j - a; }
                        if (x) { x->val = val.p; x->vlen = val.n; }
                    }
                    P->arg[na0] = PsArg{(const uint8_t *)"=", 1, false, false};
                    P->arg[na0 + 1] = PsArg{s + a, j - a, false, false};
                    P->arg[na0 + 2] = val;
                    P->narg = na0 + 3; cur->na = 3;
                    i = k; continue;
                }
            }
        }
        if (cur && cur->redir_out && c != '{') { P->why = "arguments after a redirection"; return SBX_UNSUPPORTED; }
        if (c == '{') {           // a script block (only simple Where-Object filters are understood)
            uint32_t a = ++i; int d = 1;
            while (i < n && d) { if (s[i] == '{') d++; else if (s[i] == '}') d--; if (d) i++; }
            if (i >= n) { P->why = "script block"; return SBX_UNSUPPORTED; }
            if (P->narg >= 512) return SBX_UNSUPPORTED;
            P->arg[P->narg++] = PsArg{s + a, i - a, false, true}; cur->na++;
            i++; continue;
        }
        if (c == '-' && i + 1 < n && (((s[i + 1] | 0x20) >= 'a' && (s[i + 1] | 0x20) <= 'z'))) {
            uint32_t a = i + 1, j = a;
            while (j < n && ps_wordch(s[j]) && s[j] != ':') j++;
            if (P->narg >= 511) return SBX_UNSUPPORTED;
            P->arg[P->narg++] = PsArg{s + a, j - a, true, false}; cur->na++;
            i = j;
            if (i < n && s[i] == ':') {           // -Name:value
                i++;
                if (ps_value(P, s, n, &i) < 0) return SBX_UNSUPPORTED;
                cur->na++;
            }
            continue;
        }
        if (cur && cur->redir_out) { P->why = "arguments after a redirection"; return SBX_UNSUPPORTED; }
        if (c == ',') {           // array continuation: mark by a "," argument
            if (P->narg >= 512) return SBX_UNSUPPORTED;
            P->arg[P->narg++] = PsArg{(const uint8_t *)",", 1, false, false}; cur->na++;
            i++; continue;
        }
        if (ps_value(P, s, n, &i) < 0) return SBX_UNSUPPORTED;
        cur->na++;
    }
    endcmd(0);
    if (P->ncmd && P->cmd[P->ncmd - 1].sep == '|') { P->why = "empty pipe element"; return SBX_UNSUPPORTED; }   // a trailing '|'
    return 0;
}

// ------------------------------------------------------------------ argument binding
// Values of a command: named parameters (with following values, commas joining arrays) and positionals.
struct PsBind {
    const PsArg *a; int na;
    bool used[64];
};
// values of parameter `full` (first match): returns the count, fills vals; switch params return 1 with no value
SBX_HD static inline int ps_named(PsBind *B, const char *full, const PsArg **vals, int cap, bool is_switch) {
    for (int k = 0; k < B->na; k++) {
        if (!ps_pmatch(B->a[k], full)) continue;
        B->used[k] = true;
        if (is_switch) {
            if (k + 1 < B->na && !B->a[k + 1].param && (ps_ieq(B->a[k + 1].p, B->a[k + 1].n, "$false") || ps_ieq(B->a[k + 1].p, B->a[k + 1].n, "$true"))) {
                B->used[k + 1] = true;
                return ps_ieq(B->a[k + 1].p, B->a[k + 1].n, "$true") ? 1 : 0;
            }
            return 1;
        }
        int c = 0, j = k + 1;
        while (j < B->na && !B->a[j].param && c < cap) {
            if (B->a[j].n == 1 && B->a[j].p[0] == ',' && !B->a[j].sb) { B->used[j] = true; j++; continue; }
            vals[c++] = &B->a[j]; B->used[j] = true; j++;
            if (!(j < B->na && B->a[j].n == 1 && B->a[j].p[0] == ',')) break;
        }
        return c ? c : -1;
    }
    return 0;
}
// positional values not consumed by named parameters (commas join an array into one position)
SBX_HD static inline int ps_positional(PsBind *B, int pos, const PsArg **vals, int cap) {
    int p = 0, c = 0;
    for (int k = 0; k < B->na; k++) {
        if (B->used[k] || B->a[k].param) continue;
        if (B->a[k].n == 1 && B->a[k].p[0] == ',') continue;
        if (p == pos && c < cap) vals[c++] = &B->a[k];
        bool more = k + 1 < B->na && B->a[k + 1].n == 1 && B->a[k + 1].p[0] == ',' && !B->used[k + 1];
        if (!more) p++;
        if (p > pos) break;
    }
    return c;
}
SBX_HD static inline bool ps_unknown_params(PsBind *B, SbxPs *P) {
    for (int k = 0; k < B->na; k++) if (B->a[k].param && !B->used[k]) { P->why = "parameter"; return true; }
    return false;
}

// ------------------------------------------------------------------ cmdlets
#define PS_CAP 64

SBX_HD static inline bool ps_silent(PsBind *B) {
    const PsArg *v[2];
    int k = ps_named(B, "ErrorAction", v, 2, false);
    if (k <= 0) { for (int q = 0; q < B->na; q++) if (ps_pmatch(B->a[q], "ea")) { B->used[q] = true; if (q + 1 < B->na) { B->used[q + 1] = true; v[0] = &B->a[q + 1]; k = 1; } } }
    return k > 0 && (ps_ieq(v[0]->p, v[0]->n, "SilentlyContinue") || ps_ieq(v[0]->p, v[0]->n, "Ignore") || ps_ieq(v[0]->p, v[0]->n, "0"));
}

// resolve a path argument, expanding wildcards in its last segment; appends inode indices (-2 = root)
SBX_HD static inline int ps_resolve(SbxPs *P, const PsArg *a, int *out, int cap, bool *wild) {
    uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX);
    *wild = ps_has_wild(a->p, a->n);
    int r = ps_path(P, a->p, a->n, rel);
    if (r < 0) return -1;
    SbxVfs *V = P->C->V;
    if (!*wild) {
        if (r == 0) { out[0] = -2; return 1; }
        int i = sbx_vfs_lookup(V, rel, (uint32_t)r);
        if (i < 0) return 0;
        out[0] = i; return 1;
    }
    uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
    uint32_t dl = pl ? pl - 1 : 0;
    for (uint32_t q = 0; q < dl; q++) if (rel[q] == '*' || rel[q] == '?' || rel[q] == '[') { P->why = "wildcard directory"; return -1; }
    int m = 0;
    uint64_t work = 0;
    for (uint32_t c = sbx_vfs_child_head(V, rel, dl); c && m < cap; c = V->ino[c - 1].next_sib) {
        const SbxInode &I = V->ino[c - 1];
        if (I.flags & SBX_I_DEAD) continue;
        uint32_t s0 = dl ? dl + 1 : 0;
        if (sbx_fnmatch(rel + pl, (int)((uint32_t)r - pl), V->paths + I.path_off + s0, (int)(I.path_len - s0), true, &work)) out[m++] = (int)(c - 1);
        if (work > SBX_MATCH_WORK) { P->why = "wildcard too expensive"; return -1; }
    }
    return m;
}

SBX_HD static inline void ps_sort_items(SbxPs *P, int *ix, int m) {
    SbxVfs *V = P->C->V;
    sbx_sort(ix, m, [&](int x, int y) {
        const SbxInode &A = V->ino[x], &B = V->ino[y];
        uint32_t a = A.path_len, b = B.path_len;
        while (a > 0 && V->paths[A.path_off + a - 1] != '/') a--;
        while (b > 0 && V->paths[B.path_off + b - 1] != '/') b--;
        const uint8_t *pa = V->paths + A.path_off + a, *pb = V->paths + B.path_off + b;
        uint32_t na = A.path_len - a, nb = B.path_len - b, q = na < nb ? na : nb;
        // directories first, then case-insensitive name order (the FileSystem provider's listing)
        bool da = A.flags & SBX_I_DIR, db = B.flags & SBX_I_DIR;
        if (da != db) return da;
        for (uint32_t k = 0; k < q; k++) { uint8_t u = sbx_lower(pa[k]), w = sbx_lower(pb[k]); if (u != w) return u < w; }
        return na < nb;
    });
}

SBX_HD static SBX_NOINLINE int ps_gci(SbxPs *P, PsBind *B, PsStream *out) {
    const PsArg *pv[PS_CAP], *fv[1], *dv[1];
    bool silent = ps_silent(B);
    int np = ps_named(B, "Path", pv, PS_CAP, false);
    if (np <= 0) np = ps_named(B, "LiteralPath", pv, PS_CAP, false);
    bool rec = ps_named(B, "Recurse", 0, 0, true) > 0, force = ps_named(B, "Force", 0, 0, true) > 0;
    bool names = ps_named(B, "Name", 0, 0, true) > 0, files = ps_named(B, "File", 0, 0, true) > 0, dirs = ps_named(B, "Directory", 0, 0, true) > 0;
    int nf = ps_named(B, "Filter", fv, 1, false);
    int nd = ps_named(B, "Depth", dv, 1, false);
    long depth = -1;
    if (nd > 0) { SbxArg x{dv[0]->p, dv[0]->n}; if (!sh_num(x, &depth)) return SBX_UNSUPPORTED; rec = true; }
    if (np <= 0) np = ps_positional(B, 0, pv, PS_CAP);
    if (nf <= 0) { const PsArg *f2[1]; if (ps_positional(B, 1, f2, 1) == 1) { fv[0] = f2[0]; nf = 1; } }
    if (ps_named(B, "Include", 0, 0, false) || ps_named(B, "Exclude", 0, 0, false)) { P->why = "Include/Exclude"; return SBX_UNSUPPORTED; }
    if (ps_unknown_params(B, P)) return SBX_UNSUPPORTED;
    PsArg dot{(const uint8_t *)".", 1, false, false};
    SbxVfs *V = P->C->V;
    int *ix = (int *)sbx_alloc(P->C->A, 4ull * (V->n_ino + 4));
    int *top = (int *)sbx_alloc(P->C->A, 4ull * (V->n_ino + 4));
    if (!ix || !top) return SBX_UNSUPPORTED;
    uint64_t gwork = 0;
    for (int q = 0; q < (np > 0 ? np : 1); q++) {
        const PsArg *a = np > 0 ? pv[q] : &dot;
        bool wild;
        int m = ps_resolve(P, a, top, (int)V->n_ino + 2, &wild);
        if (m < 0) return SBX_UNSUPPORTED;
        if (m == 0) {
            if (!wild) { uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX); int r = ps_path(P, a->p, a->n, rel); if (r < 0) return SBX_UNSUPPORTED;
                         SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
                         ps_error(P, "Get-ChildItem", "Cannot find path '", t.p, t.n, "' because it does not exist.", silent); }
            continue;
        }
        for (int t = 0; t < m; t++) {
            int root = top[t];
            bool rootdir = root == -2 || (V->ino[root].flags & SBX_I_DIR);
            if (!rootdir) {   // a file path lists the file itself
                if (!dirs && (nf <= 0 || sbx_fnmatch(fv[0]->p, (int)fv[0]->n, V->paths + V->ino[root].path_off, (int)V->ino[root].path_len, true, &gwork))) {
                    PsVal v = ps_item(root);
                    if (names) { const uint8_t *nm; uint32_t nn; ps_item_name(P, v, &nm, &nn); v = ps_str(nm, nn); }
                    if (!ps_push(P, out, v)) return SBX_UNSUPPORTED;
                }
                continue;
            }
            const uint8_t *rp = root == -2 ? (const uint8_t *)"" : V->paths + V->ino[root].path_off;
            uint32_t rn = root == -2 ? 0 : V->ino[root].path_len;
            // directories in breadth order per level, like the provider: list a dir, then recurse into its subdirs
            int queue_n = 0, qh = 0;
            int *queue = (int *)sbx_alloc(P->C->A, 4ull * (V->n_ino + 4));
            if (!queue) return SBX_UNSUPPORTED;
            queue[queue_n++] = root;
            while (qh < queue_n) {
                int d = queue[qh++];
                const uint8_t *dp = d == -2 ? (const uint8_t *)"" : V->paths + V->ino[d].path_off;
                uint32_t dn = d == -2 ? 0 : V->ino[d].path_len;
                int lvl = 0; for (uint32_t z = rn; z < dn; z++) if (dp[z] == '/') lvl++;
                int k2 = 0;
                uint32_t c0 = d == -2 ? V->root_head : V->ino[d].child_head;
                for (uint32_t c = c0; c; c = V->ino[c - 1].next_sib) {
                    const SbxInode &I = V->ino[c - 1];
                    if (I.flags & SBX_I_DEAD) continue;
                    uint32_t s0 = dn ? dn + 1 : 0;
                    if (!force && V->paths[I.path_off + s0] == '.') continue;   // dot-files are hidden on Unix
                    ix[k2++] = (int)(c - 1);
                }
                ps_sort_items(P, ix, k2);
                for (int k = 0; k < k2; k++) {
                    const SbxInode &I = V->ino[ix[k]];
                    bool isd = I.flags & SBX_I_DIR;
                    const uint8_t *nm = V->paths + I.path_off + (dn ? dn + 1 : 0); uint32_t nn = I.path_len - (dn ? dn + 1 : 0);
                    bool keep = (!files || !isd) && (!dirs || isd) && (nf <= 0 || sbx_fnmatch(fv[0]->p, (int)fv[0]->n, nm, (int)nn, true, &gwork));
                    if (gwork > SBX_MATCH_WORK) { P->why = "-Filter too expensive"; return SBX_UNSUPPORTED; }
                    if (keep) {
                        PsVal v = ps_item(ix[k]);
                        if (names) {   // relative to the listed root
                            uint32_t s0 = rn ? rn + 1 : 0;
                            v = ps_str(V->paths + I.path_off + s0, I.path_len - s0);
                        }
                        if (!ps_push(P, out, v)) return SBX_UNSUPPORTED;
                    }
                    if (rec && isd && (depth < 0 || lvl < depth)) queue[queue_n++] = ix[k];
                }
            }
            (void)rp;
        }
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_gc(SbxPs *P, PsBind *B, PsStream *out) {
    const PsArg *pv[PS_CAP], *hv[1], *tv[1];
    bool silent = ps_silent(B);
    int np = ps_named(B, "Path", pv, PS_CAP, false);
    if (np <= 0) np = ps_named(B, "LiteralPath", pv, PS_CAP, false);
    int nh = ps_named(B, "TotalCount", hv, 1, false);
    if (nh <= 0) nh = ps_named(B, "Head", hv, 1, false);
    if (nh <= 0) nh = ps_named(B, "First", hv, 1, false);
    int nt = ps_named(B, "Tail", tv, 1, false);
    if (nt <= 0) nt = ps_named(B, "Last", tv, 1, false);
    bool raw = ps_named(B, "Raw", 0, 0, true) > 0;
    { const PsArg *ev[1]; ps_named(B, "Encoding", ev, 1, false); }
    if (np <= 0) np = ps_positional(B, 0, pv, PS_CAP);
    if (ps_unknown_params(B, P) || np <= 0) return SBX_UNSUPPORTED;
    long head = -1, tail = -1;
    if (nh > 0) { SbxArg x{hv[0]->p, hv[0]->n}; if (!sh_num(x, &head)) return SBX_UNSUPPORTED; }
    if (nt > 0) { SbxArg x{tv[0]->p, tv[0]->n}; if (!sh_num(x, &tail)) return SBX_UNSUPPORTED; }
    SbxVfs *V = P->C->V;
    int ix[PS_CAP];
    for (int q = 0; q < np; q++) {
        bool wild;
        int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
        if (m < 0) return SBX_UNSUPPORTED;
        if (m == 0) {
            uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX); int r = ps_path(P, pv[q]->p, pv[q]->n, rel); if (r < 0) return SBX_UNSUPPORTED;
            SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
            ps_error(P, "Get-Content", "Cannot find path '", t.p, t.n, "' because it does not exist.", silent);
            continue;
        }
        for (int t = 0; t < m; t++) {
            if (ix[t] == -2 || (V->ino[ix[t]].flags & SBX_I_DIR)) {
                SbxBuf b; b.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
                if (ix[t] == -2) sb_s(&b, SBX_ROOT); else sb_abspath(&b, V, ix[t]);
                ps_error(P, "Get-Content", "Unable to get content because it is a directory: '", b.p, b.n, "'. Please use 'Get-ChildItem' instead.", silent);
                continue;
            }
            const uint8_t *d = sbx_vfs_data(V, ix[t]); uint32_t n = V->ino[ix[t]].size;
            if (raw) { if (n && !ps_push(P, out, ps_str(d, n))) return SBX_UNSUPPORTED; continue; }
            long lines = 0; for (uint32_t k = 0; k < n; k++) if (d[k] == '\n') lines++;
            if (n && d[n - 1] != '\n') lines++;
            long a0 = 0, a1 = lines;
            if (head >= 0) a1 = head < lines ? head : lines;
            if (tail >= 0) a0 = lines - tail > 0 ? lines - tail : 0;
            long ln = 0;
            for (uint32_t k = 0; k < n && ln < a1;) {
                uint32_t e = k; while (e < n && d[e] != '\n') e++;
                uint32_t e2 = e; if (e2 > k && d[e2 - 1] == '\r') e2--;
                if (ln >= a0 && !ps_push(P, out, ps_str(d + k, e2 - k))) return SBX_UNSUPPORTED;
                ln++; k = e + 1;
            }
        }
    }
    return 0;
}

// text of a value as Out-File/Set-Content writes it (strings verbatim; other objects by their default string)
SBX_HD static inline void ps_tostring(SbxPs *P, const PsVal &v, SbxBuf *o) {
    bool num;
    if (v.kind == PV_STR) sb_put(o, v.s, v.n);
    else if (v.kind == PV_NUM) sb_i(o, v.num);
    else if (v.kind == PV_BOOL) sb_s(o, v.b ? "True" : "False");
    else if (v.kind == PV_ITEM) ps_prop(P, v, PP_FULLNAME, o, &num);
    else if (v.kind == PV_MATCH) { sb_put(o, v.path, v.np); sb_c(o, ':'); sb_u(o, v.line); sb_c(o, ':'); sb_put(o, v.s, v.n); }
    else if (v.kind == PV_PATHINFO) sb_put(o, v.path, v.np);
}

SBX_HD static SBX_NOINLINE int ps_setcontent(SbxPs *P, PsBind *B, const PsStream *in, bool append, bool outfile) {
    const PsArg *pv[PS_CAP], *vv[PS_CAP], *ev[1];
    int np = ps_named(B, outfile ? "FilePath" : "Path", pv, PS_CAP, false);
    if (np <= 0 && outfile) np = ps_named(B, "Path", pv, PS_CAP, false);
    int nv = ps_named(B, outfile ? "InputObject" : "Value", vv, PS_CAP, false);
    bool nonl = ps_named(B, "NoNewline", 0, 0, true) > 0;
    if (outfile && ps_named(B, "Append", 0, 0, true) > 0) append = true;
    ps_named(B, "Encoding", ev, 1, false); ps_named(B, "Force", 0, 0, true);
    if (np <= 0) np = ps_positional(B, 0, pv, PS_CAP);
    if (nv <= 0 && !outfile) nv = ps_positional(B, 1, vv, PS_CAP);
    if (ps_unknown_params(B, P) || np != 1) return SBX_UNSUPPORTED;
    uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX);
    int r = ps_path(P, pv[0]->p, pv[0]->n, rel);
    if (r <= 0) return SBX_UNSUPPORTED;
    if (outfile && in && in->n && in->v[0].kind != PV_STR && in->v[0].kind != PV_NUM) { P->why = "Out-File of objects"; return SBX_UNSUPPORTED; }
    SbxVfs *V = P->C->V;
    int ex = sbx_vfs_lookup(V, rel, (uint32_t)r);
    if (ex >= 0 && (V->ino[ex].flags & SBX_I_DIR)) return SBX_UNSUPPORTED;
    uint32_t old = (append && ex >= 0) ? V->ino[ex].size : 0;
    SbxBuf b; b.cap = (uint32_t)(SBX_PIPE_CAP); b.p = (uint8_t *)sbx_alloc(P->C->A, b.cap); b.n = 0; b.trunc = 0;
    if (!b.p) return SBX_UNSUPPORTED;
    if (old) { const uint8_t *d = sbx_vfs_data(V, ex); sb_put(&b, d, old); }
    if (nv > 0) for (int k = 0; k < nv; k++) { sb_put(&b, vv[k]->p, vv[k]->n); if (!nonl) sb_c(&b, '\n'); }
    else if (in) for (int k = 0; k < in->n; k++) { ps_tostring(P, in->v[k], &b); if (!nonl) sb_c(&b, '\n'); }
    if (b.trunc) return SBX_UNSUPPORTED;
    uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
    if (pl > 0 && sbx_vfs_lookup(V, rel, pl - 1) < 0) {
        ps_error(P, outfile ? "Out-File" : (append ? "Add-Content" : "Set-Content"), "Could not find a part of the path '", rel, (uint32_t)r, "'.", false);
        return 0;
    }
    if (sbx_vfs_write(V, rel, (uint32_t)r, b.p, b.n) < 0) return SBX_UNSUPPORTED;
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_newitem(SbxPs *P, PsBind *B, PsStream *out) {
    const PsArg *pv[PS_CAP], *tv[1], *nv[1], *vv[1];
    bool silent = ps_silent(B);
    int np = ps_named(B, "Path", pv, PS_CAP, false);
    int nt = ps_named(B, "ItemType", tv, 1, false);
    if (nt <= 0) nt = ps_named(B, "Type", tv, 1, false);
    int nn = ps_named(B, "Name", nv, 1, false);
    int nval = ps_named(B, "Value", vv, 1, false);
    bool force = ps_named(B, "Force", 0, 0, true) > 0;
    if (np <= 0) np = ps_positional(B, 0, pv, PS_CAP);
    if (ps_unknown_params(B, P)) return SBX_UNSUPPORTED;
    bool dir = nt > 0 && (ps_ieq(tv[0]->p, tv[0]->n, "Directory") || ps_ieq(tv[0]->p, tv[0]->n, "Dir") || ps_ieq(tv[0]->p, tv[0]->n, "Container"));
    if (nt > 0 && !dir && !ps_ieq(tv[0]->p, tv[0]->n, "File")) return SBX_UNSUPPORTED;
    PsArg cur{(const uint8_t *)".", 1, false, false};
    SbxVfs *V = P->C->V;
    for (int q = 0; q < (np > 0 ? np : 1); q++) {
        const PsArg *a = np > 0 ? pv[q] : &cur;
        uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX);
        uint8_t *full = (uint8_t *)sbx_alloc(P->C->A, (uint64_t)a->n + (nn > 0 ? nv[0]->n : 0) + 4);
        if (!full) return SBX_UNSUPPORTED;
        uint32_t fl = 0;
        for (uint32_t k = 0; k < a->n; k++) full[fl++] = a->p[k];
        if (nn > 0) { full[fl++] = '/'; for (uint32_t k = 0; k < nv[0]->n; k++) full[fl++] = nv[0]->p[k]; }
        int r = ps_path(P, full, fl, rel);
        if (r <= 0) return SBX_UNSUPPORTED;
        int ex = sbx_vfs_lookup(V, rel, (uint32_t)r);
        SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
        if (ex >= 0 && !(force && dir && (V->ino[ex].flags & SBX_I_DIR)) && !(force && !dir && !(V->ino[ex].flags & SBX_I_DIR))) {
            ps_error(P, "New-Item", "An item with the specified name ", t.p, t.n, " already exists.", silent);
            continue;
        }
        uint32_t pl = (uint32_t)r; while (pl > 0 && rel[pl - 1] != '/') pl--;
        if (pl > 0 && sbx_vfs_lookup(V, rel, pl - 1) < 0 && !force && !dir) {
            ps_error(P, "New-Item", "Could not find a part of the path '", t.p, t.n, "'.", silent);
            continue;
        }
        int idx;
        if (dir) { if (!sbx_vfs_parents(V, rel, (uint32_t)r)) return SBX_UNSUPPORTED; idx = sbx_vfs_get(V, rel, (uint32_t)r, true); }
        else {
            const uint8_t *d = nval > 0 ? vv[0]->p : (const uint8_t *)""; uint32_t dl = nval > 0 ? vv[0]->n : 0;
            idx = sbx_vfs_write(V, rel, (uint32_t)r, d, dl);
        }
        if (idx < 0) return SBX_UNSUPPORTED;
        if (!ps_push(P, out, ps_item(idx))) return SBX_UNSUPPORTED;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_remove(SbxPs *P, PsBind *B) {
    const PsArg *pv[PS_CAP];
    bool silent = ps_silent(B);
    int np = ps_named(B, "Path", pv, PS_CAP, false);
    if (np <= 0) np = ps_named(B, "LiteralPath", pv, PS_CAP, false);
    bool rec = ps_named(B, "Recurse", 0, 0, true) > 0;
    ps_named(B, "Force", 0, 0, true); ps_named(B, "Confirm", 0, 0, true);
    if (np <= 0) np = ps_positional(B, 0, pv, PS_CAP);
    if (ps_unknown_params(B, P) || np <= 0) return SBX_UNSUPPORTED;
    SbxVfs *V = P->C->V;
    int ix[PS_CAP];
    for (int q = 0; q < np; q++) {
        bool wild;
        int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
        if (m < 0) return SBX_UNSUPPORTED;
        if (m == 0 && !wild) {
            uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX); int r = ps_path(P, pv[q]->p, pv[q]->n, rel); if (r < 0) return SBX_UNSUPPORTED;
            SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
            ps_error(P, "Remove-Item", "Cannot find path '", t.p, t.n, "' because it does not exist.", silent);
            continue;
        }
        for (int t = 0; t < m; t++) {
            if (ix[t] == -2) return SBX_UNSUPPORTED;
            const SbxInode &I = V->ino[ix[t]];
            if (I.flags & SBX_I_DIR) {
                bool empty = true;
                for (uint32_t c = I.child_head; c; c = V->ino[c - 1].next_sib) if (!(V->ino[c - 1].flags & SBX_I_DEAD)) { empty = false; break; }
                if (!empty && !rec) { P->why = "Remove-Item confirmation prompt"; return SBX_UNSUPPORTED; }
                sh_rm_tree(V, V->paths + I.path_off, I.path_len);
            }
            sbx_vfs_unlink(V, ix[t]);
        }
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_copymove(SbxPs *P, PsBind *B, bool mv) {
    // map onto the verified cp / mv builtins (same file semantics), converting the paths
    const PsArg *pv[PS_CAP], *dv[1];
    bool silent = ps_silent(B);
    int np = ps_named(B, "Path", pv, PS_CAP, false);
    if (np <= 0) np = ps_named(B, "LiteralPath", pv, PS_CAP, false);
    bool path_named = np > 0;
    int nd = ps_named(B, "Destination", dv, 1, false);
    bool rec = ps_named(B, "Recurse", 0, 0, true) > 0;
    ps_named(B, "Force", 0, 0, true);
    if (np <= 0) np = ps_positional(B, 0, pv, PS_CAP);
    if (nd <= 0) nd = ps_positional(B, path_named ? 0 : 1, dv, 1);
    if (ps_unknown_params(B, P) || np <= 0 || nd != 1) return SBX_UNSUPPORTED;
    SbxVfs *V = P->C->V;
    uint8_t *drel = sbx_tmp(P->C->A, SBX_PATH_MAX);
    int dr = ps_path(P, dv[0]->p, dv[0]->n, drel);
    if (dr < 0) return SBX_UNSUPPORTED;
    int ix[PS_CAP];
    SbxArg *av = (SbxArg *)sbx_alloc(P->C->A, sizeof(SbxArg) * (PS_CAP + 4));
    if (!av) return SBX_UNSUPPORTED;
    int na = 0;
    av[na++] = SbxArg{(const uint8_t *)(mv ? "mv" : "cp"), 2};
    if (rec || mv) av[na++] = SbxArg{(const uint8_t *)"-r", 2};
    for (int q = 0; q < np; q++) {
        bool wild;
        int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
        if (m < 0) return SBX_UNSUPPORTED;
        if (m == 0) {
            uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX); int r = ps_path(P, pv[q]->p, pv[q]->n, rel); if (r < 0) return SBX_UNSUPPORTED;
            SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
            ps_error(P, mv ? "Move-Item" : "Copy-Item", "Cannot find path '", t.p, t.n, "' because it does not exist.", silent);
            continue;
        }
        for (int t = 0; t < m && na < PS_CAP; t++) {
            if (ix[t] == -2) return SBX_UNSUPPORTED;
            if ((V->ino[ix[t]].flags & SBX_I_DIR) && !rec && !mv) {
                // Copy-Item of a directory without -Recurse creates the directory only
                P->why = "Copy-Item directory without -Recurse"; return SBX_UNSUPPORTED;
            }
            SbxBuf b; b.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
            sb_abspath(&b, V, ix[t]);
            av[na++] = SbxArg{b.p, b.n};
        }
    }
    if (na <= (rec || mv ? 2 : 1)) return 0;
    SbxBuf d; d.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); d.n = 0; d.cap = SBX_PATH_MAX + 16; d.trunc = 0;
    sb_relpath(&d, drel, (uint32_t)dr);
    av[na++] = SbxArg{d.p, d.n};
    // run the builtin with a private shell state rooted like this PowerShell session
    SbxSh *sh = (SbxSh *)sbx_alloc(P->C->A, sizeof(SbxSh));
    if (!sh) return SBX_UNSUPPORTED;
    memset(sh, 0, sizeof(SbxSh));
    sh->C = P->C;
    for (uint32_t k = 0; k < P->ncwd; k++) sh->cwd[k] = P->cwd[k];
    sh->ncwd = P->ncwd;
    SbxBuf errb; errb.p = sbx_tmp(P->C->A, 4096); errb.n = 0; errb.cap = 4096; errb.trunc = 0;
    SbxIO io{(const uint8_t *)"", 0, P->C->out, &errb};
    int st = bi_cpmv(sh, na, av, &io, mv);
    if (st == SBX_UNSUPPORTED || sh->unsup) return SBX_UNSUPPORTED;
    if (st && !silent) { P->why = "cp/mv error text"; return SBX_UNSUPPORTED; }
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_selectstring(SbxPs *P, PsBind *B, const PsStream *in, PsStream *out) {
    const PsArg *patv[8], *pv[PS_CAP];
    int npat = ps_named(B, "Pattern", patv, 8, false);
    int np = ps_named(B, "Path", pv, PS_CAP, false);
    bool simple = ps_named(B, "SimpleMatch", 0, 0, true) > 0, cs = ps_named(B, "CaseSensitive", 0, 0, true) > 0;
    bool notm = ps_named(B, "NotMatch", 0, 0, true) > 0, list = ps_named(B, "List", 0, 0, true) > 0;
    bool silent = ps_silent(B);
    if (npat <= 0) npat = ps_positional(B, 0, patv, 8);
    if (np <= 0) np = ps_positional(B, 1, pv, PS_CAP);
    if (ps_unknown_params(B, P) || npat != 1) return SBX_UNSUPPORTED;
    SbxRe *R = (SbxRe *)sbx_alloc(P->C->A, sizeof(SbxRe));
    if (!R || !sbx_re_compile(R, patv[0]->p, (int)patv[0]->n, true, !cs, simple, false)) return SBX_UNSUPPORTED;
    SbxVfs *V = P->C->V;
    if (np <= 0) {
        if (!in) return SBX_UNSUPPORTED;
        for (int k = 0; k < in->n; k++) {
            const PsVal &v = in->v[k];
            if (v.kind == PV_ITEM) { P->why = "Select-String on items"; return SBX_UNSUPPORTED; }
            if (v.kind != PV_STR) continue;
            int ms, me;
            bool m = sbx_re_search(R, v.s, (int)v.n, 0, &ms, &me, P->C->re_scratch);
            if (m != notm) { PsVal x = v; x.kind = PV_MATCH; x.line = (uint32_t)(k + 1); x.path = (const uint8_t *)"InputStream"; x.np = 11; if (!ps_push(P, out, x)) return SBX_UNSUPPORTED; }
        }
        if (R->over) { P->why = "Select-String: regex budget"; return SBX_UNSUPPORTED; }
        return 0;
    }
    int ix[PS_CAP];
    for (int q = 0; q < np; q++) {
        bool wild;
        int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
        if (m < 0) return SBX_UNSUPPORTED;
        if (m == 0 && !wild) {
            uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX); int r = ps_path(P, pv[q]->p, pv[q]->n, rel); if (r < 0) return SBX_UNSUPPORTED;
            SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
            ps_error(P, "Select-String", "Cannot find path '", t.p, t.n, "' because it does not exist.", silent);
            continue;
        }
        for (int t = 0; t < m; t++) {
            if (ix[t] == -2 || (V->ino[ix[t]].flags & SBX_I_DIR)) continue;
            // display path: relative to the current location when under it, else absolute
            SbxBuf b; b.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
            const SbxInode &I = V->ino[ix[t]];
            const uint8_t *pp = V->paths + I.path_off;
            if (sbx_vfs_under(V, ix[t], P->cwd, P->ncwd, false)) sb_put(&b, pp + (P->ncwd ? P->ncwd + 1 : 0), I.path_len - (P->ncwd ? P->ncwd + 1 : 0));
            else sb_abspath(&b, V, ix[t]);
            const uint8_t *d = sbx_vfs_data(V, ix[t]); uint32_t n = I.size;
            uint32_t ln = 0;
            for (uint32_t k = 0; k < n;) {
                uint32_t e = k; while (e < n && d[e] != '\n') e++;
                uint32_t e2 = e; if (e2 > k && d[e2 - 1] == '\r') e2--;
                ln++;
                int ms, me;
                bool mt = sbx_re_search(R, d + k, (int)(e2 - k), 0, &ms, &me, P->C->re_scratch);
                if (mt != notm) {
                    PsVal x = ps_str(d + k, e2 - k); x.kind = PV_MATCH; x.line = ln; x.path = b.p; x.np = b.n;
                    if (!ps_push(P, out, x)) return SBX_UNSUPPORTED;
                    if (list) break;
                }
                k = e + 1;
            }
        }
    }
    if (R->over) { P->why = "Select-String: regex budget"; return SBX_UNSUPPORTED; }
    return 0;
}

// Where-Object filters: { $_.Prop -op value }, { !$_.PSIsContainer }, { $_.PSIsContainer }; also -Property X -EQ v form
SBX_HD static SBX_NOINLINE int ps_where(SbxPs *P, PsBind *B, const PsStream *in, PsStream *out) {
    if (!in) return 0;
    if (B->na != 1 || !B->a[0].sb) { P->why = "Where-Object form"; return SBX_UNSUPPORTED; }
    const uint8_t *s = B->a[0].p; uint32_t n = B->a[0].n, i = 0;
    while (i < n && s[i] == ' ') i++;
    bool neg = false;
    if (i < n && s[i] == '!') { neg = true; i++; }
    else if (i + 4 < n && ps_ieq(s + i, 4, "-not")) { neg = true; i += 4; while (i < n && s[i] == ' ') i++; }
    if (!(i + 3 < n && s[i] == '$' && s[i + 1] == '_' && s[i + 2] == '.')) { P->why = "Where-Object expression"; return SBX_UNSUPPORTED; }
    i += 3;
    uint32_t ps0 = i; while (i < n && (((s[i] | 0x20) >= 'a' && (s[i] | 0x20) <= 'z'))) i++;
    int prop = ps_prop_id(s + ps0, i - ps0);
    if (prop == PP_NONE) { P->why = "Where-Object property"; return SBX_UNSUPPORTED; }
    while (i < n && s[i] == ' ') i++;
    const uint8_t *op = 0; uint32_t nop = 0; const uint8_t *val = 0; uint32_t nval = 0;
    if (i < n) {
        if (s[i] != '-') { P->why = "Where-Object operator"; return SBX_UNSUPPORTED; }
        op = s + i + 1; uint32_t j = i + 1; while (j < n && s[j] != ' ') j++; nop = (uint32_t)(s + j - op); i = j;
        while (i < n && s[i] == ' ') i++;
        uint32_t vs = i, ve;
        if (i < n && (s[i] == '"' || s[i] == '\'')) { uint8_t q = s[i]; vs = i + 1; ve = vs; while (ve < n && s[ve] != q) ve++; i = ve + 1; }
        else { ve = i; while (ve < n && s[ve] != ' ') ve++; i = ve; }
        val = s + vs; nval = ve - vs;
        while (i < n && s[i] == ' ') i++;
        if (i < n) { P->why = "Where-Object compound"; return SBX_UNSUPPORTED; }
    }
    SbxBuf t; t.cap = 8192; t.p = sbx_tmp(P->C->A, 8192); t.n = 0; t.trunc = 0;
    uint64_t lwork = 0;
    for (int k = 0; k < in->n; k++) {
        t.n = 0; bool num;
        if (!ps_prop(P, in->v[k], prop, &t, &num)) continue;
        bool keep;
        if (!op) keep = !(t.n == 0 || ps_ieq(t.p, t.n, "False") || ps_ieq(t.p, t.n, "0"));
        else {
            long x = 0, y = 0; SbxArg ax{t.p, t.n}, ay{val, nval};
            bool nums = sh_num(ax, &x) && sh_num(ay, &y);
            if (ps_ieq(op, nop, "eq")) keep = nums ? x == y : ps_ieq(t.p, t.n, "") ? nval == 0 : (t.n == nval && [&]() { for (uint32_t q = 0; q < nval; q++) if (sbx_lower(t.p[q]) != sbx_lower(val[q])) return false; return true; }());
            else if (ps_ieq(op, nop, "ne")) keep = nums ? x != y : !(t.n == nval && [&]() { for (uint32_t q = 0; q < nval; q++) if (sbx_lower(t.p[q]) != sbx_lower(val[q])) return false; return true; }());
            else if (ps_ieq(op, nop, "gt")) { if (!nums) return SBX_UNSUPPORTED; keep = x > y; }
            else if (ps_ieq(op, nop, "lt")) { if (!nums) return SBX_UNSUPPORTED; keep = x < y; }
            else if (ps_ieq(op, nop, "ge")) { if (!nums) return SBX_UNSUPPORTED; keep = x >= y; }
            else if (ps_ieq(op, nop, "le")) { if (!nums) return SBX_UNSUPPORTED; keep = x <= y; }
            else if (ps_ieq(op, nop, "like") || ps_ieq(op, nop, "notlike")) { keep = sbx_fnmatch(val, (int)nval, t.p, (int)t.n, true, &lwork); if (lwork > SBX_MATCH_WORK) return SBX_UNSUPPORTED; if (nop == 7) keep = !keep; }
            else if (ps_ieq(op, nop, "match") || ps_ieq(op, nop, "notmatch")) {
                SbxRe *R = (SbxRe *)sbx_alloc(P->C->A, sizeof(SbxRe));
                if (!R || !sbx_re_compile(R, val, (int)nval, true, true, false, false)) return SBX_UNSUPPORTED;
                int ms, me; keep = sbx_re_search(R, t.p, (int)t.n, 0, &ms, &me, P->C->re_scratch);
                if (R->over) return SBX_UNSUPPORTED;
                if (nop == 8) keep = !keep;
            } else { P->why = "Where-Object operator"; return SBX_UNSUPPORTED; }
        }
        if (keep != neg && !ps_push(P, out, in->v[k])) return SBX_UNSUPPORTED;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_select(SbxPs *P, PsBind *B, const PsStream *in, PsStream *out) {
    const PsArg *fv[1], *lv[1], *sv[1], *ev[1], *pv[8];
    int nf = ps_named(B, "First", fv, 1, false), nl = ps_named(B, "Last", lv, 1, false), ns = ps_named(B, "Skip", sv, 1, false);
    int ne = ps_named(B, "ExpandProperty", ev, 1, false);
    bool uniq = ps_named(B, "Unique", 0, 0, true) > 0;
    int np = ps_named(B, "Property", pv, 8, false);
    if (np <= 0) np = ps_positional(B, 0, pv, 8);
    if (ps_unknown_params(B, P)) return SBX_UNSUPPORTED;
    if (!in) return 0;
    long first = -1, last = -1, skip = 0;
    if (nf > 0) { SbxArg x{fv[0]->p, fv[0]->n}; if (!sh_num(x, &first)) return SBX_UNSUPPORTED; }
    if (nl > 0) { SbxArg x{lv[0]->p, lv[0]->n}; if (!sh_num(x, &last)) return SBX_UNSUPPORTED; }
    if (ns > 0) { SbxArg x{sv[0]->p, sv[0]->n}; if (!sh_num(x, &skip) || skip < 0 || skip > 0x7FFFFFFF) return SBX_UNSUPPORTED; }
    if (uniq && in && in->n > 8192) { P->why = "Select-Object -Unique on a large input"; return SBX_UNSUPPORTED; }   // quadratic
    int a = (int)skip, b = in->n;
    if (last >= 0 && b - last > a) a = b - (int)last;
    if (first >= 0 && a + first < b) b = a + (int)first;
    int eprop = ne > 0 ? ps_prop_id(ev[0]->p, ev[0]->n) : PP_NONE;
    if (ne > 0 && eprop == PP_NONE) { P->why = "ExpandProperty"; return SBX_UNSUPPORTED; }
    for (int k = a; k < b; k++) {
        const PsVal &v = in->v[k];
        if (uniq && v.kind == PV_STR) { bool dup = false; for (int q = 0; q < out->n && !dup; q++) dup = out->v[q].kind == PV_STR && sbx_eq(out->v[q].s, out->v[q].n, v.s, v.n); if (dup) continue; }
        if (ne > 0) {
            SbxBuf t; t.cap = 65536; t.p = (uint8_t *)sbx_alloc(P->C->A, t.cap); t.n = 0; t.trunc = 0;
            if (!t.p) return SBX_UNSUPPORTED;
            bool num;
            if (!ps_prop(P, v, eprop, &t, &num)) {
                SbxBuf e2; e2.p = sbx_tmp(P->C->A, 256); e2.n = 0; e2.cap = 256; e2.trunc = 0;
                ps_error(P, "Select-Object", "Property \"", ev[0]->p, ev[0]->n, "\" cannot be found.", false);
                continue;
            }
            PsVal x = ps_str(t.p, t.n);
            if (num) { SbxArg q{t.p, t.n}; long y; if (sh_num(q, &y)) { x.kind = PV_NUM; x.num = y; } }
            if (!ps_push(P, out, x)) return SBX_UNSUPPORTED;
            continue;
        }
        if (!ps_push(P, out, v)) return SBX_UNSUPPORTED;
    }
    if (np > 0 && ne <= 0) {
        out->nprops = 0;
        for (int q = 0; q < np && q < 8; q++) {
            if (pv[q]->n == 1 && pv[q]->p[0] == '*') { P->why = "Select-Object *"; return SBX_UNSUPPORTED; }
            int id = ps_prop_id(pv[q]->p, pv[q]->n);
            if (id == PP_NONE) { P->why = "Select-Object property"; return SBX_UNSUPPORTED; }
            out->props[out->nprops++] = id;
        }
    } else if (in->nprops) { for (int q = 0; q < in->nprops; q++) out->props[q] = in->props[q]; out->nprops = in->nprops; }
    return 0;
}

SBX_HD static SBX_NOINLINE int ps_sortobj(SbxSh *unused, SbxPs *P, PsBind *B, const PsStream *in, PsStream *out) {
    (void)unused;
    bool desc = ps_named(B, "Descending", 0, 0, true) > 0, uniq = ps_named(B, "Unique", 0, 0, true) > 0;
    const PsArg *pv[1];
    int np = ps_named(B, "Property", pv, 1, false);
    if (np <= 0) np = ps_positional(B, 0, pv, 1);
    if (ps_unknown_params(B, P)) return SBX_UNSUPPORTED;
    if (!in) return 0;
    int prop = np > 0 ? ps_prop_id(pv[0]->p, pv[0]->n) : PP_NONE;
    if (np > 0 && prop == PP_NONE) return SBX_UNSUPPORTED;
    int n = in->n;
    int *ix = (int *)sbx_alloc(P->C->A, 4ull * (n + 1));
    uint8_t **key = (uint8_t **)sbx_alloc(P->C->A, sizeof(uint8_t *) * (n + 1));
    uint32_t *kn = (uint32_t *)sbx_alloc(P->C->A, 4ull * (n + 1));
    long *kv = (long *)sbx_alloc(P->C->A, sizeof(long) * (n + 1));
    bool *isnum = (bool *)sbx_alloc(P->C->A, n + 1);
    if (!ix || !key || !kn || !kv || !isnum) return SBX_UNSUPPORTED;
    for (int k = 0; k < n; k++) {
        ix[k] = k;
        SbxBuf t; t.cap = 4096; t.p = (uint8_t *)sbx_alloc(P->C->A, t.cap); t.n = 0; t.trunc = 0;
        if (!t.p) return SBX_UNSUPPORTED;
        bool num = false;
        const PsVal &v = in->v[k];
        if (prop != PP_NONE) ps_prop(P, v, prop, &t, &num);
        else if (v.kind == PV_ITEM) ps_prop(P, v, PP_NAME, &t, &num);
        else if (v.kind == PV_NUM) { sb_i(&t, v.num); num = true; }
        else ps_tostring(P, v, &t);
        key[k] = t.p; kn[k] = t.n; isnum[k] = num;
        SbxArg q{t.p, t.n}; long y = 0; if (num && sh_num(q, &y)) kv[k] = y; else isnum[k] = false;
    }
    auto cmp = [&](int x, int y) -> int {
        if (isnum[x] && isnum[y]) return kv[x] < kv[y] ? -1 : kv[x] > kv[y] ? 1 : 0;
        uint32_t m = kn[x] < kn[y] ? kn[x] : kn[y];
        for (uint32_t q = 0; q < m; q++) { uint8_t u = sbx_lower(key[x][q]), w = sbx_lower(key[y][q]); if (u != w) return u < w ? -1 : 1; }
        return kn[x] < kn[y] ? -1 : kn[x] > kn[y] ? 1 : 0;
    };
    sbx_sort(ix, n, [&](int x, int y) { int c = cmp(x, y); if (desc) c = -c; return c ? c < 0 : x < y; });   // stable
    for (int k = 0; k < n; k++) {
        if (uniq && k > 0 && cmp(ix[k - 1], ix[k]) == 0) continue;
        if (!ps_push(P, out, in->v[ix[k]])) return SBX_UNSUPPORTED;
    }
    out->nprops = in->nprops; for (int q = 0; q < in->nprops; q++) out->props[q] = in->props[q];
    return 0;
}

// ------------------------------------------------------------------ output formatting
SBX_HD static inline void ps_pad(SbxBuf *o, uint32_t n) { for (uint32_t k = 0; k < n; k++) sb_c(o, ' '); }

SBX_HD static SBX_NOINLINE void ps_format(SbxPs *P, const PsStream *s, SbxBuf *o) {
    SbxVfs *V = P->C->V;
    int k = 0;
    while (k < s->n) {
        const PsVal &v = s->v[k];
        if (s->nprops > 0 && (v.kind == PV_ITEM || v.kind == PV_MATCH)) {
            // a projection: auto-sized table (<= 4 columns), list otherwise
            int e = k; while (e < s->n && (s->v[e].kind == PV_ITEM || s->v[e].kind == PV_MATCH)) e++;
            uint32_t w[8]; bool rnum[8];
            for (int c = 0; c < s->nprops; c++) { w[c] = sbx_strlen(ps_prop_name(s->props[c])); rnum[c] = false; }
            SbxBuf t; t.cap = 65536; t.p = sbx_tmp(P->C->A, 4096); t.cap = 4096; t.n = 0; t.trunc = 0;
            for (int r = k; r < e; r++) for (int c = 0; c < s->nprops; c++) {
                t.n = 0; bool num = false; ps_prop(P, s->v[r], s->props[c], &t, &num);
                uint32_t cw = 0; for (uint32_t q = 0; q < t.n; q++) cw += (t.p[q] & 0xC0) != 0x80;
                if (cw > w[c]) w[c] = cw;
                if (num || s->props[c] == PP_LENGTH || s->props[c] == PP_LINENUM || s->props[c] == PP_COUNT) rnum[c] = true;
            }
            if (s->nprops <= 4) {
                sb_c(o, '\n');
                for (int c = 0; c < s->nprops; c++) {
                    const char *h = ps_prop_name(s->props[c]); uint32_t hl = sbx_strlen(h);
                    if (c) sb_c(o, ' ');
                    if (rnum[c]) { ps_pad(o, w[c] - hl); sb_s(o, h); } else { sb_s(o, h); if (c + 1 < s->nprops) ps_pad(o, w[c] - hl); }
                }
                sb_c(o, '\n');
                for (int c = 0; c < s->nprops; c++) {
                    uint32_t hl = sbx_strlen(ps_prop_name(s->props[c]));
                    if (c) sb_c(o, ' ');
                    if (rnum[c]) ps_pad(o, w[c] - hl);
                    for (uint32_t q = 0; q < hl; q++) sb_c(o, '-');
                    if (!rnum[c] && c + 1 < s->nprops) ps_pad(o, w[c] - hl);
                }
                sb_c(o, '\n');
                for (int r = k; r < e; r++) {
                    for (int c = 0; c < s->nprops; c++) {
                        t.n = 0; bool num = false; ps_prop(P, s->v[r], s->props[c], &t, &num);
                        uint32_t cw = 0; for (uint32_t q = 0; q < t.n; q++) cw += (t.p[q] & 0xC0) != 0x80;
                        if (c) sb_c(o, ' ');
                        if (rnum[c]) { ps_pad(o, w[c] - cw); sb_put(o, t.p, t.n); }
                        else { sb_put(o, t.p, t.n); if (c + 1 < s->nprops) ps_pad(o, w[c] - cw); }
                    }
                    sb_c(o, '\n');
                }
                sb_c(o, '\n');
            } else {
                uint32_t lw = 0;
                for (int c = 0; c < s->nprops; c++) { uint32_t hl = sbx_strlen(ps_prop_name(s->props[c])); if (hl > lw) lw = hl; }
                sb_c(o, '\n');
                for (int r = k; r < e; r++) {
                    for (int c = 0; c < s->nprops; c++) {
                        const char *h = ps_prop_name(s->props[c]);
                        sb_s(o, h); ps_pad(o, lw - sbx_strlen(h)); sb_s(o, " : ");
                        t.n = 0; bool num; ps_prop(P, s->v[r], s->props[c], &t, &num); sb_put(o, t.p, t.n); sb_c(o, '\n');
                    }
                    sb_c(o, '\n');
                }
            }
            k = e;
            continue;
        }
        if (v.kind == PV_ITEM) {
            // default FileSystem view, grouped by parent directory
            int e = k;
            const uint8_t *dp = 0; uint32_t dn = 0;
            if (v.idx >= 0) { const SbxInode &I = V->ino[v.idx]; dp = V->paths + I.path_off; dn = I.path_len; while (dn > 0 && dp[dn - 1] != '/') dn--; if (dn) dn--; }
            while (e < s->n && s->v[e].kind == PV_ITEM) {
                const PsVal &x = s->v[e];
                if (x.idx < 0) { if (e == k) e++; break; }
                const SbxInode &I = V->ino[x.idx]; uint32_t pn = I.path_len; const uint8_t *pp = V->paths + I.path_off;
                while (pn > 0 && pp[pn - 1] != '/') pn--; if (pn) pn--;
                if (!sbx_eq(pp, pn, dp, dn)) break;
                e++;
            }
            sb_c(o, '\n'); sb_s(o, "    Directory: "); sb_relpath(o, dp ? dp : (const uint8_t *)"", dn); sb_s(o, "\n\n");
            sb_s(o, "Mode                 LastWriteTime         Length Name\n");
            sb_s(o, "----                 -------------         ------ ----\n");
            for (int r = k; r < e; r++) {
                const PsVal &x = s->v[r];
                bool dir = ps_isdir(P, x);
                sb_s(o, dir ? "d----  " : "-a---  ");
                sb_s(o, "      01-01-2026 12:00 AM ");              // 26-wide right-aligned LastWriteTime
                if (dir) ps_pad(o, 14);
                else { char t[24]; int q = 0; uint64_t sz = V->ino[x.idx].size; do { t[q++] = (char)('0' + sz % 10); sz /= 10; } while (sz); ps_pad(o, 14 - q); while (q) sb_c(o, t[--q]); }
                sb_c(o, ' ');
                const uint8_t *nm; uint32_t nn; ps_item_name(P, x, &nm, &nn); sb_put(o, nm, nn);
                sb_c(o, '\n');
            }
            sb_c(o, '\n');
            k = e;
            continue;
        }
        if (v.kind == PV_PATHINFO) {
            sb_s(o, "\nPath\n----\n"); sb_put(o, v.path, v.np); sb_s(o, "\n\n");
            k++; continue;
        }
        if (v.kind == PV_MATCH) {
            if (!(v.np == 11 && sbx_eq(v.path, 11, (const uint8_t *)"InputStream", 11))) { sb_put(o, v.path, v.np); sb_c(o, ':'); sb_u(o, v.line); sb_c(o, ':'); }
            sb_put(o, v.s, v.n); sb_c(o, '\n');
            k++; continue;
        }
        if (v.kind == PV_MEASURE) {
            sb_s(o, "\nCount             : "); sb_i(o, v.num);
            sb_s(o, "\nAverage           : \nSum               : \nMaximum           : \nMinimum           : \nStandardDeviation : \nProperty          : \n\n");
            k++; continue;
        }
        ps_tostring(P, v, o); sb_c(o, '\n');
        k++;
    }
}

// ------------------------------------------------------------------ the interpreter
SBX_HD static SBX_NOINLINE int ps_run_cmd(SbxPs *P, const PsCmd &cm, const PsStream *in, PsStream *out) {
    PsBind B; B.a = P->arg + cm.a0; B.na = cm.na;
    if (B.na > 64) return SBX_UNSUPPORTED;
    for (int k = 0; k < B.na; k++) B.used[k] = false;
    const PsArg &c0 = B.a[0];
    if (c0.param || c0.sb) { P->why = "expression statement"; return SBX_UNSUPPORTED; }
    B.a++; B.na--;
    auto is = [&](const char *x) { return ps_ieq(c0.p, c0.n, x); };
    if (is("=")) {   // assignment
        const PsArg &nm = B.a[0], &val = B.a[1];
        if (ps_ieq(nm.p, nm.n, "ErrorActionPreference")) { P->silent = ps_ieq(val.p, val.n, "SilentlyContinue") || ps_ieq(val.p, val.n, "Ignore"); return 0; }
        if (nm.n > 31) return SBX_UNSUPPORTED;
        SbxVar *x = 0;
        for (int k = 0; k < P->nvar; k++) if (sbx_eq(P->var[k].name, P->var[k].nlen, nm.p, nm.n)) x = &P->var[k];
        if (!x) { if (P->nvar >= 16) return SBX_UNSUPPORTED; x = &P->var[P->nvar++]; for (uint32_t q = 0; q < nm.n; q++) x->name[q] = nm.p[q]; x->nlen = nm.n; }
        x->val = val.p; x->vlen = val.n;
        return 0;
    }
    if (is("Get-ChildItem") || is("gci") || is("ls") || is("dir")) return ps_gci(P, &B, out);
    if (is("Get-Item") || is("gi")) {
        const PsArg *pv[PS_CAP]; bool silent = ps_silent(&B); ps_named(&B, "Force", 0, 0, true);
        int np = ps_named(&B, "Path", pv, PS_CAP, false); if (np <= 0) np = ps_positional(&B, 0, pv, PS_CAP);
        if (ps_unknown_params(&B, P) || np <= 0) return SBX_UNSUPPORTED;
        int ix[PS_CAP];
        for (int q = 0; q < np; q++) {
            bool wild; int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
            if (m < 0) return SBX_UNSUPPORTED;
            if (m == 0) { uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX); int r = ps_path(P, pv[q]->p, pv[q]->n, rel); if (r < 0) return SBX_UNSUPPORTED;
                          SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
                          ps_error(P, "Get-Item", "Cannot find path '", t.p, t.n, "' because it does not exist.", silent); continue; }
            for (int t = 0; t < m; t++) if (!ps_push(P, out, ps_item(ix[t]))) return SBX_UNSUPPORTED;
        }
        return 0;
    }
    if (is("Get-Content") || is("gc") || is("cat") || is("type")) return ps_gc(P, &B, out);
    if (is("Set-Content") || is("sc")) return ps_setcontent(P, &B, in, false, false);
    if (is("Add-Content") || is("ac")) return ps_setcontent(P, &B, in, true, false);
    if (is("Out-File")) return ps_setcontent(P, &B, in, false, true);
    if (is("New-Item") || is("ni")) return ps_newitem(P, &B, out);
    if (is("mkdir") || is("md")) {
        // mkdir = New-Item -ItemType Directory
        if (B.na + 2 > 64) return SBX_UNSUPPORTED;
        PsArg *a2 = (PsArg *)sbx_alloc(P->C->A, sizeof(PsArg) * (B.na + 3));
        if (!a2) return SBX_UNSUPPORTED;
        int m = 0;
        a2[m++] = PsArg{(const uint8_t *)"ItemType", 8, true, false}; a2[m++] = PsArg{(const uint8_t *)"Directory", 9, false, false};
        for (int k = 0; k < B.na; k++) a2[m++] = B.a[k];
        PsBind B2; B2.a = a2; B2.na = m; for (int k = 0; k < m; k++) B2.used[k] = false;
        return ps_newitem(P, &B2, out);
    }
    if (is("Remove-Item") || is("rm") || is("del") || is("erase") || is("ri") || is("rd") || is("rmdir")) return ps_remove(P, &B);
    if (is("Copy-Item") || is("cp") || is("copy") || is("cpi")) return ps_copymove(P, &B, false);
    if (is("Move-Item") || is("mv") || is("move") || is("mi")) return ps_copymove(P, &B, true);
    if (is("Test-Path")) {
        const PsArg *pv[PS_CAP], *tv[1];
        int np = ps_named(&B, "Path", pv, PS_CAP, false); int nt = ps_named(&B, "PathType", tv, 1, false);
        if (np <= 0) np = ps_positional(&B, 0, pv, PS_CAP);
        if (ps_unknown_params(&B, P) || np <= 0) return SBX_UNSUPPORTED;
        int ix[PS_CAP];
        for (int q = 0; q < np; q++) {
            bool wild; int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
            if (m < 0) { PsVal f; memset(&f, 0, sizeof(f)); f.kind = PV_BOOL; f.b = false; if (!ps_push(P, out, f)) return SBX_UNSUPPORTED; continue; }
            bool ok = m > 0;
            if (ok && nt > 0) {
                bool dir = ix[0] == -2 || (P->C->V->ino[ix[0]].flags & SBX_I_DIR);
                if (ps_ieq(tv[0]->p, tv[0]->n, "Leaf")) ok = !dir; else if (ps_ieq(tv[0]->p, tv[0]->n, "Container")) ok = dir;
            }
            PsVal f; memset(&f, 0, sizeof(f)); f.kind = PV_BOOL; f.b = ok;
            if (!ps_push(P, out, f)) return SBX_UNSUPPORTED;
        }
        return 0;
    }
    if (is("Set-Location") || is("cd") || is("sl") || is("chdir") || is("Push-Location") || is("pushd")) {
        const PsArg *pv[1];
        int np = ps_named(&B, "Path", pv, 1, false); if (np <= 0) np = ps_positional(&B, 0, pv, 1);
        if (ps_unknown_params(&B, P)) return SBX_UNSUPPORTED;
        if (np <= 0) { P->ncwd = 0; return 0; }
        uint8_t *rel = sbx_tmp(P->C->A, SBX_PATH_MAX);
        int r = ps_path(P, pv[0]->p, pv[0]->n, rel);
        if (r < 0) { P->why = "Set-Location outside the workspace"; return SBX_UNSUPPORTED; }
        int i = r == 0 ? -2 : sbx_vfs_lookup(P->C->V, rel, (uint32_t)r);
        if (i == -1 || (i >= 0 && !(P->C->V->ino[i].flags & SBX_I_DIR))) {
            SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0; sb_relpath(&t, rel, (uint32_t)r);
            ps_error(P, "Set-Location", "Cannot find path '", t.p, t.n, "' because it does not exist.", false);
            return 0;
        }
        for (int k = 0; k < r; k++) P->cwd[k] = rel[k];
        P->ncwd = (uint32_t)r;
        return 0;
    }
    if (is("Get-Location") || is("pwd") || is("gl")) {
        SbxBuf t; t.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); t.n = 0; t.cap = SBX_PATH_MAX + 16; t.trunc = 0;
        sb_relpath(&t, P->cwd, P->ncwd);
        PsVal v; memset(&v, 0, sizeof(v)); v.kind = PV_PATHINFO; v.path = t.p; v.np = t.n; v.idx = -1;
        return ps_push(P, out, v) ? 0 : SBX_UNSUPPORTED;
    }
    if (is("Resolve-Path") || is("rvpa")) {
        const PsArg *pv[PS_CAP];
        int np = ps_named(&B, "Path", pv, PS_CAP, false); if (np <= 0) np = ps_positional(&B, 0, pv, PS_CAP);
        if (ps_unknown_params(&B, P) || np <= 0) return SBX_UNSUPPORTED;
        int ix[PS_CAP];
        for (int q = 0; q < np; q++) {
            bool wild; int m = ps_resolve(P, pv[q], ix, PS_CAP, &wild);
            if (m < 0) return SBX_UNSUPPORTED;
            if (m == 0) { P->why = "Resolve-Path error"; return SBX_UNSUPPORTED; }
            for (int t = 0; t < m; t++) {
                SbxBuf b; b.p = sbx_tmp(P->C->A, SBX_PATH_MAX + 16); b.n = 0; b.cap = SBX_PATH_MAX + 16; b.trunc = 0;
                if (ix[t] == -2) sb_s(&b, SBX_ROOT); else sb_abspath(&b, P->C->V, ix[t]);
                PsVal v; memset(&v, 0, sizeof(v)); v.kind = PV_PATHINFO; v.path = b.p; v.np = b.n; v.idx = -1;
                if (!ps_push(P, out, v)) return SBX_UNSUPPORTED;
            }
        }
        return 0;
    }
    if (is("Write-Output") || is("echo") || is("write")) {
        if (B.na == 0 && in) { for (int k = 0; k < in->n; k++) if (!ps_push(P, out, in->v[k])) return SBX_UNSUPPORTED; return 0; }
        for (int k = 0; k < B.na; k++) {
            if (B.a[k].param) { if (ps_pmatch(B.a[k], "NoEnumerate")) continue; return SBX_UNSUPPORTED; }
            if (B.a[k].n == 1 && B.a[k].p[0] == ',') continue;
            if (!ps_push(P, out, ps_str(B.a[k].p, B.a[k].n))) return SBX_UNSUPPORTED;
        }
        return 0;
    }
    if (is("Write-Host")) {
        bool nonl = false; int first = 1;
        SbxBuf *o = P->C->out;
        for (int k = 0; k < B.na; k++) {
            if (B.a[k].param) {
                if (ps_pmatch(B.a[k], "NoNewline")) { nonl = true; continue; }
                if (ps_pmatch(B.a[k], "ForegroundColor") || ps_pmatch(B.a[k], "BackgroundColor")) { k++; continue; }
                return SBX_UNSUPPORTED;
            }
            if (B.a[k].n == 1 && B.a[k].p[0] == ',') continue;
            if (!first) sb_c(o, ' ');
            sb_put(o, B.a[k].p, B.a[k].n); first = 0;
        }
        if (!nonl) sb_c(o, '\n');
        return 0;
    }
    if (is("Select-String") || is("sls")) return ps_selectstring(P, &B, in, out);
    if (is("Where-Object") || is("where") || is("?")) return ps_where(P, &B, in, out);
    if (is("Select-Object") || is("select")) return ps_select(P, &B, in, out);
    if (is("Sort-Object") || is("sort")) return ps_sortobj(0, P, &B, in, out);
    if (is("Measure-Object") || is("measure")) {
        if (B.na) { P->why = "Measure-Object options"; return SBX_UNSUPPORTED; }
        PsVal v; memset(&v, 0, sizeof(v)); v.kind = PV_MEASURE; v.num = in ? in->n : 0; v.idx = -1;
        return ps_push(P, out, v) ? 0 : SBX_UNSUPPORTED;
    }
    if (is("Out-Null")) return 0;
    if (is("Out-String") || is("Out-Host") || is("Format-List") || is("Format-Table")) {
        if (B.na) { P->why = "format options"; return SBX_UNSUPPORTED; }
        if (is("Format-List")) { P->why = "Format-List"; return SBX_UNSUPPORTED; }
        if (in) { for (int k = 0; k < in->n; k++) if (!ps_push(P, out, in->v[k])) return SBX_UNSUPPORTED; out->nprops = in->nprops; for (int q = 0; q < in->nprops; q++) out->props[q] = in->props[q]; }
        return 0;
    }
    if (is("Join-Path")) {
        const PsArg *pv[1], *cv[4];
        int np = ps_named(&B, "Path", pv, 1, false); int nc = ps_named(&B, "ChildPath", cv, 4, false);
        if (np <= 0) np = ps_positional(&B, 0, pv, 1);
        if (nc <= 0) nc = ps_positional(&B, 1, cv, 4);
        if (ps_unknown_params(&B, P) || np != 1 || nc <= 0) return SBX_UNSUPPORTED;
        SbxBuf t; t.cap = 4096; t.p = sbx_tmp(P->C->A, 4096); t.n = 0; t.trunc = 0;
        sb_put(&t, pv[0]->p, pv[0]->n);
        for (int k = 0; k < nc; k++) { if (t.n && t.p[t.n - 1] != '/' && t.p[t.n - 1] != '\\') sb_c(&t, '/'); const PsArg *c = cv[k]; uint32_t s0 = 0; while (s0 < c->n && (c->p[s0] == '/' || c->p[s0] == '\\')) s0++; sb_put(&t, c->p + s0, c->n - s0); }
        for (uint32_t q = 0; q < t.n; q++) if (t.p[q] == '\\') t.p[q] = '/';
        return ps_push(P, out, ps_str(t.p, t.n)) ? 0 : SBX_UNSUPPORTED;
    }
    if (is("Split-Path")) {
        const PsArg *pv[1];
        bool leaf = ps_named(&B, "Leaf", 0, 0, true) > 0; ps_named(&B, "Parent", 0, 0, true);
        int np = ps_named(&B, "Path", pv, 1, false); if (np <= 0) np = ps_positional(&B, 0, pv, 1);
        if (ps_unknown_params(&B, P) || np != 1) return SBX_UNSUPPORTED;
        const uint8_t *p = pv[0]->p; uint32_t n = pv[0]->n;
        while (n > 1 && (p[n - 1] == '/' || p[n - 1] == '\\')) n--;
        uint32_t b = n; while (b > 0 && p[b - 1] != '/' && p[b - 1] != '\\') b--;
        if (leaf) return ps_push(P, out, ps_str(p + b, n - b)) ? 0 : SBX_UNSUPPORTED;
        uint32_t e = b; if (e > 1) e--;
        return ps_push(P, out, ps_str(p, b ? e : 0)) ? 0 : SBX_UNSUPPORTED;
    }
    if (is("Start-Sleep") || is("sleep")) return 0;
    P->why = "not a supported cmdlet";
    return SBX_UNSUPPORTED;
}

// Run a PowerShell command string. Output goes to P->C->out. Returns 0/1 or SBX_UNSUPPORTED (caller rolls back).
SBX_HD static SBX_NOINLINE int sbx_ps_run(SbxPs *P, const uint8_t *src, uint32_t n) {
    P->err = false; P->why = 0; P->silent = false;
    // automatic variables: no native program ever runs here, so $LASTEXITCODE is 0
    if (P->nvar == 0) {
        const char *nm[] = {"LASTEXITCODE", "HOME"}; const char *vl[] = {"0", SBX_ROOT};
        for (int k = 0; k < 2; k++) { SbxVar &x = P->var[P->nvar++]; uint32_t l = sbx_strlen(nm[k]); for (uint32_t q = 0; q < l; q++) x.name[q] = (uint8_t)nm[k][q]; x.nlen = l; x.val = (const uint8_t *)vl[k]; x.vlen = sbx_strlen(vl[k]); }
    }
    int pr = ps_parse(P, src, n);
    if (pr) return pr;
    SbxBuf *final = P->C->out;
    uint32_t start = final->n;
    int ci = 0; char prev = ';'; bool last_ok = true;
    while (ci < P->ncmd) {
        int pe = ci; while (pe < P->ncmd && P->cmd[pe].sep == '|') pe++;
        bool run = prev == ';' || prev == 0 || (prev == 'A' && last_ok) || (prev == 'O' && !last_ok);
        if (run) {
            bool err0 = P->err;
            PsStream *cur = 0;
            int redir_out = 0, r2 = 0; uint32_t ro_arg = 0; bool ro_app = false;
            for (int k = ci; k <= pe; k++) {
                PsStream *o = (PsStream *)sbx_alloc(P->C->A, sizeof(PsStream));
                if (!o) return SBX_UNSUPPORTED;
                o->v = 0; o->n = 0; o->cap = 0; o->nprops = 0;
                uint32_t mark = final->n;
                bool silent0 = P->silent;
                if (P->cmd[k].r2 == 1) P->silent = true;
                int st = ps_run_cmd(P, P->cmd[k], cur, o);
                P->silent = silent0;
                if (st == SBX_UNSUPPORTED || P->C->A->oom) return SBX_UNSUPPORTED;
                (void)mark;
                cur = o;
                if (P->cmd[k].redir_out) { redir_out = P->cmd[k].redir_out; ro_arg = P->cmd[k].ro_off; ro_app = P->cmd[k].ro_app; }
                r2 = P->cmd[k].r2;
            }
            (void)r2;
            if (cur && cur->n) {
                if (redir_out == 2) { /* > $null */ }
                else if (redir_out == 1) {
                    // > file: Out-File semantics (strings only)
                    PsBind B; PsArg fa[2]; fa[0] = PsArg{(const uint8_t *)"FilePath", 8, true, false}; fa[1] = P->arg[ro_arg];
                    B.a = fa; B.na = 2; B.used[0] = B.used[1] = false;
                    if (ps_setcontent(P, &B, cur, ro_app, true) == SBX_UNSUPPORTED) return SBX_UNSUPPORTED;
                } else ps_format(P, cur, final);
            } else if (redir_out == 1) {
                PsBind B; PsArg fa[2]; fa[0] = PsArg{(const uint8_t *)"FilePath", 8, true, false}; fa[1] = P->arg[ro_arg];
                B.a = fa; B.na = 2; B.used[0] = B.used[1] = false;
                PsStream empty; empty.v = 0; empty.n = 0; empty.cap = 0; empty.nprops = 0;
                if (ps_setcontent(P, &B, &empty, ro_app, true) == SBX_UNSUPPORTED) return SBX_UNSUPPORTED;
            }
            last_ok = P->err == err0;
        }
        prev = P->cmd[pe].sep;
        ci = pe + 1;
    }
    // trim leading blank lines and trailing newlines (agent harnesses show PowerShell output trimmed)
    uint32_t a = start, b = final->n;
    for (;;) {                       // drop leading lines that hold only spaces
        uint32_t q = a; while (q < b && (final->p[q] == ' ' || final->p[q] == '\r')) q++;
        if (q < b && final->p[q] == '\n') { a = q + 1; continue; }
        break;
    }
    while (b > a && (final->p[b - 1] == '\n' || final->p[b - 1] == '\r')) b--;
    if (a > start) for (uint32_t k = a; k < b; k++) final->p[start + k - a] = final->p[k];
    final->n = start + (b - a);
    return P->err ? 1 : 0;
}
