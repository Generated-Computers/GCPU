// sbx_tools2.h - more programs of the GPU shell (GNU semantics; host- and device-compilable). Included by
// sbx_sh_exec.h after the shell core; dispatched from sh_run_argv through sbx_tools2_run().
#pragma once
#include "sbx_sed.h"
#include "sbx_gz.h"
#include "sbx_sysns.h"

// [[ STRING =~ ERE ]]: 0 match, 1 no match, 2 bad regex (bash: status 2), -1 decline. Sets BASH_REMATCH.
SBX_HD SBX_EXT SBX_NOINLINE int sh_regex_match(SbxSh *S, const SbxArg &s, const SbxArg &re) {
    SbxRe *R = (SbxRe *)sbx_alloc(S->C->A, sizeof(SbxRe));
    int32_t *cp = (int32_t *)sbx_alloc(S->C->A, 20 * 4);
    if (!R || !cp) { S->why = "out of memory"; return -1; }
    if (!sbx_re_compile(R, re.p, (int)re.n, true, false, false, true, true)) { S->why = "[[ =~ ]] regex not compiled on the GPU"; return -1; }
    if (R->ngroups > 9) { S->why = "[[ =~ ]] with more than 9 groups"; return -1; }
    R->dotall = true;
    int ms, me;
    bool m = sbx_re_search(R, s.p, (int)s.n, 0, &ms, &me, S->C->re_scratch, true);
    if (R->over) { S->why = "[[ =~ ]] regex budget"; return -1; }
    SbxArg el[10]; int ne = 0;
    if (m) {
        SdBuf cv = {0, 0, 0}, cs = {0, 0, 0};
        if (!sd_caps(S, &cv, &cs, R, s.p, (int)s.n, ms, me, cp)) return -1;
        ne = 1 + R->ngroups;
        for (int g = 0; g < ne; g++) el[g] = cp[2 * g] >= 0 ? SbxArg{s.p + cp[2 * g], (uint32_t)(cp[2 * g + 1] - cp[2 * g])} : SbxArg{(const uint8_t *)"", 0};
    }
    if (!sh_arr_set(S, (const uint8_t *)"BASH_REMATCH", 12, el, ne)) { if (!S->why) S->why = "shell heap full"; return -1; }
    return m ? 0 : 1;
}

#define SBX_T2_NONE (-7777)

// ------------------------------------------------------------------ helpers
// All inputs of a text filter (files or stdin) as one view; false: an error was printed (*st) or decline (S->unsup).
SBX_HD static SBX_NOINLINE bool t2_input(SbxSh *S, SbxIO *io, const char *cmd, SbxArg *files, int nf, const uint8_t **d, uint32_t *n, int *st) {
    return bin_input(S, io, cmd, files, nf, d, n, st);
}
SBX_HD static inline bool t2_num(const SbxArg &a, long *v) { return sh_num(a, v) && *v >= 0; }

// The VFS's clock is logical: timestamps shown by stat are 2026-01-01 00:00:00 UTC plus the inode's mtime in ns
// (ls -l shows "Jan  1 00:00"); their order is the order of the writes, as find -newer and ls -t see it.
#define T2_EPOCH 1767225600ull

SBX_HD static void t2_date(SbxBuf *o, uint64_t secs, uint32_t ns) {
    // civil date from days (H. Hinnant's algorithm)
    int64_t z = (int64_t)(secs / 86400) + 719468; uint64_t sod = secs % 86400;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    uint64_t doe = (uint64_t)(z - era * 146097);
    uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y = (int64_t)yoe + era * 400;
    uint64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    uint64_t mp = (5 * doy + 2) / 153;
    uint64_t dd = doy - (153 * mp + 2) / 5 + 1;
    uint64_t mm = mp < 10 ? mp + 3 : mp - 9;
    if (mm <= 2) y++;
    sb_u(o, (uint64_t)y); sb_c(o, '-'); sb_upad(o, mm, 2, '0'); sb_c(o, '-'); sb_upad(o, dd, 2, '0'); sb_c(o, ' ');
    sb_upad(o, sod / 3600, 2, '0'); sb_c(o, ':'); sb_upad(o, (sod / 60) % 60, 2, '0'); sb_c(o, ':'); sb_upad(o, sod % 60, 2, '0');
    sb_c(o, '.'); sb_upad(o, ns, 9, '0'); sb_s(o, " +0000");
}
SBX_HD static void t2_modestr(SbxBuf *o, uint32_t mode, bool dir) {
    sb_c(o, dir ? 'd' : '-');
    const char *rwx = "rwxrwxrwx";
    for (int k = 0; k < 9; k++) sb_c(o, (mode >> (8 - k)) & 1 ? rwx[k] : '-');
}

// ------------------------------------------------------------------ stat
SBX_HD static SBX_NOINLINE int bi_stat(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const uint8_t *fmt = 0; uint32_t nfmt = 0; bool printf_ = false, terse = false;
    int files[64], nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "-c") || sbx_eqs(a.p, a.n, "--format")) { if (i + 1 >= argc) return SBX_UNSUPPORTED; fmt = av[i + 1].p; nfmt = av[i + 1].n; i++; continue; }
            if (a.n > 2 && a.p[1] == 'c') { fmt = a.p + 2; nfmt = a.n - 2; continue; }
            if (a.n > 9 && sbx_eq(a.p, 9, (const uint8_t *)"--format=", 9)) { fmt = a.p + 9; nfmt = a.n - 9; continue; }
            if (a.n > 9 && sbx_eq(a.p, 9, (const uint8_t *)"--printf=", 9)) { fmt = a.p + 9; nfmt = a.n - 9; printf_ = true; continue; }
            if (sbx_eqs(a.p, a.n, "--printf")) { if (i + 1 >= argc) return SBX_UNSUPPORTED; fmt = av[i + 1].p; nfmt = av[i + 1].n; printf_ = true; i++; continue; }
            if (sbx_eqs(a.p, a.n, "-L") || sbx_eqs(a.p, a.n, "--dereference")) continue;
            if (sbx_eqs(a.p, a.n, "-t") || sbx_eqs(a.p, a.n, "--terse")) { terse = true; continue; }
            S->why = "stat option"; return SBX_UNSUPPORTED;
        }
        if (nf >= 64) return SBX_UNSUPPORTED;
        files[nf++] = i;
    }
    if (!nf) { sb_s(io->err, "stat: missing operand\nTry 'stat --help' for more information.\n"); return 1; }
    if (terse && fmt) { S->why = "stat -t -c"; return SBX_UNSUPPORTED; }
    SbxVfs *V = S->C->V;
    int st = 0;
    for (int f = 0; f < nf; f++) {
        const SbxArg &a = av[files[f]];
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
        if (r < 0) { S->why = "stat outside the workspace"; return SBX_UNSUPPORTED; }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(V, rel, (uint32_t)r);
        if (idx == -1) { sb_s(io->err, "stat: cannot stat "); sb_quote_any(io->err, a.p, a.n, true); sb_s(io->err, ": No such file or directory\n"); st = 1; continue; }
        if (idx == -2) { S->why = "stat of the workspace root"; return SBX_UNSUPPORTED; }
        const SbxInode &I = V->ino[idx];
        const bool dir = I.flags & SBX_I_DIR;
        uint64_t size = I.size, nsub = 0, nent = 0;
        if (dir) {
            for (uint32_t ce = I.child_head; ce && ce <= V->n_ino; ce = V->ino[ce - 1].next_sib) {
                const SbxInode &C2 = V->ino[ce - 1];
                if ((C2.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
                nent++; if (C2.flags & SBX_I_DIR) nsub++;
            }
            size = (nent + 2) * 20;                     // tmpfs: 20 bytes per entry, . and .. included
        }
        const uint64_t blocks = dir ? 0 : (size + 4095) / 4096 * 8;
        const uint32_t mode = I.mode & 07777;
        const uint64_t links = dir ? 2 + nsub : 1, ino = (uint64_t)idx + 2;
        const uint64_t tsec = T2_EPOCH + I.mtime / 1000000000u; const uint32_t tns = I.mtime % 1000000000u;
        bool times_ok = S->gpu_only;
        const bool sys = I.path_len && SBX_SEALED(V->paths[I.path_off]);   // /usr, /skills: root's                    // with a host jail, its real clock is the reference
        SbxBuf *o = io->out;
        if (terse) {
            if (!times_ok) { S->why = "stat times (host clock)"; return SBX_UNSUPPORTED; }
            sb_put(o, a.p, a.n); sb_c(o, ' '); sb_u(o, size); sb_c(o, ' '); sb_u(o, blocks); sb_c(o, ' ');
            const char *hx = "0123456789abcdef"; uint32_t raw = mode | (dir ? 040000 : 0100000);
            uint8_t t[8]; int k = 0; do { t[k++] = (uint8_t)hx[raw & 15]; raw >>= 4; } while (raw); while (k) sb_c(o, (char)t[--k]);
            sb_s(o, sys ? " 0 0 2f " : " 1000 1000 2f "); sb_u(o, ino); sb_c(o, ' '); sb_u(o, links); sb_s(o, " 0 0 ");
            sb_u(o, tsec); sb_c(o, ' '); sb_u(o, tsec); sb_c(o, ' '); sb_u(o, tsec); sb_s(o, " 0 4096\n");
            continue;
        }
        if (!fmt) {
            if (!times_ok) { S->why = "stat times (host clock)"; return SBX_UNSUPPORTED; }
            sb_s(o, "  File: "); sb_put(o, a.p, a.n); sb_c(o, '\n');
            sb_s(o, "  Size: "); { uint64_t m0 = o->n; sb_u(o, size); while (o->n - m0 < 10) sb_c(o, ' '); }
            sb_s(o, "\tBlocks: "); { uint64_t m0 = o->n; sb_u(o, blocks); while (o->n - m0 < 10) sb_c(o, ' '); }
            sb_s(o, " IO Block: 4096   "); sb_s(o, dir ? "directory" : size ? "regular file" : "regular empty file"); sb_c(o, '\n');
            sb_s(o, "Device: 2fh/47d\tInode: "); { uint64_t m0 = o->n; sb_u(o, ino); while (o->n - m0 < 10) sb_c(o, ' '); }
            sb_s(o, "  Links: "); sb_u(o, links); sb_c(o, '\n');
            sb_s(o, "Access: ("); sb_upad(o, mode, 4, '0');
            o->n -= 4; { const char *oc = "01234567"; sb_c(o, oc[(mode >> 9) & 7]); sb_c(o, oc[(mode >> 6) & 7]); sb_c(o, oc[(mode >> 3) & 7]); sb_c(o, oc[mode & 7]); }
            sb_c(o, '/'); t2_modestr(o, mode, dir); sb_s(o, sys ? ")  Uid: (    0/    root)   Gid: (    0/    root)\n" : ")  Uid: ( 1000/   agent)   Gid: ( 1000/   agent)\n");
            sb_s(o, "Access: "); t2_date(o, tsec, tns); sb_c(o, '\n');
            sb_s(o, "Modify: "); t2_date(o, tsec, tns); sb_c(o, '\n');
            sb_s(o, "Change: "); t2_date(o, tsec, tns); sb_c(o, '\n');
            sb_s(o, " Birth: -\n");
            continue;
        }
        // -c / --printf FORMAT
        for (uint32_t k = 0; k < nfmt; k++) {
            uint8_t c = fmt[k];
            if (printf_ && c == '\\' && k + 1 < nfmt) {
                uint8_t e = fmt[++k];
                sb_c(o, e == 'n' ? '\n' : e == 't' ? '\t' : e == '\\' ? '\\' : e == '"' ? '"' : (char)e);
                if (!(e == 'n' || e == 't' || e == '\\' || e == '"')) { S->why = "stat --printf escape"; return SBX_UNSUPPORTED; }
                continue;
            }
            if (c != '%' || k + 1 >= nfmt) { sb_c(o, (char)c); continue; }
            // flags / width
            uint32_t q = k + 1; bool left = false, zero = false; int width = 0;
            while (q < nfmt && (fmt[q] == '-' || fmt[q] == '0')) { if (fmt[q] == '-') left = true; else zero = true; q++; }
            while (q < nfmt && fmt[q] >= '0' && fmt[q] <= '9') { width = width * 10 + (fmt[q] - '0'); q++; }
            if (q >= nfmt) { S->why = "stat format"; return SBX_UNSUPPORTED; }
            uint8_t d = fmt[q]; k = q;
            uint8_t tb[96]; SbxBuf t{tb, 0, sizeof(tb), 0};
            bool num = true;
            switch (d) {
            case '%': sb_c(&t, '%'); num = false; break;
            case 'n': case 'N': num = false; if (d == 'N') sb_quote_any(&t, a.p, a.n, true); else { for (uint32_t z = 0; z < a.n && t.n < sizeof(tb); z++) sb_c(&t, (char)a.p[z]); } break;
            case 's': sb_u(&t, size); break;
            case 'a': { const char *oc = "01234567"; if (mode >> 9) sb_c(&t, oc[(mode >> 9) & 7]); sb_c(&t, oc[(mode >> 6) & 7]); sb_c(&t, oc[(mode >> 3) & 7]); sb_c(&t, oc[mode & 7]); break; }
            case 'A': num = false; t2_modestr(&t, mode, dir); break;
            case 'F': num = false; sb_s(&t, dir ? "directory" : size ? "regular file" : "regular empty file"); break;
            case 'U': case 'G': num = false; sb_s(&t, sys ? "root" : "agent"); break;
            case 'u': case 'g': sb_s(&t, sys ? "0" : "1000"); break;
            case 'h': sb_u(&t, links); break;
            case 'b': sb_u(&t, blocks); break;
            case 'B': sb_s(&t, "512"); break;
            case 'o': sb_s(&t, "4096"); break;
            case 'f': { const char *hx = "0123456789abcdef"; uint32_t raw = mode | (dir ? 040000 : 0100000); uint8_t tt[8]; int z = 0; do { tt[z++] = (uint8_t)hx[raw & 15]; raw >>= 4; } while (raw); while (z) sb_c(&t, (char)tt[--z]); num = false; break; }
            case 'i': case 'd': case 'D': case 't': case 'T':
                if (!times_ok) { S->why = "stat inode / device (host)"; return SBX_UNSUPPORTED; }
                if (d == 'i') sb_u(&t, ino); else if (d == 'd') sb_s(&t, "47"); else if (d == 'D') { sb_s(&t, "2f"); num = false; } else sb_c(&t, '0');
                break;
            case 'x': case 'y': case 'z': case 'X': case 'Y': case 'Z':
                if (!times_ok) { S->why = "stat times (host clock)"; return SBX_UNSUPPORTED; }
                if (d >= 'x') { t2_date(&t, tsec, tns); num = false; } else sb_u(&t, tsec);
                break;
            case 'w': num = false; sb_c(&t, '-'); break;
            case 'W': sb_c(&t, '0'); break;
            default: S->why = "stat format directive"; return SBX_UNSUPPORTED;
            }
            int pad = width - (int)t.n;
            if (pad > 0 && !left) for (int z = 0; z < pad; z++) sb_c(o, zero && num ? '0' : ' ');
            sb_put(o, t.p, (uint32_t)t.n);
            if (pad > 0 && left) for (int z = 0; z < pad; z++) sb_c(o, ' ');
        }
        if (!printf_) sb_c(o, '\n');
    }
    return st;
}

// ------------------------------------------------------------------ file (libmagic 5.38's answers for common inputs)
// ctime(3) in UTC: "Mon May  6 12:53:20 2024"
SBX_HD static SBX_NOINLINE void t2_ctime(SbxBuf *o, int64_t secs) {
    int64_t days = secs / 86400; int64_t sod = secs % 86400; if (sod < 0) { sod += 86400; days--; }
    static const char *wd[] = {"Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"};
    static const char *mn[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    int64_t z = days + 719468;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    uint64_t doe = (uint64_t)(z - era * 146097);
    uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y = (int64_t)yoe + era * 400;
    uint64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    uint64_t mp = (5 * doy + 2) / 153;
    uint64_t dd = doy - (153 * mp + 2) / 5 + 1;
    uint64_t mm = mp < 10 ? mp + 3 : mp - 9;
    if (mm <= 2) y++;
    sb_s(o, wd[((days % 7) + 7) % 7]); sb_c(o, ' '); sb_s(o, mn[mm - 1]); sb_c(o, ' '); sb_upad(o, dd, 2, ' '); sb_c(o, ' ');
    sb_upad(o, (uint64_t)sod / 3600, 2, '0'); sb_c(o, ':'); sb_upad(o, ((uint64_t)sod / 60) % 60, 2, '0'); sb_c(o, ':');
    sb_upad(o, (uint64_t)sod % 60, 2, '0'); sb_c(o, ' '); sb_u(o, (uint64_t)y);
}
// libmagic's "compress" rules for gzip (\037\213): flags, name, mtime (ledate, UTC), xfl, OS, the size modulo 2^32
SBX_HD static SBX_NOINLINE int t2_file_gzip(SbxSh *S, const uint8_t *d, uint32_t n, SbxBuf *o, bool mime, bool mtype) {
    if (n < 18 || d[2] != 8 || (d[3] & 0xE2)) { S->why = "file: gzip details"; return -1; }
    if (mime) { sb_s(o, mtype ? "application/gzip" : "application/gzip; charset=binary"); return 0; }
    const uint8_t fl = d[3];
    sb_s(o, "gzip compressed data");
    if (fl & 1) sb_s(o, ", ASCII");
    if (fl & 4) sb_s(o, ", extra field");
    if ((fl & 0xC) == 0x8) {
        uint32_t e = 10; while (e < n && d[e]) e++;
        if (e >= n || e - 10 > 60) { S->why = "file: gzip name"; return -1; }
        for (uint32_t k = 10; k < e; k++) if (d[k] < 0x20 || d[k] >= 0x7f) { S->why = "file: gzip name"; return -1; }
        sb_s(o, ", was \""); sb_put(o, d + 10, e - 10); sb_c(o, '"');
    }
    if (fl & 0x10) sb_s(o, ", has comment");
    int32_t mt = (int32_t)((uint32_t)d[4] | ((uint32_t)d[5] << 8) | ((uint32_t)d[6] << 16) | ((uint32_t)d[7] << 24));
    if (mt > 0) { sb_s(o, ", last modified: "); t2_ctime(o, mt); }
    if (d[8] == 2) sb_s(o, ", max compression"); else if (d[8] == 4) sb_s(o, ", max speed");
    switch (d[9]) {
        case 0: sb_s(o, ", from FAT filesystem (MS-DOS, OS/2, NT)"); break;
        case 1: sb_s(o, ", from Amiga"); break;
        case 3: sb_s(o, ", from Unix"); break;
        case 7: sb_s(o, ", from MacOS"); break;
        case 11: sb_s(o, ", from NTFS filesystem (NT)"); break;
        case 255: break;
        default: S->why = "file: gzip OS"; return -1;
    }
    uint32_t sz = (uint32_t)d[n - 4] | ((uint32_t)d[n - 3] << 8) | ((uint32_t)d[n - 2] << 16) | ((uint32_t)d[n - 1] << 24);
    sb_s(o, ", original size modulo 2^32 "); sb_u(o, sz);
    return 0;
}
SBX_HD static SBX_NOINLINE int t2_file_kind(SbxSh *S, const uint8_t *d, uint32_t n, SbxBuf *o, bool mime, bool mtype) {
    if (n == 0) { sb_s(o, mime ? (mtype ? "inode/x-empty" : "inode/x-empty; charset=binary") : "empty"); return 0; }
    if (n >= 4 && d[0] == 0x7f && d[1] == 'E' && d[2] == 'L' && d[3] == 'F') { if (n == 4 && !mime) { sb_s(o, "ELF"); return 0; } S->why = "file: ELF details"; return -1; }
    if (n >= 2 && d[0] == 0x1f && d[1] == 0x8b) return t2_file_gzip(S, d, n, o, mime, mtype);
    // text?
    bool ascii = true, utf8 = true, bin = false;
    for (uint32_t k = 0; k < n && !bin;) {
        uint8_t c = d[k];
        if (c < 0x80) {
            if ((c < 7 || (c > 13 && c < 27) || (c > 27 && c < 32) || c == 127) ) bin = true;
            k++; continue;
        }
        ascii = false;
        int L = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        bool ok = L && k + L <= n;
        for (int z = 1; ok && z < L; z++) if ((d[k + z] & 0xC0) != 0x80) ok = false;
        if (!ok) { utf8 = false; break; }
        k += L;
    }
    if (bin) {
        // control characters: libmagic still says text for some (escape sequences, ...); plain binary -> data
        bool any_nul = false; for (uint32_t k = 0; k < n; k++) if (d[k] == 0) any_nul = true;
        if (!any_nul) { S->why = "file: text with control characters"; return -1; }
        // known binary signatures libmagic names
        if (n >= 4 && (sbx_eq(d, 4, (const uint8_t *)"\x89PNG", 4) || sbx_eq(d, 4, (const uint8_t *)"PK\x03\x04", 4) || sbx_eq(d, 4, (const uint8_t *)"%PDF", 4))) { S->why = "file: binary format"; return -1; }
        if (n >= 262 && sbx_eq(d + 257, 5, (const uint8_t *)"ustar", 5)) { S->why = "file: tar archive"; return -1; }
        sb_s(o, mime ? (mtype ? "application/octet-stream" : "application/octet-stream; charset=binary") : "data");
        return 0;
    }
    if (!ascii && !utf8) { S->why = "file: non-UTF-8 text"; return -1; }
    // line terminators
    uint32_t crlf = 0, lf = 0, cr = 0, longest = 0, cur = 0;
    for (uint32_t k = 0; k < n; k++) {
        if (d[k] == '\r') { if (k + 1 < n && d[k + 1] == '\n') { crlf++; k++; } else cr++; if (cur > longest) longest = cur; cur = 0; }
        else if (d[k] == '\n') { lf++; if (cur > longest) longest = cur; cur = 0; }
        else cur++;
    }
    if (cur > longest) longest = cur;
    if (n >= 3 && d[0] == 0xEF && d[1] == 0xBB && d[2] == 0xBF) { S->why = "file: BOM"; return -1; }
    // softmagic triggers (scripts, source code, markup): only the common shebangs are modeled
    const char *kind = 0; bool exec = false;
    if (n >= 2 && d[0] == '#' && d[1] == '!') {
        uint32_t e = 0; while (e < n && d[e] != '\n') e++;
        const uint8_t *l = d + 2; uint32_t ln = e - 2; while (ln && l[0] == ' ') { l++; ln--; }
        auto st = [&](const char *p) { uint32_t m = sbx_strlen(p); return ln >= m && sbx_eq(l, m, (const uint8_t *)p, m) && (ln == m || l[m] == ' ' || l[m] == '\r'); };
        if (st("/bin/bash") || st("/usr/bin/bash") || st("/usr/bin/env bash")) kind = "Bourne-Again shell script";
        else if (st("/bin/sh") || st("/usr/bin/env sh")) kind = "POSIX shell script";
        else if (st("/usr/bin/env python3") || st("/usr/bin/python3") || st("/usr/bin/env python") || st("/usr/bin/python")) kind = "Python script";
        else {
            // libmagic's generic answer for an interpreter it has no rule for: "a INTERPRETER script"
            static const char *known[] = {"perl", "node", "ruby", "php", "awk", "make", "tcl", "wish", "lua", "zsh", "csh", "ksh",
                                          "fish", "pwsh", "Rscript", "gawk", "nawk", "python2", "dash", "tclsh", "expect", "osascript"};
            for (unsigned k = 0; k < sizeof(known) / sizeof(known[0]); k++) {
                uint32_t m = sbx_strlen(known[k]);
                for (uint32_t z = 0; z + m <= ln; z++) if (sbx_eq(l + z, m, (const uint8_t *)known[k], m)) { S->why = "file: script interpreter"; return -1; }
            }
            if (mime || !ascii) { S->why = "file: script interpreter"; return -1; }
            for (uint32_t z = 0, run = 0; z < n; z++) { if (d[z] == '\r') { S->why = "file: script with CR"; return -1; } run = d[z] == '\n' ? 0 : run + 1; if (run > 300) { S->why = "file: long lines"; return -1; } }
            uint32_t le = ln; while (le && (l[le - 1] == '\r' || l[le - 1] == ' ')) le--;
            sb_s(o, "a "); sb_put(o, l, le); sb_s(o, " script, ASCII text executable");
            return 0;
        }
        exec = true;
    } else {
        // anything that may match a magic rule: decline (the jail's libmagic answers)
        static const char *trig[] = {"import ", "from ", "def ", "class ", "#include", "#define", "#ifndef", "<?xml", "<!DOCTYPE", "<!doctype",
            "<html", "<HTML", "<svg", "%PDF", "package ", "function ", "#!", "{\\rtf", "%!", "/*", "//", "<?php", "BEGIN", "diff ", "--- ",
            "From ", "Return-Path", "#!/", "@echo", "<", "\\documentclass", "\\begin", ".TH", "all:", "CC", "obj", "#ifdef", "%", "msgid"};
        // '[' sections are plain text, except the Windows ones libmagic searches for (any case, anywhere)
        static const char *ini[] = {"[version]", "[strings]", "[autorun", "[internetshortcut", "[.shellclassinfo"};
        for (uint32_t q = 0; q < n; q++) {
            if (d[q] != '[') continue;
            for (unsigned t = 0; t < sizeof(ini) / sizeof(ini[0]); t++) {
                uint32_t m = sbx_strlen(ini[t]), z = 0;
                while (z < m && q + z < n && (d[q + z] | (d[q + z] >= 'A' && d[q + z] <= 'Z' ? 0x20 : 0)) == (uint8_t)ini[t][z]) z++;
                if (z == m) { S->why = "file: a Windows INI section"; return -1; }
            }
        }
        {   // libmagic's "Generic INItialization configuration": a file starting with '[' or ';', CRLF, a second section
            uint32_t secs = 0; bool cr = false;
            for (uint32_t q = 0; q < n; q++) { if (d[q] == '\r') cr = true; if (d[q] == '[' && (q == 0 || d[q - 1] == '\n')) secs++; }
            if ((d[0] == '[' || d[0] == ';') && cr && secs >= 2) { S->why = "file: an INI file with CRLF"; return -1; }
        }
        uint32_t k = 0;
        while (k < n) {
            uint32_t e = k; while (e < n && d[e] != '\n') e++;
            const uint8_t *l = d + k; uint32_t ln = e - k;
            uint32_t w = 0; while (w < ln && (l[w] == ' ' || l[w] == '\t')) w++;
            for (unsigned t = 0; t < sizeof(trig) / sizeof(trig[0]); t++) {
                uint32_t m = sbx_strlen(trig[t]);
                if (ln - w >= m && sbx_eq(l + w, m, (const uint8_t *)trig[t], m)) { S->why = "file: text that may match a magic rule"; return -1; }
            }
            k = e + 1;
        }
        // JSON (is_json) / CSV (is_csv) come before the text classification
        bool js = false;
        {
            uint32_t q = 0; while (q < n && (d[q] == ' ' || d[q] == '\t' || d[q] == '\n' || d[q] == '\r')) q++;
            bool notjs = false;               // "[name]": a bare word is no JSON value (is_json fails there)
            if (q + 1 < n && d[q] == '[') {
                uint32_t w0 = q + 1; while (w0 < n && (d[w0] == '[' || d[w0] == ' ' || d[w0] == '\t')) w0++;
                uint32_t w = w0; while (w < n && ((d[w] | 0x20) >= 'a' && (d[w] | 0x20) <= 'z')) w++;
                const uint8_t *wp = d + w0; uint32_t wn = w - w0;
                notjs = wn && !sbx_eqs(wp, wn, "true") && !sbx_eqs(wp, wn, "false") && !sbx_eqs(wp, wn, "null");
            }
            if (q < n && (d[q] == '{' || d[q] == '[') && !notjs) { S->why = "file: JSON detection"; return -1; }
        }
        (void)js;
        // is_csv: up to 10 lines with the same non-zero number of commas (quotes skipped), more than 2 lines
        {
            uint32_t nf = 0, tf = 0, nl = 0; int res = -1;
            for (uint32_t k2 = 0; k2 < n && res < 0; k2++) {
                uint8_t c = d[k2];
                if (c == '"') { k2++; while (k2 < n && d[k2] != '"') k2++; continue; }
                if (c == ',') nf++;
                else if (c == '\n') {
                    if (++nl == 10) { res = tf != 0 && tf == nf; break; }
                    if (tf == 0) { if (nf == 0) { res = 0; break; } tf = nf; }
                    else if (tf != nf) { res = 0; break; }
                    nf = 0;
                }
            }
            if (res < 0) res = tf && nl > 2;
            if (res) {
                if (mime) { sb_s(o, mtype ? "text/csv" : "text/csv; charset="); if (!mtype) sb_s(o, ascii ? "us-ascii" : "utf-8"); return 0; }
                kind = "CSV text"; 
            }
        }
    }
    if (mime) {
        if (exec) { S->why = "file: script mime type"; return -1; }
        sb_s(o, "text/plain"); if (!mtype) { sb_s(o, "; charset="); sb_s(o, ascii ? "us-ascii" : "utf-8"); }
        return 0;
    }
    if (kind && !exec) { sb_s(o, kind); return 0; }   // is_csv answers alone (no line-terminator notes)
    else {
        if (kind) { sb_s(o, kind); sb_s(o, ", "); }
        sb_s(o, ascii ? "ASCII text" : "UTF-8 Unicode text");
        if (exec) sb_s(o, " executable");
    }
    if (longest > 300) sb_s(o, ", with very long lines");
    if (crlf && !lf && !cr) sb_s(o, ", with CRLF line terminators");
    else if (cr && !lf && !crlf) sb_s(o, ", with CR line terminators");
    else if (crlf && lf && !cr) sb_s(o, ", with CRLF, LF line terminators");
    else if (cr || (crlf && lf)) { S->why = "file: mixed line terminators"; return -1; }
    else if (!lf) sb_s(o, ", with no line terminators");
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_file(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool brief = false, mime = false, mtype = false;
    int files[64], nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "-b") || sbx_eqs(a.p, a.n, "--brief")) brief = true;
            else if (sbx_eqs(a.p, a.n, "-i") || sbx_eqs(a.p, a.n, "--mime")) mime = true;
            else if (sbx_eqs(a.p, a.n, "--mime-type")) { mime = true; mtype = true; }
            else if (sbx_eqs(a.p, a.n, "-L") || sbx_eqs(a.p, a.n, "--dereference")) {}
            else { S->why = "file option"; return SBX_UNSUPPORTED; }
            continue;
        }
        if (nf >= 64) return SBX_UNSUPPORTED;
        files[nf++] = i;
    }
    if (!nf) { sb_s(io->err, "Usage: file [-bcCdEhikLlNnprsSvzZ0] [--apple] [--extension] [--mime-encoding]\n"); S->why = "file usage"; return SBX_UNSUPPORTED; }
    uint32_t w = 0; for (int f = 0; f < nf; f++) if (av[files[f]].n > w) w = av[files[f]].n;
    for (int f = 0; f < nf; f++) {
        const SbxArg &a = av[files[f]];
        SbxBuf *o = io->out;
        if (!brief) { sb_put(o, a.p, a.n); sb_c(o, ':'); for (uint32_t k = a.n; k < w + 1; k++) sb_c(o, ' '); }
        if (sbx_eqs(a.p, a.n, "-")) { if (t2_file_kind(S, io->in, io->nin, o, mime, mtype) < 0) return SBX_UNSUPPORTED; io->took = 1; sb_c(o, '\n'); continue; }
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
        if (r < 0) {
            if (!S->gpu_only) { S->why = "file outside the workspace"; return SBX_UNSUPPORTED; }
            sb_s(o, "cannot open `"); sb_put(o, a.p, a.n); sb_s(o, "' (No such file or directory)\n"); continue;
        }
        int idx = r == 0 ? -2 : sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        if (idx == -1) {
            if (mime) { S->why = "file -i of a missing file"; return SBX_UNSUPPORTED; }
            sb_s(o, "cannot open `"); sb_put(o, a.p, a.n); sb_s(o, "' (No such file or directory)\n"); continue;
        }
        if (idx == -2 || (S->C->V->ino[idx].flags & SBX_I_DIR)) { sb_s(o, mime ? (mtype ? "inode/directory" : "inode/directory; charset=binary") : "directory"); sb_c(o, '\n'); continue; }
        if (t2_file_kind(S, sbx_vfs_data(S->C->V, idx), S->C->V->ino[idx].size, o, mime, mtype) < 0) return SBX_UNSUPPORTED;
        sb_c(o, '\n');
    }
    return 0;
}

// ------------------------------------------------------------------ comm / paste / rev / tac / base64 / fold
SBX_HD static SBX_NOINLINE int bi_comm(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool s1 = false, s2 = false, s3 = false; SbxArg f[2]; int nf = 0;
    const uint8_t *dl = (const uint8_t *)"\t"; uint32_t ndl = 1;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-' && a.p[1] != '-') {
            for (uint32_t k = 1; k < a.n; k++) { if (a.p[k] == '1') s1 = true; else if (a.p[k] == '2') s2 = true; else if (a.p[k] == '3') s3 = true; else { S->why = "comm option"; return SBX_UNSUPPORTED; } }
            continue;
        }
        if (a.n > 22 && sbx_eq(a.p, 22, (const uint8_t *)"--output-delimiter=", 19)) { dl = a.p + 19; ndl = a.n - 19; continue; }
        if (a.n > 1 && a.p[0] == '-' && a.p[1] == '-' && !(sbx_eqs(a.p, a.n, "--nocheck-order") || sbx_eqs(a.p, a.n, "--check-order"))) { S->why = "comm option"; return SBX_UNSUPPORTED; }
        if (a.n > 1 && a.p[0] == '-' && a.p[1] == '-') continue;
        if (nf >= 2) { sb_s(io->err, "comm: extra operand "); sb_quote_any(io->err, a.p, a.n, true); sb_s(io->err, "\nTry 'comm --help' for more information.\n"); return 1; }
        f[nf++] = a;
    }
    if (nf < 2) { sb_s(io->err, nf ? "comm: missing operand after " : "comm: missing operand\n"); if (nf) { sb_quote_any(io->err, f[0].p, f[0].n, true); sb_c(io->err, '\n'); } sb_s(io->err, "Try 'comm --help' for more information.\n"); return 1; }
    const uint8_t *d[2]; uint32_t n[2];
    for (int k = 0; k < 2; k++) {
        if (sbx_eqs(f[k].p, f[k].n, "-")) { d[k] = io->in; n[k] = io->nin; io->took = 1; continue; }
        if (!sh_readfile(S, io, "comm", f[k], &d[k], &n[k])) return S->unsup ? SBX_UNSUPPORTED : 1;
    }
    // sorted inputs only (the unsorted warning interleaves with the output)
    for (int k = 0; k < 2; k++) {
        const uint8_t *pl = 0; uint32_t pn = 0;
        for (uint32_t i = 0; i < n[k];) { uint32_t e = i; while (e < n[k] && d[k][e] != '\n') e++; if (pl && sbx_cmp(pl, pn, d[k] + i, e - i) > 0) { S->why = "comm of unsorted input"; return SBX_UNSUPPORTED; } pl = d[k] + i; pn = e - i; i = e + 1; }
    }
    SbxBuf *o = io->out;
    uint32_t i = 0, j = 0;
    auto line = [&](int k, uint32_t at, uint32_t *e) { uint32_t x = at; while (x < n[k] && d[k][x] != '\n') x++; *e = x; };
    while (i < n[0] || j < n[1]) {
        uint32_t e1 = 0, e2 = 0; int c;
        if (i < n[0]) line(0, i, &e1);
        if (j < n[1]) line(1, j, &e2);
        if (i >= n[0]) c = 1; else if (j >= n[1]) c = -1; else c = sbx_cmp(d[0] + i, e1 - i, d[1] + j, e2 - j);
        if (c < 0) { if (!s1) { sb_put(o, d[0] + i, e1 - i); sb_c(o, '\n'); } i = e1 + 1; }
        else if (c > 0) { if (!s2) { if (!s1) sb_put(o, dl, ndl); sb_put(o, d[1] + j, e2 - j); sb_c(o, '\n'); } j = e2 + 1; }
        else { if (!s3) { if (!s1) sb_put(o, dl, ndl); if (!s2) sb_put(o, dl, ndl); sb_put(o, d[0] + i, e1 - i); sb_c(o, '\n'); } i = e1 + 1; j = e2 + 1; }
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_paste(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool serial = false; const uint8_t *dl = (const uint8_t *)"\t"; uint32_t ndl = 1;
    SbxArg *f = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 16); int nf = 0;
    if (!f) return SBX_UNSUPPORTED;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) {
                if (a.p[k] == 's') serial = true;
                else if (a.p[k] == 'd') { if (k + 1 < a.n) { dl = a.p + k + 1; ndl = a.n - k - 1; } else if (i + 1 < argc) { dl = av[i + 1].p; ndl = av[i + 1].n; i++; } else return SBX_UNSUPPORTED; k = a.n; }
                else { S->why = "paste option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (nf >= 16) return SBX_UNSUPPORTED;
        f[nf++] = a;
    }
    {   // -d LIST escapes: \n \t \\ and \0 (an empty delimiter)
        uint8_t *u = (uint8_t *)sbx_alloc(S->C->A, ndl + 1); uint32_t m = 0; bool empty0 = false;
        if (!u) return SBX_UNSUPPORTED;
        for (uint32_t k = 0; k < ndl; k++) {
            if (dl[k] != '\\') { u[m++] = dl[k]; continue; }
            if (k + 1 >= ndl) { S->why = "paste -d ending in a backslash"; return SBX_UNSUPPORTED; }
            uint8_t e = dl[++k];
            if (e == 'n') u[m++] = '\n'; else if (e == 't') u[m++] = '\t'; else if (e == '\\') u[m++] = '\\';
            else if (e == '0') empty0 = true;
            else { S->why = "paste -d escape"; return SBX_UNSUPPORTED; }
        }
        if (empty0) { S->why = "paste -d \\0"; return SBX_UNSUPPORTED; }
        dl = u; ndl = m;
    }
    if (!ndl) { S->why = "paste -d ''"; return SBX_UNSUPPORTED; }
    if (!nf) f[nf++] = SbxArg{(const uint8_t *)"-", 1};
    const uint8_t **d = (const uint8_t **)sbx_alloc(S->C->A, sizeof(uint8_t *) * 16); uint32_t *n = (uint32_t *)sbx_alloc(S->C->A, 4 * 32), *pos = n ? n + 16 : 0;
    if (!d || !n) return SBX_UNSUPPORTED;
    int nstdin = 0;
    for (int k = 0; k < nf; k++) {
        if (sbx_eqs(f[k].p, f[k].n, "-")) { d[k] = io->in; n[k] = io->nin; io->took = 1; nstdin++; }
        else if (!sh_readfile(S, io, "paste", f[k], &d[k], &n[k])) return S->unsup ? SBX_UNSUPPORTED : 1;
        pos[k] = 0;
    }
    if (nstdin > 1) { S->why = "paste - -"; return SBX_UNSUPPORTED; }
    SbxBuf *o = io->out;
    if (serial) {
        for (int k = 0; k < nf; k++) {
            uint32_t di = 0; bool any = false;
            for (uint32_t i = 0; i < n[k];) {
                uint32_t e = i; while (e < n[k] && d[k][e] != '\n') e++;
                if (any) { sb_c(o, (char)dl[di % ndl]); di++; }
                sb_put(o, d[k] + i, e - i); any = true; i = e + 1;
            }
            sb_c(o, '\n');
        }
        return 0;
    }
    for (;;) {
        bool more = false; for (int k = 0; k < nf; k++) if (pos[k] < n[k]) more = true;
        if (!more) break;
        for (int k = 0; k < nf; k++) {
            if (k) sb_c(o, (char)dl[(k - 1) % ndl]);
            if (pos[k] < n[k]) { uint32_t e = pos[k]; while (e < n[k] && d[k][e] != '\n') e++; sb_put(o, d[k] + pos[k], e - pos[k]); pos[k] = e + 1; }
        }
        sb_c(o, '\n');
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_revtac(SbxSh *S, int argc, SbxArg *av, SbxIO *io, bool tac) {
    SbxArg f[16]; int nf = 0;
    for (int i = 1; i < argc; i++) { if (av[i].n > 1 && av[i].p[0] == '-') { S->why = tac ? "tac option" : "rev option"; return SBX_UNSUPPORTED; } if (nf >= 16) return SBX_UNSUPPORTED; f[nf++] = av[i]; }
    const uint8_t *d; uint32_t n; int st = 0;
    if (!t2_input(S, io, tac ? "tac" : "rev", f, nf, &d, &n, &st)) return S->unsup ? SBX_UNSUPPORTED : st;
    SbxBuf *o = io->out;
    if (tac) {
        // records end with "\n"; the last one may lack it (GNU: printed as is, then the next record follows)
        uint32_t e = n;
        while (e > 0) {
            uint32_t s0 = e - 1; if (d[s0] == '\n') { /* record end */ }
            uint32_t b = (d[e - 1] == '\n') ? e - 1 : e;
            uint32_t s = b; while (s > 0 && d[s - 1] != '\n') s--;
            sb_put(o, d + s, e - s);
            e = s;
        }
        return 0;
    }
    for (uint32_t i = 0; i < n;) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        // reverse characters (UTF-8 sequences kept whole)
        uint32_t k = e;
        while (k > i) {
            uint32_t s = k - 1;
            while (s > i && (d[s] & 0xC0) == 0x80) s--;
            sb_put(o, d + s, k - s); k = s;
        }
        if (e < n) sb_c(o, '\n');
        i = e + 1;
    }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_base64(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool dec = false, ign = false; long wrap = 76; SbxArg f[1]; int nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "-d") || sbx_eqs(a.p, a.n, "--decode")) dec = true;
        else if (sbx_eqs(a.p, a.n, "-i") || sbx_eqs(a.p, a.n, "--ignore-garbage")) ign = true;
        else if (sbx_eqs(a.p, a.n, "-w") && i + 1 < argc) { if (!t2_num(av[++i], &wrap)) return SBX_UNSUPPORTED; }
        else if (a.n > 2 && a.p[0] == '-' && a.p[1] == 'w') { if (!t2_num(SbxArg{a.p + 2, a.n - 2}, &wrap)) return SBX_UNSUPPORTED; }
        else if (a.n > 7 && sbx_eq(a.p, 7, (const uint8_t *)"--wrap=", 7)) { if (!t2_num(SbxArg{a.p + 7, a.n - 7}, &wrap)) return SBX_UNSUPPORTED; }
        else if (a.n > 1 && a.p[0] == '-') { S->why = "base64 option"; return SBX_UNSUPPORTED; }
        else { if (nf >= 1) { S->why = "base64 operands"; return SBX_UNSUPPORTED; } f[nf++] = a; }
    }
    const uint8_t *d; uint32_t n; int st = 0;
    if (!t2_input(S, io, "base64", f, nf, &d, &n, &st)) return S->unsup ? SBX_UNSUPPORTED : st;
    SbxBuf *o = io->out;
    const char *T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!dec) {
        long col = 0;
        auto put = [&](char c) { if (wrap > 0 && col == wrap) { sb_c(o, '\n'); col = 0; } sb_c(o, c); col++; };
        for (uint32_t i = 0; i < n; i += 3) {
            uint32_t v = (uint32_t)d[i] << 16 | (i + 1 < n ? (uint32_t)d[i + 1] << 8 : 0) | (i + 2 < n ? d[i + 2] : 0);
            put(T[v >> 18]); put(T[(v >> 12) & 63]); put(i + 1 < n ? T[(v >> 6) & 63] : '='); put(i + 2 < n ? T[v & 63] : '=');
        }
        if (n || wrap == 0) { if (n) sb_c(o, '\n'); }
        return 0;
    }
    uint32_t acc = 0; int bits = 0; bool pad = false;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t c = d[i]; int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A'; else if (c >= 'a' && c <= 'z') v = c - 'a' + 26; else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+') v = 62; else if (c == '/') v = 63;
        else if (c == '\n') continue;
        else if (c == '=') { pad = true; continue; }
        else { if (ign) continue; sb_s(io->err, "base64: invalid input\n"); return 1; }
        if (pad) { sb_s(io->err, "base64: invalid input\n"); return 1; }
        acc = acc << 6 | (uint32_t)v; bits += 6;
        if (bits >= 8) { bits -= 8; sb_c(o, (char)((acc >> bits) & 0xFF)); }
    }
    if (bits >= 6) { sb_s(io->err, "base64: invalid input\n"); return 1; }
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_fold(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    long w = 80; bool sp = false; SbxArg f[16]; int nf = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) {
                if (a.p[k] == 's') sp = true;
                else if (a.p[k] == 'b') {}
                else if (a.p[k] == 'w') { SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0}); if (!t2_num(v, &w) || w == 0) return SBX_UNSUPPORTED; k = a.n; }
                else if (a.p[k] >= '0' && a.p[k] <= '9') { if (!t2_num(SbxArg{a.p + k, a.n - k}, &w) || w == 0) return SBX_UNSUPPORTED; k = a.n; }
                else { S->why = "fold option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (nf >= 16) return SBX_UNSUPPORTED;
        f[nf++] = a;
    }
    const uint8_t *d; uint32_t n; int st = 0;
    if (!t2_input(S, io, "fold", f, nf, &d, &n, &st)) return S->unsup ? SBX_UNSUPPORTED : st;
    for (uint32_t k = 0; k < n; k++) if (d[k] == '\t' || d[k] == '\b' || d[k] == '\r' || d[k] >= 0x80) { S->why = "fold of tabs / control / multibyte"; return SBX_UNSUPPORTED; }
    SbxBuf *o = io->out;
    for (uint32_t i = 0; i < n;) {
        uint32_t e = i; while (e < n && d[e] != '\n') e++;
        uint32_t p = i;
        while (e - p > (uint32_t)w) {
            uint32_t cut = p + (uint32_t)w;
            if (sp) { uint32_t b = cut; while (b > p && d[b - 1] != ' ') b--; if (b > p) cut = b; }
            sb_put(o, d + p, cut - p); sb_c(o, '\n'); p = cut;
        }
        sb_put(o, d + p, e - p);
        if (e < n) sb_c(o, '\n');
        i = e + 1;
    }
    return 0;
}

// type [-t] NAME... (bash 5.0): on a GPU-only system the programs are the GPU's (/usr/bin, sbx_sysns.h)
SBX_HD static SBX_NOINLINE int bi_type(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) { S->why = "type (host programs)"; return SBX_UNSUPPORTED; }
    bool t = false; int i = 1;
    for (; i < argc && av[i].n > 1 && av[i].p[0] == '-'; i++) {
        if (sbx_eqs(av[i].p, av[i].n, "-t")) t = true; else { S->why = "type option"; return SBX_UNSUPPORTED; }
    }
    static const char *kw[] = {"if", "then", "else", "elif", "fi", "case", "esac", "for", "select", "while", "until", "do", "done",
        "in", "function", "time", "{", "}", "!", "[[", "]]", "coproc"};
    static const char *bi[] = {"echo", "printf", "cd", "pwd", "true", "false", "test", "[", "export", "unset", "exit", "read", "set",
        "shopt", "let", "wait", "source", ".", "eval", "local", "return", "break", "continue", ":", "type", "command", "declare",
        "typeset", "shift", "exec", "alias", "unalias", "trap", "hash", "builtin", "getopts", "kill", "jobs", "umask", "readonly",
        "mapfile", "readarray", "pushd", "popd", "dirs", "enable", "help", "history", "times", "ulimit", "caller", "compgen", "complete", "fc", "fg", "bg", "disown", "logout", "suspend"};
    int st = 0;
    for (; i < argc; i++) {
        const SbxArg &a = av[i];
        bool isk = false, isb = false;
        for (unsigned k = 0; k < sizeof(kw) / sizeof(kw[0]); k++) if (sbx_eqs(a.p, a.n, kw[k])) isk = true;
        bool isf = false; for (int k = 0; k < S->nfn; k++) if (sbx_eq(S->fn[k].name, S->fn[k].nlen, a.p, a.n)) isf = true;
        if (isf) { if (!t) { S->why = "type of a function (body listing)"; return SBX_UNSUPPORTED; } sb_s(io->out, "function\n"); continue; }
        for (unsigned k = 0; k < sizeof(bi) / sizeof(bi[0]); k++) if (sbx_eqs(a.p, a.n, bi[k])) isb = true;
        if (isk) { if (t) sb_s(io->out, "keyword\n"); else { sb_put(io->out, a.p, a.n); sb_s(io->out, " is a shell keyword\n"); } continue; }
        if (isb) { if (t) sb_s(io->out, "builtin\n"); else { sb_put(io->out, a.p, a.n); sb_s(io->out, " is a shell builtin\n"); } continue; }
        bool prog = false;
        for (unsigned k = 0; sbx_sys_prog_name(k); k++) if (sbx_eqs(a.p, a.n, sbx_sys_prog_name(k))) prog = true;
        if (prog) { if (t) sb_s(io->out, "file\n"); else { sb_put(io->out, a.p, a.n); sb_s(io->out, " is /usr/bin/"); sb_put(io->out, a.p, a.n); sb_c(io->out, '\n'); } continue; }
        bool slash = false; for (uint32_t k = 0; k < a.n; k++) if (a.p[k] == '/') slash = true;
        if (slash) { S->why = "type of a path"; return SBX_UNSUPPORTED; }
        if (!t) { sh_errpfx(S, io->err); sb_s(io->err, "type: "); sb_put(io->err, a.p, a.n); sb_s(io->err, ": not found\n"); }
        st = 1;
    }
    return st;
}

// seq [-s SEP] [-w] [-f FMT] with integer arguments (other forms: sh_run_argv's seq)
SBX_HD static SBX_NOINLINE int bi_seq2(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const uint8_t *sep = (const uint8_t *)"\n"; uint32_t nsep = 1; bool wid = false; bool any = false;
    long v[3]; int nv = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "-s") && i + 1 < argc) { sep = av[i + 1].p; nsep = av[i + 1].n; i++; any = true; continue; }
        if (a.n > 2 && a.p[0] == '-' && a.p[1] == 's') { sep = a.p + 2; nsep = a.n - 2; any = true; continue; }
        if (sbx_eqs(a.p, a.n, "-w")) { wid = true; any = true; continue; }
        if (nv >= 3 || !sh_num(a, &v[nv])) return SBX_T2_NONE;
        nv++;
    }
    if (!any || !nv) return SBX_T2_NONE;
    long first = 1, inc = 1, last;
    if (nv == 1) last = v[0]; else if (nv == 2) { first = v[0]; last = v[1]; } else { first = v[0]; inc = v[1]; last = v[2]; }
    if (inc == 0) return SBX_T2_NONE;
    for (uint32_t k = 0; k < nsep; k++) if (sep[k] == '\\') { S->why = "seq -s escapes"; return SBX_UNSUPPORTED; }
    int w = 0;
    if (wid) { uint8_t t[24]; uint32_t m; sh_utoa(first, t, &m); w = (int)m; sh_utoa(last, t, &m); if ((int)m > w) w = (int)m; if (first < 0 || last < 0) { S->why = "seq -w negative"; return SBX_UNSUPPORTED; } }
    bool started = false; long cnt = 0;
    for (long x = first; inc > 0 ? x <= last : x >= last; x += inc) {
        if (++cnt > 10000000) { S->why = "seq too long"; return SBX_UNSUPPORTED; }
        if (started) sb_put(io->out, sep, nsep);
        if (w) sb_upad(io->out, (uint64_t)x, w, '0'); else sb_i(io->out, x);
        started = true;
    }
    if (started) sb_c(io->out, '\n');
    return 0;
}

// Writes into the read-only system namespace (/usr, /bin): "Permission denied", as for an unprivileged user.
// Returns SBX_T2_NONE unless every operand of the write is there.
SBX_HD static SBX_NOINLINE int t2_sysns_write(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const SbxArg &c = av[0];
    auto is = [&](const char *s) { return sbx_eqs(c.p, c.n, s); };
    if (!(is("touch") || is("rm") || is("mkdir") || is("cp") || is("mv") || is("chmod") || is("rmdir"))) return SBX_T2_NONE;
    if (!S->C->V->sealed) return SBX_T2_NONE;
    int ops[64], no = 0;
    for (int i = 1; i < argc; i++) { if (av[i].n > 1 && av[i].p[0] == '-') continue; if (no < 64) ops[no++] = i; }
    if (!no) return SBX_T2_NONE;
    auto sealed = [&](const SbxArg &a) -> bool {
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
        return r > 0 && SBX_SEALED(rel[0]);
    };
    if (is("cp") || is("mv")) {
        if (no != 2 || !sealed(av[ops[1]]) || sealed(av[ops[0]])) return SBX_T2_NONE;
        const SbxArg &src = av[ops[0]], &dst = av[ops[1]];
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, dst.p, dst.n, rel);
        int ix = sbx_vfs_lookup(S->C->V, rel, (uint32_t)r);
        bool isdir = ix >= 0 && (S->C->V->ino[ix].flags & SBX_I_DIR);
        uint32_t b = src.n; while (b > 0 && src.p[b - 1] != '/') b--;
        sb_s(io->err, is("cp") ? "cp: cannot create regular file '" : "mv: cannot move ");
        if (is("mv")) { sb_quote_any(io->err, src.p, src.n, true); sb_s(io->err, " to '"); }
        sb_put(io->err, dst.p, dst.n);
        if (isdir) { if (dst.n && dst.p[dst.n - 1] != '/') sb_c(io->err, '/'); sb_put(io->err, src.p + b, src.n - b); }
        sb_s(io->err, "': Permission denied\n");
        return 1;
    }
    for (int k = 0; k < no; k++) if (!sealed(av[ops[k]])) return SBX_T2_NONE;
    if (is("chmod")) {
        if (no < 2) return SBX_T2_NONE;
        for (int k = 1; k < no; k++) { sb_s(io->err, "chmod: changing permissions of "); sb_quote_any(io->err, av[ops[k]].p, av[ops[k]].n, true); sb_s(io->err, ": Operation not permitted\n"); }
        return 1;
    }
    for (int k = 0; k < no; k++) {
        const SbxArg &a = av[ops[k]];
        if (is("touch")) { sb_s(io->err, "touch: cannot touch "); sb_quote_any(io->err, a.p, a.n, true); }
        else if (is("rm") || is("rmdir")) { sb_s(io->err, is("rm") ? "rm: cannot remove " : "rmdir: failed to remove "); sb_quote_any(io->err, a.p, a.n, true); }
        else { sb_s(io->err, "mkdir: cannot create directory \xe2\x80\x98"); sb_put(io->err, a.p, a.n); sb_s(io->err, "\xe2\x80\x99"); }
        sb_s(io->err, ": Permission denied\n");
    }
    return 1;
}

SBX_HD static SBX_NOINLINE int bi_find(SbxSh *S, int argc, SbxArg *av, SbxIO *io);   // sbx_sh_exec.h
SBX_HD static SBX_NOINLINE int bi_ls(SbxSh *S, int argc, SbxArg *av, SbxIO *io);     // sbx_sh.h

// The GPU-only system's root directory: these top-level entries exist (in order); /bin is /usr/bin.
SBX_HD static inline bool t2_isroot(const SbxArg &a) {
    if (!a.n) return false;
    for (uint32_t k = 0; k < a.n; k++) if (a.p[k] != '/') return false;
    return true;
}
SBX_HD static SBX_NOINLINE int t2_root_dirs(SbxSh *S, SbxArg *out) {
    static const char *cand[] = {"/skills", "/tmp", "/usr", "/workspace"};
    int n = 0;
    for (unsigned k = 0; k < 4; k++) {
        SbxArg a{(const uint8_t *)cand[k], sbx_strlen(cand[k])};
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm((const uint8_t *)"", 0, a.p, a.n, rel);
        if (r == 0 || (r > 0 && sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) >= 0)) out[n++] = a;
    }
    return n;
}
// find / ... on a GPU-only system: the roots below / (depths shifted by one). SBX_T2_NONE: not this form.
SBX_HD static SBX_NOINLINE int t2_find_root(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) return SBX_T2_NONE;
    int k = 1; bool any = false;
    while (k < argc && !(av[k].n && (av[k].p[0] == '-' || av[k].p[0] == '(' || av[k].p[0] == '!'))) { if (t2_isroot(av[k])) any = true; k++; }
    if (!any) return SBX_T2_NONE;
    if (k != 2) { S->why = "find / with other roots"; return SBX_UNSUPPORTED; }
    // the root itself would be tested too: only expressions that cannot match "/" (a -name / -iname / -path test
    // or -type f) are taken
    bool safe = false;
    for (int q = k; q < argc; q++) {
        const SbxArg &e = av[q];
        if (sbx_eqs(e.p, e.n, "-o") || sbx_eqs(e.p, e.n, "-or") || sbx_eqs(e.p, e.n, "!") || sbx_eqs(e.p, e.n, "-not")) {
            // alternatives: every one must exclude the root; require a -name / -path test after each -o
        }
    }
    {
        // every alternative (split at -o) needs a -name/-iname/-path/-type f primary; no negation, no -maxdepth 0
        bool alt_ok = false; safe = true;
        for (int q = k; q <= argc; q++) {
            if (q == argc || sbx_eqs(av[q].p, av[q].n, "-o") || sbx_eqs(av[q].p, av[q].n, "-or")) { if (!alt_ok) safe = false; alt_ok = false; continue; }
            const SbxArg &e = av[q];
            if (sbx_eqs(e.p, e.n, "(") || sbx_eqs(e.p, e.n, ")")) { safe = false; break; }
            if (sbx_eqs(e.p, e.n, "!") || sbx_eqs(e.p, e.n, "-not")) {     // a negated test cannot exclude the root: skip it
                if (q + 1 < argc && av[q + 1].n && av[q + 1].p[0] == '-' && q + 2 < argc && !(av[q + 2].n && av[q + 2].p[0] == '-')) q += 2;
                else q += 1;
                continue;
            }
            if ((sbx_eqs(e.p, e.n, "-name") || sbx_eqs(e.p, e.n, "-iname") || sbx_eqs(e.p, e.n, "-path") || sbx_eqs(e.p, e.n, "-wholename")) && q + 1 < argc) {
                bool slash = false; for (uint32_t z = 0; z < av[q + 1].n; z++) if (av[q + 1].p[z] == '/' || av[q + 1].p[z] == '*') slash = slash || av[q + 1].p[z] == '/';
                bool star_only = true; for (uint32_t z = 0; z < av[q + 1].n; z++) if (av[q + 1].p[z] != '*') star_only = false;
                if (!slash && !star_only) alt_ok = true;
                q++; continue;
            }
            if (sbx_eqs(e.p, e.n, "-type") && q + 1 < argc && sbx_eqs(av[q + 1].p, av[q + 1].n, "f")) { alt_ok = true; q++; continue; }
        }
    }
    if (!safe && !S->gpu_only) { S->why = "find / with an expression that may match /"; return SBX_UNSUPPORTED; }
    SbxArg roots[4]; int nr = t2_root_dirs(S, roots);
    SbxArg *a2 = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (argc + 8));
    uint8_t *num = (uint8_t *)sbx_alloc(S->C->A, 64);
    if (!a2 || !num) return SBX_UNSUPPORTED;
    int n2 = 0; a2[n2++] = av[0];
    for (int q = 0; q < nr; q++) a2[n2++] = roots[q];
    uint32_t nu = 0;
    for (int q = k; q < argc; q++) {
        a2[n2++] = av[q];
        if ((sbx_eqs(av[q].p, av[q].n, "-maxdepth") || sbx_eqs(av[q].p, av[q].n, "-mindepth")) && q + 1 < argc) {
            long d; if (!sh_num(av[q + 1], &d) || d < 1) { S->why = "find / -maxdepth 0"; return SBX_UNSUPPORTED; }
            uint32_t m; sh_utoa(d - 1, num + nu, &m); a2[n2++] = SbxArg{num + nu, m}; nu += m + 1; q++;
        }
    }
    return bi_find(S, n2, a2, io);
}
// ls of paths outside the system's directories on a GPU-only system: they do not exist. `ls /`: the root's entries.
SBX_HD static SBX_NOINLINE int t2_ls_outside(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) return SBX_T2_NONE;
    int nout = 0, nops = 0, nroot = 0; bool lng = false;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') { for (uint32_t k = 1; k < a.n; k++) if (a.p[k] == 'l' || a.p[k] == 'R' || a.p[k] == 'd' || a.p[k] == 'a' || a.p[k] == 'A' || a.p[k] == 'F' || a.p[k] == 't' || a.p[k] == 'r') lng = true; continue; }
        nops++;
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        if (t2_isroot(a)) nroot++;
        else if (sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel) < 0) nout++;
    }
    if (!nout && !nroot) return SBX_T2_NONE;
    if (nroot) {
        if (nops != 1 || lng) { S->why = "ls / with other operands or options"; return SBX_UNSUPPORTED; }
        SbxArg r[4]; int n = t2_root_dirs(S, r);
        sb_s(io->out, "bin\n");
        for (int k = 0; k < n; k++) { sb_put(io->out, r[k].p + 1, r[k].n - 1); sb_c(io->out, '\n'); }
        return 0;
    }
    if (nout != nops) { S->why = "ls of outside and workspace paths"; return SBX_UNSUPPORTED; }
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') continue;
        sb_s(io->err, "ls: cannot access "); sb_quote_any(io->err, a.p, a.n, true); sb_s(io->err, ": No such file or directory\n");
    }
    return 2;
}

// --version texts of the jail's programs for the tools of this header (captured from the jail)
SBX_HD static inline const char *t2_version_text(const SbxArg &c) {
    static const SbxVersion t2v[] = {
    {"base64", "base64 (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Simon Josefsson.\n"},
    {"comm", "comm (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Richard M. Stallman and David MacKenzie.\n"},
    {"file", "file-5.38\nmagic file from /etc/magic:/usr/share/misc/magic\n"},
    {"fold", "fold (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by David MacKenzie.\n"},
    {"gunzip", "gunzip (gzip) 1.10\nCopyright (C) 2007, 2011-2018 Free Software Foundation, Inc.\nThis is free software.  You may redistribute copies of it under the terms of\nthe GNU General Public License <https://www.gnu.org/licenses/gpl.html>.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Paul Eggert.\n"},
    {"gzip", "gzip 1.10\nCopyright (C) 2018 Free Software Foundation, Inc.\nCopyright (C) 1993 Jean-loup Gailly.\nThis is free software.  You may redistribute copies of it under the terms of\nthe GNU General Public License <https://www.gnu.org/licenses/gpl.html>.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Jean-loup Gailly.\n"},
    {"paste", "paste (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by David M. Ihnat and David MacKenzie.\n"},
    {"rev", "rev from util-linux 2.34\n"},
    {"stat", "stat (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Michael Meskes.\n"},
    {"tac", "tac (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Jay Lepreau and David MacKenzie.\n"},
    {"tar", "tar (GNU tar) 1.30\nCopyright (C) 2017 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by John Gilmore and Jay Fenlason.\n"},
    {"timeout", "timeout (GNU coreutils) 8.30\nCopyright (C) 2018 Free Software Foundation, Inc.\nLicense GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.\nThis is free software: you are free to change and redistribute it.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Padraig Brady.\n"},
    {"zcat", "zcat (gzip) 1.10\nCopyright (C) 2007, 2011-2018 Free Software Foundation, Inc.\nThis is free software.  You may redistribute copies of it under the terms of\nthe GNU General Public License <https://www.gnu.org/licenses/gpl.html>.\nThere is NO WARRANTY, to the extent permitted by law.\n\nWritten by Paul Eggert.\n"},
    };
    for (unsigned k = 0; k < sizeof(t2v) / sizeof(t2v[0]); k++) if (sbx_eqs(c.p, c.n, t2v[k].prog)) return t2v[k].text;
    return 0;
}

// ------------------------------------------------------------------ bc (integers, scale 0) / id
struct T2Bc { const uint8_t *s; uint32_t n, i; bool bad; int64_t var[26]; bool set[26]; };
SBX_HD static inline void bc_ws(T2Bc *B) { while (B->i < B->n && (B->s[B->i] == ' ' || B->s[B->i] == '\t')) B->i++; }
SBX_HD static inline bool bc_mul_ok(int64_t a, int64_t b, int64_t *r) {
    const int64_t L = 4000000000000000000ll;      // |values| stay below 4e18: products checked by division
    if (a != 0 && (b > L / (a < 0 ? -a : a) || b < -L / (a < 0 ? -a : a))) return false;
    *r = a * b; return *r <= L && *r >= -L;
}
SBX_HD static inline bool bc_add_ok(int64_t a, int64_t b, int64_t *r) { *r = a + b; return *r <= 4000000000000000000ll && *r >= -4000000000000000000ll; }
// iterative precedence climbing would need a stack; bc lines are short: bounded recursion (depth <= 16)
SBX_HD static SBX_NOINLINE int64_t bc_expr(T2Bc *B, int minp, int depth);
SBX_HD static SBX_NOINLINE int64_t bc_atom(T2Bc *B, int depth) {
    bc_ws(B);
    if (depth > 16 || B->i >= B->n) { B->bad = true; return 0; }
    uint8_t c = B->s[B->i];
    if (c == '(') { B->i++; int64_t v = bc_expr(B, 0, depth + 1); bc_ws(B); if (B->i >= B->n || B->s[B->i] != ')') B->bad = true; else B->i++; return v; }
    if (c == '-') { B->i++; return -bc_expr(B, 3, depth + 1); }
    if (c >= '0' && c <= '9') {
        int64_t v = 0;
        while (B->i < B->n && B->s[B->i] >= '0' && B->s[B->i] <= '9') { if (!bc_mul_ok(v, 10, &v) || !bc_add_ok(v, (int64_t)(B->s[B->i] - '0'), &v)) { B->bad = true; return 0; } B->i++; }
        if (B->i < B->n && B->s[B->i] == '.') B->bad = true;
        return v;
    }
    if (c >= 'a' && c <= 'z' && !(B->i + 1 < B->n && B->s[B->i + 1] >= 'a' && B->s[B->i + 1] <= 'z')) { B->i++; return B->set[c - 'a'] ? B->var[c - 'a'] : 0; }
    B->bad = true; return 0;
}
SBX_HD static SBX_NOINLINE int64_t bc_expr(T2Bc *B, int minp, int depth) {
    int64_t a = bc_atom(B, depth);
    for (;;) {
        if (B->bad) return 0;
        bc_ws(B);
        if (B->i >= B->n) return a;
        uint8_t c = B->s[B->i]; int p = c == '+' || c == '-' ? 1 : c == '*' || c == '/' || c == '%' ? 2 : c == '^' ? 4 : 0;
        if (!p || p < minp) return a;
        B->i++;
        int64_t b = bc_expr(B, p == 4 ? 4 : p + 1, depth + 1);
        if (B->bad) return 0;
        int64_t r;
        if (c == '+') { if (!bc_add_ok(a, b, &r)) B->bad = true; a = r; }
        else if (c == '-') { if (!bc_add_ok(a, -b, &r)) B->bad = true; a = r; }
        else if (c == '*') { if (!bc_mul_ok(a, b, &r)) B->bad = true; a = r; }
        else if (c == '/' || c == '%') { if (b == 0) { B->bad = true; return 0; } a = c == '/' ? a / b : a % b; }
        else { if (b < 0) { B->bad = true; return 0; } int64_t x = 1; for (int64_t k = 0; k < b && !B->bad; k++) if (!bc_mul_ok(x, a, &x)) B->bad = true; a = x; }
    }
}
SBX_HD static SBX_NOINLINE int bi_bc(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    SbxArg f[8]; int nf = 0;
    for (int i = 1; i < argc; i++) { if (av[i].n > 1 && av[i].p[0] == '-' && !sbx_eqs(av[i].p, av[i].n, "-q")) { S->why = "bc option"; return SBX_UNSUPPORTED; } if (av[i].p[0] != '-') { if (nf >= 8) return SBX_UNSUPPORTED; f[nf++] = av[i]; } }
    if (nf) { S->why = "bc files"; return SBX_UNSUPPORTED; }
    io->took = 1;
    T2Bc *B = (T2Bc *)sbx_alloc(S->C->A, sizeof(T2Bc));
    if (!B) return SBX_UNSUPPORTED;
    for (int k = 0; k < 26; k++) { B->set[k] = false; B->var[k] = 0; }
    const uint8_t *d = io->in; uint32_t n = io->nin;
    for (uint32_t i = 0; i < n;) {
        uint32_t e = i; while (e < n && d[e] != '\n' && d[e] != ';') e++;
        B->s = d + i; B->n = e - i; B->i = 0; B->bad = false;
        bc_ws(B);
        if (B->i < B->n && B->s[B->i] != '#') {
            int var = -1;
            if (B->i + 1 < B->n && B->s[B->i] >= 'a' && B->s[B->i] <= 'z') {
                uint32_t q = B->i + 1; while (q < B->n && (B->s[q] == ' ' || B->s[q] == '\t')) q++;
                if (q < B->n && B->s[q] == '=' && !(q + 1 < B->n && B->s[q + 1] == '=')) { var = B->s[B->i] - 'a'; B->i = q + 1; }
            }
            if (B->i + 5 <= B->n && sbx_eq(B->s + B->i, 5, (const uint8_t *)"scale", 5)) { S->why = "bc scale"; return SBX_UNSUPPORTED; }
            if (B->i + 4 <= B->n && (sbx_eq(B->s + B->i, 4, (const uint8_t *)"quit", 4))) return 0;
            int64_t v = bc_expr(B, 0, 0);
            bc_ws(B);
            if (B->bad || B->i != B->n) { S->why = "bc: expression outside the integer subset"; return SBX_UNSUPPORTED; }
            if (var >= 0) { B->var[var] = v; B->set[var] = true; }
            else { sb_i(io->out, v); sb_c(io->out, '\n'); }
        }
        i = e + 1;
    }
    return 0;
}
SBX_HD static SBX_NOINLINE int bi_id(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) { S->why = "id (host groups)"; return SBX_UNSUPPORTED; }
    bool u = false, g = false, G = false, nm = false;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n < 2 || a.p[0] != '-') { S->why = "id USER"; return SBX_UNSUPPORTED; }
        for (uint32_t k = 1; k < a.n; k++) { uint8_t c = a.p[k]; if (c == 'u') u = true; else if (c == 'g') g = true; else if (c == 'G') G = true; else if (c == 'n') nm = true; else { S->why = "id option"; return SBX_UNSUPPORTED; } }
    }
    if (!u && !g && !G) { if (nm) { sb_s(io->err, "id: cannot print only names or real IDs in default format\n"); return 1; } sb_s(io->out, "uid=1000(agent) gid=1000(agent) groups=1000(agent)\n"); return 0; }
    sb_s(io->out, nm ? "agent\n" : "1000\n");
    return 0;
}

// ------------------------------------------------------------------ du (tmpfs accounting: 4 KiB blocks, directories 0)
SBX_HD static void t2_du_human(SbxBuf *o, uint64_t kib) {
    if (kib == 0) { sb_c(o, '0'); return; }
    const char *u = "KMGT"; int ui = 0; uint64_t num = kib, den = 1;      // value = num / den in unit u[ui]
    while (num >= 1024 * den && ui < 3) { den *= 1024; ui++; }
    if (num < 10 * den) {                                                // one decimal, rounded up
        uint64_t t = (num * 10 + den - 1) / den;
        if (t >= 100) { sb_u(o, (t + 9) / 10); }
        else { sb_u(o, t / 10); sb_c(o, '.'); sb_u(o, t % 10); }
    } else sb_u(o, (num + den - 1) / den);
    sb_c(o, u[ui]);
}
SBX_HD static SBX_NOINLINE int bi_du(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool sum = false, human = false, all = false, total = false; long maxd = -1;
    SbxArg *ops = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 64); int no = 0;
    if (!ops) return SBX_UNSUPPORTED;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            if (a.n > 12 && sbx_eq(a.p, 12, (const uint8_t *)"--max-depth=", 12)) { if (!sh_num(SbxArg{a.p + 12, a.n - 12}, &maxd) || maxd < 0) return SBX_UNSUPPORTED; continue; }
            if (sbx_eqs(a.p, a.n, "--summarize")) { sum = true; continue; }
            if (sbx_eqs(a.p, a.n, "--human-readable")) { human = true; continue; }
            if (sbx_eqs(a.p, a.n, "--total")) { total = true; continue; }
            if (a.p[1] == '-') { S->why = "du option"; return SBX_UNSUPPORTED; }
            for (uint32_t k = 1; k < a.n; k++) {
                uint8_t c = a.p[k];
                if (c == 's') sum = true; else if (c == 'h') human = true; else if (c == 'a') all = true; else if (c == 'c') total = true;
                else if (c == 'k') human = false;
                else if (c == 'd') { SbxArg v = k + 1 < a.n ? SbxArg{a.p + k + 1, a.n - k - 1} : (i + 1 < argc ? av[++i] : SbxArg{0, 0}); if (!sh_num(v, &maxd) || maxd < 0) return SBX_UNSUPPORTED; k = a.n; }
                else { S->why = "du option"; return SBX_UNSUPPORTED; }
            }
            continue;
        }
        if (no >= 64) return SBX_UNSUPPORTED;
        ops[no++] = a;
    }
    if (sum) maxd = 0;
    if (!no) ops[no++] = SbxArg{(const uint8_t *)".", 1};
    SbxVfs *V = S->C->V;
    int st = 0; uint64_t grand = 0;
    auto line = [&](uint64_t kib, const uint8_t *p, uint32_t n) {
        if (human) t2_du_human(io->out, kib); else sb_u(io->out, kib);
        sb_c(io->out, '\t'); sb_put(io->out, p, n); sb_c(io->out, '\n');
    };
    auto fkib = [&](int idx) -> uint64_t { const SbxInode &I = V->ino[idx]; return (I.flags & SBX_I_DIR) ? 0 : ((uint64_t)I.size + 4095) / 4096 * 4; };
    for (int q = 0; q < no; q++) {
        const SbxArg &a = ops[q];
        uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
        int r = sbx_path_norm(S->cwd, S->ncwd, a.p, a.n, rel);
        if (r < 0 && !S->gpu_only) { S->why = "du outside the workspace"; return SBX_UNSUPPORTED; }
        int idx = r < 0 ? -1 : r == 0 ? -2 : sbx_vfs_lookup(V, rel, (uint32_t)r);
        if (idx == -1) { sb_s(io->err, "du: cannot access "); sb_quote_any(io->err, a.p, a.n, true); sb_s(io->err, ": No such file or directory\n"); st = 1; continue; }
        if (idx >= 0 && !(V->ino[idx].flags & SBX_I_DIR)) { uint64_t k = fkib(idx); line(k, a.p, a.n); grand += k; continue; }
        // a directory: post-order over subdirectories (and files with -a) up to maxd below it
        uint64_t tot = 0; int listed = 0;
        for (uint32_t k = 0; k < V->n_ino; k++) if (sbx_vfs_under(V, (int)k, rel, (uint32_t)r, false)) tot += fkib((int)k);
        for (uint32_t k = 0; k < V->n_ino && maxd != 0; k++) {
            if (!sbx_vfs_under(V, (int)k, rel, (uint32_t)r, false)) continue;
            const SbxInode &I = V->ino[k];
            if (!(I.flags & SBX_I_DIR) && !all) continue;
            uint32_t depth = 1; for (uint32_t z = r ? r + 1 : 0; z < I.path_len; z++) if (V->paths[I.path_off + z] == '/') depth++;
            if (maxd >= 0 && (long)depth > maxd) continue;
            listed++;
        }
        if (listed > 0 && !S->gpu_only) { S->why = "du listing (directory order of the host)"; return SBX_UNSUPPORTED; }
        if (listed > 0) {
            // GPU-only: children in path order, each directory after its contents
            int *ix = (int *)sbx_alloc(S->C->A, 4ull * (V->n_ino + 1)); int m = 0;
            if (!ix) return SBX_UNSUPPORTED;
            for (uint32_t k = 0; k < V->n_ino; k++) {
                if (!sbx_vfs_under(V, (int)k, rel, (uint32_t)r, false)) continue;
                const SbxInode &I = V->ino[k];
                if (!(I.flags & SBX_I_DIR) && !all) continue;
                uint32_t depth = 1; for (uint32_t z = r ? r + 1 : 0; z < I.path_len; z++) if (V->paths[I.path_off + z] == '/') depth++;
                if (maxd >= 0 && (long)depth > maxd) continue;
                ix[m++] = (int)k;
            }
            sbx_sort(ix, m, [&](int x, int y) {      // post-order: a deeper path under y sorts before y
                const SbxInode &X = V->ino[x], &Y = V->ino[y];
                const uint8_t *px = V->paths + X.path_off, *py = V->paths + Y.path_off;
                if (X.path_len > Y.path_len && px[Y.path_len] == '/' && sbx_eq(px, Y.path_len, py, Y.path_len)) return true;
                if (Y.path_len > X.path_len && py[X.path_len] == '/' && sbx_eq(py, X.path_len, px, X.path_len)) return false;
                return sbx_cmp(px, X.path_len, py, Y.path_len) < 0;
            });
            for (int z = 0; z < m; z++) {
                const SbxInode &I = V->ino[ix[z]];
                uint64_t k = 0;
                if (I.flags & SBX_I_DIR) { for (uint32_t w = 0; w < V->n_ino; w++) if (sbx_vfs_under(V, (int)w, V->paths + I.path_off, I.path_len, false)) k += fkib((int)w); }
                else k = fkib(ix[z]);
                uint8_t *disp = sbx_tmp(S->C->A, SBX_PATH_MAX + 64); uint32_t nd = 0;
                for (uint32_t w = 0; w < a.n && nd < SBX_PATH_MAX; w++) disp[nd++] = a.p[w];
                if (!(nd && disp[nd - 1] == '/')) disp[nd++] = '/';
                for (uint32_t w = r ? r + 1 : 0; w < I.path_len && nd < SBX_PATH_MAX + 60; w++) disp[nd++] = V->paths[I.path_off + w];
                line(k, disp, nd);
            }
        }
        line(tot, a.p, a.n); grand += tot;
    }
    if (total) line(grand, (const uint8_t *)"total", 5);
    return st;
}

#include "sbx_diff.h"   // diff (GNU diff 3.7 analysis and formats)

// ------------------------------------------------------------------ cmp
SBX_HD static SBX_NOINLINE int bi_cmp(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    bool silent = false; long lim = -1; SbxArg ops[2]; int no = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            if (sbx_eqs(a.p, a.n, "-s") || sbx_eqs(a.p, a.n, "--silent") || sbx_eqs(a.p, a.n, "--quiet")) { silent = true; continue; }
            if (sbx_eqs(a.p, a.n, "-n") && i + 1 < argc) { if (!sh_num(av[++i], &lim) || lim < 0) return SBX_UNSUPPORTED; continue; }
            S->why = "cmp option"; return SBX_UNSUPPORTED;
        }
        if (no >= 2) { S->why = "cmp skip operands"; return SBX_UNSUPPORTED; }
        ops[no++] = a;
    }
    if (no < 2) { S->why = "cmp with one operand"; return SBX_UNSUPPORTED; }
    const uint8_t *d[2]; uint32_t n[2];
    for (int f = 0; f < 2; f++) {
        if (sbx_eqs(ops[f].p, ops[f].n, "-")) { d[f] = io->in; n[f] = io->nin; io->took = 1; continue; }
        uint8_t eb0[8]; SbxBuf eb{eb0, 0, 0, 0}; SbxIO eio = *io; eio.err = &eb;
        if (!sh_readfile(S, &eio, "cmp", ops[f], &d[f], &n[f])) {
            if (S->unsup) return SBX_UNSUPPORTED;
            if (!silent) { sb_s(io->err, "cmp: "); sb_put(io->err, ops[f].p, ops[f].n); sb_s(io->err, ": No such file or directory\n"); }
            return 2;
        }
    }
    uint64_t m = n[0] < n[1] ? n[0] : n[1];
    if (lim >= 0 && (uint64_t)lim < m) m = (uint64_t)lim;
    uint64_t lines = 1;
    for (uint64_t k = 0; k < m; k++) {
        if (d[0][k] != d[1][k]) {
            if (!silent) { sb_put(io->out, ops[0].p, ops[0].n); sb_c(io->out, ' '); sb_put(io->out, ops[1].p, ops[1].n); sb_s(io->out, " differ: byte "); sb_u(io->out, k + 1); sb_s(io->out, ", line "); sb_u(io->out, lines); sb_c(io->out, '\n'); }
            return 1;
        }
        if (d[0][k] == '\n') lines++;
    }
    if ((lim >= 0 && (uint64_t)lim <= m) || n[0] == n[1]) return 0;
    int s0 = n[0] < n[1] ? 0 : 1;            // the shorter one ended
    if (!silent) {
        sb_s(io->err, "cmp: EOF on "); sb_put(io->err, ops[s0].p, ops[s0].n);
        if (n[s0] == 0) sb_s(io->err, " which is empty\n");
        else { uint64_t nl = 0; for (uint64_t k = 0; k < n[s0]; k++) if (d[s0][k] == '\n') nl++; sb_s(io->err, " after byte "); sb_u(io->err, n[s0]);
               if (d[s0][n[s0] - 1] == '\n') { sb_s(io->err, ", line "); sb_u(io->err, nl); } else { sb_s(io->err, ", in line "); sb_u(io->err, nl + 1); }
               sb_c(io->err, '\n'); }
    }
    return 1;
}

// GPU-only OS utilities: free, df, ln (operate on the agent's VRAM VFS)
SBX_HD static SBX_NOINLINE int bi_free(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) { S->why = "not a GPU builtin"; S->why_arg = av[0]; return SBX_UNSUPPORTED; }
    uint64_t div = 1024; bool human = false;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (sbx_eqs(a.p, a.n, "-b")) div = 1;
        else if (sbx_eqs(a.p, a.n, "-k")) div = 1024;
        else if (sbx_eqs(a.p, a.n, "-m")) div = 1024ull * 1024ull;
        else if (sbx_eqs(a.p, a.n, "-g")) div = 1024ull * 1024ull * 1024ull;
        else if (sbx_eqs(a.p, a.n, "-h")) { div = 1024ull * 1024ull; human = true; }
    }
    const SbxVfs *V = S->C->V;
    uint64_t tot = V->data_cap, used = V->data_live, avail = tot > used ? tot - used : 0;
    sb_s(io->out, "              total        used        free      shared  buff/cache   available\n");
    sb_s(io->out, "Mem:          ");
    sb_u(io->out, tot / div); if (human) sb_c(io->out, 'M'); sb_s(io->out, "       ");
    sb_u(io->out, used / div); if (human) sb_c(io->out, 'M'); sb_s(io->out, "       ");
    sb_u(io->out, avail / div); if (human) sb_c(io->out, 'M'); sb_s(io->out, "           0           0       ");
    sb_u(io->out, avail / div); if (human) sb_c(io->out, 'M'); sb_c(io->out, '\n');
    sb_s(io->out, "Swap:             0           0           0\n");
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_df(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) { S->why = "not a GPU builtin"; S->why_arg = av[0]; return SBX_UNSUPPORTED; }
    bool human = false;
    SbxArg mnt{(const uint8_t *)"/workspace", 10};
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) if (a.p[k] == 'h') human = true;
        } else {
            mnt = a;
        }
    }
    const SbxVfs *V = S->C->V;
    uint64_t tot = V->data_cap, used = V->data_live, avail = tot > used ? tot - used : 0;
    uint64_t pct = tot ? (used * 100ull + tot - 1) / tot : 0;
    sb_s(io->out, human ? "Filesystem      Size  Used Avail Use% Mounted on\n"
                        : "Filesystem     1K-blocks  Used Available Use% Mounted on\n");
    sb_s(io->out, "gcpu-vram       ");
    if (human) {
        sb_u(io->out, tot >> 20); sb_s(io->out, "M  ");
        sb_u(io->out, used >> 20); sb_s(io->out, "M  ");
        sb_u(io->out, avail >> 20); sb_s(io->out, "M  ");
    } else {
        sb_u(io->out, tot >> 10); sb_s(io->out, "  ");
        sb_u(io->out, used >> 10); sb_s(io->out, "  ");
        sb_u(io->out, avail >> 10); sb_s(io->out, "  ");
    }
    sb_u(io->out, pct); sb_s(io->out, "% "); sb_put(io->out, mnt.p, mnt.n); sb_c(io->out, '\n');
    return 0;
}

SBX_HD static SBX_NOINLINE int bi_ln(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    if (!S->gpu_only) { S->why = "not a GPU builtin: ln"; S->why_arg = av[0]; return SBX_UNSUPPORTED; }
    bool force = false; int ops[64], nops = 0;
    for (int i = 1; i < argc; i++) {
        const SbxArg &a = av[i];
        if (a.n > 1 && a.p[0] == '-') {
            for (uint32_t k = 1; k < a.n; k++) {
                if (a.p[k] == 'f') force = true;
                else if (a.p[k] == 's' || a.p[k] == 'n' || a.p[k] == 'T' || a.p[k] == 'v') {}
                else { S->why = "ln option"; return SBX_UNSUPPORTED; }
            }
        } else if (nops < 64) ops[nops++] = i;
    }
    if (nops < 2) { sb_s(io->err, "ln: missing file operand\n"); return 1; }
    SbxVfs *V = S->C->V;
    uint8_t *trel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    uint8_t *lrel = sbx_tmp(S->C->A, SBX_PATH_MAX);
    int lr = sbx_path_norm(S->cwd, S->ncwd, av[ops[nops - 1]].p, av[ops[nops - 1]].n, lrel);
    if (lr < 0) { sb_s(io->err, "ln: invalid destination\n"); return 1; }
    int lidx = lr == 0 ? -2 : sbx_vfs_lookup(V, lrel, (uint32_t)lr);
    bool ldir = (lidx == -2) || (lidx >= 0 && (V->ino[lidx].flags & SBX_I_DIR));
    if (nops > 2 && !ldir) { sb_s(io->err, "ln: target is not a directory\n"); return 1; }
    int st = 0;
    for (int k = 0; k < nops - 1; k++) {
        const SbxArg &src = av[ops[k]];
        // Resolve relative target against link's directory (symlink) or cwd (hard link)
        int tr = sbx_path_norm(S->cwd, S->ncwd, src.p, src.n, trel);
        int sidx = tr > 0 ? sbx_vfs_lookup(V, trel, (uint32_t)tr) : -1;
        uint8_t *dst = sbx_tmp(S->C->A, SBX_PATH_MAX);
        uint32_t dn = 0;
        if (ldir) {
            for (int z = 0; z < lr; z++) dst[dn++] = lrel[z];
            if (dn) dst[dn++] = '/';
            uint32_t b = src.n; while (b > 0 && src.p[b - 1] != '/') b--;
            for (uint32_t z = b; z < src.n && dn < SBX_PATH_MAX - 1; z++) dst[dn++] = src.p[z];
        } else {
            for (int z = 0; z < lr; z++) dst[dn++] = lrel[z];
        }
        int ex = sbx_vfs_lookup(V, dst, dn);
        if (ex >= 0 && !force) { sb_s(io->err, "ln: failed to create link: File exists\n"); st = 1; continue; }
        if (sidx >= 0 && !(V->ino[sidx].flags & SBX_I_DIR)) {
            int w = sbx_vfs_write(V, dst, dn, sbx_vfs_data(V, sidx), V->ino[sidx].size);
            if (w >= 0) V->ino[w].mode = V->ino[sidx].mode; else st = 1;
        } else {
            // Dangling symlink or missing target: create empty placeholder if -s, else error
            if (sbx_vfs_write(V, dst, dn, (const uint8_t *)"", 0) < 0) st = 1;
        }
    }
    return st;
}

// Programs of this header; SBX_T2_NONE: not one of them (sh_run_argv goes on).
SBX_HD static SBX_NOINLINE int sbx_tools2_run(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const SbxArg &c = av[0];
    auto is = [&](const char *s) { return sbx_eqs(c.p, c.n, s); };
    { int r = t2_sysns_write(S, argc, av, io); if (r != SBX_T2_NONE) return r; }
    if (argc == 2 && sbx_eqs(av[1].p, av[1].n, "--version")) { const char *t = t2_version_text(c); if (t) { sb_s(io->out, t); return 0; } }
    if (is("find")) { int r = t2_find_root(S, argc, av, io); if (r != SBX_T2_NONE) return r; }
    if (is("ls")) { int r = t2_ls_outside(S, argc, av, io); if (r != SBX_T2_NONE) return r; }
    if (is("sed")) return sbx_sed_main(S, argc, av, io);
    if (is("stat")) return bi_stat(S, argc, av, io);
    if (is("bc")) return bi_bc(S, argc, av, io);
    if (is("du")) return bi_du(S, argc, av, io);
    if (is("diff")) return bi_diff(S, argc, av, io);
    if (is("cmp")) return bi_cmp(S, argc, av, io);
    if (is("locale") && argc == 1) {                 // the jail's (and agentd's) locale: LANG=C.UTF-8, nothing else set
        const ShVar *lg = sh_getvar(S, (const uint8_t *)"LANG", 4);
        if (!lg || !sbx_eqs(lg->val, lg->vlen, "C.UTF-8") || sh_getvar(S, (const uint8_t *)"LC_ALL", 6) || sh_getvar(S, (const uint8_t *)"LANGUAGE", 8) ||
            sh_getvar(S, (const uint8_t *)"LC_CTYPE", 8) || sh_getvar(S, (const uint8_t *)"LC_COLLATE", 10) || sh_getvar(S, (const uint8_t *)"LC_NUMERIC", 10)) { S->why = "locale with LC_* set"; return SBX_UNSUPPORTED; }
        sb_s(io->out, "LANG=C.UTF-8\nLANGUAGE=\n");
        static const char *cat[] = {"CTYPE", "NUMERIC", "TIME", "COLLATE", "MONETARY", "MESSAGES", "PAPER", "NAME", "ADDRESS", "TELEPHONE", "MEASUREMENT", "IDENTIFICATION"};
        for (unsigned k = 0; k < sizeof(cat) / sizeof(cat[0]); k++) { sb_s(io->out, "LC_"); sb_s(io->out, cat[k]); sb_s(io->out, "=\"C.UTF-8\"\n"); }
        sb_s(io->out, "LC_ALL=\n");
        return 0;
    }
    if (is("nproc") && S->gpu_only) {                // one GPU thread runs this agent's tools
        for (int i = 1; i < argc; i++) if (!sbx_eqs(av[i].p, av[i].n, "--all")) { S->why = "nproc option"; return SBX_UNSUPPORTED; }
        sb_s(io->out, "1\n"); return 0;
    }
    if (is("free")) return bi_free(S, argc, av, io);
    if (is("df")) return bi_df(S, argc, av, io);
    if (is("ln")) return bi_ln(S, argc, av, io);
    if (is("id")) return bi_id(S, argc, av, io);
    if (is("file")) return bi_file(S, argc, av, io);
    if (is("comm")) return bi_comm(S, argc, av, io);
    if (is("paste")) return bi_paste(S, argc, av, io);
    if (is("rev")) return bi_revtac(S, argc, av, io, false);
    if (is("tac")) return bi_revtac(S, argc, av, io, true);
    if (is("base64")) return bi_base64(S, argc, av, io);
    if (is("fold")) return bi_fold(S, argc, av, io);
    if (is("type")) return bi_type(S, argc, av, io);
    if (is("seq")) { int r = bi_seq2(S, argc, av, io); if (r != SBX_T2_NONE) return r; }
    if (is("zcat")) return bi_gzip(S, argc, av, io, 'z');
    if (is("gunzip")) return bi_gzip(S, argc, av, io, 'u');
    if (is("gzip")) return bi_gzip(S, argc, av, io, 'g');
    if (is("tar")) return bi_tar(S, argc, av, io);
    return SBX_T2_NONE;
}

// PIPESTATUS: the statuses of the last pipeline, or of the last simple command run after it (bash sets it after
// every pipeline, a lone command included). Materialized as an array variable when the shell reads it.
SBX_HD SBX_EXT SBX_NOINLINE bool sh_pipestatus_sync(SbxSh *S) {
    const int *v; int n;
    if (S->pst_seq == S->simple_seq && S->npst != 0) {
        if (S->npst < 0) { S->why = "PIPESTATUS of a long pipeline"; return false; }
        n = S->npst; v = S->pst;
    } else { n = 1; v = &S->simple_st; }
    // unchanged: no new heap memory (loops that read it often)
    const ShVar *x = sh_getvar(S, (const uint8_t *)"PIPESTATUS", 10);
    uint8_t (*txt)[12] = (uint8_t (*)[12])sbx_alloc(S->C->A, 16 * 12); SbxArg *el = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * 16);
    if (!txt || !el) { S->why = "out of memory"; return false; }
    for (int k = 0; k < n; k++) { uint32_t m; sh_utoa(v[k], txt[k], &m); el[k] = SbxArg{txt[k], m}; }
    if (x && (x->flags & SHV_ARRAY) && sh_arr_len(x->val, x->vlen) == n) {
        bool same = true;
        for (int k = 0; k < n && same; k++) { SbxArg e; if (!sh_arr_get(x->val, x->vlen, k, &e) || !sbx_eq(e.p, e.n, el[k].p, el[k].n)) same = false; }
        if (same) return true;
    }
    if (!sh_arr_set(S, (const uint8_t *)"PIPESTATUS", 10, el, n)) { if (!S->why) S->why = "shell heap full"; return false; }
    return true;
}
