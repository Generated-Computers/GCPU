// make_host_test: run shell commands on the HOST build of the GPU shell (sbx_sh_exec.h + sbx_make.h) over a
// workspace loaded from a directory, for make's differential tests against GNU make (sandbox/tests/cc_diff.py).
// The C toolchain is not reachable from a host build (cc declines); the GPU runs of the same code use cc_gpu_test.
//   make_host_test DIR OUTDIR 'cmd1' ['cmd2' ...]   -> for each command: "=== st N" then the output; files -> OUTDIR
#include <dirent.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "sbx_sh_exec.h"

static void load(SbxVfs *V, const std::string &root, const std::string &rel) {
    DIR *d = opendir((root + "/" + rel).c_str());
    if (!d) return;
    std::vector<std::string> names;
    while (dirent *e = readdir(d)) { std::string n = e->d_name; if (n != "." && n != "..") names.push_back(n); }
    closedir(d);
    // readdir order (not sorted): the VFS then lists files in the host directory's order, as GNU make's wildcard sees it
    for (auto &n : names) {
        std::string r = rel.empty() ? n : rel + "/" + n, full = root + "/" + r;
        struct stat st; if (stat(full.c_str(), &st)) continue;
        if (S_ISDIR(st.st_mode)) {
            sbx_vfs_parents(V, (const uint8_t *)r.data(), (uint32_t)r.size()); sbx_vfs_get(V, (const uint8_t *)r.data(), (uint32_t)r.size(), true);
            load(V, root, r);
        } else {
            FILE *f = fopen(full.c_str(), "rb"); std::string data;
            char buf[65536]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) data.append(buf, k); fclose(f);
            int idx = sbx_vfs_write(V, (const uint8_t *)r.data(), (uint32_t)r.size(), (const uint8_t *)data.data(), (uint32_t)data.size());
            if (idx >= 0) V->ino[idx].mode = st.st_mode & 0777;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: make_host_test DIR OUTDIR cmd...\n"); return 2; }
    SbxVfs V; memset(&V, 0, sizeof V);
    V.ino_cap = 8192; V.ino = (SbxInode *)calloc(V.ino_cap, sizeof(SbxInode));
    V.hcap = 16384; V.htab = (uint32_t *)calloc(V.hcap, 4);
    V.paths_cap = 8192 * 128; V.paths = (uint8_t *)malloc(V.paths_cap);
    V.data_cap = 256u << 20; V.data = (uint8_t *)malloc(V.data_cap);
    sbx_vfs_init(&V);
    SbxArena A; A.cap = 512u << 20; A.p = (uint8_t *)malloc(A.cap + SBX_ARENA_RESERVE); A.n = 0; A.oom = 0;
    SbxBuf out; out.cap = 16u << 20; out.p = (uint8_t *)malloc(out.cap); out.n = 0; out.trunc = 0;
    SbxRe *re = (SbxRe *)calloc(1, sizeof(SbxRe)); int32_t *scr = (int32_t *)calloc(8 * SBX_RE_MAXI + 64, 4);
    SbxCtx C; C.V = &V; C.A = &A; C.out = &out; C.re = re; C.re_scratch = scr;
    load(&V, argv[1], "");
    sbx_sys_populate(&V); V.sealed = 1;   // /usr/bin, as agentd sets it up
    for (int i = 3; i < argc; i++) {
        SbxSh *S = (SbxSh *)calloc(1, sizeof(SbxSh));
        S->C = &C; S->gpu_only = true;
        A.n = 0; A.oom = 0; out.n = 0;
        SbxMark Mk; sbx_vfs_mark(&V, &A, &Mk);
        int st = sbx_sh_run(S, (const uint8_t *)argv[i], (uint32_t)strlen(argv[i]));
        if (st == SBX_UNSUPPORTED) {
            sbx_vfs_rollback(&V, &Mk);
            printf("=== st UNSUPPORTED (%s) [%.*s]\n", S->why ? S->why : "?", (int)S->why_arg.n, S->why_arg.p ? (const char *)S->why_arg.p : "");
        } else {
            printf("=== st %d\n", st);
            fwrite(out.p, 1, out.n, stdout);
        }
        free(S);
    }
    // dump files
    std::string od = argv[2];
    for (uint32_t k = 0; k < V.n_ino; k++) {
        const SbxInode &I = V.ino[k];
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
        std::string p((const char *)V.paths + I.path_off, I.path_len);
        if (!p.empty() && (uint8_t)p[0] < 8) { if (p[0] != SBX_TMP_MARK) continue; p = "__tmp" + p.substr(4); }
        std::string full = od + "/" + p;
        for (size_t q = od.size() + 1; q < full.size(); q++) if (full[q] == '/') { full[q] = 0; mkdir(full.c_str(), 0755); full[q] = '/'; }
        if (I.flags & SBX_I_DIR) { mkdir(full.c_str(), 0755); continue; }
        FILE *f = fopen(full.c_str(), "wb"); if (!f) continue;
        fwrite(V.data + I.data_off, 1, I.size, f); fclose(f);
        chmod(full.c_str(), I.mode & 0777);
    }
    return 0;
}
