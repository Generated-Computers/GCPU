// cc_gpu_test: run shell commands with the GPU shell ON THE GPU over a workspace loaded from a directory, with the C
// toolchain (cvm kernel) running next to it - the same device code agentd runs (sbx_sh_*, sbx_make.h, sbx_cc.h,
// cvm.cu). For the differential tests (sandbox/tests/cc_diff.py) and latency numbers.
//   AGENTD_CC_FS=usr64.rvfs cc_gpu_test DIR OUTDIR 'cmd1' ['cmd2' ...]
// prints, per command: "=== st N ms T" (or "=== st UNSUPPORTED (why) [arg]") then the output; final files -> OUTDIR
// Build: nvcc -O2 -std=c++17 -arch=sm_80 -o cc_gpu_test cc_gpu_test.cu cvm.cu ../../vm/src/fs.cpp ../../vm/src/vm.cpp -lcuda
#include <dirent.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "sbx_cc_hooks.h"
#include "sbx_sh_exec.h"
#include "sbx_cc.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cuda: %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(3); } } while (0)

static const uint32_t INO = 8192, HCAP = 16384, PATHS = INO * 128;
static const uint64_t DATA = 256ull << 20, ARENA = 384ull << 20, OUT = 8u << 20;

struct Dev {   // device-side state (one shell)
    SbxVfs V; SbxArena A; SbxBuf out; SbxCtx C; SbxSh S; SbxRe re; int32_t re_scr[8 * SBX_RE_MAXI + 64];
};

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

__global__ void k_run(Dev *D, const uint8_t *cmds, const uint32_t *off, const uint32_t *len, int n, int *st, uint32_t *outn, uint8_t *outs,
                      uint64_t *ns, char *why) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; i++) {
        SbxSh *S = &D->S;
        memset(S, 0, sizeof(SbxSh));
        S->C = &D->C; S->gpu_only = true;
        D->A.n = 0; D->A.oom = 0; D->out.n = 0;
        SbxMark M;
        sbx_vfs_mark(&D->V, &D->A, &M);
        uint64_t t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        int s = sbx_sh_run(S, cmds + off[i], len[i]);
        uint64_t t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        ns[i] = t1 - t0;
        if (s == SBX_UNSUPPORTED) {
            sbx_vfs_rollback(&D->V, &M);
            uint32_t k = 0; const char *w = S->why ? S->why : "?";
            for (; w[k] && k < 100; k++) why[i * 256 + k] = w[k];
            why[i * 256 + k++] = '|';
            for (uint32_t j = 0; j < S->why_arg.n && k < 250; j++) why[i * 256 + k++] = (char)S->why_arg.p[j];
            why[i * 256 + k] = 0;
            D->out.n = 0;
        }
        st[i] = s;
        uint32_t m = D->out.n < OUT ? D->out.n : (uint32_t)OUT;
        outn[i] = m;
        memcpy(outs + (size_t)i * OUT, D->out.p, m);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: cc_gpu_test DIR OUTDIR cmd...\n"); return 2; }
    size_t stack = getenv("CC_TEST_STACK") ? (size_t)atol(getenv("CC_TEST_STACK")) : 16384;      // agentd's default
    CK(cudaDeviceSetLimit(cudaLimitStackSize, stack));
    void *ctl = cvm_prepare(getenv("CC_TEST_SLOTS") ? atoi(getenv("CC_TEST_SLOTS")) : 2, 2000000000ull);
    if (!ctl) fprintf(stderr, "cc_gpu_test: no C toolchain (AGENTD_CC_FS); cc will decline\n");
    CK(cudaMemcpyToSymbol(g_cvm, &ctl, sizeof(ctl)));
    {   // make's stack room (sbx_make.h): CC_TEST_ROOM, default from the stack limit like agentd
        uint32_t room = getenv("CC_TEST_ROOM") ? (uint32_t)atol(getenv("CC_TEST_ROOM")) : (stack > 7168 ? (uint32_t)(stack - 4800 - 576) : 0);
        CK(cudaMemcpyToSymbol(g_mk_stack_room, &room, sizeof(room)));
        CK(cudaMemcpyToSymbol(g_sbx_sh_room, &room, sizeof(room)));
    }
    // host VFS image
    SbxVfs H; memset(&H, 0, sizeof H);
    H.ino_cap = INO; H.ino = (SbxInode *)calloc(INO, sizeof(SbxInode));
    H.hcap = HCAP; H.htab = (uint32_t *)calloc(HCAP, 4);
    H.paths_cap = PATHS; H.paths = (uint8_t *)malloc(PATHS);
    H.data_cap = DATA; H.data = (uint8_t *)malloc(DATA);
    sbx_vfs_init(&H);
    load(&H, argv[1], "");
    sbx_sys_populate(&H); H.sealed = 1;   // /usr/bin, as agentd sets it up
    Dev hd; memset(&hd, 0, sizeof hd);
    hd.V = H;
    CK(cudaMalloc(&hd.V.ino, INO * sizeof(SbxInode))); CK(cudaMemcpy(hd.V.ino, H.ino, INO * sizeof(SbxInode), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&hd.V.htab, HCAP * 4)); CK(cudaMemcpy(hd.V.htab, H.htab, HCAP * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&hd.V.paths, PATHS)); CK(cudaMemcpy(hd.V.paths, H.paths, PATHS, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&hd.V.data, DATA)); CK(cudaMemcpy(hd.V.data, H.data, H.data_used, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&hd.A.p, ARENA + SBX_ARENA_RESERVE)); hd.A.cap = ARENA;
    CK(cudaMalloc(&hd.out.p, OUT)); hd.out.cap = OUT;
    Dev *dd; CK(cudaMalloc(&dd, sizeof(Dev)));
    hd.C.V = &dd->V; hd.C.A = &dd->A; hd.C.out = &dd->out; hd.C.re = &dd->re; hd.C.re_scratch = dd->re_scr;
    CK(cudaMemcpy(dd, &hd, sizeof(Dev), cudaMemcpyHostToDevice));
    int nc = argc - 3;
    std::vector<uint8_t> cmds; std::vector<uint32_t> off, len;
    for (int i = 0; i < nc; i++) { off.push_back((uint32_t)cmds.size()); len.push_back((uint32_t)strlen(argv[3 + i])); cmds.insert(cmds.end(), argv[3 + i], argv[3 + i] + strlen(argv[3 + i])); }
    uint8_t *dc, *douts; uint32_t *doff, *dlen, *doutn; int *dst; uint64_t *dns; char *dwhy;
    CK(cudaMalloc(&dc, cmds.size() + 1)); CK(cudaMemcpy(dc, cmds.data(), cmds.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&doff, 4 * nc)); CK(cudaMemcpy(doff, off.data(), 4 * nc, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dlen, 4 * nc)); CK(cudaMemcpy(dlen, len.data(), 4 * nc, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dst, 4 * nc)); CK(cudaMalloc(&doutn, 4 * nc)); CK(cudaMalloc(&dns, 8 * nc)); CK(cudaMalloc(&dwhy, 256 * nc));
    CK(cudaMemset(dwhy, 0, 256 * nc));
    CK(cudaMalloc(&douts, OUT * nc));
    { cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, k_run)); }   // load now: lazy loading would wait behind the resident cvm kernel
    // CC_TEST_NOKERNEL=1: jobs are posted but never picked up (tests the worker-side watchdog)
    if (ctl && !getenv("CC_TEST_NOKERNEL")) CK(cvm_launch(nullptr) == 0 ? cudaSuccess : cudaErrorLaunchFailure);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    k_run<<<1, 32, 0, s>>>(dd, dc, doff, dlen, nc, dst, doutn, douts, dns, dwhy);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    if (ctl) { static char dump[8192]; if (cvm_dump(dump, sizeof dump) > 0) fputs(dump, stderr); cvm_stop(); }
    std::vector<int> st(nc); std::vector<uint32_t> on(nc); std::vector<uint64_t> ns(nc); std::vector<char> why(256 * nc);
    CK(cudaMemcpy(st.data(), dst, 4 * nc, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(on.data(), doutn, 4 * nc, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ns.data(), dns, 8 * nc, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(why.data(), dwhy, 256 * nc, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> o(OUT);
    for (int i = 0; i < nc; i++) {
        if (st[i] == SBX_UNSUPPORTED) { printf("=== st UNSUPPORTED (%s) ms %.1f\n", why.data() + 256 * i, ns[i] / 1e6); continue; }
        printf("=== st %d ms %.1f\n", st[i], ns[i] / 1e6);
        CK(cudaMemcpy(o.data(), douts + (size_t)i * OUT, on[i], cudaMemcpyDeviceToHost));
        fwrite(o.data(), 1, on[i], stdout);
    }
    fflush(stdout);
    { unsigned long long mx = 0; CK(cudaMemcpyFromSymbol(&mx, g_mk_stack_max, sizeof(mx))); fprintf(stderr, "cc_gpu_test: deepest make/cc stack use %llu B\n", mx); }
    // final workspace
    Dev fin; CK(cudaMemcpy(&fin, dd, sizeof(Dev), cudaMemcpyDeviceToHost));
    std::vector<SbxInode> ino(fin.V.n_ino); std::vector<uint8_t> paths(fin.V.paths_used), data(fin.V.data_used);
    CK(cudaMemcpy(ino.data(), fin.V.ino, ino.size() * sizeof(SbxInode), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(paths.data(), fin.V.paths, paths.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(data.data(), fin.V.data, data.size(), cudaMemcpyDeviceToHost));
    std::string od = argv[2];
    mkdir(od.c_str(), 0755);
    for (auto &I : ino) {
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
        std::string p((const char *)paths.data() + I.path_off, I.path_len);
        if (!p.empty() && (uint8_t)p[0] < 8) { if (p[0] != SBX_TMP_MARK) continue; p = "__tmp" + p.substr(4); }
        std::string full = od + "/" + p;
        for (size_t q = od.size() + 1; q < full.size(); q++) if (full[q] == '/') { full[q] = 0; mkdir(full.c_str(), 0755); full[q] = '/'; }
        if (I.flags & SBX_I_DIR) { mkdir(full.c_str(), 0755); continue; }
        FILE *f = fopen(full.c_str(), "wb"); if (!f) continue;
        fwrite(data.data() + I.data_off, 1, I.size, f); fclose(f);
        chmod(full.c_str(), I.mode & 0777);
    }
    return 0;
}
