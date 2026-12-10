// GPU vs host differential test of the workspace + shell: the same sbx_* code runs every command on the host
// and on the device (one block per command, its own VFS loaded with the fixture); output bytes, exit status
// and a canonical dump of the final workspace must be identical. Also reports device latency per command.
// cases file: u32 nfix, (u32 plen, path, u32 dlen, data)*, u32 ncases, (u32 len, cmd)*
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include "sbx_sh_exec.h"
#include "sbx_ps.h"
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

struct Slab {     // one workspace + scratch, carved from a single allocation
    SbxVfs V; SbxArena A; SbxBuf out; SbxCtx C; SbxSh S; SbxPs PS; SbxRe re; int32_t re_scr[8 * SBX_RE_MAXI + 64];
};
static const uint32_t INO = 1024, DATA = 4u << 20, ARENA = 48u << 20, OUT = 1u << 20, PATHS = INO * 128;
static size_t slab_bytes() { size_t n = sizeof(Slab) + INO * sizeof(SbxInode) + 2 * INO * 2 * 4 + PATHS + DATA + ARENA + SBX_ARENA_RESERVE + OUT + 4096; return (n + 255) & ~(size_t)255; }

SBX_HD static void slab_init(Slab *s, uint8_t *base) {
    uint8_t *p = base;
    auto take = [&](size_t n) { uint8_t *r = p; p += (n + 15) & ~(size_t)15; return r; };
    memset(&s->V, 0, sizeof(SbxVfs));
    s->V.ino_cap = INO; s->V.ino = (SbxInode *)take(INO * sizeof(SbxInode));
    s->V.hcap = 2 * INO; s->V.htab = (uint32_t *)take(2 * INO * 4);
    for (uint32_t k = 0; k < s->V.hcap; k++) s->V.htab[k] = 0;
    s->V.paths_cap = PATHS; s->V.paths = take(PATHS);
    s->V.data_cap = DATA; s->V.data = take(DATA);
    s->A.p = take(ARENA + SBX_ARENA_RESERVE); s->A.cap = ARENA; s->A.n = 0; s->A.oom = 0;
    s->out.p = take(OUT); s->out.cap = OUT; s->out.n = 0; s->out.trunc = 0;
    s->C.V = &s->V; s->C.A = &s->A; s->C.out = &s->out; s->C.re = &s->re; s->C.re_scratch = s->re_scr;
    sbx_vfs_init(&s->V);
}

// canonical dump: for every live inode in path order: path, flags&DIR, mode, size, fnv(data)
SBX_HD static uint64_t slab_digest(Slab *s) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t k = 0; k < s->V.n_ino; k++) {
        const SbxInode &I = s->V.ino[k];
        if ((I.flags & (SBX_I_USED | SBX_I_DEAD)) != SBX_I_USED) continue;
        uint64_t e = sbx_fnv(s->V.paths + I.path_off, I.path_len) * 31 + (I.flags & SBX_I_DIR) * 7 + I.mode * 13 + I.size;
        if (!(I.flags & SBX_I_DIR) && I.size) e ^= sbx_fnv(s->V.data + I.data_off, I.size) * 0x9E3779B97F4A7C15ull;
        h += sbx_mix64(e);          // order-independent
    }
    return h;
}

// ptxas cumulative stack of k_cases (4032 B with -O2 sm_80, 2026-12-09) plus the 576 B margin (sbx_tools.h)
#define SH_TEST_CHAIN 4608
SBX_HD static SBX_NOINLINE int run_case(Slab *s, uint8_t *base, const uint8_t *fix, uint32_t nfix, const uint8_t *cmd, uint32_t n, uint64_t *dig,
                                        uint32_t room = 0) {
    slab_init(s, base);
    const uint8_t *q = fix;
    for (uint32_t f = 0; f < nfix; f++) {
        uint32_t pl, dl;
        memcpy(&pl, q, 4); q += 4; const uint8_t *pp = q; q += pl;
        memcpy(&dl, q, 4); q += 4; const uint8_t *dp = q; q += dl;
        uint8_t *rel = sbx_tmp(&s->A, SBX_PATH_MAX);
        int r = sbx_path_norm((const uint8_t *)"", 0, pp, pl, rel);
        if (dl == 0xFFFFFFFFu) { sbx_vfs_parents(&s->V, rel, r); sbx_vfs_get(&s->V, rel, r, true); q -= dl == 0xFFFFFFFFu ? 0 : 0; continue; }
        sbx_vfs_write(&s->V, rel, (uint32_t)r, dp, dl);
    }
    memset(&s->S, 0, sizeof(SbxSh));
    s->S.C = &s->C;
    s->S.stack_room = room;    // the shell's recursion budget on the device (main: stack limit minus SH_TEST_CHAIN)
    sh_setvar(&s->S, (const uint8_t *)"HOME", 4, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(&s->S, (const uint8_t *)"PWD", 3, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(&s->S, (const uint8_t *)"USER", 4, (const uint8_t *)"agent", 5);
    SbxMark M;
    sbx_vfs_mark(&s->V, &s->A, &M);
    int st;
    if (n >= 4 && cmd[0] == 1 && cmd[1] == 'P' && cmd[2] == 'S' && cmd[3] == 1) {   // a PowerShell case
        memset(&s->PS, 0, sizeof(SbxPs)); s->PS.C = &s->C;
        st = sbx_ps_run(&s->PS, cmd + 4, n - 4);
    } else st = sbx_sh_run(&s->S, cmd, n);
    if (st == SBX_UNSUPPORTED) { sbx_vfs_rollback(&s->V, &M); s->out.n = 0; }
    *dig = slab_digest(s);
    return st;
}

__global__ void k_cases(uint8_t *slabs, size_t sb, const uint8_t *fix, uint32_t nfix, const uint8_t *cmds, const uint64_t *coff,
                        const uint32_t *clen, int ncases, int *st, uint64_t *dig, uint32_t *outn, uint8_t *outs, long long *cyc, uint32_t room) {
    if (threadIdx.x != 0) return;
    for (int c = blockIdx.x; c < ncases; c += gridDim.x) {
        uint8_t *base = slabs + (size_t)blockIdx.x * sb;
        Slab *s = (Slab *)base;
        long long t0 = clock64();
        st[c] = run_case(s, base + ((sizeof(Slab) + 15) & ~(size_t)15), fix, nfix, cmds + coff[c], clen[c], &dig[c], room);
        cyc[c] = clock64() - t0;
        uint32_t n = s->out.n < 65536 ? s->out.n : 65536;
        outn[c] = s->out.n;
        for (uint32_t k = 0; k < n; k++) outs[(size_t)c * 65536 + k] = s->out.p[k];
    }
}

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    std::vector<uint8_t> buf; { fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); buf.resize(n); if (fread(buf.data(), 1, n, f) != (size_t)n) return 1; fclose(f); }
    const uint8_t *q = buf.data();
    uint32_t nfix; memcpy(&nfix, q, 4); q += 4;
    const uint8_t *fix = q;
    for (uint32_t k = 0; k < nfix; k++) { uint32_t pl, dl; memcpy(&pl, q, 4); q += 4 + pl; memcpy(&dl, q, 4); q += 4 + (dl == 0xFFFFFFFFu ? 0 : dl); }
    size_t fixlen = q - fix;
    uint32_t nc; memcpy(&nc, q, 4); q += 4;
    std::vector<uint64_t> coff; std::vector<uint32_t> clen; std::vector<uint8_t> cmds;
    for (uint32_t c = 0; c < nc; c++) { uint32_t L; memcpy(&L, q, 4); q += 4; coff.push_back(cmds.size()); clen.push_back(L); cmds.insert(cmds.end(), q, q + L); q += L; }
    // host reference
    size_t sb = slab_bytes();
    std::vector<uint8_t> hslab(sb);
    std::vector<int> hst(nc); std::vector<uint64_t> hdig(nc); std::vector<std::string> hout(nc);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t c = 0; c < nc; c++) {
        Slab *s = (Slab *)hslab.data();
        hst[c] = run_case(s, hslab.data() + ((sizeof(Slab) + 15) & ~(size_t)15), fix, nfix, cmds.data() + coff[c], clen[c], &hdig[c]);
        hout[c].assign((const char *)s->out.p, s->out.n);
    }
    double hms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // device
    int G = argc > 2 ? atoi(argv[2]) : 64;
    size_t stack = argc > 3 ? atoi(argv[3]) : 32768;
    // the shell's guard room (sbx_tools.h): stack limit minus the chain below it (argv[4] overrides SH_TEST_CHAIN)
    size_t chain = argc > 4 ? atoi(argv[4]) : SH_TEST_CHAIN;
    uint32_t room = stack > chain + 256 ? (uint32_t)(stack - chain) : 256;
    CK(cudaDeviceSetLimit(cudaLimitStackSize, stack));
    uint8_t *dslabs, *dfix, *dcmds, *douts; uint64_t *dcoff, *ddig; uint32_t *dclen, *doutn; int *dst; long long *dcyc;
    CK(cudaMalloc(&dslabs, sb * G)); CK(cudaMalloc(&dfix, fixlen + 1)); CK(cudaMemcpy(dfix, fix, fixlen, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dcmds, cmds.size() + 1)); CK(cudaMemcpy(dcmds, cmds.data(), cmds.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dcoff, 8 * nc)); CK(cudaMemcpy(dcoff, coff.data(), 8 * nc, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dclen, 4 * nc)); CK(cudaMemcpy(dclen, clen.data(), 4 * nc, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dst, 4 * nc)); CK(cudaMalloc(&ddig, 8 * nc)); CK(cudaMalloc(&doutn, 4 * nc)); CK(cudaMalloc(&dcyc, 8 * nc));
    CK(cudaMalloc(&douts, (size_t)65536 * nc));
    t0 = std::chrono::steady_clock::now();
    k_cases<<<G, 32>>>(dslabs, sb, dfix, nfix, dcmds, dcoff, dclen, nc, dst, ddig, doutn, douts, dcyc, room);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int> dstv(nc); std::vector<uint64_t> ddv(nc); std::vector<uint32_t> don(nc); std::vector<long long> cyc(nc);
    std::vector<uint8_t> dout((size_t)65536 * nc);
    CK(cudaMemcpy(dstv.data(), dst, 4 * nc, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ddv.data(), ddig, 8 * nc, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(don.data(), doutn, 4 * nc, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(cyc.data(), dcyc, 8 * nc, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dout.data(), douts, dout.size(), cudaMemcpyDeviceToHost));
    int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    int bad = 0, unsup = 0; std::vector<double> us;
    for (uint32_t c = 0; c < nc; c++) {
        std::string d((const char *)dout.data() + (size_t)c * 65536, std::min<uint32_t>(don[c], 65536));
        bool ok = dstv[c] == hst[c] && ddv[c] == hdig[c] && don[c] == hout[c].size() && d == hout[c].substr(0, d.size());
        if (hst[c] == SBX_UNSUPPORTED) unsup++;
        else us.push_back(cyc[c] / (clk / 1000.0));
        if (!ok && ++bad <= 5) printf("MISMATCH case %u: %.80s\n  host st %d out %zu | dev st %d out %u\n", c, std::string((const char *)cmds.data() + coff[c], clen[c]).c_str(), hst[c], hout[c].size(), dstv[c], don[c]);
    }
    std::sort(us.begin(), us.end());
    printf("GPU == host on %d/%u commands (%d unsupported on both); host %.1f ms total, device wall %.1f ms (grid %d)\n",
           (int)nc - bad, nc, unsup, hms, dms, G);
    if (!us.empty()) printf("device time per command (one thread): median %.1f us, p90 %.1f us, max %.1f us\n",
                            us[us.size() / 2], us[us.size() * 9 / 10], us.back());
    return bad != 0;
}
