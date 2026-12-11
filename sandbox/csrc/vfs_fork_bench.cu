// vfs_fork_bench.cu - measure VRAM workspace forking and parallel branch verification on the GPU:
//   1. Populates one parent SbxVfs in VRAM (~512 KiB multi-file repo).
//   2. Forks the parent workspace into B independent branch workspaces in parallel (B GPU blocks, 128 threads/block).
//   3. Runs B independent GPU shell scripts concurrently (each mutating its own forked workspace and running
//      verification checks: 50% valid fixes, 50% broken fixes) and checks zero cross-branch leakage.
//
// Build (with existing -dc objects): make sandbox/csrc/vfs_fork_bench
// Run: CUDA_VISIBLE_DEVICES=3 ./sandbox/csrc/vfs_fork_bench [branches=64] [stack=7168]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "sbx_sh_exec.h"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(2); } } while (0)

struct BranchSlot {
    SbxVfs V;
    SbxArena A;
    SbxBuf out;
    SbxCtx C;
    SbxSh SH;
    SbxRe re;
    int32_t re_scr[8 * SBX_RE_MAXI + 64];
    SbxInode ino[512];
    uint32_t htab[1024];
    alignas(8) uint8_t paths[64 << 10];
    alignas(8) uint8_t data[2 << 20];
    alignas(8) uint8_t arena[(12 << 20) + SBX_ARENA_RESERVE];
    alignas(8) uint8_t outb[64 << 10];
};

__device__ static void slot_init(BranchSlot *s) {
    s->V.ino = s->ino; s->V.ino_cap = 512; s->V.n_ino = 0;
    s->V.htab = s->htab; s->V.hcap = 1024;
    s->V.paths = s->paths; s->V.paths_cap = sizeof(s->paths); s->V.paths_used = 0;
    s->V.data = s->data; s->V.data_cap = sizeof(s->data); s->V.data_used = 0; s->V.data_live = 0;
    s->V.clock = 0; s->V.err = 0; s->V.sealed = 0;
    s->V.base_data = 0; s->V.base_data_len = 0;
    s->A.p = s->arena; s->A.n = 0; s->A.cap = (12 << 20); s->A.oom = 0;
    s->out.p = s->outb; s->out.n = 0; s->out.cap = sizeof(s->outb); s->out.trunc = 0;
    s->C.V = &s->V; s->C.A = &s->A; s->C.out = &s->out; s->C.re = &s->re; s->C.re_scratch = s->re_scr;
}

__global__ void k_init_parent(BranchSlot *parent, uint8_t *ext_data, uint64_t ext_cap, const uint8_t *blob, uint32_t nfiles, uint32_t fsize) {
    if (threadIdx.x || blockIdx.x) return;
    slot_init(parent);
    if (ext_data) { parent->V.data = ext_data; parent->V.data_cap = ext_cap; }
    for (uint32_t i = 0; i < parent->V.hcap; i++) parent->V.htab[i] = 0;
    sbx_vfs_init(&parent->V);
    for (uint32_t i = 0; i < nfiles; i++) {
        char p[64];
        int pn = 0;
        p[pn++] = 's'; p[pn++] = 'r'; p[pn++] = 'c'; p[pn++] = '/';
        p[pn++] = 'm'; p[pn++] = 'o'; p[pn++] = 'd';
        p[pn++] = (char)('0' + (i / 10) % 10); p[pn++] = (char)('0' + i % 10);
        p[pn++] = '.'; p[pn++] = 't'; p[pn++] = 'x'; p[pn++] = 't';
        sbx_vfs_parents(&parent->V, (const uint8_t *)p, (uint32_t)pn);
        sbx_vfs_write(&parent->V, (const uint8_t *)p, (uint32_t)pn, blob + (size_t)i * fsize, fsize);
    }
    const char *cfg = "version=1\nbug=YES\nthreshold=10\n";
    sbx_vfs_write(&parent->V, (const uint8_t *)"config.ini", 10, (const uint8_t *)cfg, (uint32_t)sbx_strlen(cfg));
}

__global__ void k_fork_only(BranchSlot *branches, const BranchSlot *parent, int cow, int *ok_out) {
    const int b = blockIdx.x;
    BranchSlot *s = &branches[b];
    if (threadIdx.x == 0) slot_init(s);
    __syncthreads();
    bool ok = cow ? sbx_vfs_clone_cow_block(&s->V, &parent->V) : sbx_vfs_clone_block(&s->V, &parent->V);
    if (threadIdx.x == 0) ok_out[b] = ok ? 1 : 0;
}

__global__ void k_verify_branches(BranchSlot *branches, const char *good_cmd, uint32_t ngood,
                                  const char *bad_cmd, uint32_t nbad, uint32_t room, int *rc_out, int *outlen_out) {
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    BranchSlot *s = &branches[b];
    s->A.n = 0; s->out.n = 0; s->out.trunc = 0;
    s->SH.C = &s->C; s->SH.ncwd = 0; s->SH.gpu_only = true; s->SH.stack_room = room;
    // Even branches apply the valid fix and pass the verifier; odd branches apply a broken edit and fail.
    const bool good = (b & 1) == 0;
    int st = sbx_sh_run(&s->SH, (const uint8_t *)(good ? good_cmd : bad_cmd), good ? ngood : nbad);
    rc_out[b] = st;
    outlen_out[b] = (int)s->out.n;
}

int main(int argc, char **argv) {
    int B = argc > 1 ? atoi(argv[1]) : 64;
    size_t stack_b = argc > 2 ? (size_t)atol(argv[2]) : 7168;
    int cow = argc > 3 ? atoi(argv[3]) : 0;
    uint32_t repo_mib = argc > 4 ? (uint32_t)atoi(argv[4]) : 0;
    CK(cudaDeviceSetLimit(cudaLimitStackSize, stack_b));

    const uint32_t nfiles = 64;
    const uint32_t fsize = repo_mib ? (repo_mib << 20) / nfiles : 8192;
    const size_t total_repo = (size_t)nfiles * fsize;
    std::vector<uint8_t> hblob(total_repo, 'a');
    for (uint32_t i = 0; i < nfiles; i++) {
        for (uint32_t j = 63; j < fsize; j += 64) hblob[(size_t)i * fsize + j] = '\n';
    }
    uint8_t *dblob = nullptr;
    CK(cudaMalloc(&dblob, hblob.size()));
    CK(cudaMemcpy(dblob, hblob.data(), hblob.size(), cudaMemcpyHostToDevice));

    BranchSlot *dparent = nullptr, *dbranches = nullptr;
    CK(cudaMalloc(&dparent, sizeof(BranchSlot)));
    CK(cudaMalloc(&dbranches, (size_t)B * sizeof(BranchSlot)));
    uint8_t *dbase_data = nullptr;
    uint64_t dbase_cap = 0;
    if (cow && total_repo + 4096 > (2u << 20)) {
        dbase_cap = total_repo + 65536;
        CK(cudaMalloc(&dbase_data, dbase_cap));
    }
    int *dok = nullptr, *drc = nullptr, *dolen = nullptr;
    CK(cudaMalloc(&dok, (size_t)B * sizeof(int)));
    CK(cudaMalloc(&drc, (size_t)B * sizeof(int)));
    CK(cudaMalloc(&dolen, (size_t)B * sizeof(int)));

    k_init_parent<<<1, 1>>>(dparent, dbase_data, dbase_cap, dblob, nfiles, fsize);
    CK(cudaDeviceSynchronize());

    // Warmup + timed 1->B VRAM workspace fork (20 iterations)
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    k_fork_only<<<B, 128>>>(dbranches, dparent, cow, dok);
    CK(cudaDeviceSynchronize());
    const int reps = 20;
    CK(cudaEventRecord(e0));
    for (int r = 0; r < reps; r++) k_fork_only<<<B, 128>>>(dbranches, dparent, cow, dok);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float fork_ms = 0; CK(cudaEventElapsedTime(&fork_ms, e0, e1));
    fork_ms /= reps;

    // Parallel branch edit + test verification across all B forked workspaces simultaneously
    const char *good_cmd = "sed -i 's/bug=YES/bug=NO/' config.ini && grep -q '^bug=NO$' config.ini && awk 'END{exit (NR!=3)}' config.ini";
    const char *bad_cmd  = "sed -i 's/bug=YES/bug=MAYBE/' config.ini && grep -q '^bug=NO$' config.ini";
    const uint32_t room = stack_b > 5120 ? (uint32_t)(stack_b - 5120) : 0;
    char *dgood = nullptr, *dbad = nullptr;
    CK(cudaMalloc(&dgood, strlen(good_cmd) + 1)); CK(cudaMemcpy(dgood, good_cmd, strlen(good_cmd) + 1, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dbad, strlen(bad_cmd) + 1)); CK(cudaMemcpy(dbad, bad_cmd, strlen(bad_cmd) + 1, cudaMemcpyHostToDevice));

    CK(cudaEventRecord(e0));
    k_verify_branches<<<B, 1>>>(dbranches, dgood, (uint32_t)strlen(good_cmd), dbad, (uint32_t)strlen(bad_cmd), room, drc, dolen);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float verify_ms = 0; CK(cudaEventElapsedTime(&verify_ms, e0, e1));

    std::vector<int> hok(B), hrc(B), holen(B);
    CK(cudaMemcpy(hok.data(), dok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hrc.data(), drc, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(holen.data(), dolen, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));

    // Verify parent workspace was never mutated by any of the B branches
    const char *parent_chk = "grep -q '^bug=YES$' config.ini";
    char *dpchk = nullptr;
    CK(cudaMalloc(&dpchk, strlen(parent_chk) + 1)); CK(cudaMemcpy(dpchk, parent_chk, strlen(parent_chk) + 1, cudaMemcpyHostToDevice));
    int *dprc = nullptr, *dpolen = nullptr;
    CK(cudaMalloc(&dprc, sizeof(int))); CK(cudaMalloc(&dpolen, sizeof(int)));
    k_verify_branches<<<1, 1>>>(dparent, dpchk, (uint32_t)strlen(parent_chk), dpchk, (uint32_t)strlen(parent_chk), room, dprc, dpolen);
    CK(cudaDeviceSynchronize());
    int hprc = -1; CK(cudaMemcpy(&hprc, dprc, sizeof(int), cudaMemcpyDeviceToHost));

    int ok_forks = 0, pass_even = 0, fail_odd = 0;
    for (int b = 0; b < B; b++) {
        if (hok[b]) ok_forks++;
        if ((b & 1) == 0 && hrc[b] == 0) pass_even++;
        if ((b & 1) == 1 && hrc[b] == 1) fail_odd++;
    }
    // Check overlay bytes used in branch 0 after edit+verify
    SbxVfs b0v{};
    CK(cudaMemcpy(&b0v, &dbranches[0].V, sizeof(SbxVfs), cudaMemcpyDeviceToHost));
    printf("vfs_fork_bench [%s]: %d branches x %.1f MiB repo (%.1f MiB logical total)\n",
           cow ? "CoW" : "full-copy", B, total_repo / 1048576.0, ((double)B * total_repo) / 1048576.0);
    printf("  1 -> %d parallel VRAM fork:   %.3f ms total (%.2f us/branch), branch0 overlay=%llu B (base=%llu B)\n",
           B, fork_ms, (fork_ms * 1000.0) / B, (unsigned long long)b0v.data_used, (unsigned long long)b0v.base_data_len);
    printf("  %d parallel edit+verify runs: %.3f ms total (%.1f us/branch)\n",
           B, verify_ms, (verify_ms * 1000.0) / B);
    printf("  isolation check: forks=%d/%d, valid_branches_passed=%d/%d, broken_branches_rejected=%d/%d, parent_untouched=%d (rc0=%d rc1=%d)\n",
           ok_forks, B, pass_even, (B + 1) / 2, fail_odd, B / 2, hprc == 0, hrc[0], B > 1 ? hrc[1] : -1);
    return (ok_forks == B && pass_even == (B + 1) / 2 && fail_odd == B / 2 && hprc == 0) ? 0 : 1;
}
