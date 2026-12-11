// npyvm-mps: isolated CUDA MPS sidecar running native nvptx64 CPython (python_sql.cubin) for agentd.
//
// Runs under user-mode CUDA MPS with a small SM share (e.g. CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=4) so its
// 64 KiB per-thread CUDA stack reserves ~504 MiB of VRAM instead of 13.6 GiB, and enforces hardware MMU
// separation from the LLM engine + agentd process. All per-call handoff runs GPU-to-GPU via mapped pinned
// /dev/shm memory (mps_proxy_kernel <-> agentd.cu), so this process uses 0.00 s host CPU after READY and
// can be SIGSTOPped.
#include <cuda.h>
#include <cuda_runtime.h>
#include <elf.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "npyvm_mps.h"
#include "sbx_vfs.h"
#include "../../vm/src/pyvm_abi.h"
#include "../../vm/src/vm.h"

static_assert(sizeof(rv::lx::WsVfs) == sizeof(SbxVfs), "WsVfs != SbxVfs");
static_assert(sizeof(rv::lx::WsInode) == sizeof(SbxInode), "WsInode != SbxInode");

namespace {
struct NCtlH {
    uint64_t magic;
    CUdeviceptr ram, kmem, fs, io;
    uint32_t ram_size, op, brk, brk_lo, brk_hi, hart, state, exit_code;
    int32_t ret;
    uint32_t nsys, pad;
    uint64_t t0, t1, icount0, sys_ns;
    CUdeviceptr envp, argv0;
    CUdeviceptr job; uint64_t deadline; uint32_t exec_dead, killed;
};
struct NSlotH {
    CUdeviceptr c; uint32_t k, ntab;
    CUdeviceptr tab, snap_ram, snap_kmem;
    uint32_t lo_end, hi_start, snap_brk, nexec;
    uint64_t calls, restore_ns;
    uint32_t go, arrived, done, stop_all, call_brk, dead;
};
struct Mod { CUmodule m; CUfunction entry, serve; CUdeviceptr ctl, slot; };

struct ProxySlot {
    PyCtl *bctl;       // bridge PyCtl in our mapped pinned address space
    PyJob *bjob;       // bridge PyJob[k] in our mapped pinned address space
    uint8_t *breq, *bin, *bout0, *bout1, *bws, *bov;
    PyCtl *lctl;       // local VRAM PyCtl (served by gcpu_serve)
    PyJob *ljob;       // local VRAM PyJob[k]
    SbxVfs *lvfs;      // local VRAM SbxVfs (unpacked from bws per call)
    uint8_t *lvfs_mem; // backing VRAM for lvfs
    uint32_t vfs_ino;
    uint64_t vfs_data;
    uint32_t k;
};

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rel_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_gpu(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rel_gpu(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ void wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

// Persistent proxy kernel: 1 block x nslots threads. Bridges mapped pinned /dev/shm <-> local VRAM gcpu_serve.
__global__ void mps_proxy_kernel(ProxySlot *slots, uint32_t nslots) {
    const uint32_t k = threadIdx.x;
    if (blockIdx.x != 0 || k >= nslots) return;
    ProxySlot &P = slots[k];
    PyCtl *bc = P.bctl, *lc = P.lctl;
    PyJob *bj = P.bjob, *lj = P.ljob;
    SbxVfs *V = P.lvfs;
    // Wire V's backing arrays inside our local VRAM slab
    const uint32_t hcap = P.vfs_ino * 2u;
    const uint32_t pcap = P.vfs_ino * 128u;
    uint8_t *m = P.lvfs_mem;
    V->ino = (SbxInode *)m; m += (size_t)P.vfs_ino * sizeof(SbxInode);
    V->htab = (uint32_t *)m; m += (size_t)hcap * sizeof(uint32_t);
    V->paths = m; m += pcap;
    V->data = m;
    V->ino_cap = P.vfs_ino; V->hcap = hcap; V->paths_cap = pcap; V->data_cap = P.vfs_data;

    for (;;) {
        while (ld_acq_sys(&bj->state) != PJ_RUN) {
            if (ld_acq_sys(&bc->stop)) {
                st_rel_gpu(&lc->stop, 1u);
                return;
            }
            __nanosleep(20000);
        }
        bj->pad = 1;
        // 1. Copy request and stdin from shared pinned bridge into local VRAM
        const uint32_t rn = bj->io.req_n < lj->reqcap ? bj->io.req_n : lj->reqcap;
        for (uint32_t i = 0; i < rn; i++) lj->reqbuf[i] = P.breq[i];
        const uint32_t in_n = bj->io.in_n < lj->incap ? bj->io.in_n : lj->incap;
        for (uint32_t i = 0; i < in_n; i++) lj->inbuf[i] = P.bin[i];

        bj->pad = 2;
        // 2. Unpack serialized workspace into local VRAM SbxVfs (zero cross-process VRAM pointers)
        for (uint32_t i = 0; i < V->hcap; i++) V->htab[i] = 0;
        V->n_ino = 0; V->paths_used = 0; V->data_used = 0; V->data_live = 0;
        V->clock = 1; V->err = 0; V->sealed = 0;
        sbx_vfs_init(V);
        const uint32_t nfiles = rd32(P.bws);
        uint32_t o = 4;
        for (uint32_t i = 0; i < nfiles && o + 12 <= NPY_MPS_WS_CAP; i++) {
            const uint32_t fl = rd32(P.bws + o); o += 4;
            const uint32_t pl = rd32(P.bws + o); o += 4;
            if (o + pl + 4 > NPY_MPS_WS_CAP) break;
            const uint8_t *path = P.bws + o; o += pl;
            const uint32_t dl = rd32(P.bws + o); o += 4;
            if (o + dl > NPY_MPS_WS_CAP) break;
            const uint8_t *data = P.bws + o; o += dl;
            if (fl & SBX_I_DIR) {
                sbx_vfs_parents(V, path, pl);
                sbx_vfs_get(V, path, pl, true);
            } else {
                sbx_vfs_parents(V, path, pl);
                sbx_vfs_write(V, path, pl, dl ? data : path, dl);
            }
        }

        bj->pad = 3;
        // 3. Dispatch to local gcpu_serve (unmodified python_sql.cubin)
        lj->io.req = lj->reqbuf; lj->io.req_n = rn;
        lj->io.in = in_n ? lj->inbuf : nullptr; lj->io.in_n = in_n;
        lj->io.out[0] = lj->obuf[0]; lj->io.out[1] = lj->obuf[1];
        lj->io.ocap = lc->ocap; lj->io.on[0] = lj->io.on[1] = 0;
        lj->io.merged = bj->io.merged;
        lj->io.ws = (const rv::lx::WsVfs *)V;
        lj->io.seed = bj->io.seed;
        lj->budget = bj->budget;
        lj->end = 0;
        lj->t_post = bj->t_post;
        __threadfence();
        st_rel_gpu(&lj->state, PJ_RUN);

        bj->pad = 4;
        // 4. Wait for local gcpu_serve to finish
        while (ld_acq_gpu(&lj->state) != PJ_DONE) {
            if (ld_acq_sys(&bc->stop)) {
                st_rel_gpu(&lc->stop, 1u);
                break;
            }
            __nanosleep(20000);
        }

        bj->pad = 5;
        // 5. Copy stdout/stderr + status + compact overlay back to shared pinned bridge
        const uint32_t ocap = NPY_MPS_OUT_CAP;
        const uint32_t n0 = lj->io.on[0] < ocap ? lj->io.on[0] : ocap;
        const uint32_t n1 = lj->io.on[1] < ocap ? lj->io.on[1] : ocap;
        for (uint32_t i = 0; i < n0; i++) P.bout0[i] = lj->obuf[0][i];
        for (uint32_t i = 0; i < n1; i++) P.bout1[i] = lj->obuf[1][i];
        bj->io.on[0] = n0; bj->io.on[1] = n1;
        bj->end = lj->end; bj->exit_code = lj->exit_code;
        bj->cause = lj->cause; bj->tval = lj->tval; bj->pc = lj->pc;
        bj->icount = lj->icount; bj->t_start = lj->t_start; bj->t_end = lj->t_end;

        namespace lx = rv::lx;
        uint32_t oo = 4, on = 0;
        for (uint32_t i = 0; i < lx::NOVL; i++) {
            const uint8_t *e = lj->kmem + lx::ov(i);
            const uint32_t fl = *(const uint32_t *)(e + lx::OF_FLAGS);
            if (!(fl & lx::OV_USED)) continue;
            const uint32_t pl = *(const uint32_t *)(e + lx::OF_PLEN);
            const uint8_t *ep = e + lx::OF_PATH;
            const bool is_file = !(fl & (lx::OV_DIR | lx::OV_WHITEOUT));
            const uint32_t addr = is_file ? *(const uint32_t *)(e + lx::OF_ADDR) : 0u;
            const uint32_t sz   = (is_file && addr) ? *(const uint32_t *)(e + lx::OF_SIZE) : 0u;
            if (oo + 12u + pl + sz > NPY_MPS_OV_CAP) break;
            wr32(P.bov + oo, fl); oo += 4;
            wr32(P.bov + oo, pl); oo += 4;
            for (uint32_t z = 0; z < pl; z++) P.bov[oo++] = ep[z];
            wr32(P.bov + oo, sz); oo += 4;
            if (sz) {
                const uint8_t *src = lj->ram + addr;
                for (uint32_t z = 0; z < sz; z++) P.bov[oo++] = src[z];
            }
            on++;
        }
        wr32(P.bov, on);

        // Mirror stats into bridge PyCtl
        bc->calls = lc->calls; bc->instr = lc->instr;
        bc->run_ns = lc->run_ns; bc->wait_ns = lc->wait_ns;

        st_rel_gpu(&lj->state, PJ_FREE);
        __threadfence_system();
        st_rel_sys(&bj->state, PJ_DONE);
    }
}

// Fast GPU snapshot kernel: copies all ntab global entries [dst, src, len] -> src (slab) in one launch.
__global__ void snapshot_globals_kernel(const uint64_t *tab, uint32_t ntab) {
    for (uint32_t e = blockIdx.x * blockDim.x + threadIdx.x; e < ntab; e += gridDim.x * blockDim.x) {
        const uint8_t *src = (const uint8_t *)tab[3 * e];
        uint8_t *dst = (uint8_t *)tab[3 * e + 1];
        const uint64_t n = tab[3 * e + 2];
        if (!((uintptr_t)dst & 7) && !((uintptr_t)src & 7) && !(n & 7)) {
            uint64_t *d64 = (uint64_t *)dst; const uint64_t *s64 = (const uint64_t *)src;
            for (uint64_t b = 0; b < n / 8; b++) d64[b] = s64[b];
        } else {
            for (uint64_t b = 0; b < n; b++) dst[b] = src[b];
        }
    }
}

bool list_globals(const std::vector<char> &img, CUmodule m, std::vector<std::pair<CUdeviceptr, size_t>> &out) {
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)img.data();
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(img.data() + eh->e_shoff);
    const char *shstr = img.data() + sh[eh->e_shstrndx].sh_offset;
    struct SymInfo { const char *name; uint64_t val, size; uint16_t shndx; };
    std::vector<SymInfo> syms;
    std::vector<CUdeviceptr> sec_base(eh->e_shnum, 0);
    std::vector<bool> sec_linear(eh->e_shnum, false);
    std::vector<int> sec_first(eh->e_shnum, -1), sec_last(eh->e_shnum, -1);

    for (int i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type != SHT_SYMTAB) continue;
        const Elf64_Sym *sy = (const Elf64_Sym *)(img.data() + sh[i].sh_offset);
        const char *str = img.data() + sh[sh[i].sh_link].sh_offset;
        for (size_t k = 0; k < sh[i].sh_size / sizeof(Elf64_Sym); k++) {
            if (ELF64_ST_TYPE(sy[k].st_info) != STT_OBJECT || sy[k].st_shndx == 0 || sy[k].st_shndx >= eh->e_shnum) continue;
            std::string sn = shstr + sh[sy[k].st_shndx].sh_name;
            if (sn != ".nv.global" && sn != ".nv.global.init") continue;
            const char *nm = str + sy[k].st_name;
            if (!strcmp(nm, "gcpu_ctl")) continue;
            int idx = (int)syms.size();
            syms.push_back({nm, sy[k].st_value, sy[k].st_size, sy[k].st_shndx});
            if (sec_first[sy[k].st_shndx] < 0) sec_first[sy[k].st_shndx] = idx;
            sec_last[sy[k].st_shndx] = idx;
        }
    }
    // Verify section linearity via 2 cuModuleGetGlobal calls per section (avoids 23k MPS IPC round trips)
    for (int s = 0; s < eh->e_shnum; s++) {
        int a = sec_first[s], b = sec_last[s];
        if (a < 0) continue;
        CUdeviceptr pa = 0, pb = 0; size_t na = 0, nb = 0;
        if (cuModuleGetGlobal(&pa, &na, m, syms[a].name) == CUDA_SUCCESS &&
            cuModuleGetGlobal(&pb, &nb, m, syms[b].name) == CUDA_SUCCESS &&
            (pb - pa) == (syms[b].val - syms[a].val)) {
            sec_base[s] = pa - syms[a].val;
            sec_linear[s] = true;
        }
    }
    out.reserve(syms.size());
    for (const auto &s : syms) {
        if (sec_linear[s.shndx]) {
            out.push_back({sec_base[s.shndx] + s.val, (size_t)s.size});
        } else {
            CUdeviceptr p; size_t n;
            if (cuModuleGetGlobal(&p, &n, m, s.name) != CUDA_SUCCESS) return false;
            out.push_back({p, n});
        }
    }
    return true;
}

static volatile sig_atomic_t g_quit = 0;
static void on_sig(int) { g_quit = 1; }
}  // namespace

#define CK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char *s_ = "?"; cuGetErrorString(e_, &s_); fprintf(stderr, "npyvm-mps: %s at %s:%d\n", s_, __FILE__, __LINE__); return 1; } } while (0)

int main(int argc, char **argv) {
    const char *shm = nullptr, *cub = nullptr, *usr = nullptr;
    uint32_t nslots = 1, ram_mib = 256;
    uint64_t budget = 400000000ull;
    size_t npy_stack = 65536;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shm") && i + 1 < argc) shm = argv[++i];
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc) cub = argv[++i];
        else if (!strcmp(argv[i], "--usr") && i + 1 < argc) usr = argv[++i];
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) nslots = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ram-mib") && i + 1 < argc) ram_mib = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--budget") && i + 1 < argc) budget = (uint64_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--stack") && i + 1 < argc) npy_stack = (size_t)atol(argv[++i]);
    }
    if (!shm || !cub || !usr || !nslots) {
        fprintf(stderr, "usage: npyvm-mps --shm NAME --cubin PATH --usr DIR --slots N [--ram-mib M] [--budget B]\n");
        return 2;
    }

    signal(SIGINT, on_sig); signal(SIGTERM, on_sig);
    CK(cuInit(0));
    cudaSetDevice(0);
    CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, npy_stack));

    char path[256];
    snprintf(path, sizeof path, "/dev/shm/%s", shm);
    int fd = open(path, O_RDWR);
    if (fd < 0) { perror("npyvm-mps: open bridge"); return 1; }
    size_t bsize = npy_mps_total_bytes(nslots);
    uint8_t *hbase = (uint8_t *)mmap(nullptr, bsize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (hbase == MAP_FAILED) { perror("npyvm-mps: mmap bridge"); return 1; }
    CK(cuMemHostRegister(hbase, bsize, CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE));
    CUdeviceptr dbase_u = 0;
    CK(cuMemHostGetDevicePointer(&dbase_u, hbase, 0));
    uint8_t *dbase = (uint8_t *)dbase_u;

    FILE *f = fopen(cub, "rb");
    if (!f) { fprintf(stderr, "npyvm-mps: cannot open %s\n", cub); return 1; }
    fseek(f, 0, SEEK_END); long cn = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> img(cn);
    if (fread(img.data(), 1, cn, f) != (size_t)cn) { fclose(f); return 1; }
    fclose(f);

    PyCtl H; memset(&H, 0, sizeof H);
    H.magic = PY_MAGIC; H.nslots = nslots; H.ram_size = ram_mib << 20;
    H.ksize = rv::lx::KSIZE; H.budget = budget; H.ocap = NPY_MPS_OUT_CAP;
    std::vector<uint8_t> fsimg = rv::build_fs({{"/usr", usr}}, "/", false);
    CUdeviceptr dfs; CK(cuMemAlloc(&dfs, fsimg.size())); CK(cuMemcpyHtoD(dfs, fsimg.data(), fsimg.size()));
    H.fs = (const uint8_t *)dfs;

    const char *env[] = {"LANG=C.UTF-8", "HOME=/workspace", "PATH=/usr/bin:/bin"};
    std::string blob; std::vector<size_t> offs;
    for (const char *e : env) { offs.push_back(blob.size()); blob += e; blob.push_back(0); }
    const size_t a0 = blob.size(); blob += "/usr/bin/python3"; blob.push_back(0);
    CUdeviceptr dstr; CK(cuMemAlloc(&dstr, blob.size())); CK(cuMemcpyHtoD(dstr, blob.data(), blob.size()));
    std::vector<uint64_t> ep; for (size_t o : offs) ep.push_back(dstr + o);
    ep.push_back(0); ep.push_back(6); ep.push_back(4096); ep.push_back(0); ep.push_back(0);
    CUdeviceptr denv; CK(cuMemAlloc(&denv, ep.size() * 8)); CK(cuMemcpyHtoD(denv, ep.data(), ep.size() * 8));

    std::vector<PyJob> jobs(nslots);
    memset(jobs.data(), 0, sizeof(PyJob) * nslots);
    std::vector<Mod> mods(nslots);
    PyJob *dj = nullptr; CK(cuMemAlloc((CUdeviceptr *)&dj, sizeof(PyJob) * nslots));
    H.jobs = dj;
    PyCtl *dlctl = nullptr; CK(cuMemAlloc((CUdeviceptr *)&dlctl, sizeof(PyCtl)));

    std::vector<CUstream> st(nslots);
    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = mods[k];
        CK(cuModuleLoadData(&M.m, img.data()));
        CK(cuModuleGetFunction(&M.entry, M.m, "gcpu_entry"));
        CK(cuModuleGetFunction(&M.serve, M.m, "gcpu_serve"));
        CK(cuFuncLoad(M.serve));
        size_t n; CK(cuModuleGetGlobal(&M.ctl, &n, M.m, "gcpu_ctl"));
        PyJob &J = jobs[k];
        CK(cuMemAlloc((CUdeviceptr *)&J.ram, H.ram_size)); CK(cuMemsetD8((CUdeviceptr)J.ram, 0, H.ram_size));
        CK(cuMemAlloc((CUdeviceptr *)&J.kmem, H.ksize)); CK(cuMemsetD8((CUdeviceptr)J.kmem, 0, H.ksize));
        J.reqcap = NPY_MPS_REQ_CAP; J.incap = NPY_MPS_IN_CAP;
        CK(cuMemAlloc((CUdeviceptr *)&J.reqbuf, J.reqcap)); CK(cuMemAlloc((CUdeviceptr *)&J.inbuf, J.incap));
        CK(cuMemAlloc((CUdeviceptr *)&J.obuf[0], H.ocap)); CK(cuMemAlloc((CUdeviceptr *)&J.obuf[1], H.ocap));
        J.io.out[0] = J.obuf[0]; J.io.out[1] = J.obuf[1]; J.io.ocap = H.ocap;
        NCtlH c; memset(&c, 0, sizeof c);
        c.magic = 0x5654414e55504347ull; c.ram = (CUdeviceptr)J.ram; c.kmem = (CUdeviceptr)J.kmem; c.fs = dfs;
        c.io = (CUdeviceptr)&dj[k].io; c.ram_size = H.ram_size; c.op = 1; c.brk_lo = c.brk = 1u << 20;
        c.brk_hi = H.ram_size - (64u << 10); c.hart = k; c.envp = denv; c.argv0 = dstr + a0;
        CK(cuMemcpyHtoD(M.ctl, &c, sizeof c));
    }
    CK(cuMemcpyHtoD((CUdeviceptr)dj, jobs.data(), sizeof(PyJob) * nslots));
    fprintf(stderr, "npyvm-mps: launching INIT for %u slots...\n", nslots); fflush(stderr);
    for (uint32_t k = 0; k < nslots; k++) {
        CK(cuStreamCreate(&st[k], CU_STREAM_NON_BLOCKING));
        CK(cuLaunchKernel(mods[k].entry, 1, 1, 1, 1, 1, 1, 0, st[k], nullptr, nullptr));
    }
    CK(cuCtxSynchronize());
    fprintf(stderr, "npyvm-mps: INIT done, snapshotting globals...\n"); fflush(stderr);

    std::vector<ProxySlot> pslots(nslots);
    const uint32_t vfs_ino = 4096;
    const uint64_t vfs_data = NPY_MPS_WS_CAP;
    const size_t vfs_bytes = (size_t)vfs_ino * sizeof(SbxInode) + (size_t)vfs_ino * 2u * sizeof(uint32_t)
                           + (size_t)vfs_ino * 128u + vfs_data;

    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = mods[k];
        PyJob &J = jobs[k];
        NCtlH c; CK(cuMemcpyDtoH(&c, M.ctl, sizeof c));
        if (c.state != 1 || c.ret != 0) {
            fprintf(stderr, "npyvm-mps: slot %u INIT failed (state=%u ret=%d)\n", k, c.state, c.ret);
            return 1;
        }
        std::vector<std::pair<CUdeviceptr, size_t>> gl;
        if (!list_globals(img, M.m, gl)) return 1;
        size_t slab_bytes = 0;
        for (auto &[p, n] : gl) slab_bytes += (n + 7) & ~size_t(7);
        CUdeviceptr slab = 0;
        CK(cuMemAlloc(&slab, slab_bytes ? slab_bytes : 8));
        std::vector<uint64_t> tab; tab.reserve(gl.size() * 3);
        size_t off = 0;
        for (auto &[p, n] : gl) {
            CUdeviceptr s = slab + off;
            tab.push_back(p); tab.push_back(s); tab.push_back(n);
            off += (n + 7) & ~size_t(7);
        }
        NSlotH S; memset(&S, 0, sizeof S);
        S.c = (CUdeviceptr)dlctl; S.k = k; S.ntab = (uint32_t)gl.size();
        CK(cuMemAlloc(&S.tab, tab.size() * 8)); CK(cuMemcpyHtoDAsync(S.tab, tab.data(), tab.size() * 8, st[k]));
        snapshot_globals_kernel<<<64, 256, 0, (cudaStream_t)st[k]>>>((const uint64_t *)S.tab, S.ntab);
        CK(cuStreamSynchronize(st[k]));
        CK(cuMemAlloc(&S.snap_ram, H.ram_size)); CK(cuMemcpyDtoD(S.snap_ram, (CUdeviceptr)J.ram, H.ram_size));
        CK(cuMemAlloc(&S.snap_kmem, H.ksize)); CK(cuMemcpyDtoD(S.snap_kmem, (CUdeviceptr)J.kmem, H.ksize));
        uint32_t mlow = 0; CK(cuMemcpyDtoH(&mlow, (CUdeviceptr)J.kmem + rv::lx::K_MLOW, 4));
        S.lo_end = (c.brk + 4095) & ~4095u; S.hi_start = mlow & ~4095u; S.snap_brk = c.brk;
        CK(cuMemAlloc(&M.slot, sizeof S)); CK(cuMemcpyHtoD(M.slot, &S, sizeof S));

        // Local VRAM SbxVfs for this slot (initialized on the GPU at kernel start)
        const size_t vhdr = (sizeof(SbxVfs) + 15u) & ~size_t(15);
        uint8_t *vmem = nullptr;
        CK(cuMemAlloc((CUdeviceptr *)&vmem, vhdr + vfs_bytes));
        CK(cuMemsetD8((CUdeviceptr)vmem, 0, vhdr + vfs_bytes));

        ProxySlot &P = pslots[k];
        P.bctl  = (PyCtl *)(dbase + NPY_MPS_CTL_OFF);
        P.bjob  = (PyJob *)(dbase + NPY_MPS_JOBS_OFF) + k;
        P.breq  = dbase + npy_mps_req_off(k);
        P.bin   = dbase + npy_mps_in_off(k);
        P.bout0 = dbase + npy_mps_out0_off(k);
        P.bout1 = dbase + npy_mps_out1_off(k);
        P.bws   = dbase + npy_mps_ws_off(k);
        P.bov   = dbase + npy_mps_ov_off(k);
        P.lctl  = dlctl; P.ljob = &dj[k];
        P.lvfs  = (SbxVfs *)vmem; P.lvfs_mem = vmem + vhdr;
        P.vfs_ino = vfs_ino; P.vfs_data = vfs_data; P.k = k;
    }
    CK(cuMemcpyHtoD((CUdeviceptr)dlctl, &H, sizeof H));
    ProxySlot *dps = nullptr;
    CK(cuMemAlloc((CUdeviceptr *)&dps, sizeof(ProxySlot) * nslots));
    CK(cuMemcpyHtoD((CUdeviceptr)dps, pslots.data(), sizeof(ProxySlot) * nslots));

    // Force-load mps_proxy_kernel BEFORE launching persistent gcpu_serve loops (CUDA 12 lazy loading
    // waits for an idle device on first kernel load, which would deadlock behind gcpu_serve!).
    { cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, mps_proxy_kernel); }
    std::vector<CUstream> serve_st(nslots);
    CUstream proxy_st;
    CK(cuStreamCreate(&proxy_st, CU_STREAM_NON_BLOCKING));
    mps_proxy_kernel<<<1, nslots, 0, (cudaStream_t)proxy_st>>>(dps, nslots);
    if (cudaGetLastError() != cudaSuccess) { fprintf(stderr, "npyvm-mps: proxy launch failed\n"); return 1; }
    for (uint32_t k = 0; k < nslots; k++) {
        CK(cuStreamCreate(&serve_st[k], CU_STREAM_NON_BLOCKING));
        void *args[] = {&mods[k].slot};
        CK(cuLaunchKernel(mods[k].serve, 1, 1, 1, 64, 1, 1, 0, serve_st[k], args, nullptr));
    }
    for (auto s : st) cuStreamDestroy(s);

    int sms = 0; cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0);
    size_t fr = 0, tot = 0; cuMemGetInfo(&fr, &tot);
    const char *pct = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
    printf("NPYVM_MPS_READY pid=%d slots=%u pct=%s sms=%d stack=%zu vram_used_mib=%.0f\n",
           (int)getpid(), nslots, pct ? pct : "default", sms, npy_stack, (tot - fr) / 1048576.0);
    fflush(stdout);

    volatile uint32_t *bstop = (volatile uint32_t *)(hbase + offsetof(PyCtl, stop));
    while (!g_quit && !*bstop) usleep(20000);
    *bstop = 1;
    uint32_t one = 1;
    cuMemcpyHtoDAsync((CUdeviceptr)dlctl + offsetof(PyCtl, stop), &one, 4, proxy_st);
    cuStreamSynchronize(proxy_st);
    for (auto s : serve_st) { cuStreamSynchronize(s); cuStreamDestroy(s); }
    cuStreamDestroy(proxy_st);
    cuMemHostUnregister(hbase);
    munmap(hbase, bsize);
    return 0;
}
