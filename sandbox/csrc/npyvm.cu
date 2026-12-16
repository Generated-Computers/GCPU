// npyvm.cu - python3 for agentd as native CPython on the GPU (vm/native): a drop-in for pyvm.cu with the same
// entry points and the same job-slot protocol (pyvm.h / vm/src/pyvm_abi.h), so agentd.cu is unchanged: its workers
// post PyJobs, and the overlay a call leaves in J->kmem / J->ram is committed into the VFS exactly as for pyvm.
//
// Instead of one rvvm interpreter block per slot, every slot is its own load of the native CPython module
// (AGENTD_PYTHON_NATIVE = python.cubin from vm/native/build.sh): its globals are that slot's interpreter. At boot
// (host, before the resident graph runs) each module runs INIT (interpreter start + the native zygote), and its
// writable globals, RAM and kernel area are snapshotted; gcpu_serve (vm/native/gcpu_rt.cpp), a persistent kernel
// per module and a root node of the resident graph, restores that snapshot on the GPU before every call.
// /usr comes from AGENTD_NPY_USR (a directory, built into the RVFS image here).
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "npyvm_mps.h"
#include "pyvm.h"
#include "../../vm/src/vm.h"
#include "../../vm/native/npyvm_abi.h"

namespace {
struct NCtlH {   // == gcpu_rt.cpp NCtl (prefix the host sets)
    uint64_t magic;
    CUdeviceptr ram, kmem, fs, io;
    uint32_t ram_size, op, brk, brk_lo, brk_hi, hart, state, exit_code;
    int32_t ret;
    uint32_t nsys, pad;
    uint64_t t0, t1, icount0, sys_ns;
    CUdeviceptr envp, argv0;
    CUdeviceptr job; uint64_t deadline; uint32_t exec_dead, killed;
};
struct NSlotH {  // == gcpu_rt.cpp NSlot
    CUdeviceptr c; uint32_t k, ntab;
    CUdeviceptr tab, snap_ram, snap_kmem;
    uint32_t lo_end, hi_start, snap_brk, nexec;
    uint64_t calls, restore_ns;
    uint32_t go, arrived, done, stop_all, call_brk, dead;
};
struct Mod { CUmodule m; CUfunction entry, serve; CUdeviceptr ctl, slot; CUstream serve_st; };

PyCtl *g_dctl = nullptr;
std::vector<Mod> g_mods;
CUstream g_stream = nullptr;
std::vector<CUdeviceptr> g_allocs;   // device memory of the in-context mode, freed if it cannot start
CUresult npy_alloc(CUdeviceptr *p, size_t n) {
    CUresult e = cuMemAlloc(p, n);
    if (e == CUDA_SUCCESS) g_allocs.push_back(*p);
    return e;
}
const uint32_t kThreads = 64;   // executor threads per slot (one is used up by each exit()/_exit()/kill)
// MPS sidecar state (when AGENTD_NPY_MPS=1)
bool g_mps = false;
uint8_t *g_mps_host = nullptr;
size_t g_mps_bytes = 0;
pid_t g_mps_pid = -1;
std::string g_mps_shm;

#define NCK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char *s_ = "?"; cuGetErrorString(e_, &s_); fprintf(stderr, "npyvm: %s at %s:%d\n", s_, __FILE__, __LINE__); return nullptr; } } while (0)

// Fast GPU snapshot kernel: copies all ntab global entries [src, dst, len] into the snapshot slab in one launch.
__global__ void npy_snapshot_globals_kernel(const uint64_t *tab, uint32_t ntab) {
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

// Writable globals of a module (ELF symtab: .nv.global / .nv.global.init, except gcpu_ctl).
// Uses 2-probe ELF section linearity (4 driver calls instead of ~23k cuModuleGetGlobal calls per slot).
bool globals(const std::vector<char> &img, CUmodule m, std::vector<std::pair<CUdeviceptr, size_t>> &out) {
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
}  // namespace

extern "C" int pyvm_enabled() { return g_dctl != nullptr; }
static size_t g_stack = 0;
extern "C" size_t pyvm_stack_bytes() { return g_dctl && !g_mps ? g_stack : 0; }

static void *prepare_slots(uint32_t nslots, uint64_t budget) {
    const char *cub = getenv("AGENTD_PYTHON_NATIVE"), *usr = getenv("AGENTD_NPY_USR");
    if (!cub || !*cub || !usr || !*usr || !nslots) return nullptr;
    const double t_begin = (double)clock() / CLOCKS_PER_SEC;
    FILE *f = fopen(cub, "rb");
    if (!f) { fprintf(stderr, "npyvm: cannot open %s: python3 stays unavailable\n", cub); return nullptr; }
    fseek(f, 0, SEEK_END); long cn = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> img(cn);
    if (fread(img.data(), 1, cn, f) != (size_t)cn) { fclose(f); return nullptr; }
    fclose(f);
    const uint32_t ram_mib = getenv("AGENTD_NPY_RAM_MIB") ? (uint32_t)atoi(getenv("AGENTD_NPY_RAM_MIB")) : 256;
    const char *mps_env = getenv("AGENTD_NPY_MPS");
    if (mps_env && atoi(mps_env)) {
        // Spawn isolated MPS sidecar (npyvm-mps) with small SM percentage so its 256 KiB stack takes 2 GiB
        // instead of 54 GiB, and agentd keeps its own small stack. Note that MPS isolates memory, not faults: a GPU fault in
        // python3 would end every client of the GPU, the model server included (hence the guards in vm/native).
        char bname[64], bpath[128];
        snprintf(bname, sizeof bname, "gcpu-npy-mps-%d", (int)getpid());
        snprintf(bpath, sizeof bpath, "/dev/shm/%s", bname);
        g_mps_shm = bpath;
        g_mps_bytes = npy_mps_total_bytes(nslots);
        int fd = open(bpath, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || ftruncate(fd, (off_t)g_mps_bytes) != 0) { fprintf(stderr, "npyvm: cannot create %s\n", bpath); return nullptr; }
        g_mps_host = (uint8_t *)mmap(nullptr, g_mps_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (g_mps_host == MAP_FAILED) { g_mps_host = nullptr; return nullptr; }
        memset(g_mps_host, 0, g_mps_bytes);
        NCK(cuMemHostRegister(g_mps_host, g_mps_bytes, CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE));
        CUdeviceptr dbase_u = 0;
        NCK(cuMemHostGetDevicePointer(&dbase_u, g_mps_host, 0));
        uint8_t *dbase = (uint8_t *)dbase_u;

        PyCtl *hc = (PyCtl *)(g_mps_host + NPY_MPS_CTL_OFF);
        hc->magic = PY_MPS_MAGIC; hc->nslots = nslots;
        hc->ram_size = (uint32_t)NPY_MPS_WS_CAP; hc->ksize = (uint32_t)NPY_MPS_OV_CAP;
        hc->ocap = (uint32_t)NPY_MPS_OUT_CAP; hc->budget = budget;
        hc->jobs = (PyJob *)(dbase + NPY_MPS_JOBS_OFF);
        PyJob *hj = (PyJob *)(g_mps_host + NPY_MPS_JOBS_OFF);
        for (uint32_t k = 0; k < nslots; k++) {
            hj[k].reqbuf = dbase + npy_mps_req_off(k); hj[k].reqcap = (uint32_t)NPY_MPS_REQ_CAP;
            hj[k].inbuf  = dbase + npy_mps_in_off(k);  hj[k].incap  = (uint32_t)NPY_MPS_IN_CAP;
            hj[k].obuf[0] = dbase + npy_mps_out0_off(k); hj[k].obuf[1] = dbase + npy_mps_out1_off(k);
            hj[k].ram  = dbase + npy_mps_ws_off(k);
            hj[k].kmem = dbase + npy_mps_ov_off(k);
            hj[k].io.out[0] = hj[k].obuf[0]; hj[k].io.out[1] = hj[k].obuf[1]; hj[k].io.ocap = hc->ocap;
        }

        // Locate npyvm-mps binary next to this .so (or override with AGENTD_NPY_MPS_BIN)
        std::string bin;
        if (const char *eb = getenv("AGENTD_NPY_MPS_BIN")) bin = eb;
        else {
            Dl_info di;
            if (dladdr((void *)&pyvm_prepare, &di) && di.dli_fname) {
                bin = di.dli_fname;
                auto p = bin.rfind('/');
                bin = (p != std::string::npos ? bin.substr(0, p + 1) : "") + "npyvm-mps";
            } else bin = "sandbox/csrc/npyvm-mps";
        }
        int pfd[2];
        if (pipe(pfd) != 0) return nullptr;
        pid_t pid = fork();
        if (pid == 0) {
            prctl(PR_SET_PDEATHSIG, SIGTERM);
            close(pfd[0]);
            dup2(pfd[1], STDOUT_FILENO);
            close(pfd[1]);
            const char *pct = getenv("AGENTD_NPY_MPS_PCT");
            setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", pct && *pct ? pct : "4", 1);
            char s_slots[16], s_ram[16], s_bud[32], s_stk[32];
            snprintf(s_slots, sizeof s_slots, "%u", nslots);
            snprintf(s_ram, sizeof s_ram, "%u", ram_mib);
            snprintf(s_bud, sizeof s_bud, "%llu", (unsigned long long)budget);
            const char *stk = getenv("AGENTD_NPY_STACK");
            snprintf(s_stk, sizeof s_stk, "%s", stk && *stk ? stk : std::to_string(NPY_STACK).c_str());
            const char *argv[] = {bin.c_str(), "--shm", bname, "--cubin", cub, "--usr", usr,
                                  "--slots", s_slots, "--ram-mib", s_ram, "--budget", s_bud, "--stack", s_stk, nullptr};
            execv(bin.c_str(), (char *const *)argv);
            fprintf(stderr, "npyvm: execv %s failed\n", bin.c_str());
            _exit(127);
        }
        close(pfd[1]);
        char line[512] = {0}; size_t pos = 0;
        while (pos + 1 < sizeof line) {
            ssize_t r = read(pfd[0], line + pos, 1);
            if (r <= 0 || line[pos] == '\n') break;
            pos++;
        }
        close(pfd[0]);
        if (strncmp(line, "NPYVM_MPS_READY", 15) != 0) {
            fprintf(stderr, "npyvm: MPS sidecar failed to start (%s)\n", line);
            kill(pid, SIGTERM); waitpid(pid, nullptr, 0);
            cuMemHostUnregister(g_mps_host); munmap(g_mps_host, g_mps_bytes); unlink(bpath);
            g_mps_host = nullptr; return nullptr;
        }
        g_mps = true; g_mps_pid = pid;
        unlink(bpath); g_mps_shm.clear();   // both processes have it mapped: nothing is left behind however they end
        g_dctl = (PyCtl *)(dbase + NPY_MPS_CTL_OFF);
        fprintf(stderr, "npyvm: MPS isolated sidecar ready: %s\n", line);
        return g_dctl;
    }
    PyCtl H; memset(&H, 0, sizeof H);
    H.magic = PY_MAGIC; H.nslots = nslots; H.ram_size = ram_mib << 20; H.ksize = rv::lx::KSIZE; H.budget = budget; H.ocap = 1u << 20;
    size_t npy_stack = getenv("AGENTD_NPY_STACK") ? (size_t)atol(getenv("AGENTD_NPY_STACK")) : 0;
    {   // in this context the stack is reserved for every thread the GPU can hold: take what fits
        size_t fr = 0, tot = 0; CUdevice dev; int sms = 0;
        NCK(cuMemGetInfo(&fr, &tot)); NCK(cuCtxGetDevice(&dev));
        NCK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
        const size_t slots = (size_t)nslots * (2 * ((size_t)H.ram_size + H.ksize) + (64u << 20));
        for (size_t s : {256, 192, 128, 96, 64})
            if (!npy_stack && (s == 64 || (size_t)sms * 2048 * (s << 10) + slots < fr / 2)) npy_stack = s << 10;
        const size_t need = (size_t)sms * 2048 * npy_stack + (size_t)nslots * (2 * ((size_t)H.ram_size + H.ksize) + (64u << 20));
        if (need > fr) {
            fprintf(stderr, "npyvm: not enough device memory: python3 in agentd's own context needs %.1f GiB (mostly its stack), "
                            "%.1f GiB are free. Use AGENTD_NPY_MPS=1 (about 2 GiB of stack; needs an MPS daemon) or a lower --gpu-mem\n",
                    need / 1073741824.0, fr / 1073741824.0);
            return nullptr;
        }
    }
    std::vector<uint8_t> fsimg = rv::build_fs({{"/usr", usr}}, "/", false);
    CUdeviceptr dfs; NCK(npy_alloc(&dfs, fsimg.size())); NCK(cuMemcpyHtoD(dfs, fsimg.data(), fsimg.size()));
    H.fs = (const uint8_t *)dfs;
    // environment of INIT: LANG / HOME / PATH like the rv32 zygote (+ an empty auxv)
    const char *env[] = {"LANG=C.UTF-8", "HOME=/workspace", "PATH=/usr/bin:/bin"};
    std::string blob; std::vector<size_t> offs;
    for (const char *e : env) { offs.push_back(blob.size()); blob += e; blob.push_back(0); }
    const size_t a0 = blob.size(); blob += "/usr/bin/python3"; blob.push_back(0);
    CUdeviceptr dstr; NCK(npy_alloc(&dstr, blob.size())); NCK(cuMemcpyHtoD(dstr, blob.data(), blob.size()));
    std::vector<uint64_t> ep; for (size_t o : offs) ep.push_back(dstr + o);
    ep.push_back(0); ep.push_back(6); ep.push_back(4096); ep.push_back(0); ep.push_back(0);
    CUdeviceptr denv; NCK(npy_alloc(&denv, ep.size() * 8)); NCK(cuMemcpyHtoD(denv, ep.data(), ep.size() * 8));
    std::vector<PyJob> jobs(nslots);
    memset(jobs.data(), 0, sizeof(PyJob) * nslots);
    g_mods.resize(nslots);
    PyJob *dj; NCK(npy_alloc((CUdeviceptr *)&dj, sizeof(PyJob) * nslots));
    H.jobs = dj;
    NCK(npy_alloc((CUdeviceptr *)&g_dctl, sizeof(PyCtl)));
    // 1. every slot: load the module, allocate its process, start INIT (all slots in parallel)
    std::vector<CUstream> st(nslots);
    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = g_mods[k];
        NCK(cuModuleLoadData(&M.m, img.data()));
        npy_set_stack(M.m, npy_stack);
        NCK(cuModuleGetFunction(&M.entry, M.m, "gcpu_entry"));
        NCK(cuModuleGetFunction(&M.serve, M.m, "gcpu_serve"));
        NCK(cuFuncLoad(M.serve));   // now: CUDA's lazy loading would wait for an idle device behind the resident loop
        size_t n; NCK(cuModuleGetGlobal(&M.ctl, &n, M.m, "gcpu_ctl"));
        PyJob &J = jobs[k];
        NCK(npy_alloc((CUdeviceptr *)&J.ram, H.ram_size)); NCK(cuMemsetD8((CUdeviceptr)J.ram, 0, H.ram_size));
        NCK(npy_alloc((CUdeviceptr *)&J.kmem, H.ksize)); NCK(cuMemsetD8((CUdeviceptr)J.kmem, 0, H.ksize));
        J.reqcap = 64u << 10; J.incap = 4u << 20;
        NCK(npy_alloc((CUdeviceptr *)&J.reqbuf, J.reqcap)); NCK(npy_alloc((CUdeviceptr *)&J.inbuf, J.incap));
        NCK(npy_alloc((CUdeviceptr *)&J.obuf[0], H.ocap)); NCK(npy_alloc((CUdeviceptr *)&J.obuf[1], H.ocap));
        J.io.out[0] = J.obuf[0]; J.io.out[1] = J.obuf[1]; J.io.ocap = H.ocap;
        NCtlH c; memset(&c, 0, sizeof c);
        c.magic = 0x5654414e55504347ull; c.ram = (CUdeviceptr)J.ram; c.kmem = (CUdeviceptr)J.kmem; c.fs = dfs;
        c.io = (CUdeviceptr)&dj[k].io; c.ram_size = H.ram_size; c.op = 1; c.brk_lo = c.brk = 1u << 20;
        c.brk_hi = H.ram_size - (64u << 10); c.hart = k; c.envp = denv; c.argv0 = dstr + a0;
        NCK(cuMemcpyHtoD(M.ctl, &c, sizeof c));
    }
    // INIT and CALL need the stack the program was told about (agentd.cu does not lower it afterwards).
    NCK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, npy_stack));
    g_stack = npy_stack;
    NCK(cuMemcpyHtoD((CUdeviceptr)dj, jobs.data(), sizeof(PyJob) * nslots));
    for (uint32_t k = 0; k < nslots; k++) {
        NCK(cuStreamCreate(&st[k], CU_STREAM_NON_BLOCKING));
        NCK(cuLaunchKernel(g_mods[k].entry, 1, 1, 1, 1, 1, 1, 0, st[k], nullptr, nullptr));
    }
    NCK(cuCtxSynchronize());
    // 2. snapshots and slot descriptors
    size_t gbytes = 0, ntab = 0;
    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = g_mods[k];
        PyJob &J = jobs[k];
        NCtlH c; NCK(cuMemcpyDtoH(&c, M.ctl, sizeof c));
        if (c.state != 1 || c.ret != 0) {
            fprintf(stderr, "npyvm: slot %u: INIT failed (state %u, ret %d); python3 stays unavailable\n", k, c.state, c.ret);
            return nullptr;
        }
        std::vector<std::pair<CUdeviceptr, size_t>> gl;
        if (!globals(img, M.m, gl)) { fprintf(stderr, "npyvm: cannot list the module's globals\n"); return nullptr; }
        // Pack all writable globals (8-byte aligned so gcpu_serve uses 64-bit copies) into one slab,
        // and snapshot all ~23k globals in ONE GPU kernel launch instead of 23k host cuMemcpyDtoDAsync calls.
        size_t slab_bytes = 0;
        for (auto &[p, n] : gl) slab_bytes += (n + 7) & ~size_t(7);
        CUdeviceptr slab = 0;
        NCK(npy_alloc(&slab, slab_bytes ? slab_bytes : 8));
        std::vector<uint64_t> tab;
        tab.reserve(gl.size() * 3);
        size_t off = 0;
        for (auto &[p, n] : gl) {
            CUdeviceptr s = slab + off;
            tab.push_back(p); tab.push_back(s); tab.push_back(n);
            off += (n + 7) & ~size_t(7);
            gbytes += n;
        }
        ntab = gl.size();
        NSlotH S; memset(&S, 0, sizeof S);
        S.c = (CUdeviceptr)g_dctl; S.k = k; S.ntab = (uint32_t)gl.size();
        NCK(npy_alloc(&S.tab, tab.size() * 8));
        NCK(cuMemcpyHtoDAsync(S.tab, tab.data(), tab.size() * 8, st[k]));
        npy_snapshot_globals_kernel<<<64, 256, 0, (cudaStream_t)st[k]>>>((const uint64_t *)S.tab, S.ntab);
        NCK(npy_alloc(&S.snap_ram, H.ram_size)); NCK(cuMemcpyDtoDAsync(S.snap_ram, (CUdeviceptr)J.ram, H.ram_size, st[k]));
        NCK(npy_alloc(&S.snap_kmem, H.ksize)); NCK(cuMemcpyDtoDAsync(S.snap_kmem, (CUdeviceptr)J.kmem, H.ksize, st[k]));
        NCK(cuStreamSynchronize(st[k]));
        uint32_t mlow = 0; NCK(cuMemcpyDtoH(&mlow, (CUdeviceptr)J.kmem + rv::lx::K_MLOW, 4));
        S.lo_end = (c.brk + 4095) & ~4095u; S.hi_start = mlow & ~4095u; S.snap_brk = c.brk;
        NCK(npy_alloc(&M.slot, sizeof S)); NCK(cuMemcpyHtoD(M.slot, &S, sizeof S));
        NCK(cuStreamCreate(&M.serve_st, CU_STREAM_NON_BLOCKING));
        if (k == 0)
            fprintf(stderr, "npyvm: zygote: brk %.1f MiB, mmap region %.1f MiB, %zu globals %.1f MiB, INIT %.2f s\n",
                    (c.brk - c.brk_lo) / 1048576.0, (H.ram_size - S.hi_start) / 1048576.0, gl.size(), gbytes / 1048576.0,
                    (c.t1 - c.t0) / 1e9);
    }
    NCK(cuMemcpyHtoD((CUdeviceptr)g_dctl, &H, sizeof H));
    NCK(cuStreamCreate(&g_stream, CU_STREAM_NON_BLOCKING));
    for (auto s : st) cuStreamDestroy(s);
    int regs = 0, lmem = 0;
    cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, g_mods[0].serve); cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, g_mods[0].serve);
    fprintf(stderr, "npyvm: %s: %u slots (native CPython, one module each, %zu globals), RAM %u MiB per slot; gcpu_serve %d regs, %d B local; "
                    "boot %.1f s CPU\n", cub, nslots, ntab, ram_mib, regs, lmem, (double)clock() / CLOCKS_PER_SEC - t_begin);
    return g_dctl;
}

// Every way to fail must leave nothing behind: agentd goes on without python3, and a half-built slot folded into the
// resident graph would fault there and take the whole system (chat included) down with it.
extern "C" void *pyvm_prepare(uint32_t nslots, uint64_t budget) {
    void *r = prepare_slots(nslots, budget);
    if (r) return r;
    const bool asked = getenv("AGENTD_PYTHON_NATIVE") && *getenv("AGENTD_PYTHON_NATIVE");
    for (auto &M : g_mods) if (M.m) cuModuleUnload(M.m);
    for (CUdeviceptr p : g_allocs) cuMemFree(p);
    g_mods.clear(); g_allocs.clear(); g_dctl = nullptr; g_mps = false;
    if (asked) fprintf(stderr, "npyvm: python3 stays unavailable\n");
    return nullptr;
}

extern "C" int pyvm_set_stop(const uint32_t *dev_flag) {
    if (!g_dctl) return 0;
    if (g_mps) return 0;   // MPS sidecar watches bridge PyCtl.stop directly
    return cuMemcpyHtoD((CUdeviceptr)g_dctl + offsetof(PyCtl, stopp), &dev_flag, sizeof(dev_flag)) == CUDA_SUCCESS ? 0 : -1;
}

extern "C" int pyvm_fold(void *graph) {
    if (!g_dctl || g_mps) return 0;   // MPS sidecar already running in its isolated context
    for (auto &M : g_mods) {
        void *args[] = {&M.slot};
        CUDA_KERNEL_NODE_PARAMS kp = {};
        kp.func = M.serve; kp.gridDimX = kp.gridDimY = kp.gridDimZ = 1; kp.blockDimX = kThreads; kp.blockDimY = kp.blockDimZ = 1;
        kp.kernelParams = args;
        CUgraphNode n;
        if (cuGraphAddKernelNode(&n, (CUgraph)graph, nullptr, 0, &kp) != CUDA_SUCCESS) { fprintf(stderr, "npyvm: fold failed\n"); return -1; }
    }
    return 0;
}

extern "C" int pyvm_launch(void *) {
    if (!g_dctl || g_mps) return 0;   // MPS sidecar already running in its isolated context
    for (auto &M : g_mods) {
        void *args[] = {&M.slot};
        if (cuLaunchKernel(M.serve, 1, 1, 1, kThreads, 1, 1, 0, M.serve_st, args, nullptr) != CUDA_SUCCESS) return -1;
    }
    return 0;
}

extern "C" void pyvm_stop() {
    if (!g_dctl) return;
    if (g_mps) {
        if (g_mps_host) *(volatile uint32_t *)(g_mps_host + offsetof(PyCtl, stop)) = 1;
        if (g_mps_pid > 0) { kill(g_mps_pid, SIGCONT); kill(g_mps_pid, SIGTERM); waitpid(g_mps_pid, nullptr, 0); g_mps_pid = -1; }
        if (g_mps_host) { cuMemHostUnregister(g_mps_host); munmap(g_mps_host, g_mps_bytes); g_mps_host = nullptr; }
        if (!g_mps_shm.empty()) { unlink(g_mps_shm.c_str()); g_mps_shm.clear(); }
        g_dctl = nullptr; g_mps = false;
        return;
    }
    uint32_t one = 1;
    cuMemcpyHtoDAsync((CUdeviceptr)g_dctl + offsetof(PyCtl, stop), &one, 4, g_stream);
    cuStreamSynchronize(g_stream);
    for (auto &M : g_mods) {
        if (M.serve_st) { cuStreamSynchronize(M.serve_st); cuStreamDestroy(M.serve_st); M.serve_st = nullptr; }
    }
    g_dctl = nullptr;
}
