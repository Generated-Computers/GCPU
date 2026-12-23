// npyvm.cu - python3 for agentd as native CPython on the GPU (vm/native): a drop-in for pyvm.cu with the same
// entry points and the same job-slot protocol (pyvm.h / vm/src/pyvm_abi.h), so agentd.cu is unchanged: its workers
// post PyJobs, and the overlay a call leaves in J->kmem / J->ram is committed into the VFS exactly as for pyvm.
//
// Instead of one rvvm interpreter block per slot, every slot is its own load of the native CPython module
// (AGENTD_PYTHON_NATIVE = python.cubin from vm/native/build.sh) with its own window of memory (npyvm_abi.h). At boot
// (host, before the resident graph runs) each module runs INIT (interpreter start + the native zygote), and its
// RAM and kernel area are snapshotted; gcpu_serve (vm/native/gcpu_rt.cpp), a persistent kernel
// per module and a root node of the resident graph, restores that snapshot on the GPU before every call.
// /usr comes from AGENTD_NPY_USR (a directory, built into the RVFS image here).
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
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
    CUdeviceptr c; uint32_t k, again;
    CUdeviceptr snap_ram, snap_kmem;
    uint32_t lo_end, hi_start, snap_brk, nexec;
    uint64_t calls, restore_ns;
    uint32_t go, arrived, done, stop_all, pad2, dead;
};
struct Mod { CUmodule m; CUfunction entry, serve; CUdeviceptr ctl, slot; CUstream serve_st; };

PyCtl *g_dctl = nullptr;
std::vector<Mod> g_mods;
CUstream g_stream = nullptr;
std::vector<CUdeviceptr> g_allocs, g_windows;   // device memory of the in-context mode, freed if it cannot start
CUresult npy_alloc(CUdeviceptr *p, size_t n) {
    CUresult e = cuMemAlloc(p, n);
    if (e == CUDA_SUCCESS) g_allocs.push_back(*p);
    return e;
}
// threads per slot: 128 executors (one is used up by each os._exit(), crash or kill) and a last warp that only watches
// (npy_serve_watcher in npyvm_abi.h; an older cubin uses 159 of them as executors)
const uint32_t kThreads = 160;
// MPS sidecar state (when AGENTD_NPY_MPS=1)
bool g_mps = false;
uint8_t *g_mps_host = nullptr;
size_t g_mps_bytes = 0;
pid_t g_mps_pid = -1;
std::string g_mps_shm;

#define NCK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char *s_ = "?"; cuGetErrorString(e_, &s_); fprintf(stderr, "npyvm: %s at %s:%d\n", s_, __FILE__, __LINE__); return nullptr; } } while (0)
// cuModuleLoadData of python3's cubin. A cubin runs only on its own GPU generation (the released package: compute
// capability 8.x); when it has no code for this GPU, say what to do instead of only "no kernel image is available".
static CUresult npy_load_module(CUmodule *m, const void *img, CUdevice dev, const char *who) {
    const CUresult e = cuModuleLoadData(m, img);
    if (e == CUDA_ERROR_NO_BINARY_FOR_GPU) {
        int ma = 0, mi = 0;
        cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        fprintf(stderr, "%s: the python3 cubin has no code for this GPU (compute capability %d.%d; the released package is for "
                "8.x). Build python3 for it: vm/native/build.sh with ARCH=sm_%d0 (docs/QWEN4_SETUP.md)\n", who, ma, mi, ma);
    }
    return e;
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
    H.magic = PY_MAGIC; H.nslots = nslots; H.ram_size = ((ram_mib + 1) & ~1u) << 20; H.ksize = rv::lx::KSIZE; H.budget = budget; H.ocap = 1u << 20;
    CUdevice dev; NCK(cuCtxGetDevice(&dev));
    size_t npy_stack = getenv("AGENTD_NPY_STACK") ? (size_t)atol(getenv("AGENTD_NPY_STACK")) : 0;
    {   // in this context the stack is reserved for every thread the GPU can hold: take what fits
        size_t fr = 0, tot = 0; int sms = 0;
        NCK(cuMemGetInfo(&fr, &tot));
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
    const std::vector<std::string> env = {"LANG=C.UTF-8", "HOME=/workspace", "PATH=/usr/bin:/bin"};    // of INIT
    std::vector<PyJob> jobs(nslots);
    memset(jobs.data(), 0, sizeof(PyJob) * nslots);
    g_mods.resize(nslots);
    PyJob *dj; NCK(npy_alloc((CUdeviceptr *)&dj, sizeof(PyJob) * nslots));
    H.jobs = dj;
    NCK(npy_alloc((CUdeviceptr *)&g_dctl, sizeof(PyCtl)));
    // INIT and CALL need the stack the program was told about (agentd.cu does not lower it afterwards).
    NCK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, npy_stack));
    g_stack = npy_stack;
    // 1. every slot: load the module, allocate its process, start INIT (all slots in parallel)
    std::vector<CUstream> st(nslots);
    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = g_mods[k];
        NCK(npy_load_module(&M.m, img.data(), dev, "npyvm"));
        NCK(cuModuleGetFunction(&M.entry, M.m, "gcpu_entry"));
        NCK(cuModuleGetFunction(&M.serve, M.m, "gcpu_serve"));
        NCK(cuFuncLoad(M.serve));   // now: CUDA's lazy loading would wait for an idle device behind the resident loop
        size_t n; NCK(cuModuleGetGlobal(&M.ctl, &n, M.m, "gcpu_ctl"));
        PyJob &J = jobs[k];
        NCK(npy_window((CUdeviceptr *)&J.ram, H.ram_size, dev)); g_windows.push_back((CUdeviceptr)J.ram);
        if (!npy_set_limits(M.m, npy_stack, (CUdeviceptr)J.ram)) { fprintf(stderr, "npyvm: %s is of another version of GCPU (get the current one: make python)\n", cub); return nullptr; }
        NCK(npy_alloc((CUdeviceptr *)&J.kmem, H.ksize)); NCK(cuMemsetD8((CUdeviceptr)J.kmem, 0, H.ksize));
        J.reqcap = 64u << 10; J.incap = 4u << 20;
        NCK(npy_alloc((CUdeviceptr *)&J.reqbuf, J.reqcap)); NCK(npy_alloc((CUdeviceptr *)&J.inbuf, J.incap));
        NCK(npy_alloc((CUdeviceptr *)&J.obuf[0], H.ocap)); NCK(npy_alloc((CUdeviceptr *)&J.obuf[1], H.ocap));
        J.io.out[0] = J.obuf[0]; J.io.out[1] = J.obuf[1]; J.io.ocap = H.ocap;
        NCtlH c; memset(&c, 0, sizeof c);
        c.magic = 0x5654414e55504347ull; c.ram = (CUdeviceptr)J.ram; c.kmem = (CUdeviceptr)J.kmem; c.fs = dfs;
        c.io = (CUdeviceptr)&dj[k].io; c.ram_size = H.ram_size; c.op = 1;      // (the program sets brk_lo and brk: behind its variables)
        c.brk_hi = H.ram_size - (64u << 10); c.hart = k;
        NCK(npy_env((CUdeviceptr)J.ram, env, "/usr/bin/python3", &c.envp, &c.argv0));
        NCK(cuMemcpyHtoD(M.ctl, &c, sizeof c));
    }
    NCK(cuMemcpyHtoD((CUdeviceptr)dj, jobs.data(), sizeof(PyJob) * nslots));
    for (uint32_t k = 0; k < nslots; k++) {
        NCK(cuStreamCreate(&st[k], CU_STREAM_NON_BLOCKING));
        NCK(cuLaunchKernel(g_mods[k].entry, 1, 1, 1, 1, 1, 1, 0, st[k], nullptr, nullptr));
    }
    NCK(cuCtxSynchronize());
    // 2. snapshots and slot descriptors
    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = g_mods[k];
        PyJob &J = jobs[k];
        NCtlH c; NCK(cuMemcpyDtoH(&c, M.ctl, sizeof c));
        if (c.state != 1 || c.ret != 0) {
            fprintf(stderr, "npyvm: slot %u: INIT failed (state %u, ret %d); python3 stays unavailable\n", k, c.state, c.ret);
            return nullptr;
        }
        NSlotH S; memset(&S, 0, sizeof S);
        S.c = (CUdeviceptr)g_dctl; S.k = k;
        NCK(npy_alloc(&S.snap_ram, H.ram_size)); NCK(cuMemcpyDtoDAsync(S.snap_ram, (CUdeviceptr)J.ram, H.ram_size, st[k]));
        NCK(npy_alloc(&S.snap_kmem, H.ksize)); NCK(cuMemcpyDtoDAsync(S.snap_kmem, (CUdeviceptr)J.kmem, H.ksize, st[k]));
        NCK(cuStreamSynchronize(st[k]));
        uint32_t mlow = 0; NCK(cuMemcpyDtoH(&mlow, (CUdeviceptr)J.kmem + rv::lx::K_MLOW, 4));
        S.lo_end = (c.brk + 4095) & ~4095u; S.hi_start = mlow & ~4095u; S.snap_brk = c.brk;
        NCK(npy_alloc(&M.slot, sizeof S)); NCK(cuMemcpyHtoD(M.slot, &S, sizeof S));
        NCK(cuStreamCreate(&M.serve_st, CU_STREAM_NON_BLOCKING));
        if (k == 0)
            fprintf(stderr, "npyvm: zygote: variables %.1f MiB, brk %.1f MiB, mmap region %.1f MiB, INIT %.2f s\n",
                    (c.brk_lo - NPY_DATA_OFF) / 1048576.0, (c.brk - c.brk_lo) / 1048576.0, (H.ram_size - S.hi_start) / 1048576.0,
                    (c.t1 - c.t0) / 1e9);
    }
    NCK(cuMemcpyHtoD((CUdeviceptr)g_dctl, &H, sizeof H));
    NCK(cuStreamCreate(&g_stream, CU_STREAM_NON_BLOCKING));
    for (auto s : st) cuStreamDestroy(s);
    int regs = 0, lmem = 0;
    cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, g_mods[0].serve); cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, g_mods[0].serve);
    fprintf(stderr, "npyvm: %s: %u slots (native CPython, one module each), RAM %u MiB per slot; gcpu_serve %d regs, %d B local; "
                    "boot %.1f s CPU\n", cub, nslots, ram_mib, regs, lmem, (double)clock() / CLOCKS_PER_SEC - t_begin);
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
    for (CUdeviceptr p : g_windows) npy_window_free(p);
    g_mods.clear(); g_allocs.clear(); g_windows.clear(); g_dctl = nullptr; g_mps = false;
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
