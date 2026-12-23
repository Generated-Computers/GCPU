// npyvm-mps: isolated CUDA MPS sidecar running native nvptx64 CPython (python_sql.cubin) for agentd.
//
// Runs under user-mode CUDA MPS with a small SM share (e.g. CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=4) so its
// 256 KiB per-thread CUDA stack reserves 2 GiB of VRAM instead of 54 GiB, and enforces hardware MMU
// separation from the LLM engine + agentd process. All per-call handoff runs GPU-to-GPU via mapped pinned
// /dev/shm memory (mps_proxy_kernel <-> agentd.cu).
//
// The GPU enforces each call's time limit. gcpu_serve's watcher thread ends a call at its next interruption point. A call
// inside a long C loop (a runaway regex, sum(itertools.count())) has none: when it is still running some seconds past its
// limit (AGENTD_NPY_GRACE_S), the bridge kernel answers the call and then ends, which takes the host processes out of
// their sleep to restart python3. Nothing on the host polls: the worker sleeps until the bridge kernel ends (an
// interrupt), its supervisor until the worker says so.
//
// Two processes: the worker that owns the GPU context, and a supervisor (no CUDA) that ends a worker with a runaway
// kernel and starts the next one. The other slots' requests are still in the bridge, so the new worker runs them again; a
// call changes nothing outside its own overlay, so running it twice is safe.
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <signal.h>
#include <errno.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "npyvm_mps.h"
#include "sbx_vfs.h"
#include "../../vm/src/pyvm_abi.h"
#include "../../vm/src/vm.h"
#include "../../vm/native/npyvm_abi.h"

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
    CUdeviceptr c; uint32_t k, again;
    CUdeviceptr snap_ram, snap_kmem;
    uint32_t lo_end, hi_start, snap_brk, nexec;
    uint64_t calls, restore_ns;
    uint32_t go, arrived, done, stop_all, pad2, dead;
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
    uint64_t grace_ns;  // how long past its limit a call may take to stop
    uint64_t *deadline; // gcpu_serve's deadline of the running call (NCtlH.deadline)
    uint32_t *quit;     // local VRAM, shared by the slots: the bridge kernel ends (a call cannot be interrupted)
};

__device__ __forceinline__ uint64_t now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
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

// Warp-cooperative aligned copy (32 threads/slot = coalesced 256-byte PCIe bursts!).
__device__ __forceinline__ void warp_cpy(uint8_t *dst, const uint8_t *src, uint32_t n, uint32_t lane) {
    const unsigned m = 0xffffffffu;
    uint64_t du = __shfl_sync(m, (unsigned long long)(uintptr_t)dst, 0);
    uint64_t su = __shfl_sync(m, (unsigned long long)(uintptr_t)src, 0);
    n = __shfl_sync(m, n, 0);
    dst = (uint8_t *)(uintptr_t)du;
    src = (const uint8_t *)(uintptr_t)su;
    if (n < 256) {
        if (lane == 0 && n) sbx_cpy_fast(dst, src, n);
        __syncwarp(m);
        return;
    }
    uint32_t lead = (uint32_t)((8u - ((uintptr_t)dst & 7u)) & 7u);
    if (lane < lead) dst[lane] = src[lane];
    dst += lead; src += lead; n -= lead;
    const uint32_t srem = (uint32_t)((uintptr_t)src & 7u);
    if (srem == 0) {
        uint64_t *d8 = (uint64_t *)dst; const uint64_t *s8 = (const uint64_t *)src;
        uint32_t q = n >> 3;
        for (uint32_t i = lane; i < q; i += 32) d8[i] = s8[i];
        uint32_t done = q << 3; dst += done; src += done; n -= done;
    } else {
        const uint64_t *s8 = (const uint64_t *)(src - srem);
        uint64_t *d8 = (uint64_t *)dst;
        const uint32_t shl = srem * 8u, shr = 64u - shl;
        uint32_t q = (n - 8u) >> 3;
        for (uint32_t i = lane; i < q; i += 32) {
            uint64_t lo = s8[i], hi = s8[i + 1];
            d8[i] = (lo >> shl) | (hi << shr);
        }
        uint32_t done = q << 3; dst += done; src += done; n -= done;
    }
    if (lane < n) dst[lane] = src[lane];
    __syncwarp(m);
}

// Persistent proxy kernel: 1 warp (32 threads) per slot. Bridges mapped pinned /dev/shm <-> local VRAM gcpu_serve.
__global__ void mps_proxy_kernel(ProxySlot *slots, uint32_t nslots) {
    const uint32_t k = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31u;
    const unsigned m = 0xffffffffu;
    if (k >= nslots) return;
    ProxySlot &P = slots[k];
    PyCtl *bc = P.bctl, *lc = P.lctl;
    PyJob *bj = P.bjob, *lj = P.ljob;
    SbxVfs *V = P.lvfs;
    // Wire V's backing arrays inside our local VRAM slab
    const uint32_t hcap = P.vfs_ino * 2u;
    const uint32_t pcap = P.vfs_ino * 128u;
    if (lane == 0) {
        uint8_t *mptr = P.lvfs_mem;
        V->ino = (SbxInode *)mptr; mptr += (size_t)P.vfs_ino * sizeof(SbxInode);
        V->htab = (uint32_t *)mptr; mptr += (size_t)hcap * sizeof(uint32_t);
        V->paths = mptr; mptr += pcap;
        V->data = mptr;
        V->ino_cap = P.vfs_ino; V->hcap = hcap; V->paths_cap = pcap; V->data_cap = P.vfs_data;
    }
    __syncwarp(m);

    auto time_up = [&]() {                    // answer the call: its time is up, no output, no files changed
        bj->io.on[0] = bj->io.on[1] = 0; bj->end = PY_BUDGET; bj->exit_code = 137; bj->cause = bj->pc = 0; bj->icount = 0;
        wr32(P.bov, 0);
        __threadfence_system();
        st_rel_sys(&bj->state, PJ_DONE);
    };
    bool lvfs_valid = false;
    for (;;) {
        uint32_t go = 0;
        if (lane == 0) {
            while (ld_acq_sys(&bj->state) != PJ_RUN) {
                if (ld_acq_sys(&bc->stop)) {
                    st_rel_gpu(&lc->stop, 1u);
                    go = 2; break;
                }
                if (ld_acq_gpu(P.quit)) { go = 2; break; }
                __nanosleep(5000);
            }
            if (go == 0) {
                const uint64_t end_by = bj->t_end;
                if (end_by && now_ns() >= end_by) { time_up(); go = 1; }   // its caller has given up already
            }
        }
        __syncwarp(m);                               // (memory order: the lanes read what lane 0's acquire saw)
        go = __shfl_sync(m, go, 0);
        if (go == 2) return;
        if (go == 1) continue;

        uint32_t rn = 0, in_n = 0;
        if (lane == 0) {
            bj->pad = 1;
            rn = bj->io.req_n < lj->reqcap ? bj->io.req_n : lj->reqcap;
            in_n = bj->io.in_n < lj->incap ? bj->io.in_n : lj->incap;
        }
        // 1. Copy request and stdin from shared pinned bridge into local VRAM (warp-parallel)
        warp_cpy(lj->reqbuf, P.breq, rn, lane);
        warp_cpy(lj->inbuf, P.bin, in_n, lane);

        // 2. Unpack serialized workspace into local VRAM SbxVfs (warp-parallel; skip if unchanged and lvfs_valid on this worker)
        uint32_t hdr = 0, o = 4;
        if (lane == 0) {
            bj->pad = 2;
            hdr = rd32(P.bws);
        }
        hdr = __shfl_sync(m, hdr, 0);
        const bool reuse = (hdr & 0x40000000u) != 0 && lvfs_valid;
        const uint32_t nfiles = hdr & 0x3fffffffu;
        if (!reuse) {
            for (uint32_t i = lane; i < hcap; i += 32) V->htab[i] = 0;
            __syncwarp(m);
            if (lane == 0) {
                V->n_ino = 0; V->paths_used = 0; V->data_used = 0; V->data_live = 0;
                V->clock = 1; V->err = 0; V->sealed = 0;
                sbx_vfs_init(V);
            }
            for (uint32_t i = 0; i < nfiles; i++) {
                uint8_t *fdst = nullptr; const uint8_t *fsrc = nullptr; uint32_t flen = 0;
                uint32_t stop_unpack = 0;
                if (lane == 0) {
                    if (o + 12 > NPY_MPS_WS_CAP) { stop_unpack = 1; }
                    else {
                        const uint32_t fl = rd32(P.bws + o); o += 4;
                        const uint32_t pl = rd32(P.bws + o); o += 4;
                        if (o + pl + 4 > NPY_MPS_WS_CAP) { stop_unpack = 1; }
                        else {
                            const uint8_t *path = P.bws + o; o += pl;
                            const uint32_t dl = rd32(P.bws + o); o += 4;
                            if (o + dl > NPY_MPS_WS_CAP) { stop_unpack = 1; }
                            else {
                                const uint8_t *data = P.bws + o; o += dl;
                                if (fl & SBX_I_DIR) {
                                    sbx_vfs_parents(V, path, pl);
                                    sbx_vfs_get(V, path, pl, true);
                                } else {
                                    int idx = sbx_vfs_write(V, path, pl, path, 0);
                                    if (idx >= 0 && dl && V->data_used + dl <= V->data_cap) {
                                        SbxInode *I = &V->ino[idx];
                                        I->data_off = V->base_data_len + V->data_used;
                                        I->size = dl;
                                        fdst = V->data + V->data_used;
                                        fsrc = data;
                                        flen = dl;
                                        V->data_used += dl;
                                        V->data_live += dl;
                                    } else if (idx >= 0 && dl) {
                                        V->err = 1;
                                    }
                                }
                            }
                        }
                    }
                }
                if (__shfl_sync(m, stop_unpack, 0)) break;
                if (__shfl_sync(m, flen, 0)) warp_cpy(fdst, fsrc, flen, lane);
            }
            lvfs_valid = true;
        }
        if (lane == 0) wr32(P.bws, 0x80000000u | nfiles);   // mark lvfs cached while preserving nfiles in bits 0..29

        // 3 & 4. Dispatch to local gcpu_serve and wait for it to finish (lane 0)
        uint32_t quit_now = 0;
        if (lane == 0) {
            bj->pad = 3;
            lj->io.req = lj->reqbuf; lj->io.req_n = rn;
            lj->io.in = in_n ? lj->inbuf : nullptr; lj->io.in_n = in_n;
            lj->io.out[0] = lj->obuf[0]; lj->io.out[1] = lj->obuf[1];
            lj->io.ocap = lc->ocap; lj->io.on[0] = lj->io.on[1] = 0;
            lj->io.merged = bj->io.merged;
            lj->io.ws = (const rv::lx::WsVfs *)V;
            lj->io.seed = bj->io.seed;
            const uint64_t t0 = now_ns();
            const uint64_t end_by = bj->t_end;
            uint64_t budget = bj->budget ? bj->budget : lc->budget;          // 6 "instructions" per us of GPU time
            if (end_by) {
                const uint64_t left = end_by > t0 ? (end_by - t0) / 1000ull * 6ull : 0ull;
                if (left < budget) budget = left ? left : 1ull;
            }
            lj->budget = budget;
            lj->end = 0;
            lj->t_post = bj->t_post;
            __threadfence();
            st_rel_gpu(&lj->state, PJ_RUN);

            bj->pad = 4;
            uint64_t limit = t0 + budget * 1000ull / 6ull + P.grace_ns;
            bool stopping = false;
            while (ld_acq_gpu(&lj->state) != PJ_DONE) {
                const uint64_t t = now_ns();
                if (!stopping && ld_acq_sys(&bc->stop)) {                    // the watcher ends the call
                    stopping = true;
                    st_rel_gpu(&lc->stop, 1u);
                    if (t + P.grace_ns < limit) limit = t + P.grace_ns;
                }
                const uint64_t e = *(volatile uint64_t *)&bj->t_end;          // the caller ends the call early (task cancelled)
                if (e && e < t) {
                    asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(P.deadline), "l"(1ull) : "memory");
                    if (e + P.grace_ns < limit) limit = e + P.grace_ns;
                }
                if (ld_acq_gpu(P.quit)) { quit_now = 1; break; }             // (the next worker runs this call again)
                if (t > limit) {                                             // nothing on the GPU can interrupt it
                    bc->NPY_MPS_ENDED = NPY_MPS_STUCK;
                    time_up();
                    st_rel_gpu(P.quit, 1u);
                    quit_now = 1; break;
                }
                __nanosleep(5000);
            }
        }
        __syncwarp(m);
        if (__shfl_sync(m, quit_now, 0)) return;

        // 5. Copy stdout/stderr + status + compact overlay back to shared pinned bridge (warp-parallel)
        uint32_t n0 = 0, n1 = 0;
        if (lane == 0) {
            bj->pad = 5;
            const uint32_t ocap = NPY_MPS_OUT_CAP;
            n0 = lj->io.on[0] < ocap ? lj->io.on[0] : ocap;
            n1 = lj->io.on[1] < ocap ? lj->io.on[1] : ocap;
        }
        warp_cpy(P.bout0, lj->obuf[0], n0, lane);
        warp_cpy(P.bout1, lj->obuf[1], n1, lane);

        namespace lx = rv::lx;
        uint32_t oo = 4, on = 0, ohi = 0;
        if (lane == 0) ohi = lx::ov_count_raw(*(const uint32_t *)(lj->kmem + lx::K_OVL_HI));
        ohi = __shfl_sync(m, ohi, 0);
        for (uint32_t i = 0; i < ohi; i++) {
            uint8_t *fdst = nullptr; const uint8_t *fsrc = nullptr; uint32_t flen = 0;
            uint32_t stop_ov = 0;
            if (lane == 0) {
                const uint8_t *e = lj->kmem + lx::ov(i);
                const uint32_t fl = *(const uint32_t *)(e + lx::OF_FLAGS);
                if (fl & lx::OV_USED) {
                    const uint32_t pl = *(const uint32_t *)(e + lx::OF_PLEN);
                    const uint8_t *ep = e + lx::OF_PATH;
                    const bool is_file = !(fl & (lx::OV_DIR | lx::OV_WHITEOUT));
                    const uint32_t addr = is_file ? *(const uint32_t *)(e + lx::OF_ADDR) : 0u;
                    const uint32_t sz   = (is_file && addr) ? *(const uint32_t *)(e + lx::OF_SIZE) : 0u;
                    if (oo + 12u + pl + sz > NPY_MPS_OV_CAP) { stop_ov = 1; }
                    else {
                        wr32(P.bov + oo, fl); oo += 4;
                        wr32(P.bov + oo, pl); oo += 4;
                        sbx_cpy_fast(P.bov + oo, ep, pl); oo += pl;
                        wr32(P.bov + oo, sz); oo += 4;
                        if (sz) { fdst = P.bov + oo; fsrc = lj->ram + addr; flen = sz; oo += sz; }
                        on++;
                    }
                }
            }
            if (__shfl_sync(m, stop_ov, 0)) break;
            if (__shfl_sync(m, flen, 0)) warp_cpy(fdst, fsrc, flen, lane);
        }

        if (lane == 0) {
            bj->io.on[0] = n0; bj->io.on[1] = n1;
            bj->end = lj->end; bj->exit_code = lj->exit_code;
            bj->cause = lj->cause; bj->tval = lj->tval; bj->pc = lj->pc;
            bj->icount = lj->icount; bj->t_start = lj->t_start; bj->t_end = lj->t_end;
            wr32(P.bov, on);

            // statistics (gcpu_serve's own leave out the calls that end in exit())
            atomicAdd(&bc->calls, 1ull); atomicAdd(&bc->instr, (unsigned long long)lj->icount);
            atomicAdd(&bc->run_ns, (unsigned long long)(lj->t_end - lj->t_start)); atomicAdd(&bc->wait_ns, (unsigned long long)(lj->t_start - lj->t_post));

            st_rel_gpu(&lj->state, PJ_FREE);
            __threadfence_system();
            st_rel_sys(&bj->state, PJ_DONE);
        }
        __syncwarp(m);
    }
}

static PyCtl *g_bridge;            // host view
static int g_wake[2] = {-1, -1};   // supervisor: a signal arrived
static void on_sig(int) {          // the system goes down: the GPU side sees `stop` and ends
    if (g_bridge) __atomic_store_n(&g_bridge->stop, 1u, __ATOMIC_RELEASE);
    if (g_wake[1] >= 0 && write(g_wake[1], "T", 1) < 0) {}
}
}  // namespace

#define CK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char *s_ = "?"; cuGetErrorString(e_, &s_); fprintf(stderr, "npyvm-mps: %s at %s:%d\n", s_, __FILE__, __LINE__); return 1; } } while (0)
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

static std::string mps_ctl(const std::string &cmd) {
    std::string out; char b[256];
    FILE *p = popen(("echo '" + cmd + "' | timeout 10 nvidia-cuda-mps-control 2>/dev/null").c_str(), "r");
    if (!p) return out;
    while (fgets(b, sizeof b, p)) out += b;
    if (pclose(p) != 0) out.clear();
    return out;
}
// End a worker whose kernels may still run. Never a plain kill: an MPS client that dies with work on the GPU faults
// every other client of that GPU, the model server included. terminate_client ends this client's work alone.
// Returns false (and leaves the worker running) if MPS does not confirm it.
static bool end_worker(pid_t w) {
    const std::string srv = mps_ctl("get_server_list");
    bool done = false;
    for (size_t i = 0; i < srv.size();) {
        const size_t e = srv.find_first_of(" \n", i);
        const std::string s = srv.substr(i, e == std::string::npos ? e : e - i);
        if (!s.empty() && s.find_first_not_of("0123456789") == std::string::npos &&
            mps_ctl("get_client_list " + s).find(std::to_string(w)) != std::string::npos)
            done = !mps_ctl("terminate_client " + s + " " + std::to_string(w)).empty() || done;
        if (e == std::string::npos) break;
        i = e + 1;
    }
    if (!done) return false;
    usleep(200000);
    kill(w, SIGKILL); waitpid(w, nullptr, 0);
    return true;
}
static double now_s() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// The supervisor: returns the exit status of the sidecar. It sleeps until the worker sends a byte ('R' ready, 'S' a call
// cannot be interrupted) or ends (end of file), or until a signal arrives.
static int supervise(int argc, char **argv, int fd, uint8_t *hbase, uint32_t nslots) {
    PyCtl *bc = (PyCtl *)hbase;
    PyJob *bj = (PyJob *)(hbase + NPY_MPS_JOBS_OFF);
    auto stopping = [&] { return __atomic_load_n(&bc->stop, __ATOMIC_ACQUIRE) != 0; };
    int ev = -1;
    auto spawn = [&]() -> pid_t {
        int pf[2];
        if (ev >= 0) close(ev);
        if (pipe2(pf, O_CLOEXEC) != 0) { ev = -1; return -1; }
        char sfd[16], sev[16]; snprintf(sfd, sizeof sfd, "%d", fd); snprintf(sev, sizeof sev, "%d", pf[1]);
        std::vector<char *> av(argv, argv + argc);
        for (const char *a : {"--worker-fd", (const char *)sfd, "--event-fd", (const char *)sev}) av.push_back((char *)a);
        av.push_back(nullptr);
        for (uint32_t k = 0; k < nslots; k++) bj[k].pad = 0;
        bc->NPY_MPS_ENDED = 0;
        const pid_t p = fork();
        if (p == 0) { prctl(PR_SET_PDEATHSIG, SIGTERM); fcntl(pf[1], F_SETFD, 0); execv("/proc/self/exe", av.data()); _exit(127); }
        close(pf[1]); ev = pf[0];
        return p;
    };
    auto down = [&](pid_t w) { if (w > 0 && !end_worker(w)) { kill(w, SIGKILL); waitpid(w, nullptr, 0); } };   // do not stay behind
    int early = 0;                                         // workers in a row that ended before they were ready
    bool ready = false;
    double until = 0;                                      // the system goes down: when to stop waiting for the worker
    pid_t w = spawn();
    while (w > 0) {
        if (stopping() && until == 0) until = now_s() + 8;
        pollfd pf[2] = {{ev, POLLIN, 0}, {g_wake[0], POLLIN, 0}};
        const double left = until - now_s();
        const int n = poll(pf, 2, until == 0 ? -1 : left > 0 ? (int)(left * 1000) + 1 : 0);
        if (n < 0 && errno == EINTR) continue;
        char c = 0;
        if (n > 0 && pf[1].revents && read(g_wake[0], &c, 1) < 0) {}
        if (n == 0) { down(w); return 0; }
        if (!pf[0].revents) continue;
        c = 0;
        const bool ended = read(ev, &c, 1) <= 0;
        if (!ended && c == 'R') { ready = true; early = 0; continue; }
        if (ended) {
            waitpid(w, nullptr, 0); w = -1;
            if (stopping()) return 0;
            for (uint32_t k = 0; k < nslots; k++)          // a crash: do not run the calls it was at again
                if (__atomic_load_n(&bj[k].state, __ATOMIC_ACQUIRE) == PJ_RUN && bj[k].pad) {
                    bj[k].io.on[0] = bj[k].io.on[1] = 0; bj[k].end = PY_FAULT; bj[k].exit_code = 139; bj[k].cause = bj[k].pc = 0; bj[k].icount = 0;
                    memset(hbase + npy_mps_ov_off(k), 0, 4);
                    __atomic_store_n(&bj[k].state, (uint32_t)PJ_DONE, __ATOMIC_RELEASE);
                }
            if (!ready && ++early >= 3) { fprintf(stderr, "npyvm-mps: the worker does not start: python3 stays unavailable\n"); break; }
        } else if (stopping()) { down(w); return 0; }
        else if (!end_worker(w)) { fprintf(stderr, "npyvm-mps: a call cannot be interrupted and MPS cannot end it: python3 stays unavailable\n"); break; }
        fprintf(stderr, "npyvm-mps: %s; starting a new worker\n", ended ? "the worker ended" : "a call could not be interrupted");
        ready = false;
        w = spawn();
    }
    __atomic_store_n(&bc->NPY_MPS_GONE, 1u, __ATOMIC_RELEASE);         // never let an agent wait for it
    while (w > 0 && !stopping()) { char c; if (read(g_wake[0], &c, 1) < 0 && errno != EINTR) break; }
    down(w);
    return 1;
}

int main(int argc, char **argv) {
    const char *shm = nullptr, *cub = nullptr, *usr = nullptr;
    int wfd = -1, evfd = -1;
    uint32_t nslots = 1, ram_mib = 256;
    uint64_t budget = 400000000ull;
    size_t npy_stack = NPY_STACK;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shm") && i + 1 < argc) shm = argv[++i];
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc) cub = argv[++i];
        else if (!strcmp(argv[i], "--usr") && i + 1 < argc) usr = argv[++i];
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) nslots = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ram-mib") && i + 1 < argc) ram_mib = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--budget") && i + 1 < argc) budget = (uint64_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--stack") && i + 1 < argc) npy_stack = (size_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--worker-fd") && i + 1 < argc) wfd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--event-fd") && i + 1 < argc) evfd = atoi(argv[++i]);
    }
    if (!shm || !cub || !usr || !nslots) {
        fprintf(stderr, "usage: npyvm-mps --shm NAME --cubin PATH --usr DIR --slots N [--ram-mib M] [--budget B]\n");
        return 2;
    }

    char path[256];
    snprintf(path, sizeof path, "/dev/shm/%s", shm);
    int fd = wfd >= 0 ? wfd : open(path, O_RDWR);          // a restarted worker: the name is gone by then, the fd is not
    if (fd < 0) { perror("npyvm-mps: open bridge"); return 1; }
    size_t bsize = npy_mps_total_bytes(nslots);
    uint8_t *hbase = (uint8_t *)mmap(nullptr, bsize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (hbase == MAP_FAILED) { perror("npyvm-mps: mmap bridge"); return 1; }
    if (wfd < 0 && pipe2(g_wake, O_CLOEXEC) != 0) { perror("npyvm-mps: pipe"); return 1; }
    g_bridge = (PyCtl *)hbase;
    signal(SIGINT, on_sig); signal(SIGTERM, on_sig); signal(SIGPIPE, SIG_IGN);
    if (wfd < 0) return supervise(argc, argv, fd, hbase, nslots);
    close(fd);
    // A hardware queue for every kernel that runs for long (the bridge, and one per slot) and some more: with the few that an MPS
    // client has by default, a kernel that is started later can wait behind one that never ends.
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", std::to_string(nslots < 12 ? 16 : nslots + 4 < 32 ? nslots + 4 : 32).c_str(), 1);
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    CK(cuDevicePrimaryCtxSetFlags(0, CU_CTX_SCHED_BLOCKING_SYNC));     // waits sleep until the GPU's interrupt
    cudaSetDevice(0);
    CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, npy_stack));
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
    H.magic = PY_MAGIC; H.nslots = nslots; H.ram_size = ((ram_mib + 1) & ~1u) << 20;
    H.ksize = rv::lx::KSIZE; H.budget = budget; H.ocap = NPY_MPS_OUT_CAP;
    std::vector<uint8_t> fsimg = rv::build_fs({{"/usr", usr}}, "/", false);
    CUdeviceptr dfs; CK(cuMemAlloc(&dfs, fsimg.size())); CK(cuMemcpyHtoD(dfs, fsimg.data(), fsimg.size()));
    H.fs = (const uint8_t *)dfs;

    const std::vector<std::string> env = {"LANG=C.UTF-8", "HOME=/workspace", "PATH=/usr/bin:/bin"};    // of INIT
    std::vector<PyJob> jobs(nslots);
    memset(jobs.data(), 0, sizeof(PyJob) * nslots);
    std::vector<Mod> mods(nslots);
    PyJob *dj = nullptr; CK(cuMemAlloc((CUdeviceptr *)&dj, sizeof(PyJob) * nslots));
    H.jobs = dj;
    PyCtl *dlctl = nullptr; CK(cuMemAlloc((CUdeviceptr *)&dlctl, sizeof(PyCtl)));

    std::vector<CUstream> st(nslots);
    for (uint32_t k = 0; k < nslots; k++) {
        Mod &M = mods[k];
        CK(npy_load_module(&M.m, img.data(), dev, "npyvm-mps"));
        CK(cuModuleGetFunction(&M.entry, M.m, "gcpu_entry"));
        CK(cuModuleGetFunction(&M.serve, M.m, "gcpu_serve"));
        CK(cuFuncLoad(M.serve));
        size_t n; CK(cuModuleGetGlobal(&M.ctl, &n, M.m, "gcpu_ctl"));
        PyJob &J = jobs[k];
        CK(npy_window((CUdeviceptr *)&J.ram, H.ram_size, dev));
        if (!npy_set_limits(M.m, npy_stack, (CUdeviceptr)J.ram)) { fprintf(stderr, "npyvm-mps: %s is of another version of GCPU (get the current one: make python)\n", cub); return 1; }
        CK(cuMemAlloc((CUdeviceptr *)&J.kmem, H.ksize)); CK(cuMemsetD8((CUdeviceptr)J.kmem, 0, H.ksize));
        J.reqcap = NPY_MPS_REQ_CAP; J.incap = NPY_MPS_IN_CAP;
        CK(cuMemAlloc((CUdeviceptr *)&J.reqbuf, J.reqcap)); CK(cuMemAlloc((CUdeviceptr *)&J.inbuf, J.incap));
        CK(cuMemAlloc((CUdeviceptr *)&J.obuf[0], H.ocap)); CK(cuMemAlloc((CUdeviceptr *)&J.obuf[1], H.ocap));
        J.io.out[0] = J.obuf[0]; J.io.out[1] = J.obuf[1]; J.io.ocap = H.ocap;
        NCtlH c; memset(&c, 0, sizeof c);
        c.magic = 0x5654414e55504347ull; c.ram = (CUdeviceptr)J.ram; c.kmem = (CUdeviceptr)J.kmem; c.fs = dfs;
        c.io = (CUdeviceptr)&dj[k].io; c.ram_size = H.ram_size; c.op = 1;      // (the program sets brk_lo and brk: behind its variables)
        c.brk_hi = H.ram_size - (64u << 10); c.hart = k;
        CK(npy_env((CUdeviceptr)J.ram, env, "/usr/bin/python3", &c.envp, &c.argv0));
        CK(cuMemcpyHtoD(M.ctl, &c, sizeof c));
    }
    CK(cuMemcpyHtoD((CUdeviceptr)dj, jobs.data(), sizeof(PyJob) * nslots));
    fprintf(stderr, "npyvm-mps: launching INIT for %u slots...\n", nslots); fflush(stderr);
    for (uint32_t k = 0; k < nslots; k++) {
        CK(cuStreamCreate(&st[k], CU_STREAM_NON_BLOCKING));
        CK(cuLaunchKernel(mods[k].entry, 1, 1, 1, 1, 1, 1, 0, st[k], nullptr, nullptr));
    }
    CK(cuCtxSynchronize());
    fprintf(stderr, "npyvm-mps: INIT done\n"); fflush(stderr);

    uint32_t *quit = nullptr;
    CK(cuMemAlloc((CUdeviceptr *)&quit, 4)); CK(cuMemsetD32((CUdeviceptr)quit, 0, 1));
    const double grace = getenv("AGENTD_NPY_GRACE_S") ? atof(getenv("AGENTD_NPY_GRACE_S")) : 3.0;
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
        NSlotH S; memset(&S, 0, sizeof S);
        S.c = (CUdeviceptr)dlctl; S.k = k; S.again = 1;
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
        P.grace_ns = (uint64_t)(grace * 1e9); P.quit = quit; P.deadline = (uint64_t *)(M.ctl + offsetof(NCtlH, deadline));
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
    const uint32_t pgrid = (nslots + 31u) / 32u, pblk = (nslots < 32u ? nslots : 32u) * 32u;
    mps_proxy_kernel<<<pgrid, pblk, 0, (cudaStream_t)proxy_st>>>(dps, nslots);
    if (cudaGetLastError() != cudaSuccess) { fprintf(stderr, "npyvm-mps: proxy launch failed\n"); return 1; }
    // Every call that ends abnormally (a crash, os._exit(), the time limit) uses up one of gcpu_serve's threads. When they are
    // used up, the kernel ends and is started again; a thread per slot sleeps until then. Pick the largest block size that still
    // leaves room for all slots plus the proxy kernel on our SMs (more threads -> faster snapshot restore and more retries).
    int sms = 0, maxt = 64;
    cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0);
    cuFuncGetAttribute(&maxt, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, mods[0].serve);
    uint32_t kThreads = (nslots + 1 <= (uint32_t)sms) ? 256u : (nslots + 1 <= (uint32_t)sms * 2u) ? 128u : 64u;
    if (maxt > 0 && kThreads > (uint32_t)maxt) kThreads = (uint32_t)maxt;
    auto launch = [&](uint32_t k) {
        void *args[] = {&mods[k].slot};
        return cuLaunchKernel(mods[k].serve, 1, 1, 1, kThreads, 1, 1, 0, serve_st[k], args, nullptr);
    };
    for (uint32_t k = 0; k < nslots; k++) {
        CK(cuStreamCreate(&serve_st[k], CU_STREAM_NON_BLOCKING));
        CK(launch(k));
    }
    for (auto s : st) cuStreamDestroy(s);
    CUcontext ctx; CK(cuCtxGetCurrent(&ctx));
    std::vector<std::thread> keep;
    for (uint32_t k = 0; k < nslots; k++)
        keep.emplace_back([&, k] {
            NSlotH S;
            cuCtxSetCurrent(ctx);
            while (cuStreamSynchronize(serve_st[k]) == CUDA_SUCCESS && cuMemcpyDtoH(&S, mods[k].slot, sizeof S) == CUDA_SUCCESS &&
                   npy_serve_retired(S.nexec, kThreads) && !__atomic_load_n(&g_bridge->stop, __ATOMIC_ACQUIRE)) {
                const uint32_t used = S.nexec;
                S.nexec = S.go = S.arrived = S.done = S.stop_all = S.dead = 0;
                fprintf(stderr, "npyvm-mps: slot %u: %u calls ended abnormally: starting its GPU kernel again\n", k, used);
                if (cuMemcpyHtoD(mods[k].slot, &S, sizeof S) != CUDA_SUCCESS || launch(k) != CUDA_SUCCESS) break;
            }
        });

    size_t fr = 0, tot = 0; cuMemGetInfo(&fr, &tot);
    const char *pct = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
    printf("NPYVM_MPS_READY pid=%d slots=%u pct=%s sms=%d threads=%u stack=%zu vram_used_mib=%.0f\n",
           (int)getpid(), nslots, pct ? pct : "default", sms, kThreads, npy_stack, (tot - fr) / 1048576.0);
    fflush(stdout);
    if (write(evfd, "R", 1) < 0) {}

    cuStreamSynchronize(proxy_st);       // sleeps until the bridge kernel ends: the system stops, or a call cannot be interrupted
    if (g_bridge->NPY_MPS_ENDED == NPY_MPS_STUCK) {
        if (write(evfd, "S", 1) < 0) {}
        for (;;) pause();                // the supervisor ends this process (it must not exit with a kernel running: end_worker)
    }
    for (auto &t : keep) t.join();
    for (auto s : serve_st) { cuStreamSynchronize(s); cuStreamDestroy(s); }
    cuStreamDestroy(proxy_st);
    cuMemHostUnregister(hbase);
    munmap(hbase, bsize);
    return 0;
}
