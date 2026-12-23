// npy_run - test harness of native CPython on the GPU (vm/native): loads the program cubin, builds the /usr image
// and the workspace (rvvm's fs.cpp), runs INIT once (interpreter start + zygote), snapshots the process RAM
// and the kernel area, then for each request restores the snapshot and runs CALL.
// Host code runs only to set things up and to print results; the program runs on one GPU thread.
//
// usage: npy_run --cubin F --usr DIR [--ram MiB] [--stack BYTES] [--ws DIR] [--cwd D] [--reps N] [--batch FILE]
//                [--deadline S] [--corrupt SEED,N] [--skip I] -- argv...
//   --deadline: end a call after S seconds (if that does not work, npy_run reports it and ends with code 9)
//   --corrupt: before each call write N random words into the process memory. Whatever the program does then, it must end
//              as an error of that call, never as a fault of the GPU (code 4). --skip: start with call I of the batch.
//   --batch FILE: lines "WSDIR\tCWD\targv0\x1fargv1..." (one call each, results as JSON lines on stdout)
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "../src/linux.h"
#include "../src/vm.h"
#include "npyvm_abi.h"

using namespace rv;

#define CK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char *s_; cuGetErrorString(e_, &s_); fprintf(stderr, "npy_run: %s at %s:%d: %s\n", s_, __FILE__, __LINE__, #x); exit(3); } } while (0)

struct NCtl {   // == gcpu_rt.cpp
    uint64_t magic;
    CUdeviceptr ram, kmem, fs, io;
    uint32_t ram_size, op, brk, brk_lo, brk_hi, hart, state, exit_code;
    int32_t ret;
    uint32_t nsys, pad;
    uint64_t t0, t1, icount0, sys_ns;
    CUdeviceptr envp, argv0, job;
    uint64_t deadline;
    uint32_t exec_dead, killed, breaker, left;
};
struct DIO {   // == lx::HartIO with device pointers
    CUdeviceptr req; uint32_t req_n;
    CUdeviceptr in; uint32_t in_n;
    CUdeviceptr out[2]; uint32_t ocap;
    uint32_t on[2];
    uint32_t merged;
    CUdeviceptr ws;
    uint32_t seed;
};
static_assert(sizeof(DIO) == sizeof(lx::HartIO), "HartIO layout");

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<char> slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "npy_run: cannot read %s\n", p.c_str()); exit(2); }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), {});
}

struct WsDev { CUdeviceptr v = 0; std::vector<CUdeviceptr> bufs; };
static WsDev ws_upload(const std::string &dir) {
    WsHost w;
    build_ws(w, dir);
    WsDev d;
    auto up = [&](const void *p, size_t n) { CUdeviceptr x; CK(cuMemAlloc(&x, n ? n : 8)); if (n) CK(cuMemcpyHtoD(x, p, n)); d.bufs.push_back(x); return x; };
    lx::WsVfs v = w.v;
    v.ino = (lx::WsInode *)up(w.ino.data(), w.ino.size() * sizeof(lx::WsInode));
    v.htab = (uint32_t *)up(w.htab.data(), w.htab.size() * 4);
    v.paths = (uint8_t *)up(w.paths.data(), w.paths.size());
    v.data = (uint8_t *)up(w.data.data(), w.data.size());
    d.v = up(&v, sizeof v);
    return d;
}
static void ws_free(WsDev &d) { for (auto x : d.bufs) cuMemFree(x); d.bufs.clear(); }

int main(int argc, char **argv) {
    std::string cubin, usr, wsdir, cwd = "/workspace", batch, save_snap, load_snap;
    uint32_t ram_mib = 256, reps = 1, corrupt = 0;
    uint64_t cseed = 0;
    double limit = 0;
    size_t skip = 0;
    size_t stack = 256 << 10;
    std::vector<std::string> args;
    std::vector<std::string> env = {"LANG=C.UTF-8", "HOME=/workspace", "PATH=/usr/bin:/bin"};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--cubin") cubin = nx();
        else if (a == "--usr") usr = nx();
        else if (a == "--ws") wsdir = nx();
        else if (a == "--cwd") cwd = nx();
        else if (a == "--ram") ram_mib = atoi(argv[++i]);
        else if (a == "--stack") stack = strtoull(argv[++i], 0, 0);
        else if (a == "--reps") reps = atoi(argv[++i]);
        else if (a == "--batch") batch = nx();
        else if (a == "--env") env.push_back(nx());
        else if (a == "--deadline") limit = atof(argv[++i]);
        else if (a == "--skip") skip = strtoull(argv[++i], 0, 0);
        else if (a == "--corrupt") { char *e; cseed = strtoull(argv[++i], &e, 0); corrupt = *e == ',' ? atoi(e + 1) : 1; }
        else if (a == "--") { for (i++; i < argc; i++) args.push_back(argv[i]); }
        else { fprintf(stderr, "npy_run: unknown option %s\n", a.c_str()); return 2; }
    }
    double t_all = now();
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
#if CUDA_VERSION >= 13000   // CUDA 13: cuCtxCreate takes a CUctxCreateParams* (NULL: none) before the flags
    CUcontext ctx; CK(cuCtxCreate(&ctx, nullptr, 0, dev));
#else
    CUcontext ctx; CK(cuCtxCreate(&ctx, 0, dev));
#endif
    CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, stack));
    std::vector<char> img = slurp(cubin);
    double tl = now();
    CUmodule mod; CK(cuModuleLoadData(&mod, img.data()));
    const uint32_t ram_size = ((ram_mib + 1) & ~1u) << 20;
    CUdeviceptr ram; CK(npy_window(&ram, ram_size, dev));
    if (!npy_set_limits(mod, stack, ram)) { fprintf(stderr, "npy_run: the cubin is of another version\n"); return 3; }
    CUfunction fn; CK(cuModuleGetFunction(&fn, mod, "gcpu_entry"));
    int regs = 0, lmem = 0; cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn); cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    size_t stk = 0; cuCtxGetLimit(&stk, CU_LIMIT_STACK_SIZE);
    fprintf(stderr, "npy_run: module %.1f MiB loaded in %.2f s; gcpu_entry %d regs, %d B local, stack limit %zu, stack top 0x%x\n",
            img.size() / 1048576.0, now() - tl, regs, lmem, stk, npy_probe_stack_top(mod));
    CUdeviceptr dctl; size_t ctl_sz; CK(cuModuleGetGlobal(&dctl, &ctl_sz, mod, "gcpu_ctl"));
    CUdeviceptr dfault, dover; size_t fsz;
    CK(cuModuleGetGlobal(&dfault, &fsz, mod, "gcpu_fault")); CK(cuModuleGetGlobal(&dover, &fsz, mod, "gcpu_stack_over"));
    // /usr image
    std::vector<std::pair<std::string, std::string>> mounts = {{"/usr", usr}};
    std::vector<uint8_t> fsimg = build_fs(mounts, "/", false);
    CUdeviceptr dfs; CK(cuMemAlloc(&dfs, fsimg.size())); CK(cuMemcpyHtoD(dfs, fsimg.data(), fsimg.size()));
    CUdeviceptr kmem, dio, obuf[2], reqb, inb;
    const uint32_t ocap = 4u << 20;
    CK(cuMemAlloc(&kmem, lx::KSIZE)); CK(cuMemsetD8(kmem, 0, lx::KSIZE));
    CK(cuMemAlloc(&dio, sizeof(DIO))); CK(cuMemAlloc(&obuf[0], ocap)); CK(cuMemAlloc(&obuf[1], ocap));
    CK(cuMemAlloc(&reqb, 1 << 20)); CK(cuMemAlloc(&inb, 1 << 20));
    DIO io; memset(&io, 0, sizeof io);
    io.out[0] = obuf[0]; io.out[1] = obuf[1]; io.ocap = ocap;
    CK(cuMemcpyHtoD(dio, &io, sizeof io));
    NCtl c; memset(&c, 0, sizeof c);
    c.magic = 0x5654414e55504347ull; c.ram = ram; c.kmem = kmem; c.fs = dfs; c.io = dio; c.ram_size = ram_size; c.op = 1;
    c.brk_hi = ram_size - (64u << 10);         // (the program sets brk_lo and brk: behind its variables)
    CK(npy_env(ram, env, "/usr/bin/python3", &c.envp, &c.argv0));
    CK(cuMemcpyHtoD(dctl, &c, sizeof c));

    auto run = [&](const char *what) {
        double t = now();
        CK(cuLaunchKernel(fn, 1, 1, 1, c.deadline ? npy_serve_watcher(0) + 1 : 1, 1, 1, 0, 0, nullptr, nullptr));   // (the watcher: a warp of its own)
        CUresult r;
        if (c.deadline) {
            while ((r = cuStreamQuery(0)) == CUDA_ERROR_NOT_READY && now() - t < limit + 5) std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (r == CUDA_ERROR_NOT_READY) { printf("{\"hung\": true}\n"); fflush(stdout); fprintf(stderr, "npy_run: %s: cannot be interrupted\n", what); _Exit(9); }
        } else r = cuCtxSynchronize();
        double dt = now() - t;
        if (r != CUDA_SUCCESS) { const char *s; cuGetErrorString(r, &s); fprintf(stderr, "npy_run: %s: kernel failed: %s\n", what, s); exit(4); }
        CK(cuMemcpyDtoH(&c, dctl, sizeof c));
        uint32_t flt = 0, over = 0, zero = 0;
        CK(cuMemcpyDtoH(&flt, dfault, 4)); CK(cuMemcpyDtoH(&over, dover, 4)); CK(cuMemcpyHtoD(dover, &zero, 4));
        if (!c.state && (flt || over)) {   // the program's own checks ended it (in gcpu_serve the watcher thread reports this)
            c.state = 3; c.exit_code = 139;
            if (over) fprintf(stderr, "npy_run: %s: stack overflow\n", what);
            else fprintf(stderr, "npy_run: %s: segmentation fault in function %u\n", what, flt);
        }
        return dt;
    };
    auto outputs = [&](std::string &o, std::string &e) {
        DIO r; CK(cuMemcpyDtoH(&r, dio, sizeof r));
        uint32_t n0 = std::min(r.on[0], ocap), n1 = std::min(r.on[1], ocap);
        o.resize(n0); e.resize(n1);
        if (n0) CK(cuMemcpyDtoH(&o[0], obuf[0], n0));
        if (n1) CK(cuMemcpyDtoH(&e[0], obuf[1], n1));
    };
    double ti = run("init");
    const double t_init_end = now();
    std::string o, e;
    outputs(o, e);
    fprintf(stderr, "npy_run: INIT state=%u ret=%d exit=%u %.3f s (kernel %.3f s, %u syscalls, %.3f s in them)\n", c.state, c.ret, c.exit_code, ti,
            (c.t1 - c.t0) / 1e9, c.nsys, c.sys_ns / 1e9);
    if (!o.empty()) fprintf(stderr, "--- init stdout\n%s", o.c_str());
    if (!e.empty()) fprintf(stderr, "--- init stderr\n%s", e.c_str());
    if (c.state != 1 || c.ret != 0) return 1;
    if (args.empty() && batch.empty()) return 0;
    // snapshot
    CUdeviceptr sram, skmem;
    CK(cuMemAlloc(&sram, ram_size)); CK(cuMemcpyDtoD(sram, ram, ram_size));
    CK(cuMemAlloc(&skmem, lx::KSIZE)); CK(cuMemcpyDtoD(skmem, kmem, lx::KSIZE));
    NCtl snapc = c;

    struct Req { std::string ws, cwd; std::vector<std::string> argv; };
    std::vector<Req> reqs;
    if (!batch.empty()) {
        std::ifstream bf(batch);
        std::string line;
        while (std::getline(bf, line)) {
            if (line.empty()) continue;
            Req q; size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
            q.ws = line.substr(0, t1); q.cwd = line.substr(t1 + 1, t2 - t1 - 1);
            std::string av = line.substr(t2 + 1); size_t s = 0, k;
            while ((k = av.find('\x1f', s)) != std::string::npos) { q.argv.push_back(av.substr(s, k - s)); s = k + 1; }
            q.argv.push_back(av.substr(s));
            reqs.push_back(q);
        }
    } else for (uint32_t r = 0; r < reps; r++) reqs.push_back({wsdir, cwd, args});

    uint32_t mlow = 0; CK(cuMemcpyDtoH(&mlow, kmem + lx::K_MLOW, 4));
    for (size_t qi = skip; qi < reqs.size(); qi++) {
        Req &q = reqs[qi];
        double t0 = now();
        CK(cuMemcpyDtoD(ram, sram, ram_size)); CK(cuMemcpyDtoD(kmem, skmem, lx::KSIZE));
        CK(cuCtxSynchronize());
        double trest = now() - t0;
        WsDev wd = ws_upload(q.ws);
        std::string req = q.cwd; req.push_back(0);
        req += std::to_string(q.argv.size()); req.push_back(0);
        for (auto &a : q.argv) { req += a; req.push_back(0); }
        for (auto &kv : env) { req += kv; req.push_back(0); }
        CK(cuMemcpyHtoD(reqb, req.data(), req.size()));
        DIO io2; memset(&io2, 0, sizeof io2);
        io2.req = reqb; io2.req_n = (uint32_t)req.size(); io2.out[0] = obuf[0]; io2.out[1] = obuf[1]; io2.ocap = ocap;
        io2.ws = wd.v; io2.seed = 0x1234567u + (uint32_t)qi;
        CK(cuMemcpyHtoD(dio, &io2, sizeof io2));
        NCtl cc = snapc; cc.op = 2; cc.state = 0; cc.killed = 0; cc.left = 0;
        if (limit > 0) {   // (the GPU's clock: from the end of INIT)
            static const double h0 = now(); static const uint64_t g0 = snapc.t1;
            cc.deadline = g0 + (uint64_t)((now() - h0 + limit + (h0 - t_init_end)) * 1e9);
        }
        CK(cuMemcpyHtoD(dctl, &cc, sizeof cc));
        c = cc;
        if (corrupt) {
            std::mt19937_64 g(cseed * 1000003 + qi);
            for (uint32_t k = 0; k < corrupt; k++) {
                const uint64_t areas[3][2] = {{NPY_DATA_OFF, snapc.brk_lo}, {snapc.brk_lo, snapc.brk}, {mlow, ram_size - 65536u}};
                const auto &ar = areas[g() % 8 < 5 ? 0 : 1 + g() % 2];
                if (ar[1] <= ar[0] + 16) continue;
                const uint64_t at = ar[0] + g() % ((ar[1] - ar[0]) / 8) * 8;
                uint64_t v = g();
                switch (g() % 8) {
                case 0: break;                                                          // any bits
                case 1: v %= 256; break;                                                // NULL and small numbers
                case 2: v = ram + v % ram_size; break;                                  // some address, not aligned
                case 3: v = ram + NPY_DATA_OFF + v % (snapc.brk - NPY_DATA_OFF) / 8 * 8; break;    // another object
                case 4: v = ((uint64_t)NPY_FN_HI << 32) + v % 6000 * 8; break;          // another function
                case 5: v = ram + (1ull << 32) - 8 + v % 64; break;                     // the end of the window
                case 6: v = ~v % 4096; v = ~v; break;                                   // small negative numbers
                case 7: CK(cuMemcpyDtoH(&v, ram + at, 8)); v ^= 1ull << (g() % 64); break;         // one bit
                }
                CK(cuMemcpyHtoD(ram + at, &v, 8));
            }
        }
        double dt = run("call");
        outputs(o, e);
        ws_free(wd);
        if (!batch.empty()) {
            auto js = [](const std::string &s) {
                std::string r = "\"";
                for (unsigned char ch : s) {
                    if (ch == '"' || ch == '\\') { r += '\\'; r += (char)ch; }
                    else if (ch < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", ch); r += b; }
                    else r += (char)ch;
                }
                return r + "\"";
            };
            printf("{\"i\": %zu, \"state\": %u, \"exit\": %d, \"seconds\": %.4f, \"kernel_s\": %.4f, \"restore_s\": %.4f, \"nsys\": %u, \"sys_s\": %.4f, \"stdout\": %s, \"stderr\": %s}\n",
                   qi, c.state, c.state == 1 ? c.ret : (int)c.exit_code, dt, (c.t1 - c.t0) / 1e9, trest, c.nsys, c.sys_ns / 1e9,
                   js(o).c_str(), js(e).c_str());
            fflush(stdout);
        } else {
            fwrite(o.data(), 1, o.size(), stdout); fflush(stdout);
            fwrite(e.data(), 1, e.size(), stderr);
            fprintf(stderr, "npy_run: CALL %zu state=%u exit=%d %.4f s (kernel %.4f s, restore %.4f s, %u syscalls %.4f s)\n", qi, c.state,
                    c.state == 1 ? c.ret : (int)c.exit_code, dt, (c.t1 - c.t0) / 1e9, trest, c.nsys, c.sys_ns / 1e9);
        }
    }
    fprintf(stderr, "npy_run: total %.2f s\n", now() - t_all);
    return 0;
}
