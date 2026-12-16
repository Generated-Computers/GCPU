// npy_run - test harness of native CPython on the GPU (vm/native): loads the program cubin, builds the /usr image
// and the workspace (rvvm's fs.cpp), runs INIT once (interpreter start + zygote), snapshots the module's
// .data/.bss and the process RAM / kernel area, then for each request restores the snapshot and runs CALL.
// Host code runs only to set things up and to print results; the program runs on one GPU thread.
//
// usage: npy_run --cubin F --usr DIR [--ram MiB] [--stack BYTES] [--ws DIR] [--cwd D] [--reps N] [--batch FILE]
//                [--save-snap F | --load-snap F] -- argv...
//   --batch FILE: lines "WSDIR\tCWD\targv0\x1fargv1..." (one call each, results as JSON lines on stdout)
#include <cuda.h>
#include <elf.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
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
    CUdeviceptr envp, argv0;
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

// section (index, size) and in-section offset of a symbol in the cubin ELF
static bool elf_sym(const std::vector<char> &img, const char *name, uint64_t &off, uint64_t &secsize, std::string &secname) {
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)img.data();
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(img.data() + eh->e_shoff);
    const char *shstr = img.data() + sh[eh->e_shstrndx].sh_offset;
    for (int i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type != SHT_SYMTAB) continue;
        const Elf64_Sym *sy = (const Elf64_Sym *)(img.data() + sh[i].sh_offset);
        const char *str = img.data() + sh[sh[i].sh_link].sh_offset;
        for (size_t k = 0; k < sh[i].sh_size / sizeof(Elf64_Sym); k++)
            if (!strcmp(str + sy[k].st_name, name)) {
                off = sy[k].st_value; secsize = sh[sy[k].st_shndx].sh_size; secname = shstr + sh[sy[k].st_shndx].sh_name;
                return true;
            }
    }
    return false;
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

struct Seg { CUdeviceptr base; size_t size; CUdeviceptr save; };

int main(int argc, char **argv) {
    std::string cubin, usr, wsdir, cwd = "/workspace", batch, save_snap, load_snap;
    uint32_t ram_mib = 256, reps = 1;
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
        else if (a == "--") { for (i++; i < argc; i++) args.push_back(argv[i]); }
        else { fprintf(stderr, "npy_run: unknown option %s\n", a.c_str()); return 2; }
    }
    double t_all = now();
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    CUcontext ctx; CK(cuCtxCreate(&ctx, 0, dev));
    CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, stack));
    std::vector<char> img = slurp(cubin);
    double tl = now();
    CUmodule mod; CK(cuModuleLoadData(&mod, img.data()));
    npy_set_stack(mod, stack);
    CUfunction fn; CK(cuModuleGetFunction(&fn, mod, "gcpu_entry"));
    int regs = 0, lmem = 0; cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn); cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    size_t stk = 0; cuCtxGetLimit(&stk, CU_LIMIT_STACK_SIZE);
    fprintf(stderr, "npy_run: module %.1f MiB loaded in %.2f s; gcpu_entry %d regs, %d B local, stack limit %zu\n",
            img.size() / 1048576.0, now() - tl, regs, lmem, stk);
    CUdeviceptr dctl; size_t ctl_sz; CK(cuModuleGetGlobal(&dctl, &ctl_sz, mod, "gcpu_ctl"));
    // the module's writable globals: every object symbol of .nv.global / .nv.global.init (the driver places each
    // variable on its own, so the snapshot copies them one by one: a table of (address, size))
    std::vector<Seg> segs;
    {
        const Elf64_Ehdr *eh = (const Elf64_Ehdr *)img.data();
        const Elf64_Shdr *sh = (const Elf64_Shdr *)(img.data() + eh->e_shoff);
        const char *shstr = img.data() + sh[eh->e_shstrndx].sh_offset;
        size_t tot = 0, fail = 0;
        for (int i = 0; i < eh->e_shnum; i++) {
            if (sh[i].sh_type != SHT_SYMTAB) continue;
            const Elf64_Sym *sy = (const Elf64_Sym *)(img.data() + sh[i].sh_offset);
            const char *str = img.data() + sh[sh[i].sh_link].sh_offset;
            for (size_t k = 0; k < sh[i].sh_size / sizeof(Elf64_Sym); k++) {
                if (ELF64_ST_TYPE(sy[k].st_info) != STT_OBJECT || sy[k].st_shndx == 0 || sy[k].st_shndx >= eh->e_shnum) continue;
                std::string sn = shstr + sh[sy[k].st_shndx].sh_name;
                if (sn != ".nv.global" && sn != ".nv.global.init") continue;
                CUdeviceptr p; size_t n;
                if (cuModuleGetGlobal(&p, &n, mod, str + sy[k].st_name) != CUDA_SUCCESS) { fail++; continue; }
                segs.push_back({p, n, 0});
                tot += n;
            }
        }
        fprintf(stderr, "npy_run: %zu writable globals, %.2f MiB (%zu not found)\n", segs.size(), tot / 1048576.0, fail);
    }
    if (getenv("NPY_SYMDBG")) {   // where the driver put each visible global
        for (const char *nm : {"gcpu_ctl", "gcpu_anchor_data", "gcpu_anchor_bss"}) {
            CUdeviceptr p; size_t n; uint64_t off, ssz; std::string sn;
            cuModuleGetGlobal(&p, &n, mod, nm); elf_sym(img, nm, off, ssz, sn);
            fprintf(stderr, "  %s at %#llx size %zu; elf %s +%#lx\n", nm, (unsigned long long)p, n, sn.c_str(), (unsigned long)off);
        }
    }
    // /usr image
    std::vector<std::pair<std::string, std::string>> mounts = {{"/usr", usr}};
    std::vector<uint8_t> fsimg = build_fs(mounts, "/", false);
    CUdeviceptr dfs; CK(cuMemAlloc(&dfs, fsimg.size())); CK(cuMemcpyHtoD(dfs, fsimg.data(), fsimg.size()));
    const uint32_t ram_size = ram_mib << 20;
    CUdeviceptr ram, kmem, dio, obuf[2], reqb, inb;
    const uint32_t ocap = 4u << 20;
    CK(cuMemAlloc(&ram, ram_size)); CK(cuMemsetD8(ram, 0, ram_size));
    CK(cuMemAlloc(&kmem, lx::KSIZE)); CK(cuMemsetD8(kmem, 0, lx::KSIZE));
    CK(cuMemAlloc(&dio, sizeof(DIO))); CK(cuMemAlloc(&obuf[0], ocap)); CK(cuMemAlloc(&obuf[1], ocap));
    CK(cuMemAlloc(&reqb, 1 << 20)); CK(cuMemAlloc(&inb, 1 << 20));
    DIO io; memset(&io, 0, sizeof io);
    io.out[0] = obuf[0]; io.out[1] = obuf[1]; io.ocap = ocap;
    CK(cuMemcpyHtoD(dio, &io, sizeof io));
    // envp (+ an empty auxv) and argv0 in device memory
    std::vector<uint64_t> ptrs; std::string blob;
    std::vector<size_t> offs;
    for (auto &e : env) { offs.push_back(blob.size()); blob += e; blob.push_back(0); }
    size_t a0off = blob.size(); blob += "/usr/bin/python3"; blob.push_back(0);
    CUdeviceptr dstr; CK(cuMemAlloc(&dstr, blob.size())); CK(cuMemcpyHtoD(dstr, blob.data(), blob.size()));
    for (auto o : offs) ptrs.push_back(dstr + o);
    ptrs.push_back(0); ptrs.push_back(6); ptrs.push_back(4096); ptrs.push_back(0); ptrs.push_back(0);   // NULL, AT_PAGESZ, AT_NULL
    CUdeviceptr denv; CK(cuMemAlloc(&denv, ptrs.size() * 8)); CK(cuMemcpyHtoD(denv, ptrs.data(), ptrs.size() * 8));
    NCtl c; memset(&c, 0, sizeof c);
    c.magic = 0x5654414e55504347ull; c.ram = ram; c.kmem = kmem; c.fs = dfs; c.io = dio; c.ram_size = ram_size; c.op = 1;
    c.brk_lo = c.brk = 1u << 20; c.brk_hi = ram_size - (64u << 10); c.envp = denv; c.argv0 = dstr + a0off;
    CK(cuMemcpyHtoD(dctl, &c, sizeof c));

    auto run = [&](const char *what) {
        double t = now();
        CK(cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, 0, nullptr, nullptr));
        CUresult r = cuCtxSynchronize();
        double dt = now() - t;
        if (r != CUDA_SUCCESS) { const char *s; cuGetErrorString(r, &s); fprintf(stderr, "npy_run: %s: kernel failed: %s\n", what, s); exit(4); }
        CK(cuMemcpyDtoH(&c, dctl, sizeof c));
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
    std::string o, e;
    outputs(o, e);
    fprintf(stderr, "npy_run: INIT state=%u ret=%d exit=%u %.3f s (kernel %.3f s, %u syscalls, %.3f s in them)\n", c.state, c.ret, c.exit_code, ti,
            (c.t1 - c.t0) / 1e9, c.nsys, c.sys_ns / 1e9);
    if (!o.empty()) fprintf(stderr, "--- init stdout\n%s", o.c_str());
    if (!e.empty()) fprintf(stderr, "--- init stderr\n%s", e.c_str());
    if (c.state != 1 || c.ret != 0) return 1;
    if (args.empty() && batch.empty()) return 0;
    // snapshot
    for (auto &s : segs) { CK(cuMemAlloc(&s.save, s.size)); CK(cuMemcpyDtoD(s.save, s.base, s.size)); }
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

    for (size_t qi = 0; qi < reqs.size(); qi++) {
        Req &q = reqs[qi];
        double t0 = now();
        for (auto &s : segs) CK(cuMemcpyDtoD(s.base, s.save, s.size));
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
        NCtl cc = snapc; cc.op = 2; cc.state = 0;
        CK(cuMemcpyHtoD(dctl, &cc, sizeof cc));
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
