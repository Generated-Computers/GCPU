// cvm_test: run riscv64 programs on the GPU with the cvm kernel (one-shot launches), for tests and benchmarks.
// The GPU counterpart of vm/src/rv64run.cpp: a workspace directory is copied into device memory in the agent VFS
// layout, the program runs on the GPU, and the files it wrote under /workspace and /tmp are written to --out.
//   AGENTD_CC_FS=usr64.rvfs cvm_test [--ws DIR] [--cwd DIR] [--out DIR] [--stdin FILE] [--env K=V]... [--reps N]
//                                     (--sys 0 | prog.elf) -- argv0 args...
// Build: nvcc -O2 -std=c++17 -arch=sm_80 -o cvm_test cvm_test.cu cvm.cu ../../vm/src/fs.cpp ../../vm/src/vm.cpp -lcuda
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "cvm.h"
#include "../../vm/src/vm.h"

using namespace rv;
using namespace rv::cvm;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "cuda: %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(3); } } while (0)

static std::vector<uint8_t> slurp(const std::string &fn) {
    std::ifstream f(fn, std::ios::binary);
    if (!f) { fprintf(stderr, "cvm_test: cannot read %s\n", fn.c_str()); exit(2); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}
template <class T> static T *dup(const std::vector<T> &v) {
    T *p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T) + 16));
    if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
static double now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    std::string ws_dir, cwd = "/workspace", out_dir, stdin_file, prog;
    std::vector<std::string> env, args;
    int sys = -1, reps = 1;
    int i = 1;
    for (; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--ws") ws_dir = next();
        else if (a == "--cwd") cwd = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--stdin") stdin_file = next();
        else if (a == "--env") env.push_back(next());
        else if (a == "--sys") sys = atoi(next().c_str());
        else if (a == "--reps") reps = atoi(next().c_str());
        else if (a == "--") { i++; break; }
        else prog = a;
    }
    for (; i < argc; i++) args.push_back(argv[i]);
    Ctl *dc = (Ctl *)cvm_prepare_ex(1, 4000000000ull, 1);
    if (!dc) { fprintf(stderr, "cvm_test: cvm_prepare failed (AGENTD_CC_FS?)\n"); return 2; }
    Ctl hc; CK(cudaMemcpy(&hc, dc, sizeof hc, cudaMemcpyDeviceToHost));
    Job hj; CK(cudaMemcpy(&hj, hc.jobs, sizeof hj, cudaMemcpyDeviceToHost));
    // workspace in device memory (the agent VFS layout)
    WsHost W;
    lx::WsVfs dv{};
    if (!ws_dir.empty()) {
        build_ws(W, ws_dir);
        dv = W.v;
        dv.ino = dup(W.ino); dv.htab = dup(W.htab); dv.paths = dup(W.paths); dv.data = dup(W.data);
    }
    lx::WsVfs *dws = nullptr;
    CK(cudaMalloc(&dws, sizeof dv)); CK(cudaMemcpy(dws, &dv, sizeof dv, cudaMemcpyHostToDevice));
    std::vector<uint8_t> elf;
    const uint8_t *delf = nullptr;
    if (sys < 0) { elf = slurp(prog); delf = dup(elf); }
    std::string blob;
    for (auto &s : args) { blob += s; blob.push_back(0); }
    for (auto &s : env) { blob += s; blob.push_back(0); }
    CK(cudaMemcpy(hj.args, blob.data(), blob.size(), cudaMemcpyHostToDevice));
    std::vector<uint8_t> inb;
    if (!stdin_file.empty()) { inb = slurp(stdin_file); CK(cudaMemcpy(hj.inbuf, inb.data(), inb.size(), cudaMemcpyHostToDevice)); }
    hj.sys = sys; hj.elf = delf; hj.elf_len = (uint32_t)elf.size();
    hj.args_len = (uint32_t)blob.size(); hj.argc = (uint32_t)args.size(); hj.envc = (uint32_t)env.size();
    hj.ncwd = (uint32_t)cwd.size(); memcpy(hj.cwd, cwd.data(), cwd.size());
    memset(&hj.io, 0, sizeof hj.io);
    hj.io.in = inb.empty() ? nullptr : hj.inbuf; hj.io.in_n = (uint32_t)inb.size();
    hj.io.out[0] = hj.obuf[0]; hj.io.out[1] = hj.obuf[1]; hj.io.ocap = hc.ocap;
    hj.io.ws = ws_dir.empty() ? nullptr : dws;
    hj.budget = 0; hj.seq = 1;
    double best = 1e9;
    Job r;
    for (int rep = 0; rep < reps; rep++) {
        hj.state = CJ_RUN; hj.io.on[0] = hj.io.on[1] = 0;
        CK(cudaMemcpy(hc.jobs, &hj, sizeof hj, cudaMemcpyHostToDevice));
        double t0 = now();
        CK(cvm_launch(nullptr) == 0 ? cudaSuccess : cudaErrorLaunchFailure);
        CK(cudaDeviceSynchronize());
        double dt = now() - t0;
        CK(cudaMemcpy(&r, hc.jobs, sizeof r, cudaMemcpyDeviceToHost));
        if (dt < best) best = dt;
        fprintf(stderr, "[cvm_test] rep %d: end %u exit %u, %llu instructions, %.3f s wall (%.2f M/s), setup %u us\n", rep, r.end,
                r.exit_code, (unsigned long long)r.icount, dt, r.icount / dt / 1e6, r.setup_us);
    }
    std::vector<uint8_t> o(hc.ocap);
    CK(cudaMemcpy(o.data(), hj.obuf[0], std::min(r.io.on[0], hc.ocap), cudaMemcpyDeviceToHost));
    fwrite(o.data(), 1, std::min(r.io.on[0], hc.ocap), stdout); fflush(stdout);
    CK(cudaMemcpy(o.data(), hj.obuf[1], std::min(r.io.on[1], hc.ocap), cudaMemcpyDeviceToHost));
    fwrite(o.data(), 1, std::min(r.io.on[1], hc.ocap), stderr);
    if (!out_dir.empty()) {
        std::vector<uint8_t> km(lx::KSIZE), ram(hc.ram_size);
        CK(cudaMemcpy(km.data(), hj.kmem, km.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ram.data(), hj.ram, ram.size(), cudaMemcpyDeviceToHost));
        for (uint32_t k = 0; k < lx::NOVL; k++) {
            const uint8_t *e = km.data() + lx::ov(k);
            uint32_t fl, pl, addr, size;
            memcpy(&fl, e + lx::OF_FLAGS, 4); memcpy(&pl, e + lx::OF_PLEN, 4); memcpy(&addr, e + lx::OF_ADDR, 4); memcpy(&size, e + lx::OF_SIZE, 4);
            if (!(fl & lx::OV_USED) || (fl & (lx::OV_DIR | lx::OV_WHITEOUT))) continue;
            std::string p((const char *)e + lx::OF_PATH, pl), rel;
            if (p.rfind("/workspace/", 0) == 0) rel = p.substr(11); else if (p.rfind("/tmp/", 0) == 0) rel = "tmp/" + p.substr(5); else continue;
            std::string dst = out_dir + "/" + rel;
            for (size_t q = out_dir.size() + 1; q < dst.size(); q++) if (dst[q] == '/') { dst[q] = 0; mkdir(dst.c_str(), 0755); dst[q] = '/'; }
            FILE *f = fopen(dst.c_str(), "wb");
            if (!f) continue;
            fwrite(ram.data() + addr, 1, size, f); fclose(f);
            if (size >= 4 && !memcmp(ram.data() + addr, "\x7f" "ELF", 4)) chmod(dst.c_str(), 0755);
        }
    }
    fprintf(stderr, "[cvm_test] best %.3f s\n", best);
    return r.end == CE_EXITED ? (int)(r.exit_code & 255) : 128 + (int)r.end;
}
