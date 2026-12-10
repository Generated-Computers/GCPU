// rvvm C API (used by python/rvvm.py through ctypes).
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include "vm.h"

using namespace rv;

namespace {
struct CBatch {
    Batch b;
    std::vector<std::unique_ptr<Program>> progs;
};
thread_local std::string g_err;
template <class F>
int guard(F f) {
    try { return f(); } catch (std::exception& e) { g_err = e.what(); return -1; }
}
}  // namespace

extern "C" {
const char* rvvm_last_error() { return g_err.c_str(); }

void* rvvm_batch_new(uint32_t ram_size, uint32_t ring_cap) {
    CBatch* c = new CBatch;
    c->b.ram_size = ram_size;
    c->b.ring_cap = ring_cap;
    return c;
}
void rvvm_batch_free(void* p) { delete (CBatch*)p; }

int rvvm_add_program_elf(void* p, const char* path) {
    return guard([&] {
        CBatch* c = (CBatch*)p;
        c->progs.emplace_back(new Program(load_elf(path)));
        c->b.progs.push_back(c->progs.back().get());
        return (int)c->b.progs.size() - 1;
    });
}

int rvvm_add_hart(void* p, int prog, const uint8_t* input, uint32_t len) {
    return guard([&] {
        CBatch* c = (CBatch*)p;
        if (prog < 0 || prog >= (int)c->b.progs.size()) throw std::runtime_error("bad program index");
        c->b.prog_of.push_back((uint32_t)prog);
        c->b.input.resize(c->b.prog_of.size());
        c->b.input.back().assign(input, input + len);
        return (int)c->b.prog_of.size() - 1;
    });
}

// tier: "ref", "cpu", "gpu" or "jit". mode/layout/jit_mode < 0 keep the defaults.
int rvvm_run(void* p, const char* tier, uint64_t budget, int threads, int device, int mode, int layout, int jit_mode,
             double* seconds) {
    return guard([&] {
        CBatch* c = (CBatch*)p;
        std::string t = tier;
        double t0 = now_sec();
        if (t == "ref") run_ref(c->b, budget, threads);
        else if (t == "cpu") run_cpu(c->b, budget, threads);
        else if (t == "gpu" || t == "jit") {
            GpuOptions o;
            o.device = device; o.jit = t == "jit";
            if (mode >= 0) o.mode = mode;
            if (layout >= 0) o.layout = layout;
            o.jit_mode = jit_mode;
            GpuStats s = run_gpu(c->b, budget, o);
            t0 = now_sec() - s.seconds;
        } else throw std::runtime_error("unknown tier " + t);
        if (seconds) *seconds = now_sec() - t0;
        return 0;
    });
}

int rvvm_hart_result(void* p, uint32_t h, uint32_t* st, uint32_t* exit_code, uint64_t* icount, uint32_t* pc,
                     uint32_t* cause, uint32_t* tval, uint32_t* regs32) {
    CBatch* c = (CBatch*)p;
    if (h >= c->b.res.size()) return -1;
    const HartResult& r = c->b.res[h];
    *st = r.status; *exit_code = r.exit_code; *icount = r.icount; *pc = r.pc; *cause = r.cause; *tval = r.tval;
    if (regs32) memcpy(regs32, r.regs, sizeof r.regs);
    return 0;
}

uint32_t rvvm_hart_output(void* p, uint32_t h, char* buf, uint32_t cap) {
    CBatch* c = (CBatch*)p;
    if (h >= c->b.res.size()) return 0;
    const std::string& o = c->b.res[h].out;
    if (buf) memcpy(buf, o.data(), std::min<size_t>(cap, o.size()));
    return (uint32_t)o.size();
}
}
