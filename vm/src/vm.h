// rvvm host-side API: programs, batches of harts, and the execution tiers.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "rv.h"
#include "linux.h"

namespace rv {

struct Segment { uint32_t addr, memsz; std::vector<uint8_t> data; };

struct Program {
    std::string name;
    uint32_t entry = 0;
    std::vector<Segment> segs;
    uint32_t text_lo = 0, text_hi = 0;  // pre-decoded executable range [lo, hi)
    uint32_t image_end = 0;             // highest loaded address (brk starts above it)
    uint32_t phdr = 0, phent = 0, phnum = 0;  // program headers in guest memory (Linux auxv)
    std::vector<UOp> code;              // decode(word at text_lo + 4 i)
    std::vector<uint32_t> words;        // raw instruction words of the text range
    std::vector<uint64_t> prof;         // optional per-instruction execution counts (CPU tier profile / JIT input)
};

Program load_elf(const std::string& path);
Program load_flat(const std::vector<uint8_t>& blob, uint32_t base, uint32_t entry, const std::string& name);
void predecode(Program& p);

// A parked Linux-mode hart (rvvm run --snapshot): harts started from it resume at its ecall.
struct Snapshot {
    uint32_t ram_size = 0, ksize = 0, pc = 0, brk = 0, brk_lo = 0, brk_hi = 0;
    uint64_t icount = 0;
    uint32_t regs[32] = {0};
    std::vector<uint8_t> kmem, fs;
    Program prog;                // its code (pre-decoded) and RAM pages as segments
};
Snapshot load_snapshot(const std::string& path);

// A host copy of an agent workspace (sbx_vfs layout, lx_sbx.h) built from a host directory, for tests.
struct WsHost {
    std::vector<lx::WsInode> ino;
    std::vector<uint32_t> htab;
    std::vector<uint8_t> paths, data;
    lx::WsVfs v{};
};
void build_ws(WsHost& w, const std::string& dir);

struct HartResult {
    uint32_t status = ST_RUNNING, exit_code = 0, cause = C_NONE, tval = 0, pc = 0;
    uint64_t icount = 0;
    uint64_t out_bytes = 0;  // total bytes written to stdout (also those not kept)
    std::string out;         // stdout (kept up to Batch::keep_out bytes)
    uint32_t regs[32] = {0};
    uint32_t brk = 0, brk_lo = 0, brk_hi = 0;
};

struct Batch {
    uint32_t ram_size = 1u << 20;   // bytes of RAM per hart (power of two not required, multiple of 4)
    uint32_t ring_cap = 4096;       // per-hart stdout ring bytes (power of two; 0 = count only)
    uint64_t keep_out = 1u << 16;   // bytes of stdout kept per hart on the host
    std::vector<Program*> progs;
    std::vector<uint32_t> prog_of;               // program index per hart
    std::vector<std::vector<uint8_t>> input;     // per-hart input bytes (may be empty)
    std::vector<HartResult> res;                 // filled by the tiers
    // Linux mode (linux.h): kernel_size != 0 gives each hart a kernel area of that size outside
    // its RAM; the initial stack (argc/argv/envp/auxv) is passed as the hart's input block, built by
    // setup_linux(). fs_image is the shared read-only file system (build_fs).
    uint32_t kernel_size = 0;
    const Snapshot* snap = nullptr;              // harts start from this snapshot (Linux mode)
    std::vector<lx::HartIO> hio;                 // per-hart I/O (empty: none); pointers in host memory
    WsHost* ws = nullptr;                        // the workspace hio[].ws points at (GPU tiers copy it)
    bool keep_state = false;                     // CPU tier: keep each hart's final RAM and kernel area (snapshots)
    std::vector<std::vector<uint8_t>> ram_out, kmem_out;
    uint32_t stack_size = 8u << 20;
    std::vector<uint8_t> fs_image;
    uint32_t n() const { return (uint32_t)prog_of.size(); }
};

// Initial architectural state of hart h (registers, input placement, brk window).
struct HartInit { uint32_t pc, sp, a1, a2, brk_lo, brk_hi; };
HartInit hart_init(const Batch& b, uint32_t h);
// Fill one hart's RAM image (contiguous, ram_size bytes, assumed zeroed).
void build_image(const Batch& b, uint32_t h, uint8_t* ram);

// Tiers. budget = max retired instructions per hart (0 = unlimited).
void run_ref(Batch& b, uint64_t budget, int threads);   // independent reference interpreter
void run_cpu(Batch& b, uint64_t budget, int threads);   // pre-decoded interpreter, multi-threaded

struct GpuOptions {
    int device = 0;
    int mode = 1;           // 0 = per-thread switch, 1 = warp min-pc block scheduler
    int layout = 1;         // 0 = contiguous RAM per hart, 1 = word-interleaved across harts
    int block_threads = 128;
    uint64_t slice = 1ull << 22;  // instructions per hart per launch (host drains rings between)
    bool jit = false;       // NVRTC tier
    int jit_mode = -1;      // 0 = direct block chaining, 1 = warp min-pc scheduler, 2 = hybrid; -1 = auto
    bool pyvm = false;               // jit_source: GCPU's pyvm kernel (pv_run of a forked python3 hart)
    double jit_cover = 0.999;        // with a profile: fraction of executed instructions to translate
    uint32_t jit_max_instr = 1u << 30;  // with a profile: cap on translated instructions
    bool verbose = false;
};
struct GpuStats { double seconds = 0, init_seconds = 0, compile_seconds = 0; int launches = 0; };
GpuStats run_gpu(Batch& b, uint64_t budget, const GpuOptions& o);

double now_sec();

// Linux mode: fill b.input with each hart's initial stack (argv, envp, auxv) and enable the kernel area.
void setup_linux(Batch& b, const std::vector<std::string>& argv, const std::vector<std::string>& envp);
// RVFS image from host directories/files: mounts = (guest path, host path); cwd = initial directory.
std::vector<uint8_t> build_fs(const std::vector<std::pair<std::string, std::string>>& mounts, const std::string& cwd,
                              bool verbose = false);

}  // namespace rv
