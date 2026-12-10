// rv64run: host (CPU) runner for rvvm's RV64 Linux mode - a development and test tool only (GCPU runs these
// programs on the GPU: sandbox/csrc/cvm.cu). Runs one static riscv64 ELF with a read-only /usr image, an optional
// workspace directory, stdin, and writes the files the program created under /workspace or /tmp to --out.
//   rv64run [--ram 64M] [--mount GUEST=HOST]... [--ws DIR] [--cwd DIR] [--out DIR] [--stdin FILE] [--env K=V]...
//           [--budget N] [--strace] [--count] prog.elf [-- argv0 args...]
//   rv64run --mount GUEST=HOST... --mkfs FILE      (the read-only image only)
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "lx64.h"
#include "vm.h"

using namespace rv;

static std::vector<uint8_t> slurp(const std::string& fn) {
    std::ifstream f(fn, std::ios::binary);
    if (!f) { fprintf(stderr, "rv64run: cannot read %s\n", fn.c_str()); exit(2); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}
static uint64_t parse_size(const char* s) {
    char* e; double v = strtod(s, &e);
    if (*e == 'K' || *e == 'k') v *= 1024; else if (*e == 'M' || *e == 'm') v *= 1 << 20; else if (*e == 'G' || *e == 'g') v *= 1 << 30;
    return (uint64_t)v;
}

int main(int argc, char** argv) {
    uint32_t ram = 64u << 20;
    std::vector<std::pair<std::string, std::string>> mounts;
    std::string ws_dir, cwd = "/", out_dir, stdin_file, prog;
    std::vector<std::string> env, args;
    uint64_t budget = 0;
    int strace = 0; bool count = false;
    std::string prof_file;
    int i = 1;
    for (; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return std::string(argv[++i]); };
        if (a == "--ram") ram = (uint32_t)parse_size(next().c_str());
        else if (a == "--mount") { std::string m = next(); size_t k = m.find('='); mounts.push_back({m.substr(0, k), m.substr(k + 1)}); }
        else if (a == "--ws") ws_dir = next();
        else if (a == "--cwd") cwd = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--stdin") stdin_file = next();
        else if (a == "--env") env.push_back(next());
        else if (a == "--budget") budget = strtoull(next().c_str(), nullptr, 0);
        else if (a == "--strace") strace = 1;
        else if (a == "--count") count = true;
        else if (a == "--profile") prof_file = next();   // pc histogram: "addr count" lines
        else if (a == "--mkfs") {   // write the RVFS image of the mounts to FILE and exit (cvm's AGENTD_CC_FS)
            std::string out = next();
            std::vector<uint8_t> img = build_fs(mounts, cwd);
            FILE* f = fopen(out.c_str(), "wb");
            if (!f || fwrite(img.data(), 1, img.size(), f) != img.size()) { fprintf(stderr, "rv64run: cannot write %s\n", out.c_str()); return 1; }
            fclose(f);
            fprintf(stderr, "rv64run: %s: %.1f MiB\n", out.c_str(), img.size() / 1048576.0);
            return 0;
        }
        else if (a == "--") { i++; break; }
        else if (prog.empty()) prog = a;
        else { fprintf(stderr, "rv64run: unexpected %s\n", a.c_str()); return 2; }
    }
    for (; i < argc; i++) args.push_back(argv[i]);
    if (prog.empty()) { fprintf(stderr, "usage: rv64run [options] prog.elf [-- argv...]\n"); return 2; }
    if (args.empty()) args.push_back(prog);

    std::vector<uint8_t> elf = slurp(prog);
    std::vector<uint8_t> fs = build_fs(mounts, cwd);
    WsHost W;
    if (!ws_dir.empty()) build_ws(W, ws_dir);
    std::vector<uint8_t> mem(ram, 0), kmem(lx::KSIZE, 0), inb;
    if (!stdin_file.empty()) inb = slurp(stdin_file);
    const uint32_t ocap = 64u << 20;
    std::vector<uint8_t> o0(ocap), o1(ocap);
    lx::HartIO io{};
    io.in = stdin_file.empty() ? nullptr : inb.data(); io.in_n = (uint32_t)inb.size();
    io.out[0] = o0.data(); io.out[1] = o1.data(); io.ocap = ocap;
    io.ws = ws_dir.empty() ? nullptr : &W.v;

    r64::ElfInfo I;
    const uint32_t stack = 8u << 20, top = ram - r64::SCRATCH;
    int pr = r64::elf_parse(elf.data(), (uint32_t)elf.size(), top - stack, I);
    if (pr) { fprintf(stderr, "rv64run: %s: cannot load (%d)\n", prog.c_str(), pr); return 126; }
    r64::elf_copy(elf.data(), I, mem.data(), 0, 1);

    r64::Hart64 h;
    memset(&h, 0, sizeof h);
    h.strace = strace;
    h.ram = mem.data(); h.kmem = kmem.data(); h.fs = fs.data(); h.io = &io; h.ram_size = ram; h.resv = ~0ull;
    h.brk_lo = h.brk = (I.end + 4095) & ~4095u; h.brk_hi = top - stack;
    std::string blob;
    for (auto& s : args) { blob += s; blob.push_back(0); }
    for (auto& s : env) { blob += s; blob.push_back(0); }
    uint32_t sp = r64::build_stack(h, I, elf.data(), top, (const uint8_t*)blob.data(), (uint32_t)args.size(), (uint32_t)env.size(),
                                   (uint32_t)blob.size(), 1);
    if (!sp) { fprintf(stderr, "rv64run: stack does not fit\n"); return 126; }
    h.X[2] = sp; h.pc = I.entry; h.cause = C_NONE;
    // kernel area: cwd
    lx::kinit(h);
    lx::kw(h, lx::K_CWDLEN, (uint32_t)cwd.size());
    for (size_t k = 0; k < cwd.size(); k++) h.kmem[lx::K_CWD + k] = (uint8_t)cwd[k];

    // pre-decoded text
    const uint32_t lo = I.text_lo, nw = (I.text_hi - I.text_lo) / 4;
    std::vector<r64::UOp> code(nw);
    for (uint32_t k = 0; k < nw; k++) code[k] = r64::decode(lx::rd32(h, lo + 4 * k), lo + 4 * k);

    std::vector<uint64_t> prof(prof_file.empty() ? 0 : nw), opc(256);
    double t0 = now_sec();
    int status = 0;   // 0 running, 1 exited, 2 fault, 3 budget
    for (;;) {
        if (budget && h.icount >= budget) { status = 3; break; }
        const uint32_t off = (uint32_t)h.pc - lo, idx = (off >> 2) | (off << 30);
        r64::UOp u;
        if (h.pc < 0x100000000ull && idx < nw) u = code[idx];
        else {
            if ((h.pc & 3) || h.pc + 4 > ram) { h.cause = C_FETCH_FAULT; h.tval = (uint32_t)h.pc; status = 2; break; }
            u = r64::decode(lx::rd32(h, (uint32_t)h.pc), (uint32_t)h.pc);
        }
        if (!prof.empty() && idx < nw) { prof[idx]++; opc[u.op]++; }
        int ev = r64::exec(u, h);
        if (ev == EV_OK) { h.icount++; continue; }
        if (ev == EV_ECALL) {
            int rc = r64::linux_syscall64(h);
            h.icount++;
            if (rc == 1) { status = 1; break; }
            continue;
        }
        if (ev == EV_FENCE_I) { h.icount++; for (uint32_t k = 0; k < nw; k++) code[k] = r64::decode(lx::rd32(h, lo + 4 * k), lo + 4 * k); continue; }
        status = 2; break;
    }
    double dt = now_sec() - t0;
    if (!prof_file.empty()) {
        FILE* pf = fopen(prof_file.c_str(), "w");
        for (uint32_t k = 0; k < nw; k++) if (prof[k]) fprintf(pf, "%x %llu\n", lo + 4 * k, (unsigned long long)prof[k]);
        fclose(pf);
        FILE* of = fopen((prof_file + ".ops").c_str(), "w");
        for (int k = 0; k < 256; k++) if (opc[k]) fprintf(of, "%d %llu\n", k, (unsigned long long)opc[k]);
        fclose(of);
    }
    fwrite(o0.data(), 1, std::min(io.on[0], ocap), stdout);
    fwrite(o1.data(), 1, std::min(io.on[1], ocap), stderr);
    fflush(stdout);
    if (!out_dir.empty()) {   // the overlay's files under /workspace and /tmp
        for (uint32_t k = 0; k < lx::NOVL; k++) {
            const uint8_t* e = kmem.data() + lx::ov(k);
            uint32_t fl, pl, addr, size;
            memcpy(&fl, e + lx::OF_FLAGS, 4); memcpy(&pl, e + lx::OF_PLEN, 4); memcpy(&addr, e + lx::OF_ADDR, 4); memcpy(&size, e + lx::OF_SIZE, 4);
            if (!(fl & lx::OV_USED) || (fl & (lx::OV_DIR | lx::OV_WHITEOUT))) continue;
            std::string p((const char*)e + lx::OF_PATH, pl), rel;
            if (p.rfind("/workspace/", 0) == 0) rel = p.substr(11); else if (p.rfind("/tmp/", 0) == 0) rel = "tmp/" + p.substr(5); else continue;
            std::string dst = out_dir + "/" + rel;
            for (size_t q = out_dir.size() + 1; q < dst.size(); q++) if (dst[q] == '/') { dst[q] = 0; mkdir(dst.c_str(), 0755); dst[q] = '/'; }
            FILE* f = fopen(dst.c_str(), "wb");
            if (!f) { fprintf(stderr, "rv64run: cannot write %s\n", dst.c_str()); continue; }
            fwrite(mem.data() + addr, 1, size, f);
            fclose(f);
            if (size >= 4 && !memcmp(mem.data() + addr, "\x7f" "ELF", 4)) chmod(dst.c_str(), 0755);
        }
    }
    if (count) fprintf(stderr, "[rv64run] %llu instructions, %.3f s (%.1f M/s), status %d exit %u\n", (unsigned long long)h.icount, dt,
                       h.icount / dt / 1e6, status, h.exit_code);
    if (status == 2) { fprintf(stderr, "rv64run: fault cause %u tval %#x at pc %#llx\n", h.cause, h.tval, (unsigned long long)h.pc); return 139; }
    if (status == 3) { fprintf(stderr, "rv64run: budget exhausted\n"); return 137; }
    return (int)(h.exit_code & 255);
}
