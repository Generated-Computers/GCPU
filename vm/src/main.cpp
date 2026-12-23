// rvvm command line: run a batch of harts on one tier and report results.
//   rvvm run [options] prog.elf [prog2.elf ...]      (hart h runs program h % nprogs, or blocks)
//   rvvm disasm prog.elf
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <cuda.h>
#include "vm.h"
#include "jit.h"
#include "linux.h"

using namespace rv;

// Target of `rvvm jitc`: the GPU that will load the cubin (device 0 of CUDA_VISIBLE_DEVICES), sm_80 without one.
// A cubin only loads on its own major architecture (sm_80 code does not run on Blackwell), so --arch must match.
static std::string default_jit_arch() {
    CUdevice d;
    int major = 0, minor = 0;
    if (cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&d, 0) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d) == CUDA_SUCCESS && major > 0)
        return "sm_" + std::to_string(major) + std::to_string(minor);
    return "sm_80";
}

static const char* kOpNames[] = {
    "nop", "li", "addi", "slti", "sltiu", "xori", "ori", "andi", "slli", "srli", "srai",
    "add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and",
    "mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu",
    "lb", "lh", "lw", "lbu", "lhu", "sb", "sh", "sw",
    "lr.w", "sc.w", "amoswap.w", "amoadd.w", "amoxor.w", "amoand.w", "amoor.w", "amomin.w", "amomax.w", "amominu.w", "amomaxu.w",
    "csrrw", "csrrs", "csrrc", "csrrwi", "csrrsi", "csrrci",
    "beq", "bne", "blt", "bge", "bltu", "bgeu", "jal", "jalr", "ecall", "ebreak", "fence.i", "illegal", "sentinel"};
static_assert(sizeof(kOpNames) / sizeof(kOpNames[0]) == NUM_OPS, "op names");

static uint64_t parse_size(const char* s) {
    char* e;
    double v = strtod(s, &e);
    if (*e == 'K' || *e == 'k') v *= 1024; else if (*e == 'M' || *e == 'm') v *= 1 << 20;
    else if (*e == 'G' || *e == 'g') v *= 1 << 30;
    return (uint64_t)v;
}

static uint64_t fnv64(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static std::string hexs(const std::string& s) {
    static const char* d = "0123456789abcdef";
    std::string o;
    for (unsigned char c : s) { o += d[c >> 4]; o += d[c & 15]; }
    return o;
}

// Zygote snapshot (see vm/README.md, "Zygote snapshots"): a parked Linux-mode hart, its pre-decoded code and the
// file-system image, for agentd's pyvm to fork from.
//   u32 magic 'PYSN', version, ram_size, ksize, text_lo, nwords, entry, pc, brk, brk_lo, brk_hi, npages, fs_len, pad
//   u64 icount; u32 regs[32]; kernel area [ksize]; UOps [nwords]; npages x (u32 page, 4096 bytes); fs image [fs_len]
static void write_snapshot(const std::string& fn, const Batch& b, const Program& p, const HartResult& r) {
    const std::vector<uint8_t>& ram = b.ram_out[0];
    const std::vector<uint8_t>& km = b.kmem_out[0];
    std::vector<uint32_t> pages;
    for (uint32_t pg = 0; pg < b.ram_size / 4096; pg++) {
        const uint64_t* w = (const uint64_t*)(ram.data() + (size_t)pg * 4096);
        bool nz = false;
        for (int k = 0; k < 512 && !nz; k++) nz = w[k] != 0;
        if (nz) pages.push_back(pg);
    }
    FILE* f = fopen(fn.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + fn);
    uint32_t hdr[14] = {0x4e535950u, 1, b.ram_size, (uint32_t)km.size(), p.text_lo, (uint32_t)p.code.size(), p.entry, r.pc,
                        r.brk, r.brk_lo, r.brk_hi, (uint32_t)pages.size(), (uint32_t)b.fs_image.size(), 0};
    fwrite(hdr, 4, 14, f);
    uint64_t ic = r.icount;
    fwrite(&ic, 8, 1, f);
    fwrite(r.regs, 4, 32, f);
    fwrite(km.data(), 1, km.size(), f);
    fwrite(p.code.data(), sizeof(UOp), p.code.size(), f);
    for (uint32_t pg : pages) { fwrite(&pg, 4, 1, f); fwrite(ram.data() + (size_t)pg * 4096, 1, 4096, f); }
    fwrite(b.fs_image.data(), 1, b.fs_image.size(), f);
    fclose(f);
    fprintf(stderr, "snapshot: %s: pc %08x, %llu instructions, %zu RAM pages (%.1f MiB), fs image %.1f MiB\n", fn.c_str(), r.pc,
            (unsigned long long)ic, pages.size(), pages.size() / 256.0, b.fs_image.size() / 1048576.0);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: rvvm run [--tier ref|cpu|gpu|jit] [--harts N] [--ram SIZE] [--budget N] [--threads T]\n"
                        "                [--mode 0|1] [--layout 0|1] [--block T] [--slice N] [--jit-mode 0|1] [--device D]\n"
                        "                [--ring BYTES] [--assign round|block] [--results FILE] [--outputs FILE] [--reps N] [--print] prog.elf...\n"
                        "                Linux mode: [--mount GUEST=HOST]... [--env K=V]... [--cwd DIR] [--stack SIZE] prog.elf -- argv0 args...\n"
                        "       rvvm disasm prog.elf\n");
        return 2;
    }
    std::string cmd = argv[1];
    try {
        if (cmd == "disasm") {
            Program p = load_elf(argv[2]);
            printf("entry %08x text [%08x, %08x) image_end %08x\n", p.entry, p.text_lo, p.text_hi, p.image_end);
            for (size_t i = 0; i < p.code.size(); i++) {
                const UOp& u = p.code[i];
                printf("%08x: %08x  %-10s rd=%u rs1=%u rs2=%u imm=%08x\n", p.text_lo + (uint32_t)(4 * i), p.words[i],
                       kOpNames[u.op], u.rd, u.rs1, u.rs2, u.imm);
            }
            return 0;
        }
        if (cmd == "jitc") {  // rvvm jitc prog.elf [--jit-profile F] [--jit-cover C] [--jit-max N] [--ram S] [--harts N] [--arch sm_XX] [-o src.cu]
            GpuOptions o;
            uint32_t ram = 256u << 20, harts = 1;
            std::string pin, outf, cubin_out, arch;
            bool pyvm = false;
            for (int i = 3; i < argc; i++) if (std::string(argv[i]) == "--pyvm") pyvm = true;
            Snapshot snap;
            Program p;
            if (pyvm) { snap = load_snapshot(argv[2]); p = snap.prog; ram = snap.ram_size; }   // argv[2]: python.snap
            else p = load_elf(argv[2]);
            for (int i = 3; i < argc; i++) {
                std::string a = argv[i];
                auto next = [&]() -> const char* { if (i + 1 >= argc) throw std::runtime_error("missing value"); return argv[++i]; };
                if (a == "--jit-profile") pin = next();
                else if (a == "--jit-cover") o.jit_cover = atof(next());
                else if (a == "--jit-max") o.jit_max_instr = (uint32_t)parse_size(next());
                else if (a == "--ram") ram = (uint32_t)parse_size(next());
                else if (a == "--harts") harts = (uint32_t)parse_size(next());
                else if (a == "--jit-mode") o.jit_mode = atoi(next());
                else if (a == "-o") outf = next();
                else if (a == "--cubin-out") cubin_out = next();
                else if (a == "--arch") arch = next();
                else if (a == "--pyvm") {}
                else throw std::runtime_error("unknown option " + a);
            }
            if (o.jit_mode < 0) o.jit_mode = harts <= 64 ? 0 : 2;
            if (pyvm) { o.pyvm = true; o.jit_mode = 0; o.layout = 0; }
            o.verbose = true;
            if (!pin.empty()) {
                std::ifstream pf(pin, std::ios::binary);
                p.prof.assign(p.code.size(), 0);
                pf.read((char*)p.prof.data(), p.prof.size() * 8);
                if (!pf) throw std::runtime_error("bad profile");
            }
            uint32_t nb = 0;
            double t0 = now_sec();
            std::string src = jit_source(p, 0, o, ram, &nb);
            double t1 = now_sec();
            if (!outf.empty()) { std::ofstream f(outf); f << src; }
            bool cached = false;
            if (arch.empty()) arch = default_jit_arch();
            std::string cubin = jit_compile(src, "--gpu-architecture=" + arch, &cached);
            double t2 = now_sec();
            if (!cubin_out.empty()) { std::ofstream f(cubin_out, std::ios::binary); f.write(cubin.data(), cubin.size()); }
            printf("{\"blocks\":%u,\"src_bytes\":%zu,\"translate_s\":%.3f,\"nvrtc_s\":%.3f,\"cached\":%d,\"cubin_bytes\":%zu}\n", nb,
                   src.size(), t1 - t0, t2 - t1, (int)cached, cubin.size());
            return 0;
        }
        if (cmd != "run") throw std::runtime_error("unknown command " + cmd);
        std::string tier = "cpu", results, outputs, assign = "round";
        uint32_t harts = 1;
        uint64_t budget = 0;
        int threads = (int)std::thread::hardware_concurrency();
        bool print = false;
        std::vector<uint8_t> reps;
        Batch b;
        GpuOptions go;
        std::vector<std::string> files, gargv, genv;
        std::vector<std::pair<std::string, std::string>> mounts;
        std::string cwd = "/", fsdump, prof_out, prof_in, snap_out, snap_in, ws_dir, stdin_file;
        bool merged = false;
        bool linux_mode = false;
        for (int i = 2; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--") {  // the rest is the guest's argv (Linux mode; argv[0] first)
                linux_mode = true;
                for (int j = i + 1; j < argc; j++) gargv.push_back(argv[j]);
                break;
            }
            auto next = [&]() -> const char* { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--tier") tier = next();
            else if (a == "--harts") harts = (uint32_t)parse_size(next());
            else if (a == "--ram") b.ram_size = (uint32_t)parse_size(next());
            else if (a == "--budget") budget = parse_size(next());
            else if (a == "--threads") threads = atoi(next());
            else if (a == "--mode") go.mode = atoi(next());
            else if (a == "--layout") go.layout = atoi(next());
            else if (a == "--block") go.block_threads = atoi(next());
            else if (a == "--slice") go.slice = parse_size(next());
            else if (a == "--jit-mode") go.jit_mode = atoi(next());
            else if (a == "--device") go.device = atoi(next());
            else if (a == "--ring") b.ring_cap = (uint32_t)parse_size(next());
            else if (a == "--assign") assign = next();
            else if (a == "--results") results = next();
            else if (a == "--outputs") outputs = next();
            else if (a == "--reps") { uint32_t r = (uint32_t)parse_size(next()); reps.assign((uint8_t*)&r, (uint8_t*)&r + 4); }
            else if (a == "--print") print = true;
            else if (a == "-v") go.verbose = true;
            else if (a == "--linux") linux_mode = true;
            else if (a == "--profile-out") prof_out = next();   // CPU tier: write per-instruction counts
            else if (a == "--jit-profile") prof_in = next();    // JIT only the hot blocks of this profile
            else if (a == "--jit-cover") go.jit_cover = atof(next());
            else if (a == "--jit-max") go.jit_max_instr = (uint32_t)parse_size(next());
            else if (a == "--mount") {  // GUEST=HOST
                std::string m = next();
                size_t k = m.find('=');
                if (k == std::string::npos) throw std::runtime_error("--mount needs GUEST=HOST");
                mounts.push_back({m.substr(0, k), m.substr(k + 1)});
                linux_mode = true;
            }
            else if (a == "--env") { genv.push_back(next()); linux_mode = true; }
            else if (a == "--cwd") cwd = next();
            else if (a == "--stack") b.stack_size = (uint32_t)parse_size(next());
            else if (a == "--snapshot") snap_out = next();
            else if (a == "--from-snapshot") snap_in = next();  // harts fork from this zygote; argv after --, --cwd, --env
            else if (a == "--ws") ws_dir = next();             // with --from-snapshot: /workspace = DIR (agent VFS layout)
            else if (a == "--stdin") stdin_file = next();
            else if (a == "--merged") merged = true;           // stderr into the stdout buffer (2>&1)   // CPU tier, 1 hart: write the parked hart (zygote) to FILE
            else if (a.size() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else files.push_back(a);
        }
        Snapshot snap;
        WsHost wsh;
        std::vector<std::vector<uint8_t>> iobuf;   // request / stdin / output storage of the harts' HartIO
        if (!snap_in.empty()) {   // start every hart from a zygote snapshot (python3 calls); argv after --
            snap = load_snapshot(snap_in);
            files.assign(1, snap_in);
            linux_mode = false;   // the image, stack and kernel area come from the snapshot
            b.ram_size = snap.ram_size; b.kernel_size = snap.ksize; b.fs_image = snap.fs; b.snap = &snap;
            if (gargv.empty()) gargv.push_back("python3");
        }
        if (files.empty()) throw std::runtime_error("no program given");
        std::vector<Program> progs;
        for (auto& f : files) progs.push_back(b.snap ? snap.prog : load_elf(f));
        for (auto& p : progs) b.progs.push_back(&p);
        if (!prof_out.empty()) progs[0].prof.assign(progs[0].code.size(), 0);
        if (!prof_in.empty()) {
            std::ifstream pf(prof_in, std::ios::binary);
            progs[0].prof.assign(progs[0].code.size(), 0);
            pf.read((char*)progs[0].prof.data(), progs[0].prof.size() * 8);
            if (!pf) throw std::runtime_error("profile does not match the program: " + prof_in);
        }
        uint32_t np = (uint32_t)progs.size();
        for (uint32_t h = 0; h < harts; h++)
            b.prog_of.push_back(assign == "block" ? (uint32_t)((uint64_t)h * np / harts) : h % np);
        if (!reps.empty()) b.input.assign(harts, reps);
        if (linux_mode) {
            if (gargv.empty()) gargv.push_back(files[0]);
            double tf = now_sec();
            b.fs_image = build_fs(mounts, cwd, go.verbose);
            if (go.verbose) fprintf(stderr, "rvfs: built in %.3f s\n", now_sec() - tf);
            setup_linux(b, gargv, genv);
        }

        if (b.snap) {
            if (!ws_dir.empty()) build_ws(wsh, ws_dir == "-" ? std::string() : ws_dir);
            std::string req = cwd + std::string(1, '\0') + std::to_string(gargv.size()) + std::string(1, '\0');
            for (auto& a : gargv) req += a + std::string(1, '\0');
            for (auto& e : genv) req += e + std::string(1, '\0');
            std::vector<uint8_t> sin;
            if (!stdin_file.empty()) { std::ifstream sf(stdin_file, std::ios::binary); sin.assign((std::istreambuf_iterator<char>(sf)), {}); }
            iobuf.resize(4 * harts);
            b.hio.assign(harts, lx::HartIO{});
            for (uint32_t h = 0; h < harts; h++) {
                lx::HartIO& io = b.hio[h];
                iobuf[4 * h].assign(req.begin(), req.end());
                iobuf[4 * h + 1] = sin;
                iobuf[4 * h + 2].assign(1u << 20, 0); iobuf[4 * h + 3].assign(1u << 20, 0);
                io.req = iobuf[4 * h].data(); io.req_n = (uint32_t)req.size();
                io.in = stdin_file.empty() ? nullptr : iobuf[4 * h + 1].data(); io.in_n = (uint32_t)sin.size();
                io.out[0] = iobuf[4 * h + 2].data(); io.out[1] = iobuf[4 * h + 3].data(); io.ocap = 1u << 20;
                io.merged = merged ? 1 : 0; io.ws = ws_dir.empty() ? nullptr : &wsh.v; io.seed = h + 1;
            }
            b.ws = ws_dir.empty() ? nullptr : &wsh;
            if (tier == "cpu") b.keep_state = true;
        }
        if (!snap_out.empty()) {
            if (tier != "cpu" || harts != 1 || !linux_mode) throw std::runtime_error("--snapshot needs --tier cpu, 1 hart, Linux mode");
            b.keep_state = true;
        }
        double t0 = now_sec(), init = 0, compile = 0;
        int launches = 0;
        if (tier == "ref") run_ref(b, budget, threads);
        else if (tier == "cpu") run_cpu(b, budget, threads);
        else if (tier == "gpu" || tier == "jit") {
            go.jit = tier == "jit";
            GpuStats st = run_gpu(b, budget, go);
            init = st.init_seconds; compile = st.compile_seconds; launches = st.launches;
            t0 = now_sec() - st.seconds;
        } else throw std::runtime_error("unknown tier " + tier);
        double dt = now_sec() - t0;
        if (!snap_out.empty()) {
            const HartResult& r = b.res[0];
            if (r.status != ST_EXITED || r.exit_code != lx::PARK_CODE)
                throw std::runtime_error("--snapshot: the hart did not park on /dev/gcpu-request (status " + std::to_string(r.status) +
                                         ", exit " + std::to_string(r.exit_code) + ")\n" + r.out);
            write_snapshot(snap_out, b, progs[0], r);
        }
        if (!prof_out.empty()) {
            std::ofstream pf(prof_out, std::ios::binary);
            pf.write((const char*)progs[0].prof.data(), progs[0].prof.size() * 8);
            uint64_t tot = 0, hotn = 0;
            std::vector<uint64_t> c(progs[0].prof);
            for (auto v : c) { tot += v; hotn += v != 0; }
            std::sort(c.begin(), c.end(), std::greater<uint64_t>());
            uint64_t acc = 0; size_t k = 0;
            std::string cov;
            for (double f : {0.9, 0.99, 0.999, 1.0}) {
                while (k < c.size() && acc < f * tot) acc += c[k++];
                cov += " " + std::to_string(f) + ":" + std::to_string(k);
            }
            fprintf(stderr, "profile: %llu instructions executed, %llu distinct pcs; pcs needed for coverage%s\n",
                    (unsigned long long)tot, (unsigned long long)hotn, cov.c_str());
        }

        uint64_t total = 0, digest = 1469598103934665603ull;
        std::map<std::string, uint32_t> counts;
        static const char* sn[] = {"running", "exited", "break", "fault"};
        FILE* rf = results.empty() ? nullptr : fopen(results.c_str(), "w");
        for (uint32_t h = 0; h < harts; h++) {
            const HartResult& r = b.res[h];
            total += r.icount;
            counts[sn[r.status & 3]]++;
            uint32_t hdr[6] = {r.status, r.exit_code, r.cause, r.tval, r.pc, (uint32_t)r.out.size()};
            digest = fnv64(digest, hdr, sizeof hdr);
            digest = fnv64(digest, &r.icount, 8);
            digest = fnv64(digest, r.regs, sizeof r.regs);
            digest = fnv64(digest, r.out.data(), r.out.size());
            if (print) printf("[hart %u] status=%s exit=%u icount=%llu pc=%08x cause=%d tval=%08x\n%s", h, sn[r.status & 3],
                              r.exit_code, (unsigned long long)r.icount, r.pc, (int)r.cause, r.tval, r.out.c_str());
            if (print && h < b.hio.size()) {
                const lx::HartIO& io = b.hio[h];
                for (int k = 0; k < 2; k++)
                    printf("--- %s (%u bytes)\n%.*s", k ? "stderr" : "stdout", io.on[k], (int)std::min(io.on[k], io.ocap), (const char*)io.out[k]);
                if (h < b.kmem_out.size() && !b.kmem_out[h].empty()) {   // what agentd would commit to the workspace
                    const uint8_t* km = b.kmem_out[h].data();
                    for (uint32_t i = 0; i < lx::NOVL; i++) {
                        const uint32_t* e = (const uint32_t*)(km + lx::ov(i));
                        if (!(e[0] & lx::OV_USED)) continue;
                        printf("--- overlay %s %.*s (%u bytes)\n", e[0] & lx::OV_WHITEOUT ? "deleted" : e[0] & lx::OV_DIR ? "dir" : "file",
                               (int)e[5], (const char*)(km + lx::ov(i) + lx::OF_PATH), e[2]);
                    }
                }
            }
            if (rf) {
                fprintf(rf, "{\"hart\":%u,\"prog\":%u,\"status\":\"%s\",\"exit\":%u,\"icount\":%llu,\"pc\":%u,\"cause\":%d,\"tval\":%u,"
                            "\"out_bytes\":%llu,\"out\":\"%s\",\"regs\":[",
                        h, b.prog_of[h], sn[r.status & 3], r.exit_code, (unsigned long long)r.icount, r.pc, (int)r.cause, r.tval,
                        (unsigned long long)r.out_bytes, hexs(r.out).c_str());
                for (int i = 0; i < 32; i++) fprintf(rf, "%s%u", i ? "," : "", r.regs[i]);
                fprintf(rf, "]}\n");
            }
        }
        if (rf) fclose(rf);
        if (!outputs.empty()) {  // "<hart> <exit & 255 | -1-status> <stdout hex>", the native harness's format
            FILE* of = fopen(outputs.c_str(), "w");
            for (uint32_t h = 0; h < harts; h++) {
                const HartResult& r = b.res[h];
                fprintf(of, "%u %d %s\n", h, r.status == ST_EXITED ? (int)(r.exit_code & 255) : -1 - (int)r.status, hexs(r.out).c_str());
            }
            fclose(of);
        }
        std::string sc;
        for (auto& kv : counts) sc += (sc.empty() ? "" : ",") + ("\"" + kv.first + "\":" + std::to_string(kv.second));
        std::string pn;
        for (auto& f : files) pn += (pn.empty() ? "\"" : ",\"") + f.substr(f.find_last_of('/') + 1) + "\"";
        printf("{\"tier\":\"%s\",\"progs\":[%s],\"harts\":%u,\"ram\":%u,\"mode\":%d,\"layout\":%d,\"jit_mode\":%d,\"block\":%d,"
               "\"slice\":%llu,\"threads\":%d,\"total_instr\":%llu,\"seconds\":%.6f,\"init_seconds\":%.4f,\"compile_seconds\":%.3f,\"launches\":%d,"
               "\"minstr_per_s\":%.2f,\"status\":{%s},\"digest\":\"%016llx\"}\n",
               tier.c_str(), pn.c_str(), harts, b.ram_size, go.mode, go.layout, go.jit_mode, go.block_threads,
               (unsigned long long)go.slice, threads,
               (unsigned long long)total, dt, init, compile, launches, total / dt / 1e6, sc.c_str(),
               (unsigned long long)digest);
    } catch (std::exception& e) {
        fprintf(stderr, "rvvm: %s\n", e.what());
        return 1;
    }
    return 0;
}
