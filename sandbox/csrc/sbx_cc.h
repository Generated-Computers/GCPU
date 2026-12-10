// sbx_cc.h - the GPU shell's C toolchain on the cvm kernel (protocol: cvm.h). Device code for agentd's workers
// (and the GPU tests): `cc` / `gcc` / `c99` / `clang` / `tcc` / `cpp` / `ar` / `ranlib` become jobs of the C
// compiler (tcc for riscv64, a system program of the /usr image), and a workspace executable (`./prog`,
// `build/tool args`) becomes a job of its own. A job gets the shell's cwd, exported variables, stdin and the agent's
// workspace; its stdout / stderr and the files it wrote come back like a process's. No host code runs.
//
// The compiler driver maps gcc's command line onto tcc's: it always links statically against musl (the only
// libc), makes `char` signed (as on x86-64; the riscv64 ABI default is unsigned) and drops flags that have no
// meaning here (-march, -mtune, sanitizers, LTO, some -Wl options). Programs are LP64 like x86-64 (long and
// pointers are 8 bytes). -S (assembly output) and C++ are not available.
//
// Include sbx_cc_hooks.h before the shell (it routes SBX_CC_RUN / SBX_CC_EXEC here) and this file after it:
//   sbx_cc_run(S, argc, av, io)          cc / gcc / ar / ...
//   sbx_cc_exec(S, idx, argc, av, io)    a workspace executable (VFS inode idx)
#pragma once
#include "cvm.h"

__device__ rv::cvm::Ctl *g_cvm;
// agentd's per-call wall-clock deadline (defined before the shell by agentd.cu); also bounds the cvm waits here
#ifndef SBX_CALL_EXPIRED
#define SBX_CALL_EXPIRED(S) false
#endif
#ifndef SBX_CALL_DEADLINE
#define SBX_CALL_DEADLINE() 0ull                // the call's absolute deadline (globaltimer ns), 0: none
#endif
#ifndef SBX_CC_WMON
#define SBX_CC_WMON(slot) ((void)0)             // progress mark in agentd's worker mirror
#endif      // set by the host (cvm_prepare's result); null: no C toolchain

#define CCVU32(x) (*(volatile uint32_t *)&(x))
__device__ __forceinline__ uint32_t cc_ld_acq(const uint32_t *p) {
    uint32_t v; asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cc_st_rel(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t cc_cas_acq(uint32_t *p, uint32_t cmp, uint32_t v) {
    uint32_t old; asm volatile("atom.acquire.gpu.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(v) : "memory"); return old;
}
__device__ __forceinline__ void sb_hex64(SbxBuf *b, uint64_t v) {
    char t[16]; int n = 0;
    do { const uint32_t d = (uint32_t)(v & 15); t[n++] = (char)(d < 10 ? '0' + d : 'a' + d - 10); v >>= 4; } while (v);
    while (n) sb_c(b, t[--n]);
}
__device__ __forceinline__ uint64_t cc_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// Commit a finished job's overlay (files created, changed or deleted under /workspace and /tmp) into the VFS.
// Executables (ELF ET_EXEC / ET_DYN) get mode 0755 like a linker's output. Returns false if the workspace is full.
__device__ __noinline__ bool cc_commit(SbxVfs *V, SbxArena *A, const rv::cvm::Job *J) {
    namespace lx = rv::lx;
    uint8_t *rel = sbx_tmp(A, SBX_PATH_MAX);
    bool ok = true;
    for (int pass = 0; pass < 2; pass++)            // directories first, then files and deletions
        for (uint32_t i = 0; i < lx::NOVL; i++) {
            const uint8_t *e = J->kmem + lx::ov(i);
            const uint32_t fl = *(const uint32_t *)(e + lx::OF_FLAGS), pl = *(const uint32_t *)(e + lx::OF_PLEN);
            if (!(fl & lx::OV_USED) || ((fl & lx::OV_DIR) && !(fl & lx::OV_WHITEOUT)) != (pass == 0)) continue;
            const uint8_t *p = e + lx::OF_PATH;
            int rn = -1;
            if (pl > 11 && sbx_eq(p, 11, (const uint8_t *)"/workspace/", 11)) {
                rn = (int)pl - 11; for (int k = 0; k < rn; k++) rel[k] = p[11 + k];
            } else if (pl > 5 && sbx_eq(p, 5, (const uint8_t *)"/tmp/", 5)) {
                rel[0] = SBX_TMP_MARK; for (uint32_t k = 1; k < pl; k++) rel[k] = p[k]; rn = (int)pl;
            }
            if (rn <= 0) continue;
            if (fl & lx::OV_WHITEOUT) {
                int idx = sbx_vfs_lookup(V, rel, (uint32_t)rn);
                if (idx >= 0) sbx_vfs_unlink(V, idx);
            } else if (fl & lx::OV_DIR) {
                if (sbx_vfs_lookup(V, rel, (uint32_t)rn) < 0 && sbx_vfs_parents(V, rel, (uint32_t)rn)) sbx_vfs_get(V, rel, (uint32_t)rn, true);
            } else {
                const uint32_t addr = *(const uint32_t *)(e + lx::OF_ADDR), size = *(const uint32_t *)(e + lx::OF_SIZE);
                const uint8_t *d = addr ? J->ram + addr : rel;
                const int w = sbx_vfs_write(V, rel, (uint32_t)rn, d, addr ? size : 0);
                if (w == -1) { ok = false; continue; }
                if (w >= 0 && addr && size >= 18 && d[0] == 0x7f && d[1] == 'E' && d[2] == 'L' && d[3] == 'F' && (d[16] == 2 || d[16] == 3) && d[17] == 0)
                    V->ino[w].mode = 0755;
            }
        }
    return ok;
}

// Run one job (thread 0 of a worker): sys >= 0 a system program, else the ELF at elf/elf_len. args: argv then
// the exported variables are appended here. Output, workspace changes and the status come back.
__device__ __noinline__ int cc_job(SbxSh *S, int sys, const uint8_t *elf, uint32_t elf_len, int argc, const SbxArg *av, SbxIO *io,
                                   const char *name, uint64_t budget) {
    rv::cvm::Ctl *c = g_cvm;
    if (!c) { S->why = "the C toolchain is not installed on this GPU system"; S->why_arg = SbxArg{(const uint8_t *)name, sbx_strlen(name)}; return SBX_UNSUPPORTED; }
    SbxCtx *C = S->C;
    mk_used(S);                                      // stack statistics (make's recipes nest shells)
    if (!sh_flush_all(S)) return SBX_UNSUPPORTED;    // earlier redirections reach the files first
    rv::cvm::Job *J = nullptr;
    const uint64_t tmo = c->timeout_ns, t_enter = cc_ns();
    for (;;) {                                       // a free job slot (bounded by the watchdog too)
        for (uint32_t k = 0; k < c->nslots && !J; k++)
            if (CCVU32(c->jobs[k].state) == rv::cvm::CJ_FREE && cc_cas_acq(&c->jobs[k].state, rv::cvm::CJ_FREE, rv::cvm::CJ_SETUP) == rv::cvm::CJ_FREE) J = &c->jobs[k];
        if (J) break;
        SBX_CC_WMON(0xffffu);                    // waiting for a slot
        if ((tmo && cc_ns() - t_enter > tmo) || SBX_CALL_EXPIRED(S)) {
            c->wd.t = cc_ns(); c->wd.slot = 0xffffffffu; c->wd.where = 3; atomicAdd((unsigned long long *)&c->wd.count, 1ull);
            sb_s(io->err, name); sb_s(io->err, ": timed out: no GPU C job slot became free within ");
            sb_u(io->err, tmo / 1000000000ull); sb_s(io->err, " s (all slots busy)\n");
            return 124;
        }
        __nanosleep(200000);
    }
    uint8_t *q = J->args; uint32_t n = 0; const uint32_t cap = J->args_cap - 16;
    bool fit = true;
    auto put = [&](const uint8_t *p, uint32_t m) { for (uint32_t k = 0; k < m; k++) { if (n >= cap) { fit = false; return; } q[n++] = p[k]; } };
    for (int i = 0; i < argc; i++) { put(av[i].p, av[i].n); if (n < cap) q[n++] = 0; else fit = false; }
    uint32_t envc = 0;
    for (int i = 0; i < S->nvar; i++) {
        const ShVar &v = S->var[i];
        if (!(v.flags & SHV_EXPORT) || (v.flags & SHV_ANY_ARR)) continue;
        put(v.name, v.nlen); put((const uint8_t *)"=", 1); put(v.val, v.vlen);
        if (n < cap) q[n++] = 0; else fit = false;
        envc++;
    }
    if (!fit) { __threadfence(); cc_st_rel(&J->state, rv::cvm::CJ_FREE); S->why = "command line too long for the GPU C toolchain"; return SBX_UNSUPPORTED; }
    J->args_len = n; J->argc = (uint32_t)argc; J->envc = envc;
    // cwd: /workspace[/dir] or /tmp[/dir]
    {
        uint32_t m = 0;
        auto cput = [&](const uint8_t *p, uint32_t k) { for (uint32_t t = 0; t < k && m < 255; t++) J->cwd[m++] = (char)p[t]; };
        if (S->ncwd && S->cwd[0] == SBX_TMP_MARK) { cput((const uint8_t *)"/", 1); cput(S->cwd + 1, S->ncwd - 1); }
        else { cput((const uint8_t *)"/workspace", 10); if (S->ncwd && !SBX_RESERVED(S->cwd[0])) { cput((const uint8_t *)"/", 1); cput(S->cwd, S->ncwd); } }
        J->ncwd = m;
    }
    const uint32_t nin = io->nin < J->incap ? io->nin : J->incap;
    for (uint32_t k = 0; k < nin; k++) J->inbuf[k] = io->in[k];
    J->io.req = nullptr; J->io.req_n = 0;
    J->io.in = nin ? J->inbuf : nullptr; J->io.in_n = nin;
    J->io.out[0] = J->obuf[0]; J->io.out[1] = J->obuf[1]; J->io.ocap = c->ocap; J->io.on[0] = J->io.on[1] = 0;
    J->io.merged = io->out == io->err;
    J->io.ws = (const rv::lx::WsVfs *)C->V;
    J->io.seed = 0;
    J->sys = sys; J->elf = elf; J->elf_len = elf_len;
    J->seq = (uint32_t)atomicAdd(&c->calls, 0ull) + 1;
    J->budget = budget; J->end = 0; J->icount = 0;
    J->t_post = cc_ns();
    {   // the job's deadline: the C toolchain's timeout, or the tool call's deadline if that comes first
        uint64_t d = tmo ? J->t_post + tmo : 0;
        const uint64_t cd = SBX_CALL_DEADLINE();
        if (cd && (!d || cd < d)) d = cd;
        J->deadline = d;
    } J->phase = rv::cvm::CP_IDLE; J->live_pc = 0; J->live_icount = 0; J->live_ns = 0;
    __threadfence();
    cc_st_rel(&J->state, rv::cvm::CJ_RUN);
    // wait for the job; past its deadline (+10 s for the kernel's own check) the worker gives the slot up: the call
    // ends now, the kernel frees the slot when it notices (cvm.cu)
    for (;;) {
        const uint32_t st0 = cc_ld_acq(&J->state);
        if (st0 == rv::cvm::CJ_DONE) break;
        SBX_CC_WMON((uint32_t)(J - c->jobs));
        if ((J->deadline && cc_ns() > J->deadline + 10000000000ull) || SBX_CALL_EXPIRED(S)) {
            uint32_t from = rv::cvm::CJ_RUN;
            bool gave_up = cc_cas_acq(&J->state, from, rv::cvm::CJ_ABANDONED) == from;
            if (!gave_up) { from = rv::cvm::CJ_BUSY; gave_up = cc_cas_acq(&J->state, from, rv::cvm::CJ_ABANDONED) == from; }
            if (gave_up) {
                c->wd.t = cc_ns(); c->wd.slot = (uint32_t)(J - c->jobs); c->wd.state = from; c->wd.phase = CCVU32(J->phase);
                c->wd.pc = J->live_pc; c->wd.icount = J->live_icount; c->wd.where = 2;
                atomicAdd((unsigned long long *)&c->wd.count, 1ull);
                sb_s(io->err, name); sb_s(io->err, ": timed out after "); sb_u(io->err, tmo / 1000000000ull);
                sb_s(io->err, " s (GPU wall-clock limit; the job did not answer: slot "); sb_u(io->err, (uint64_t)(J - c->jobs));
                sb_s(io->err, from == rv::cvm::CJ_RUN ? ", never started" : ", running"); sb_s(io->err, ", phase ");
                sb_u(io->err, CCVU32(J->phase)); sb_s(io->err, ", guest pc 0x"); sb_hex64(io->err, J->live_pc);
                sb_s(io->err, ", "); sb_u(io->err, J->live_icount); sb_s(io->err, " instructions)\n");
                return 124;
            }
        }
        __nanosleep(50000);
    }
    const uint32_t ocap = c->ocap;
    sb_put(io->out, J->obuf[0], J->io.on[0] < ocap ? J->io.on[0] : ocap);
    if (!J->io.merged) sb_put(io->err, J->obuf[1], J->io.on[1] < ocap ? J->io.on[1] : ocap);
    if (J->io.on[0] > ocap || (!J->io.merged && J->io.on[1] > ocap)) sb_s(io->err, "\n[output beyond 1 MiB was cut]\n");
    if (nin) io->took = 1;
    const bool ok = J->end == rv::cvm::CE_EXITED || J->end == rv::cvm::CE_FAULT || J->end == rv::cvm::CE_BREAK || J->end == rv::cvm::CE_TIMEOUT ||
                    J->end == rv::cvm::CE_BUDGET ? cc_commit(C->V, C->A, J) : true;
    int st;
    const uint32_t end = J->end;
    if (end == rv::cvm::CE_EXITED) {
        st = (int)(J->exit_code & 255);
        if (sys < 0 && st == 134) { sh_errpfx2(S, io->err); sb_s(io->err, "Aborted (core dumped)\n"); }
    } else if (end == rv::cvm::CE_BUDGET) { sb_s(io->err, name); sb_s(io->err, ": killed: the program used its whole GPU instruction budget\n"); st = 137; }
    else if (end == rv::cvm::CE_TIMEOUT) {
        sb_s(io->err, name); sb_s(io->err, ": timed out after "); sb_u(io->err, tmo / 1000000000ull);
        sb_s(io->err, " s (GPU wall-clock limit; guest pc 0x"); sb_hex64(io->err, J->pc); sb_s(io->err, ", ");
        sb_u(io->err, J->icount); sb_s(io->err, " instructions)\n");
        st = 124;
    } else if (end == rv::cvm::CE_STOPPED) { sb_s(io->err, name); sb_s(io->err, ": stopped: the system is shutting down\n"); st = 143; }
    else if (end == rv::cvm::CE_NOEXEC) {
        sh_errpfx2(S, io->err); sb_s(io->err, name); sb_s(io->err, ": cannot execute binary file: Exec format error\n"); st = 126;
    } else if (end == rv::cvm::CE_TOOBIG) {
        sb_s(io->err, name); sb_s(io->err, ": the program does not fit the GPU process memory\n"); st = 126;
    } else {   // a fault: like SIGSEGV / SIGILL
        sh_errpfx2(S, io->err);
        const bool ill = J->cause == rv::C_ILLEGAL;
        sb_s(io->err, ill ? "Illegal instruction (core dumped) " : "Segmentation fault (core dumped) ");
        sb_s(io->err, name); sb_c(io->err, '\n');
        st = ill ? 132 : 139;
    }
    if (!ok) sb_s(io->err, "the workspace is full: some written files were not kept\n");
    __threadfence();
    cc_st_rel(&J->state, rv::cvm::CJ_FREE);
    return st;
}

__device__ __noinline__ int sbx_cc_exec(SbxSh *S, int idx, int argc, SbxArg *av, SbxIO *io) {
    const SbxInode &I = S->C->V->ino[idx];
    char name[64]; uint32_t k = 0;
    for (; k < av[0].n && k < 63; k++) name[k] = (char)av[0].p[k];
    name[k] = 0;
    const uint64_t budget = 0;   // the kernel's default (AGENTD_CC_BUDGET)
    return cc_job(S, -1, sbx_vfs_data(S->C->V, idx), I.size, argc, av, io, name, budget);
}

// gcc's command line -> tcc's
__device__ __noinline__ int sbx_cc_run(SbxSh *S, int argc, SbxArg *av, SbxIO *io) {
    const SbxArg c = av[0];
    auto is = [&](const SbxArg &a, const char *s) { return sbx_eqs(a.p, a.n, s); };
    SbxArg *o = (SbxArg *)sbx_alloc(S->C->A, sizeof(SbxArg) * (argc + 8));
    if (!o) return SBX_UNSUPPORTED;
    int no = 0;
    o[no++] = SbxArg{(const uint8_t *)"tcc", 3};
    if (is(c, "ranlib") || is(c, "/usr/bin/ranlib")) {   // tcc's archives always have their index
        for (int i = 1; i < argc; i++) if (av[i].n && av[i].p[0] != '-') {
            uint8_t *rel = sbx_tmp(S->C->A, SBX_PATH_MAX);
            int r = sh_path(S, av[i], rel);
            if (r < 0) return SBX_UNSUPPORTED;
            if (r == 0 || sbx_vfs_lookup(S->C->V, rel, (uint32_t)r) < 0) {
                sb_s(io->err, "ranlib: '"); sb_put(io->err, av[i].p, av[i].n); sb_s(io->err, "': No such file\n");
                return 1;
            }
        }
        return 0;
    }
    if (is(c, "ar") || is(c, "/usr/bin/ar")) {
        if (argc < 2) { sb_s(io->err, "Usage: ar [-]{dmpqrstx}[abcDfilMNoOPsSTuvV] archive-file file...\n"); return 1; }
        // tcc -ar [crstvx] lib files: keys without '-', always with the index ('s'); 'u' / 'D' / 'U' are no-ops here
        SbxArg k = av[1];
        uint32_t b = k.n && k.p[0] == '-' ? 1 : 0;
        uint8_t *nk = (uint8_t *)sbx_alloc(S->C->A, k.n + 2);
        if (!nk) return SBX_UNSUPPORTED;
        uint32_t m = 0; bool hs = false, rep = false;
        for (uint32_t i = b; i < k.n; i++) {
            const uint8_t ch = k.p[i];
            if (ch == 'u' || ch == 'D' || ch == 'U' || ch == 'S') continue;
            if (ch == 'r' || ch == 'q') { if (!rep) nk[m++] = 'r'; rep = true; continue; }
            if (ch == 'd') { S->why = "ar d"; S->why_arg = SbxArg{(const uint8_t *)"ar d", 4}; return SBX_UNSUPPORTED; }
            if (ch == 't' || ch == 'x' || ch == 'c' || ch == 'v') { nk[m++] = ch; continue; }
            if (ch == 's') { hs = true; continue; }
            S->why = "ar option"; S->why_arg = SbxArg{(const uint8_t *)"ar (this option)", 16}; return SBX_UNSUPPORTED;
        }
        if (rep || hs) nk[m++] = 's';
        o[no++] = SbxArg{(const uint8_t *)"-ar", 3};
        o[no++] = SbxArg{nk, m};
        for (int i = 2; i < argc; i++) o[no++] = av[i];
        return cc_job(S, 0, nullptr, 0, no, o, io, "ar", 0);
    }
    const bool cpp = is(c, "cpp");
    bool link = !cpp, signedness = false, any_input = false;
    if (cpp) o[no++] = SbxArg{(const uint8_t *)"-E", 2};
    for (int i = 1; i < argc; i++) {
        const SbxArg a = av[i];
        if (is(a, "--version") || (is(a, "-v") && argc == 2)) {
            sb_s(io->out, "cc (GCPU) tcc 0.9.28rc for riscv64-linux-musl, running on the GPU\n");
            sb_s(io->out, "This is TinyCC (LGPL) built for GCPU's RV64 GPU processes; programs are static, LP64, signed char.\n");
            return 0;
        }
        if (is(a, "-dumpversion")) { sb_s(io->out, "0.9.28\n"); return 0; }
        if (is(a, "-dumpmachine")) { sb_s(io->out, "riscv64-linux-musl\n"); return 0; }
        if (is(a, "-print-prog-name=cc1") || (a.n > 12 && sbx_eq(a.p, 12, (const uint8_t *)"-print-file-", 12))) { sb_put(io->out, a.p, 0); sb_c(io->out, '\n'); return 0; }
        if (is(a, "-S")) { S->why = "cc -S"; S->why_arg = SbxArg{(const uint8_t *)"cc -S (assembly output)", 23}; return SBX_UNSUPPORTED; }
        if (is(a, "-c") || is(a, "-E") || is(a, "-M") || is(a, "-MM") || is(a, "-r") || is(a, "-shared") || is(a, "-fsyntax-only")) link = false;
        if (is(a, "-funsigned-char") || is(a, "-fsigned-char")) signedness = true;
        if (is(a, "-ansi")) { o[no++] = SbxArg{(const uint8_t *)"-std=c89", 8}; continue; }
        if ((is(a, "-MT") || is(a, "-MQ")) && i + 1 < argc) { i++; continue; }
        if (a.n > 3 && (sbx_eq(a.p, 3, (const uint8_t *)"-MT", 3) || sbx_eq(a.p, 3, (const uint8_t *)"-MQ", 3))) continue;
        if (a.n > 7 && (sbx_eq(a.p, 7, (const uint8_t *)"-march=", 7) || sbx_eq(a.p, 7, (const uint8_t *)"-mtune=", 7))) continue;
        if (is(a, "-m64") || is(a, "-mno-red-zone")) continue;
        if (is(a, "-fsyntax-only")) { o[no++] = SbxArg{(const uint8_t *)"-c", 2}; o[no++] = SbxArg{(const uint8_t *)"-o", 2}; o[no++] = SbxArg{(const uint8_t *)"/dev/null", 9}; continue; }
        if (a.n > 4 && sbx_eq(a.p, 4, (const uint8_t *)"-Wl,", 4)) {
            // keep the linker options tcc knows; drop the GNU ld tuning ones
            uint8_t *w = (uint8_t *)sbx_alloc(S->C->A, a.n + 1);
            if (!w) return SBX_UNSUPPORTED;
            uint32_t m = 0; for (uint32_t k = 0; k < 4; k++) w[m++] = a.p[k];
            uint32_t s0 = 4; bool kept = false;
            for (uint32_t k = 4; k <= a.n; k++) {
                if (k < a.n && a.p[k] != ',') continue;
                SbxArg part{a.p + s0, k - s0};
                const bool drop = is(part, "--gc-sections") || is(part, "--as-needed") || is(part, "--no-as-needed") || is(part, "-O1") ||
                                  is(part, "-O2") || is(part, "--build-id") || is(part, "--no-undefined") || is(part, "--sort-common") ||
                                  is(part, "-z") || is(part, "relro") || is(part, "now") || is(part, "noexecstack") || is(part, "--hash-style=gnu");
                if (!drop) { if (kept) w[m++] = ','; for (uint32_t t = 0; t < part.n; t++) w[m++] = part.p[t]; kept = true; }
                s0 = k + 1;
            }
            if (kept) o[no++] = SbxArg{w, m};
            continue;
        }
        if (a.n && a.p[0] != '-') any_input = true;
        o[no++] = a;
    }
    if (!any_input && !cpp) {
        bool info = false;
        for (int i = 1; i < argc; i++) if (is(av[i], "-")) info = true;
        if (!info) { sb_put(io->err, c.p, c.n); sb_s(io->err, ": fatal error: no input files\ncompilation terminated.\n"); return 1; }
    }
    if (!signedness) o[no++] = SbxArg{(const uint8_t *)"-fsigned-char", 13};
    if (link) o[no++] = SbxArg{(const uint8_t *)"-static", 7};
    char name[16]; uint32_t k = 0; for (; k < c.n && k < 15; k++) name[k] = (char)c.p[k]; name[k] = 0;
    return cc_job(S, 0, nullptr, 0, no, o, io, name, 0);
}
