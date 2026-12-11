// sbx_sysns.h - the GPU shell's read-only system namespace: /usr/bin (and /bin, the same directory) holds one entry
// per program the GPU provides, so agents probing for tools (`which make`, `ls /usr/bin/gcc*`, `test -x
// /usr/bin/make`, `cat /usr/bin/make | head -1`, `/usr/bin/make --version`) see a small, consistent Linux. The
// entries live in the agent's VFS under SBX_SYS_MARK (sbx_vfs.h), are filled at task start (sbx_sys_populate)
// and sealed read-only with /skills; they are never exported. Running one runs the GPU program of that name
// (sbx_sh_run.h). Contents are a two-line marker, not machine code: there is no host binary behind them.
#pragma once
#include "sbx_tools.h"   // SBX_NOINLINE, sbx_vfs.h

// Every program name the GPU shell runs (builtins, GPU python3, GPU make / C toolchain, GPU git). Keep in step with
// sh_run_argv (sbx_sh_exec.h) and the `which` list (sbx_sh_run.h).
// (function-local: a namespace-scope array would be host memory in device code)
SBX_HD static inline const char *sbx_sys_prog_name(unsigned k) {
    static const char *const sbx_sys_progs[] = {
    "awk", "bash", "basename", "cat", "cc", "chmod", "cmp", "cp", "cut", "c99", "diff", "dirname", "echo", "egrep", "env",
    "false", "fgrep", "find", "gcc", "git", "grep", "head", "install", "jq", "ls", "make", "mawk", "md5sum", "mkdir",
    "mktemp", "mv", "nl", "od", "printenv", "printf", "pwd", "python", "python3", "python3.12", "readlink", "realpath",
    "rm", "rmdir", "sed", "seq", "sh", "sha256sum", "sleep", "sort", "tail", "tcc", "tee", "test", "timeout", "touch",
    "tr", "tree", "true", "uniq", "wc", "whoami", "xargs", "xxd", "ar", "ranlib", "cpp", "[", "stat", "file", "comm", "paste",
    "rev", "tac", "base64", "fold", "bc", "id", "locale", "nproc", "gzip", "gunzip", "zcat", "tar", "type", "hash",
    "df", "free", "ifne", "ln", "sqlite3"};
    return k < sizeof(sbx_sys_progs) / sizeof(sbx_sys_progs[0]) ? sbx_sys_progs[k] : 0;
}

// Fill /usr and /usr/bin (before the VFS is sealed). Returns false if the VFS is full.
// (noinline: its buffers stay out of the callers' frames: agentd's task init is inlined into the persistent kernel)
SBX_HD static SBX_NOINLINE bool sbx_sys_populate(SbxVfs *V) {
    uint8_t p[64];
    const uint8_t usr[4] = {SBX_SYS_MARK, 'u', 's', 'r'};
    int d = sbx_vfs_get(V, usr, 4, true);
    if (d < 0) return false;
    V->ino[d].mode = 0755;
    const uint8_t ub[8] = {SBX_SYS_MARK, 'u', 's', 'r', '/', 'b', 'i', 'n'};
    d = sbx_vfs_get(V, ub, 8, true);
    if (d < 0) return false;
    V->ino[d].mode = 0755;
    for (unsigned k = 0; sbx_sys_prog_name(k); k++) {
        const char *nm = sbx_sys_prog_name(k);
        uint32_t n = 0;
        for (; n < 8; n++) p[n] = ub[n];
        p[n++] = '/';
        for (uint32_t i = 0; nm[i] && n < 60; i++) p[n++] = (uint8_t)nm[i];
        // "#!/gcpu/gpu-program NAME\n# GCPU runs NAME on the GPU; there is no host binary.\n"
        uint8_t body[160]; uint32_t b = 0;
        const char *h1 = "#!/gcpu/gpu-program ", *h2 = "\n# GCPU runs ", *h3 = " on the GPU; there is no host binary.\n";
        for (uint32_t i = 0; h1[i]; i++) body[b++] = (uint8_t)h1[i];
        for (uint32_t i = 0; nm[i]; i++) body[b++] = (uint8_t)nm[i];
        for (uint32_t i = 0; h2[i]; i++) body[b++] = (uint8_t)h2[i];
        for (uint32_t i = 0; nm[i]; i++) body[b++] = (uint8_t)nm[i];
        for (uint32_t i = 0; h3[i]; i++) body[b++] = (uint8_t)h3[i];
        int f = sbx_vfs_write(V, p, n, body, b);
        if (f < 0) return false;
        V->ino[f].mode = 0755;
    }
    return true;
}

// Is rel (a normalized path) a program entry of the system namespace? Sets the program name.
SBX_HD static inline bool sbx_sys_prog(const uint8_t *rel, uint32_t n, SbxArg *name) {
    if (n <= 9 || rel[0] != SBX_SYS_MARK || !sbx_eq(rel + 1, 8, (const uint8_t *)"usr/bin/", 8)) return false;
    for (uint32_t k = 9; k < n; k++) if (rel[k] == '/') return false;
    *name = SbxArg{rel + 9, n - 9};
    return true;
}
