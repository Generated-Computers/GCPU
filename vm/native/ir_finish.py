#!/usr/bin/python3 -I
"""The last changes to a GPU program's LLVM IR (after sandbox_pass.cpp, before llc), on its text.

Names: every symbol whose name contains '.' (except llvm.* intrinsics) is renamed ('.' -> '_$') and the CUDA device-runtime
names (malloc, free, vprintf, __assertfail: musl's own) get a __gcpu_ prefix: llvm-split promotes private symbols such as
.str.5 to externals, and PTX identifiers may not start with '.'.

Stack guard: every function that calls another one (or has a large frame) first compares the stack pointer with the end of the
thread's stack. Running over it would be a GPU fault, which ends every process that shares the GPU; with the guard the thread
sets gcpu_stack_over and leaves, and gcpu_serve's watcher reports the call as failed (gcpu_rt.cpp).

usage: ir_finish.py IN.ll OUT.ll
"""
import re
import sys

SYM_RE = re.compile(r'@([-a-zA-Z$._0-9]+)')
STR_RE = re.compile(r'c"[^"]*"')


RESERVED = {"malloc", "free", "vprintf", "vfprintf", "printf", "__assertfail"}   # CUDA device-runtime names: ptxas special-cases them


def rename_dots(line):
    def sym(m):
        n = m.group(1)
        if n in RESERVED:
            return "@__gcpu_" + n
        if "." not in n or n.startswith("llvm."):
            return m.group(0)
        return "@" + n.replace(".", "_$")
    out, last = [], 0
    for m in STR_RE.finditer(line):   # leave string constants alone
        out.append(SYM_RE.sub(sym, line[last:m.start()])); out.append(m.group(0)); last = m.end()
    out.append(SYM_RE.sub(sym, line[last:]))
    return "".join(out)


GUARD = ('  call void asm sideeffect "{ .reg .u32 gsp, gse; .reg .pred gpp; stacksave.u32 gsp; ld.const.u32 gse, [$1]; '
         'setp.lt.u32 gpp, gsp, gse; @gpp st.global.u32 [$0], 1; @gpp exit; }", "l,l,~{memory}"'
         '(ptr @gcpu_stack_over, ptr addrspace(4) @gcpu_stack_end)')
ARRAY_RE = re.compile(r"\[(\d+) x ")


def stack_guard(lines):
    """Insert GUARD after the allocas of every function that needs one."""
    out, n, guarded, seen = [], 0, 0, 0
    while n < len(lines):
        l = lines[n]
        out.append(l)
        n += 1
        if not (l.startswith("define ") and l.endswith("{")):
            continue
        end = lines.index("}", n)
        body = lines[n:end]
        seen += 1
        calls = any((" call " in b or " invoke " in b) and " asm " not in b and "@llvm." not in b for b in body)
        big = any(" = alloca " in b and max([int(x) for x in ARRAY_RE.findall(b)] or [0]) > 128 for b in body)
        if "nvptx_kernel" in l or "@__gcpu_tr_" in l or not (calls or big):
            out += body
            n = end
            continue
        # the entry block ends at its terminator; its allocas come first
        at, k = 0, 0
        if body and re.match(r'^("[^"]*"|[-\w.$]+):', body[0]):
            at = k = 1
        while k < len(body) and not re.match(r"^  (br|ret|switch|unreachable|indirectbr|invoke) ?", body[k]):
            if " = alloca " in body[k]:
                at = k + 1
            k += 1
        out += body[:at] + [GUARD] + body[at:]
        n = end
        guarded += 1
    lines[:] = out
    sys.stderr.write("stack guard: %d of %d functions\n" % (guarded, seen))


def main(src, dst):
    lines = open(src).read().split("\n")
    stack_guard(lines)
    lines = [rename_dots(l) if "@" in l else l for l in lines]
    # i1 globals (GlobalOpt's shrink-to-bool) as i8: an extern i1 would be printed as a .pred global (invalid PTX); i1 loads and
    # stores through the opaque pointer still read/write one byte
    for n, l in enumerate(lines):
        if l.startswith("@") and (" global i1 " in l or " constant i1 " in l):
            lines[n] = l.replace(" global i1 false", " global i8 0").replace(" global i1 true", " global i8 1") \
                        .replace(" constant i1 false", " constant i8 0").replace(" constant i1 true", " constant i8 1")
    open(dst, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
