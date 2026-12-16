#!/usr/bin/python3 -I
"""Break reference cycles between global variable initializers for the NVPTX backend.

PTX needs every global used in an initializer to be emitted before it, so LLVM's NVPTX printer rejects cycles
("Circular dependency found in global variable set"). CPython's static objects are full of them (type objects
point at each other and at themselves). For every global on a cycle (a non-trivial SCC or a self reference) this
keeps the original initializer in a private constant twin `@X.gcpu_init`, makes `@X` a zero-initialised mutable
global, and emits `__gcpu_init_cycles()`, which copies every twin into its global; the device runtime calls it first
thing. Twins are referenced only by that function, so the remaining graph is acyclic.

With --rename-dots, every symbol whose name contains '.' (except llvm.* intrinsics) is renamed ('.' -> '_$') and the CUDA
device-runtime names (malloc, free, vprintf, __assertfail: musl's own) get a __gcpu_ prefix:
llvm-split promotes private symbols such as .str.5 to externals, and PTX identifiers may not start with '.'.

With --tramp, every indirect call goes through one trampoline per signature (__gcpu_tr_N(fp, args...)): ptxas and
nvlink resolve each indirect call site against every address-taken function of its prototype, and CPython has
~100,000 such sites (inlined Py_DECREF -> tp_dealloc and the tp_* slots), which makes them run for hours and use
hundreds of GB. With trampolines there are a few hundred indirect sites; the cost is one extra call level.

With --stack-guard, every function that calls another one (or has a large frame) first compares the stack pointer with the
end of the thread's stack. Running over it would be a GPU fault, which ends every process that shares the GPU; with the
guard the thread sets gcpu_stack_over and leaves, and gcpu_serve's watcher reports the call as failed (gcpu_rt.cpp).

With --keep-all, a global table takes every defined function's address (nvlink keeps only those and what kernels reach).

usage: break_cycles.py IN.ll OUT.ll [--rename-dots] [--tramp] [--stack-guard] [--keep-all]
"""
import re
import sys

GLOBAL_RE = re.compile(r'^(@[-a-zA-Z$._0-9]+|@"[^"]*") = ')
NAME_RE = re.compile(r'@(?:[-a-zA-Z$._0-9]+|"[^"]*")')
OPEN, CLOSE = "([{<", ")]}>"


def skip_balanced(s, i):
    """s[i] is an opening bracket: index just past its matching close (strings c"..." skipped)."""
    depth = 0
    while i < len(s):
        ch = s[i]
        if ch == '"':
            i = s.index('"', i + 1) + 1
            continue
        if ch in OPEN:
            depth += 1
        elif ch in CLOSE:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced")


def split_global(line):
    """-> (head 'NAME = <linkage...> global|constant ', type, init, tail ', align ...') or None (declarations)."""
    m = GLOBAL_RE.match(line)
    if not m:
        return None
    rest_at = m.end()
    km = re.compile(r'\b(global|constant) ').search(line, rest_at)
    if not km:
        return None
    head_end = km.end()
    prefix = line[rest_at:km.start()]
    if "external" in prefix.split() or "extern_weak" in prefix.split():
        return None
    # type: up to the first top-level space after a complete type
    i = head_end
    if line[i] in OPEN:
        i = skip_balanced(line, i)
    else:
        while i < len(line) and line[i] not in " ,":
            i += 1
    ty = line[head_end:i]
    if i >= len(line) or line[i] != " ":
        return None   # no initializer
    j = i + 1
    # initializer: up to the first top-level ", " that starts the attribute list (or end of line)
    k = j
    while k < len(line):
        ch = line[k]
        if ch == '"':
            k = line.index('"', k + 1) + 1
            continue
        if ch in OPEN:
            k = skip_balanced(line, k)
            continue
        if ch == ",":
            break
        k += 1
    return line[:head_end], ty, line[j:k], line[k:]


def tarjan(nodes, edges):
    index, low, on, stack, out = {}, {}, set(), [], []
    counter = [0]
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(edges.get(root, ())))]
        index[root] = low[root] = counter[0]; counter[0] += 1
        stack.append(root); on.add(root)
        while work:
            v, it = work[-1]
            adv = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1
                    stack.append(w); on.add(w)
                    work.append((w, iter(edges.get(w, ()))))
                    adv = True
                    break
                elif w in on:
                    low[v] = min(low[v], index[w])
            if adv:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop(); on.discard(w); comp.append(w)
                    if w == v:
                        break
                out.append(comp)
    return out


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


CALL_RE = re.compile(r'^(\s*(?:%[-\w.$]+ = )?(?:tail |musttail |notail )?call )(.*?)(%[-\w.$]+)\((.*)$')
RETATTR = re.compile(r'\b(noundef|nonnull|noalias|inreg|signext|zeroext|align \d+|dereferenceable(?:_or_null)?\(\d+\)|range\([^)]*\)|nofpclass\([^)]*\))\s*')
FLAGS = {"fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc"}


def split_top(s):
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        if ch == '"':
            j = s.index('"', i + 1); cur.append(s[i:j + 1]); i = j + 1; continue
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip()); cur = []
        else:
            cur.append(ch)
        i += 1
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def first_type(a):
    if a[0] in "{<[":
        return a[:skip_balanced(a, 0)]
    return a.split()[0]


def trampolines(lines):
    sigs, defs, n_sites = {}, [], 0
    for n, l in enumerate(lines):
        if " call " not in l or "%" not in l or not l.startswith(" "):
            continue
        m = CALL_RE.match(l)
        if not m or "..." in m.group(2) or " asm " in m.group(2):
            continue
        pre, mid, fp, rest = m.groups()
        try:
            end = skip_balanced("(" + rest, 0) - 1
        except (ValueError, IndexError):
            continue
        args_s, tail = rest[:end - 1], rest[end:]
        # mid: [flags] [cc] [return attrs] return-type
        toks = mid.strip()
        while toks.split(" ", 1)[0] in FLAGS:
            toks = toks.split(" ", 1)[1] if " " in toks else ""
        rattrs = " ".join(x for x in ("signext", "zeroext") if re.search(r"\b%s\b" % x, toks))
        ret = RETATTR.sub("", toks).strip()
        if not ret or ret.startswith(("cc ", "fastcc", "coldcc")):
            continue
        args = split_top(args_s) if args_s.strip() else []
        try:
            atys = [(first_type(a), " ".join(x for x in ("signext", "zeroext") if re.search(r"\b%s\b" % x, a))) for a in args]
        except (ValueError, IndexError):
            continue
        key = (ret, rattrs, tuple(atys))
        k = sigs.get(key)
        if k is None:
            k = sigs[key] = len(sigs)
            params = ", ".join("%s %s%%a%d" % (t, (x + " ") if x else "", i) for i, (t, x) in enumerate(atys))
            cargs = params
            body = ("  call %s%s %%f(%s)\n  ret void" % ((rattrs + " ") if rattrs else "", ret, cargs) if ret == "void" else
                    "  %%r = call %s%s %%f(%s)\n  ret %s %%r" % ((rattrs + " ") if rattrs else "", ret, cargs, ret))
            defs.append("define internal %s%s @__gcpu_tr_%d(ptr %%f%s) noinline {\n%s\n}" %
                        ((rattrs + " ") if rattrs else "", ret, k, (", " + params) if params else "", body))
        lines[n] = "%s%s @__gcpu_tr_%d(ptr %s%s%s" % (pre.replace("musttail ", "tail "), mid, k, fp, (", " + args_s) if args_s.strip() else "", ")" + tail)
        n_sites += 1
    lines.extend(defs)
    sys.stderr.write("trampolines: %d indirect call sites -> %d signatures\n" % (n_sites, len(sigs)))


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


DEF_RE = re.compile(r'^define [^@]*@([-\w.$]+)\(')


def keep_all(lines):
    """A table taking the address of every defined function: nvlink keeps address-taken functions (and what
    kernels reach) only, and the program's module has no kernel that reaches it (see gcpu_rt.cpp)."""
    names = [m.group(1) for m in map(DEF_RE.match, lines) if m]
    lines.append("@__gcpu_all_fns = global [%d x ptr] [%s], align 8" % (len(names), ", ".join("ptr @" + n for n in names)))
    sys.stderr.write("keep-all: %d functions\n" % len(names))


def main(src, dst, dots=False, tramp=False, keep=False, guard=False):
    lines = open(src).read().split("\n")
    if tramp:
        trampolines(lines)
    if guard:
        stack_guard(lines)
    if keep:
        keep_all(lines)
    if dots:
        lines = [rename_dots(l) if "@" in l else l for l in lines]
        # i1 globals (GlobalOpt's shrink-to-bool) as i8: an extern i1 would be printed as a .pred global
        # (invalid PTX); i1 loads and stores through the opaque pointer still read/write one byte
        for n, l in enumerate(lines):
            if l.startswith("@") and (" global i1 " in l or " constant i1 " in l):
                lines[n] = l.replace(" global i1 false", " global i8 0").replace(" global i1 true", " global i8 1") \
                            .replace(" constant i1 false", " constant i8 0").replace(" constant i1 true", " constant i8 1")
    info = {}
    for n, ln in enumerate(lines):
        if not ln.startswith("@"):
            continue
        p = split_global(ln)
        if p:
            info[GLOBAL_RE.match(ln).group(1)] = (n, p)
    edges = {g: set(x for x in NAME_RE.findall(p[2]) if x in info) for g, (n, p) in info.items()}
    cyc = set()
    for comp in tarjan(list(info), edges):
        if len(comp) > 1 or comp[0] in edges[comp[0]]:
            cyc.update(comp)
    body = []
    for g in sorted(cyc):
        n, (head, ty, init, tail) = info[g]
        twin = (g[:-1] + '_$gcpu_init"') if g.endswith('"') else g + "_$gcpu_init"
        al = re.search(r", align (\d+)", tail)
        newhead = re.sub(r"\bconstant $", "global ", head)
        newhead = newhead.replace(" unnamed_addr ", " ").replace(" local_unnamed_addr ", " ")
        lines[n] = newhead + ty + " zeroinitializer" + tail
        lines.append("%s = private constant %s %s%s" % (twin, ty, init, (", align " + al.group(1)) if al else ""))
        k = len(body)
        body.append("  %%s%d = getelementptr %s, ptr null, i64 1\n  %%n%d = ptrtoint ptr %%s%d to i64\n"
                    "  call void @llvm.memcpy.p0.p0.i64(ptr %s, ptr %s, i64 %%n%d, i1 false)" % (k, ty, k, k, g, twin, k))
    lines = [l for l in lines if not (l.startswith("declare ") and "@__gcpu_init_cycles(" in l)]
    lines.append("define void @__gcpu_init_cycles() {\n%s\n  ret void\n}" % "\n".join(body))
    if not any(l.startswith("declare void @llvm.memcpy.p0.p0.i64") for l in lines):
        lines.append("declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)")
    open(dst, "w").write("\n".join(lines) + "\n")
    sys.stderr.write("break_cycles: %d globals, %d on cycles (made runtime-initialised)\n" % (len(info), len(cyc)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--rename-dots" in sys.argv[3:], "--tramp" in sys.argv[3:], "--keep-all" in sys.argv[3:],
         "--stack-guard" in sys.argv[3:])
