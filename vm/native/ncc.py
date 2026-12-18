#!/usr/bin/python3 -I
"""GCPU native: a cross 'C compiler' for nvptx64 (sm_80) against the musl-nvptx64 sysroot.

Compile steps emit LLVM bitcode objects. A link step (no -c/-E/-S/-M) llvm-links the inputs with the needed parts
of libc.bc and fails like a real linker if a symbol stays undefined (so autoconf's function checks are right).
Runtime symbols the device runtime provides (__gcpu_*) count as defined.
"""
import glob, os, subprocess, sys, tempfile

N = os.environ.get("GCPU_NPY_ROOT", os.environ.get("NPY", "/opt/gcpu-data/npy"))
L = N + "/llvm/bin"
SR = os.environ.get("NCC_SYSROOT", N + "/sysroot")
_CLANG_INC = sorted(glob.glob(N + "/llvm/lib/clang/*/include"))
_CLANG_INC_DIR = _CLANG_INC[-1] if _CLANG_INC else (N + "/llvm/lib/clang/23/include")
ARCH = os.environ.get("GCPU_ARCH", os.environ.get("ARCH", "sm_80"))
BASE = [L + "/clang", "--target=nvptx64-nvidia-cuda", f"-march={ARCH}", "-nogpulib", "-nostdinc",
        "-isystem", SR + "/include", "-idirafter", _CLANG_INC_DIR, "-D__linux__", "-Dlinux", "-D__unix__", "-Dunix", "-D__gnu_linux__",
        "-fno-builtin-printf", "-fmath-errno", "-Wno-unused-command-line-argument"]
RUNTIME_OK = ("__gcpu_", "llvm.", "__nvvm_")


def main(argv):
    link = not any(a in ("-c", "-E", "-S", "-M", "-MM") for a in argv)
    if not link:
        extra = [] if ("-E" in argv or "-M" in argv or "-MM" in argv) else ["-emit-llvm"]
        return subprocess.call(BASE + extra + argv)
    out, inputs, cargs, i = "a.out", [], [], 0
    while i < len(argv):
        a = argv[i]
        if a == "-o":
            out = argv[i + 1]; i += 2; continue
        if a.startswith("-l") or a.startswith("-L") or a.startswith("-Wl,") or a in ("-static", "-shared", "-pthread", "-rdynamic"):
            if a.startswith("-l") and a[2:] not in ("m", "c", "pthread", "dl", "util", "rt"):
                lib = os.path.join(SR, "lib", "lib%s.a" % a[2:])
                if not os.path.exists(lib):
                    sys.stderr.write("ncc: cannot find -l%s\n" % a[2:]); return 1
                inputs.append(("lib", lib))
            i += 1; continue
        if a.endswith((".c", ".o", ".bc", ".a")) and not a.startswith("-"):
            inputs.append(("src" if a.endswith(".c") else ("lib" if a.endswith(".a") else "obj"), a))
        else:
            cargs.append(a)
        i += 1
    with tempfile.TemporaryDirectory() as td:
        objs, libs = [], []
        for k, (kind, f) in enumerate(inputs):
            if kind == "src":
                o = os.path.join(td, "s%d.bc" % k)
                r = subprocess.call(BASE + ["-emit-llvm", "-c", "-o", o] + cargs + [f])
                if r: return r
                objs.append(o)
            elif kind == "lib":
                libs.append(f)
            else:
                objs.append(f)
        if not objs:
            sys.stderr.write("ncc: no input files\n"); return 1
        # llvm-link's --only-needed applies to every input but the first: link the objects first
        whole = os.path.join(td, "whole.bc")
        r = subprocess.call([L + "/llvm-link", "-o", whole] + objs)
        if r: return r
        r = subprocess.call([L + "/llvm-link", "-o", out, whole, "--only-needed"] + libs + [SR + "/bc/libc.bc"])
        if r: return r
        u = subprocess.run([L + "/llvm-nm", "--undefined-only", "-j", out], capture_output=True, text=True).stdout.split()
        bad = [s for s in u if not s.startswith(RUNTIME_OK)]
        if bad:
            sys.stderr.write("ncc: undefined symbols: %s\n" % " ".join(bad[:20]))
            os.unlink(out)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
