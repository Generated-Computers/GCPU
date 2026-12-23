#!/usr/bin/env python3
"""Pack the GPU-native python3 (build.sh's cubin + its /usr tree) for distribution.

  python3 -I vm/native/package.py --cubin NPY/out/python_sql.cubin --usr NPY/fsroot_pkgs/usr --src NPY/src --out DIR [--arch sm_100]

Writes DIR/gcpu-python-3.12-sm80.tar.gz (sm100 etc. for --arch; unpack it in sandbox/data: gcpu_serve finds it there) and
its .sha256. --arch is the build's ARCH (default sm_80); with cuobjdump on PATH the cubin is checked against it. The build
machine's paths, which the compiler leaves in assertion texts and in _sysconfigdata, are replaced by neutral text of the
same length, so nothing in the binary moves. The script fails if anything from --forbid is left in any packed file.
"""
import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile

# the GPUs a cubin of each ARCH runs on: its own major compute capability, same or newer minor
GPUS = {"sm_80": "compute capability 8.x (A100, A30, A40, ...)", "sm_90": "compute capability 9.0 (H100, H200)",
        "sm_100": "compute capability 10.x (B200, B300, GB200, GB300)", "sm_120": "compute capability 12.x (RTX 50 series, RTX PRO 6000)"}
README = """GCPU's GPU-native python3 for NVIDIA GPUs of {gpus}. Other GPUs need their own build.

python_sql.cubin   CPython 3.12 with SQLite, compiled to GPU code
python_usr/        its standard library and a few pure-Python packages (pytest, PyYAML, Jinja2, ...)
licenses/          the licenses of everything in here

Unpack this archive in GCPU's sandbox/data/ folder; gcpu_serve.py then offers python3 to the agents.
Sources and build instructions: vm/native/ in https://github.com/Generated-Computers/GCPU
"""
SQLITE = "SQLite is in the public domain: https://www.sqlite.org/copyright.html\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--usr", required=True)
    ap.add_argument("--src", required=True, help="the unpacked sources (Python-3.12.*, musl-*): license texts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="sm_80", help="the ARCH the cubin was built for (vm/native/build.sh)")
    ap.add_argument("--forbid", default=r"/home/|/mnt/|/data/|/scratch/", help="regular expression of texts that must not be left")
    a = ap.parse_args()
    name = "gcpu-python-3.12-" + a.arch.replace("_", "")
    gpus = GPUS.get(a.arch, "compute capability %s.%s" % (a.arch[3:-1], a.arch[-1]))
    if shutil.which("cuobjdump"):                                           # e.g. "ELF file 1: python_sql.sm_100.cubin"
        got = subprocess.run(["cuobjdump", "--list-elf", a.cubin], capture_output=True, text=True).stdout
        if "." + a.arch + ".cubin" not in got:
            sys.exit("%s is not an %s cubin: %s" % (a.cubin, a.arch, got.strip()))
    root = os.path.realpath(os.path.join(a.src, ".."))                     # the build root ($NPY of build.sh)
    roots = {os.path.abspath(os.path.join(a.src, "..")).encode(), root.encode(), os.path.dirname(root).encode()}

    def clean(b):
        for r in sorted(roots, key=len, reverse=True):                      # /build/______... : same length
            b = b.replace(r, b"/build" + b"_" * (len(r) - 6)) if len(r) > 6 else b
        return b

    files = {"python_sql.cubin": clean(open(a.cubin, "rb").read()), "README.txt": README.format(gpus=gpus).encode(), "licenses/SQLite.txt": SQLITE.encode()}
    modes = {}
    for d, dirs, fs in os.walk(a.usr):
        dirs.sort()
        for f in sorted(fs):
            p = os.path.join(d, f)
            rel = "python_usr/" + os.path.relpath(p, a.usr)
            if os.path.islink(p) or not os.path.isfile(p):
                sys.exit("not a regular file: " + p)
            files[rel] = clean(open(p, "rb").read())
            if f.endswith(".pyc"):
                # "Unchecked hash-based" (PEP 552): valid whatever the source's file time is. By default a .pyc is stale when
                # that time changed (unpacking, cp), and compiling the library again at start needs more stack than the GPU has.
                files[rel] = files[rel][:4] + b"\x01\0\0\0" + bytes(8) + files[rel][16:]
            modes[rel] = 0o755 if os.access(p, os.X_OK) else 0o644
    for d in sorted(os.listdir(a.src)):
        lic = {"Python": ["LICENSE", "Doc/license.rst"], "musl": ["COPYRIGHT"]}.get(d.split("-")[0], [])
        for f in lic:
            files["licenses/%s-%s" % (d, os.path.basename(f))] = clean(open(os.path.join(a.src, d, f), "rb").read())
    no_pyc = [n for n in files if n.startswith("python_usr/lib/python3.12/") and n.endswith(".py") and "site-packages" not in n
              and "/".join(n.split("/")[:-1]) + "/__pycache__/" + n.split("/")[-1][:-3] + ".cpython-312.pyc" not in files]
    if no_pyc:
        print("not precompiled: %d files, e.g. %s" % (len(no_pyc), no_pyc[:5]))
    names = " ".join(files)
    for need in ("licenses/Python-", "licenses/musl-", "python_usr/lib/python3.12/encodings/"):
        if need not in names:
            sys.exit("missing in the package: " + need)
    # paths of people's machines inside third-party texts (a docstring's /home/user example) are not from this build
    bad = [(n, m.group(0)) for n, b in files.items() for m in [re.search(a.forbid.encode(), b)]
           if m and (n.endswith(".cubin") or "_sysconfigdata" in n)]
    who = re.compile("|".join(re.escape(x) for x in {os.environ.get("USER") or "\0", *[p for p in root.split("/") if len(p) > 8]}).encode())
    bad += [(n, "build path or user name") for n, b in files.items() if who.search(b)]
    if bad:
        sys.exit("private text left: %s" % bad[:10])
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, name + ".tar.gz")
    with open(out + ".tmp", "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as t:
        for n in sorted(files):
            ti = tarfile.TarInfo(n)                                         # owner and time: none
            ti.size, ti.mode = len(files[n]), modes.get(n, 0o644)
            t.addfile(ti, io.BytesIO(files[n]))
    os.replace(out + ".tmp", out)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    open(out + ".sha256", "w").write("%s  %s\n" % (h, os.path.basename(out)))
    print("%s: %d files, %.1f MB packed, %.1f MB unpacked\nsha256 %s" % (
        out, len(files), os.path.getsize(out) / 1e6, sum(map(len, files.values())) / 1e6, h))


if __name__ == "__main__":
    main()
