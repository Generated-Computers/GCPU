#!/usr/bin/env python3
"""ncc_gpu_exec: compile any standard C program directly to native nvptx64 GPU machine code (.cubin)
and execute it on NVIDIA GPU SMs with ZERO RISC-V CPU emulation (no rvvm) and ZERO GSP dependency.

Pipeline:
  prog.c + ncc_main_glue.c --(clang --target=nvptx64)--> bitcode
  --(llvm-link + gcpu_rt.bc + musl libc.bc)--> opt -O2 --> sandbox_pass.cpp --> ir_finish.py --> llc --> ptxas --> prog.cubin
  --> executed natively on GPU SMs via npy_run.

Usage:
  python3 vm/native/ncc_gpu_exec.py prog.c --gpu 0 [-- arg1 arg2 ...]
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def compile_c_to_cubin(c_files: list[str], out_cubin: str, npy_root: str, cuda_dir: str = "/usr/local/cuda",
                       arch: str = "sm_80", opt_level: str = "O2") -> float:
    t0 = time.monotonic()
    llvm_bin = os.path.join(npy_root, "llvm", "bin")
    ncc = os.path.join(HERE, "ncc.py")
    glue = os.path.join(HERE, "ncc_main_glue.c")
    rt_bc = os.path.join(npy_root, "obj", "gcpu_rt.bc")
    libc_bc = os.path.join(npy_root, "sysroot", "bc", "libc.bc")
    env = dict(os.environ, GCPU_NPY_ROOT=npy_root, NPY=npy_root, GCPU_ARCH=arch)
    ptx_attr = "+ptx86" if arch.startswith("sm_10") or arch.startswith("sm_12") else ("+ptx80" if arch.startswith("sm_9") else "+ptx78")

    with tempfile.TemporaryDirectory(prefix="gcpu_ncc_") as td:
        bcs = []
        for idx, src in enumerate([glue] + list(c_files)):
            bc = os.path.join(td, f"u{idx}.bc")
            subprocess.run([sys.executable, ncc, f"-{opt_level}", "-c", "-o", bc, src], env=env, check=True)
            bcs.append(bc)
        prog_bc = os.path.join(td, "prog.bc")
        linked_bc = os.path.join(td, "linked.bc")
        o2_bc = os.path.join(td, "o2.bc")
        opt_bc = os.path.join(td, "opt.bc")
        opt_ll = os.path.join(td, "opt.ll")
        nc_ll = os.path.join(td, "nc.ll")
        nc_bc = os.path.join(td, "nc.bc")
        ptx = os.path.join(td, "prog.ptx")

        subprocess.run([os.path.join(llvm_bin, "llvm-link"), "-o", prog_bc] + bcs + [rt_bc], check=True)
        subprocess.run([os.path.join(llvm_bin, "llvm-link"), "-o", linked_bc, prog_bc, "--only-needed", libc_bc], check=True)
        api = (["-internalize-public-api-list=gcpu_" + s for s in
                "entry serve probe_sp dispatch ctl fault win_hi stack_over stack_end stack_soft stack_top usp image rel image_bytes rel_n data_end".split()] +
               ["-internalize-public-api-list=__gcpu_" + s for s in
                "memcpy memmove memset memcmp memchr strlen strcmp strncmp".split()])
        subprocess.run([os.path.join(llvm_bin, "opt"), *api, "-expand-variadics-override=lowering",
                        f"-passes=internalize,globaldce,default<{opt_level}>,expand-variadics", "-o", o2_bc, linked_bc], check=True)
        subprocess.run([os.path.join(llvm_bin, "opt"), "-load-pass-plugin=" + os.path.join(npy_root, "bin", "gcpu_sandbox.so"),
                        "-passes=gcpu-sandbox,globaldce", "-o", opt_bc, o2_bc], check=True)
        subprocess.run([os.path.join(llvm_bin, "llvm-dis"), "-o", opt_ll, opt_bc], check=True)
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "ir_finish.py"), opt_ll, nc_ll], check=True)
        subprocess.run([os.path.join(llvm_bin, "llvm-as"), "-o", nc_bc, nc_ll], check=True)
        subprocess.run([
            os.path.join(llvm_bin, "llc"), f"-{opt_level}", "-mtriple=nvptx64-nvidia-cuda",
            f"-mcpu={arch}", f"-mattr={ptx_attr}", "-o", ptx, nc_bc,
        ], check=True)
        subprocess.run([os.path.join(cuda_dir, "bin", "ptxas"), f"-arch={arch}", "-O3", "-o", out_cubin, ptx], check=True)
    return time.monotonic() - t0


def run_cubin(cubin: str, npy_root: str, gpu: str = "0", prog_args: list[str] | None = None,
              ws_dir: str | None = None, reps: int = 1) -> subprocess.CompletedProcess:
    npy_run = os.path.join(npy_root, "bin", "npy_run")
    with tempfile.TemporaryDirectory(prefix="gcpu_ncc_usr_") as empty_usr:
        cmd = [npy_run, "--cubin", cubin, "--usr", empty_usr, "--ram", "64", "--stack", "32768", "--reps", str(reps)]
        if ws_dir:
            cmd += ["--ws", ws_dir]
        cmd += ["--", "prog"] + list(prog_args or [])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        return subprocess.run(cmd, env=env, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("c_files", nargs="+")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--npy-root", default=os.environ.get("GCPU_NPY_ROOT", "/opt/gcpu-data/npy"))
    ap.add_argument("--out-cubin", default=None)
    ap.add_argument("--arch", default=os.environ.get("GCPU_ARCH", os.environ.get("ARCH", "sm_80")))
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--ws", default=None)
    argv = sys.argv[1:]
    if "--" in argv:
        idx = argv.index("--")
        own_argv, prog_args = argv[:idx], argv[idx + 1:]
    else:
        own_argv, prog_args = argv, []
    a = ap.parse_args(own_argv)

    with tempfile.TemporaryDirectory(prefix="gcpu_ncc_out_") as td:
        cubin = a.out_cubin or os.path.join(td, "prog.cubin")
        t_compile = compile_c_to_cubin(a.c_files, cubin, a.npy_root, arch=a.arch)
        r = run_cubin(cubin, a.npy_root, gpu=a.gpu, prog_args=prog_args, ws_dir=a.ws, reps=a.reps)
        sys.stderr.write(f"[ncc_gpu_exec] compiled native nvptx64 cubin in {t_compile:.2f} s ({os.path.getsize(cubin) / 1024:.1f} KiB)\n")
        if r.stderr:
            sys.stderr.write(r.stderr)
        sys.stdout.write(r.stdout)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
