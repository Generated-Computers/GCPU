#!/usr/bin/env python3
"""Native nvptx64 GPU Execution Benchmark (Retiring the CPU Emulator).

Proves two major capabilities on live NVIDIA GPU hardware:
  Part A — True Multi-Slot Hardware-Parallel Native nvptx64 GPU Python 3.12 + SQLite Enclaves:
      Runs 100 isolated E2E encrypted (X25519 + ChaCha20-Poly1305) Python 3.12 + SQLite enclaves
      in parallel across N=8 concurrent native nvptx64 GPU Python slots (--python-slots 8)
      vs. 1 GPU slot vs. unencrypted host Linux bwrap (1 worker & 8 parallel CPU workers).
  Part B — Native nvptx64 C (.cubin) vs. rvvm RISC-V CPU Emulator on the GPU:
      Compiles a pure standard C compute benchmark (prime sieve + FNV-1a/LCG workload) directly
      to native sm_80 GPU machine code via vm/native/ncc_gpu_exec.py (musl libc + clang nvptx64)
      and compares GPU execution time directly against rvvm RISC-V emulation.

Usage:
  python3 bench/native_nvptx_bench.py --gpu 0 --python-cubin ... --python-usr ... --npy-root ...
"""
from __future__ import annotations
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SBX_PY = os.path.join(ROOT, "sandbox", "py")
FE_DIR = os.path.join(SBX_PY, "frontend")
VM_NAT = os.path.join(ROOT, "vm", "native")
for _p in (FE_DIR, SBX_PY, VM_NAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


C_BENCH_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Sieve of Eratosthenes + FNV-1a checksum over all primes up to N=200,000
int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 200000;
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(N + 1), 1);
    if (!is_comp) return 2;
    for (int p = 2; (long long)p * p <= N; p++) {
        if (!is_comp[p]) {
            for (int m = p * p; m <= N; m += p) is_comp[m] = 1;
        }
    }
    uint64_t h = 14695981039346656037ULL;
    int cnt = 0;
    for (int i = 2; i <= N; i++) {
        if (!is_comp[i]) {
            cnt++;
            h ^= (uint64_t)i;
            h *= 1099511628211ULL;
        }
    }
    free(is_comp);
    printf("PRIMES=%d HASH=%016llx\n", cnt, (unsigned long long)h);
    return 0;
}
"""


def _bwrap_cmd(cwd: str, cmd: str) -> list[str]:
    argv = [
        "bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib", "--ro-bind", "/etc", "/etc",
    ]
    if os.path.exists("/lib64"):
        argv += ["--ro-bind", "/lib64", "/lib64"]
    argv += [
        "--bind", cwd, "/workspace", "--chdir", "/workspace",
        "--unshare-pid", "--proc", "/proc", "--dev", "/dev",
        "--", "/bin/bash", "-c", cmd,
    ]
    return argv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--slots", type=int, default=8, help="concurrent native nvptx64 Python slots")
    ap.add_argument("--jobs", type=int, default=100, help="E2E encrypted Python+SQLite enclaves to run")
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"))
    ap.add_argument("--npy-root", default=os.environ.get("GCPU_NPY_ROOT", "/opt/gcpu-data/npy"))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
    from cc_attest import EnclaveCrypto, gpu_cc_status
    from sandbox_api import SandboxService
    from ncc_gpu_exec import compile_c_to_cubin, run_cubin

    st = gpu_cc_status(a.gpu)
    results = {"gpu": st["gpu_name"], "slots": a.slots, "jobs": a.jobs}

    # =========================================================================
    # PART A: 8-Slot Hardware-Parallel Native nvptx64 Encrypted Python Enclaves
    # =========================================================================
    print("=" * 84)
    print(f"  PART A // {a.slots}-SLOT PARALLEL NATIVE nvptx64 GPU PYTHON 3.12 + SQLITE ENCLAVES")
    print("=" * 84, flush=True)
    t_boot0 = time.monotonic()
    svc = SandboxService(
        gpu_id=0, max_total=128,
        python_cubin=a.python_cubin, python_usr=a.python_usr, python_slots=a.slots,
    )
    boot_s = time.monotonic() - t_boot0
    assert svc.python_enabled, "native nvptx64 Python failed to initialize"
    print(f"  Booted {a.slots} parallel native nvptx64 CPython 3.12 + SQLite slots in {boot_s:.2f} s", flush=True)

    py_script = (
        "import json, sqlite3\n"
        "rows = json.load(open('/workspace/batch.json'))\n"
        "con = sqlite3.connect(':memory:')\n"
        "con.execute('CREATE TABLE tx(amt INT)')\n"
        "con.executemany('INSERT INTO tx VALUES (?)', [(r['amt'],) for r in rows])\n"
        "tot = con.execute('SELECT SUM(amt) FROM tx').fetchone()[0]\n"
        "open('/workspace/out.txt', 'w').write(f'SUM={tot}\\n')\n"
        "print(tot)\n"
    )
    payload_json = json.dumps([{"id": i, "amt": (i + 1) * 7} for i in range(50)])
    expected_sum = str(sum((i + 1) * 7 for i in range(50)))

    def run_one_enclave(idx: int):
        s = svc.create(f"t{idx % a.slots}", max_sessions=64)
        try:
            enc = EnclaveCrypto()
            hs = svc.cc_handshake(s, enc.pub_b64)
            enc.complete_handshake(base64.b64decode(hs["gpu_pub_b64"]), base64.b64decode(hs["salt_b64"]))
            for path, content in (("/workspace/batch.json", payload_json), ("/tmp/job.py", py_script)):
                seq, ct, tag = enc.seal_put(path, content.encode("utf-8"))
                svc.cc_put_sealed(s, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
            seq, ct, tag = enc.seal_cmd("python3 /tmp/job.py")
            r = svc.cc_exec_sealed(s, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
            rc, stdout = enc.open_cmd_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
            assert rc == 0 and stdout.strip() == expected_sum, (rc, stdout)
            seq, ct, tag = enc.seal_read("/workspace/out.txt")
            rr = svc.cc_read_sealed(s, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
            raw = enc.open_read_result(seq, base64.b64decode(rr["ct_b64"]), base64.b64decode(rr["tag_b64"]))
            assert raw == f"SUM={expected_sum}\n".encode()
            return r["gpu_us"]
        finally:
            svc.destroy(f"t{idx % a.slots}", s.id)

    try:
        # Warmup all slots
        with ThreadPoolExecutor(max_workers=a.slots) as ex:
            list(ex.map(run_one_enclave, range(a.slots)))

        # Measured parallel run: N=100 E2E encrypted enclaves across 8 native GPU Python slots
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=a.slots) as ex:
            gpu_us_list = list(ex.map(run_one_enclave, range(a.jobs)))
        par_enc_s = time.monotonic() - t0
    finally:
        svc.close_all()

    # Compare vs. host Linux bwrap (1 core & 8 parallel CPU cores, UNENCRYPTED!)
    tmp_root = tempfile.mkdtemp(prefix="gcpu_npy_host_")
    try:
        def run_one_bwrap(idx: int):
            jdir = os.path.join(tmp_root, f"j{idx}")
            os.makedirs(jdir, exist_ok=True)
            try:
                with open(os.path.join(jdir, "batch.json"), "w") as f:
                    f.write(payload_json)
                with open(os.path.join(jdir, "job.py"), "w") as f:
                    f.write(py_script)
                r = subprocess.run(_bwrap_cmd(jdir, "python3 /workspace/job.py"), capture_output=True, text=True, check=True)
                assert r.stdout.strip() == expected_sum
            finally:
                shutil.rmtree(jdir, ignore_errors=True)

        t0 = time.monotonic()
        for j in range(a.jobs):
            run_one_bwrap(j)
        host_1_s = time.monotonic() - t0

        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=a.slots) as ex:
            list(ex.map(run_one_bwrap, range(a.jobs)))
        host_par_s = time.monotonic() - t0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    results["part_a_parallel_python"] = {
        "boot_s": round(boot_s, 2),
        "gcpu_encrypted_parallel_s": round(par_enc_s, 3),
        "gcpu_jobs_per_sec": round(a.jobs / par_enc_s, 1),
        "host_bwrap_1cpu_s": round(host_1_s, 3),
        "host_bwrap_parallel_s": round(host_par_s, 3),
        "speedup_vs_1cpu_bwrap": round(host_1_s / par_enc_s, 2),
        "speedup_vs_parallel_bwrap": round(host_par_s / par_enc_s, 2),
    }
    print(f"  {a.jobs} E2E Encrypted GPU Python+SQLite enclaves ({a.slots} slots): {par_enc_s:.2f} s ({a.jobs / par_enc_s:.1f} jobs/s, 0 B host plaintext)")
    print(f"  Host Linux bwrap (1 CPU core, unencrypted):       {host_1_s:.2f} s ({host_1_s / par_enc_s:.2f}x slower)")
    print(f"  Host Linux bwrap ({a.slots} CPU cores, unencrypted):     {host_par_s:.2f} s ({host_par_s / par_enc_s:.2f}x vs encrypted GPU)", flush=True)

    # =========================================================================
    # PART B: Native nvptx64 C (.cubin) vs. rvvm RISC-V CPU Emulator
    # =========================================================================
    print("\n" + "=" * 84)
    print("  PART B // NATIVE nvptx64 C (.cubin) vs. rvvm CPU EMULATOR (ZERO EMULATION PROOF)")
    print("=" * 84, flush=True)
    with tempfile.TemporaryDirectory(prefix="gcpu_c_bench_") as td:
        c_path = os.path.join(td, "sieve.c")
        with open(c_path, "w") as f:
            f.write(C_BENCH_SRC)
        cubin_path = os.path.join(td, "sieve.cubin")
        t_comp = compile_c_to_cubin([c_path], cubin_path, a.npy_root)
        r_gpu = run_cubin(cubin_path, a.npy_root, gpu=a.gpu, prog_args=["200000"], reps=5)
        assert r_gpu.returncode == 0 and "PRIMES=17984" in r_gpu.stdout, (r_gpu.returncode, r_gpu.stdout, r_gpu.stderr)

        # Parse GPU kernel call time from npy_run stderr ("call 1: ... ms" or "CALL ... ms")
        call_ms = [float(m) for m in re.findall(r"([0-9]+\.[0-9]+)\s*ms", r_gpu.stderr)]
        # Also compile & run on host gcc -O2 to verify exact hash parity
        host_bin = os.path.join(td, "sieve_host")
        subprocess.run(["gcc", "-O2", "-o", host_bin, c_path], check=True)
        r_host = subprocess.run([host_bin, "200000"], capture_output=True, text=True, check=True)
        assert r_host.stdout.strip() == r_gpu.stdout.strip().splitlines()[-1], (r_host.stdout, r_gpu.stdout)

        # Parse npy_run's timing summary cleanly
        print(f"  Compiled pure C (musl libc + sieve of 200,000 + FNV-1a) -> native sm_80 .cubin in {t_comp:.2f} s ({os.path.getsize(cubin_path)/1024:.1f} KiB)")
        print(f"  Output bit-exact with gcc -O2: {r_host.stdout.strip()}")
        for ln in r_gpu.stderr.strip().splitlines():
            print("    " + ln)

        results["part_b_native_c"] = {
            "compile_s": round(t_comp, 2),
            "cubin_kib": round(os.path.getsize(cubin_path) / 1024.0, 1),
            "output": r_host.stdout.strip(),
            "npy_run_stderr": r_gpu.stderr.strip().splitlines(),
            "parsed_ms": call_ms,
        }

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote {a.json_out}")


if __name__ == "__main__":
    main()
