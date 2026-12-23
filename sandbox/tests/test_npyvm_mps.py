"""End-to-end test of MPS-isolated native nvptx64 CPython (npyvm-mps) inside agentd.

Starts an isolated user-mode CUDA MPS daemon on the target GPU, runs sandbox/tests/agentd_py.py
(7 tests: hello, args/env/stdin/exit, workspace read/write, unittest, stdlib/sqlite, etc.) with
GCPU_AGENTD_LIB=libsbx_agentd_npy.so and AGENTD_NPY_MPS=1 (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=4),
verifies all 7 tests pass and VRAM stays bounded, and cleanly shuts
down the MPS daemon.
"""
import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)


def sm_count(gpu):
    """Streaming multiprocessors of nvidia-smi's GPU `gpu` (PCI bus order), or 108 (A100) if the driver cannot say."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        d, n = ctypes.c_int(0), ctypes.c_int(0)
        if cu.cuInit(0) == 0 and cu.cuDeviceGet(ctypes.byref(d), int(gpu)) == 0 and \
                cu.cuDeviceGetAttribute(ctypes.byref(n), 16, d) == 0 and n.value > 0:   # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            return n.value
    except OSError:
        pass
    return 108


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--usr", required=True)
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--pct", default="4")
    ap.add_argument("--host-python", default=None)
    a = ap.parse_args()

    pipe_dir = tempfile.mkdtemp(prefix="gcpu_mps_pipe_")
    log_dir = tempfile.mkdtemp(prefix="gcpu_mps_log_")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_dir
    env["CUDA_MPS_LOG_DIRECTORY"] = log_dir
    try:
        # Start user-mode CUDA MPS daemon on this GPU
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"failed to start MPS daemon: {r.stderr or r.stdout}")
        time.sleep(0.5)

        run_env = dict(env)
        run_env["GCPU_AGENTD_LIB"] = os.path.join(SBX, "csrc", "libsbx_agentd_npy.so")
        run_env["AGENTD_PYTHON_NATIVE"] = a.cubin
        run_env["AGENTD_NPY_USR"] = a.usr
        run_env["AGENTD_NPY_MPS"] = "1"
        run_env["AGENTD_NPY_MPS_PCT"] = str(a.pct)
        run_env["AGENTD_PY_SLOTS"] = "2"
        run_env["AGENTD_NPY_RAM_MIB"] = "256"
        # agentd keeps its own small stack; npyvm-mps has 256 KiB per thread, on pct% of the SMs
        # Under an MPS daemon started with CUDA_VISIBLE_DEVICES=a.gpu, clients see GPU 0.
        run_env["CUDA_VISIBLE_DEVICES"] = "0"
        cmd = [sys.executable, os.path.join(HERE, "agentd_py.py"), a.tokdir,
               "--gpu", "0", "--lib", run_env["GCPU_AGENTD_LIB"]]
        if a.host_python:
            cmd += ["--host-python", a.host_python]
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, env=run_env)
        peak_mib = 0
        while p.poll() is None:
            q = subprocess.run(
                ["nvidia-smi", "-i", str(a.gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            )
            if q.returncode == 0 and q.stdout.strip().isdigit():
                peak_mib = max(peak_mib, int(q.stdout.strip()))
            time.sleep(0.25)
        wall = time.monotonic() - t0
        print(f"test_npyvm_mps: exit={p.returncode} wall={wall:.2f}s peak_gpu_vram={peak_mib} MiB (pct={a.pct}%)")
        assert p.returncode == 0, f"agentd_py.py failed under MPS (rc={p.returncode})"
        # agentd's stacks 3.4 GiB and python3's 2 GiB on an A100 (108 SMs): stack memory is reserved per SM, so the
        # bound grows with the GPU (B300, 148 SMs: 12.3 GB; measured 11.2 GB)
        bound = 9000 * sm_count(a.gpu) // 108
        assert peak_mib < bound, f"expected bounded VRAM under MPS (< {bound} MiB), saw {peak_mib} MiB"
    finally:
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.3)
        shutil.rmtree(pipe_dir, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
