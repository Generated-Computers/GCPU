"""Boot an engine, run the smoke client from a CUDA-less process, stop the engine.

    python tests/smoke.py --gpu 2 --model PATH [boot args ...]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def boot(model, gpu, shm, extra, log_path, timeout_s=1800):
    """Start gcpu_core.boot; return (Popen, READY dict). Raises with the log tail if the process dies first."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=ROOT)
    log = open(log_path, "w")
    p = subprocess.Popen([sys.executable, "-m", "gcpu_core.boot", "--model", model, "--shm", shm] + extra,
                         env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, text=True)
    t0 = time.time()
    for line in p.stdout:
        if line.startswith("{") and '"READY"' in line:
            return p, json.loads(line)
        if time.time() - t0 > timeout_s:
            break
    p.kill()
    log.close()
    tail = open(log_path).read()[-4000:]
    raise RuntimeError(f"boot failed (rc={p.wait()}):\n{tail}")


def start_rdma(shm, log_path, extra=(), timeout_s=60, boot_p=None):
    """Start gcpu-rdma for a running engine; return (Popen, RDMA_READY dict). On failure, also stop boot_p (the
    engine it was meant for), so no booted engine is left behind."""
    log = open(log_path, "w")
    p = subprocess.Popen([os.path.join(ROOT, "gcpu_core", "gcpu-rdma"), "--shm", shm, *extra], stdout=subprocess.PIPE,
                         stderr=log, text=True)
    t0 = time.time()
    for line in p.stdout:
        if '"RDMA_READY"' in line:
            return p, json.loads(line)
        if time.time() - t0 > timeout_s:
            break
    p.kill()
    err = f"gcpu-rdma failed (rc={p.wait()}): {open(log_path).read()[-2000:]}"
    if boot_p is not None:
        try:
            stop(boot_p, shm)
        except Exception:
            boot_p.kill()
    raise RuntimeError(err)


def cpu_ticks(pid):
    """utime + stime of a process (all threads), in clock ticks."""
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return int(f[11]) + int(f[12])


def stop(p, shm):
    from gcpu_core import abi
    c = abi.Client(shm)
    st = c.stats()
    c.stop_engine(); c.close()
    try:
        out = p.communicate(timeout=120)[0]
    except subprocess.TimeoutExpired:
        p.kill(); out = "timeout"
    return st, p.returncode, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--shm", default="gcpu_smoke")
    a, extra = ap.parse_known_args()
    os.makedirs(os.path.join(ROOT, "..", "logs", "step4"), exist_ok=True)
    p, ready = boot(a.model, a.gpu, a.shm, extra, os.path.join(ROOT, "..", "logs", "step4", f"{a.shm}_boot.log"))
    print("READY", json.dumps(ready), flush=True)
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, "client_smoke.py"), a.shm, a.model],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=ROOT), cwd=ROOT, timeout=300)
    finally:
        st, rc, out = stop(p, a.shm)
    print("boot exit", rc, (out or "").strip()[-200:])
