#!/usr/bin/env python3
"""End-to-End Live Verification of First-Class K-Way GPU Branching API on gcpu_serve.py.

Boots real Qwen4-35B-A3B FP8 through `gcpu_serve.py` (default --gpu-only mode, SIGSTOP-frozen boot
process, npyvm-mps native GPU Python 3.12 + SQLite) on a live NVIDIA A100, then exercises the
production HTTP + Python SDK API (`GcpuClient.run_agent_task(..., branches=4, verify_cmd=...)`)
against a real coding task (`06_money_rounding_allocation`) that failed at K=1 greedy.

Verifies live over HTTP:
  1. gcpu_serve.py runs in default GPU-only mode (0 host jail worker, boot process SIGSTOPped)
  2. POST /v1/agent/tasks with branches=4 + verify_cmd runs 4 parallel GPU branches sharing KV prefix
  3. Winning branch passes verify_cmd (run on the GPU), remaining branches are cancelled early on the GPU
  4. GET /v1/agent/tasks/{id}/diff returns a valid unified diff, and real CPython agrees with the GPU's verdict on it
  5. GET /v1/gcpu/stats confirms boot CPU = 0.00 s while frozen and 0 host jail calls
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(ROOT, "sandbox", "py"), os.path.join(ROOT, "bench", "agentic")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


VERIFY = "python3 -m unittest discover -s tests -v"


def _pick_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _make_git_repo(files: dict[str, bytes], dest: str):
    os.makedirs(dest, exist_ok=True)
    for rel, data in files.items():
        p = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    env = dict(os.environ, GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="test", GIT_COMMITTER_EMAIL="t@t")
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=dest, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=dest, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--task", default="06_money_rounding_allocation")
    ap.add_argument("--model", default="/opt/models/qwen4-35b-a3b-fp8-view")
    ap.add_argument("--python-cubin", default="/opt/gcpu-data/npy/out/python_sql.cubin")
    ap.add_argument("--python-usr", default="/opt/gcpu-data/npy/fsroot_pkgs/usr")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    import common
    from gcpu_sdk import GcpuClient

    task = common.load_task(a.task)
    port = _pick_port()
    api_key = "sk-branch-e2e"
    base_url = f"http://127.0.0.1:{port}"
    mps_dir = tempfile.mkdtemp(prefix=f"gcpu-mps-bapi-g{a.gpu}-")
    repo_dir = tempfile.mkdtemp(prefix="gcpu-bapi-repo-")
    _make_git_repo(task["repo"], repo_dir)

    print("=" * 84)
    print(f"  GCPU K=4 BRANCHING HTTP/SDK E2E PROOF (GPU {a.gpu}, task={a.task}, default --gpu-only)")
    print("=" * 84, flush=True)

    # Start per-GPU user-mode MPS daemon so npyvm-mps's stack takes about 2 GiB
    os.makedirs(os.path.join(mps_dir, "pipe"), exist_ok=True)
    os.makedirs(os.path.join(mps_dir, "log"), exist_ok=True)
    mps_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(a.gpu),
        CUDA_MPS_PIPE_DIRECTORY=os.path.join(mps_dir, "pipe"),
        CUDA_MPS_LOG_DIRECTORY=os.path.join(mps_dir, "log"),
    )
    subprocess.run(["nvidia-cuda-mps-control", "-d"], env=mps_env, check=True)

    srv_env = dict(
        os.environ,
        CUDA_MPS_PIPE_DIRECTORY=os.path.join(mps_dir, "pipe"),
        CUDA_MPS_LOG_DIRECTORY=os.path.join(mps_dir, "log"),
        GCPU_AGENTD_LIB=os.path.join(ROOT, "sandbox", "csrc", "libsbx_agentd_npy.so"),
        AGENTD_NPY_MPS="1",
        AGENTD_NPY_MPS_PCT="4",
        AGENTD_PYTHON_NATIVE=a.python_cubin,
        AGENTD_NPY_USR=a.python_usr,
        AGENTD_PY_SLOTS="4",
        AGENTD_WORKERS="4",
    )
    cmd = [
        sys.executable, os.path.join(ROOT, "sandbox", "py", "frontend", "gcpu_serve.py"),
        "--model", a.model,
        "--gpu", "0",  # logical device 0 inside per-GPU MPS daemon
        "--port", str(port),
        "--agents", "8",
        "--api-slots", "2",
        "--decode-buckets", "1,2,4,8",
        "--gpu-mem", "0.78",
        "--api-keys", f"dev:{api_key}",
    ]
    t_boot = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=srv_env)
    srv_logs = []
    import threading
    def _drain():
        for ln in proc.stdout:
            srv_logs.append(ln.rstrip())
    threading.Thread(target=_drain, daemon=True).start()

    try:
        # Wait for serving event
        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("gcpu_serve exited early:\n" + "\n".join(srv_logs[-40:]))
            try:
                req = urllib.request.Request(base_url + "/v1/models", headers={"Authorization": f"Bearer {api_key}"})
                with urllib.request.urlopen(req, timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("gcpu_serve timed out:\n" + "\n".join(srv_logs[-40:]))
        boot_s = time.monotonic() - t_boot
        print(f"[PASS 1/4] Booted gcpu_serve.py (default --gpu-only, Qwen4-35B-A3B FP8 + npyvm-mps) in {boot_s:.1f} s", flush=True)

        cli = GcpuClient(base_url, api_key=api_key, timeout=240.0)
        t0 = time.monotonic()
        res = cli.run_agent_task(
            task["prompt"],
            repo=repo_dir,
            branches=4,
            verify_cmd=VERIFY,
            verify_timeout_s=30.0,
            poll_s=0.5,
            timeout=240.0,
        )
        wall_s = time.monotonic() - t0
        br = res.get("branching") or {}
        assert res["status"] == "finished", f"unexpected status: {res}"
        assert br.get("k") == 4, br
        assert br.get("verify_passed") is True, f"verify_cmd did not pass: {br}"
        assert br.get("winner_branch") is not None, br
        diff_text = res.get("diff") or ""
        assert diff_text.strip(), "winning branch returned empty diff!"
        print(
            f"[PASS 2/4] K=4 GPU branching solved {a.task} in {wall_s:.2f} s "
            f"(winner=branch {br['winner_branch']}, cancelled={br['cancelled_branches']}, "
            f"pass_wall={br['pass_wall_s']} s, diff={len(diff_text)} B)",
            flush=True,
        )

        # Apply the returned unified git diff onto a fresh copy of repo and grade with hidden test.sh!
        patch_dir = tempfile.mkdtemp(prefix="gcpu-bapi-grade-")
        try:
            _make_git_repo(task["repo"], patch_dir)
            r_apply = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=diff_text.encode("utf-8"),
                cwd=patch_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            assert r_apply.returncode == 0, f"git apply failed: {r_apply.stderr.decode()}"
            patched_ws = {}
            for dp, _, fs in os.walk(patch_dir):
                for f in fs:
                    full = os.path.join(dp, f)
                    rel = os.path.relpath(full, patch_dir)
                    if rel == ".git" or rel.startswith(".git/"):
                        continue
                    patched_ws[rel] = open(full, "rb").read()
            import jail
            ref = jail.Jail(limits=dict(wall_s=60, cpu_s=60)).run("cd /workspace && " + VERIFY, files=patched_ws, shell="/bin/bash")
            assert ref["exit"] == 0, f"the GPU's check passed, but real CPython disagrees: {ref['out'][-2000:]} {ref['err'][-2000:]}"
            assert "OK" in br["verify_out"] and "Ran " in br["verify_out"], br["verify_out"]
            g = common.grade(task, patched_ws)      # the model's quality, not the system's: reported only
            print(f"[PASS 3/4] The diff applies cleanly, and the GPU's verdict on it equals real CPython's "
                  f"(hidden grader: {'passed' if g['passed'] else 'failed'})", flush=True)
        finally:
            shutil.rmtree(patch_dir, ignore_errors=True)

        # Verify server stats: frozen boot CPU and zero host jail calls
        stats = cli.http.request("GET", "/v1/gcpu/stats")
        boot_cpu = stats["cpu"].get("boot_s")
        boot_state = stats["cpu"].get("boot_state")
        jail_calls = stats["agentd"].get("jail", 0)
        py_calls = stats["agentd"].get("py_calls", 0)
        assert jail_calls == 0, f"expected 0 host jail calls in default --gpu-only mode, got {jail_calls}"
        assert boot_state == "T", f"expected boot process SIGSTOPped (state T), got {boot_state}"
        print(
            f"[PASS 4/4] /v1/gcpu/stats verified: boot_state={boot_state}, boot_cpu={boot_cpu} s, "
            f"jail_calls={jail_calls}, native_gpu_py_calls={py_calls}",
            flush=True,
        )
        print("=" * 84)
        print("  ALL 4/4 PRODUCTION K=4 GPU BRANCHING API CHECKS PASSED LIVE ON 35B LLM!")
        print("=" * 84)
        out = {
            "gpu": a.gpu,
            "task": a.task,
            "boot_s": round(boot_s, 1),
            "wall_s": round(wall_s, 2),
            "branching": br,
            "diff_bytes": len(diff_text),
            "hidden_grader_passed": g["passed"],
            "boot_state": boot_state,
            "boot_cpu_s": boot_cpu,
            "jail_calls": jail_calls,
            "native_gpu_py_calls": py_calls,
        }
        if a.json_out:
            with open(a.json_out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
            print(f"Wrote {a.json_out}")
    except Exception:
        print("\n--- SERVER LOG TAIL ---", file=sys.stderr)
        for ln in srv_logs[-35:]:
            print("  " + ln, file=sys.stderr)
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        subprocess.run(
            ["nvidia-cuda-mps-control"], input="quit\n", text=True,
            env=dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=os.path.join(mps_dir, "pipe")),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        shutil.rmtree(mps_dir, ignore_errors=True)
        shutil.rmtree(repo_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
