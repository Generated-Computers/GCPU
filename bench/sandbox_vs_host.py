#!/usr/bin/env python3
"""Reproducible head-to-head benchmark: GCPU GPU Sandbox vs. Host Linux Isolation Baselines.

Measures on the same machine:
  1. Workspace cold start + first exec (GCPU GPU Sandbox vs. bwrap / subprocess / git-repo copy)
  2. K-way repo fork + isolated edit + verify + unified diff (GCPU O(1) CoW VRAM fork vs.
     host directory copy + bwrap/bash + git diff, and git worktree)
  3. End-to-End Encrypted GPU Enclave overhead (plain GPU exec vs. X25519 + ChaCha20-Poly1305 inside HBM)
  4. 256-way 128 MiB CoW VRAM fork (if sandbox/csrc/vfs_fork_bench is built)
  5. Optional native GPU python3 + sqlite3 inside plain & encrypted GPU enclave (--python-cubin / --python-usr)

Usage:
  python3 bench/sandbox_vs_host.py --gpu 0
  python3 bench/sandbox_vs_host.py --gpu 0 --branches 32 --repo-files 64
"""
from __future__ import annotations
import argparse
import base64
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SBX_PY = os.path.join(ROOT, "sandbox", "py")
FE_DIR = os.path.join(SBX_PY, "frontend")
for _p in (FE_DIR, SBX_PY):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _make_repo_files(nfiles: int, file_kb: int) -> dict[str, str]:
    pad = ("# " + ("x" * 77) + "\n") * max(1, (file_kb * 1024) // 80)
    files = {
        "config.ini": "mode=prod\nretries=3\nbug=YES\n",
        "orders.json": json.dumps([{"id": i, "amt": i * 10} for i in range(1, 21)]) + "\n",
    }
    for i in range(max(0, nfiles - 2)):
        files[f"src/mod_{i:03d}.py"] = f"VALUE = {i}\n" + pad
    return files


def _write_host_repo(root: str, files: dict[str, str]):
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)


def _has_bwrap() -> bool:
    if not shutil.which("bwrap"):
        return False
    r = subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--unshare-pid", "--", "/bin/true"],
        capture_output=True,
    )
    return r.returncode == 0


def _run_host_cmd(cwd: str, cmd: str, use_bwrap: bool):
    if use_bwrap:
        argv = [
            "bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/etc", "/etc",
        ]
        if os.path.exists("/lib64"):
            argv += ["--ro-bind", "/lib64", "/lib64"]
        argv += ["--bind", cwd, "/workspace", "--chdir", "/workspace",
                 "--unshare-pid", "--proc", "/proc", "--dev", "/dev",
                 "--", "/bin/bash", "-c", cmd]
        return subprocess.run(argv, capture_output=True, text=True, check=True)
    return subprocess.run(["/bin/bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--branches", type=int, default=32, help="number of parallel workspace forks to benchmark")
    ap.add_argument("--repo-files", type=int, default=64, help="number of files in the synthetic repo")
    ap.add_argument("--file-kb", type=int, default=4, help="size of each synthetic file in KiB")
    ap.add_argument("--iters", type=int, default=20, help="iterations for steady-state exec latency")
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from cc_attest import EnclaveCrypto, gpu_cc_status
    from sandbox_api import SandboxService

    files = _make_repo_files(a.repo_files, a.file_kb)
    repo_kib = sum(len(v.encode("utf-8")) for v in files.values()) / 1024.0
    use_bwrap = _has_bwrap()
    host_label = "bwrap (Linux ns)" if use_bwrap else "host bash + copytree"

    svc = SandboxService(gpu_id=0, data_mib=32, arena_mib=16, max_total=max(128, a.branches + 16),
                         python_cubin=a.python_cubin, python_usr=a.python_usr)
    st = gpu_cc_status(a.gpu)
    results = {
        "gpu": st["gpu_name"],
        "repo_files": len(files),
        "repo_kib": round(repo_kib, 1),
        "branches": a.branches,
        "host_isolation": host_label,
        "gpu_python3": svc.python_enabled,
    }

    try:
        # Warmup GPU
        w = svc.create("bench", files={"w.txt": "ok\n"})
        svc.exec(w, "cat w.txt")
        svc.destroy("bench", w.id)

        # ---- 1. Steady-state shell exec latency: GCPU plain vs GCPU E2E encrypted vs Host ----
        base = svc.create("bench", files=files, max_sessions=a.branches + 16)
        enc = EnclaveCrypto()
        hs = svc.cc_handshake(base, enc.pub_b64)
        enc.complete_handshake(base64.b64decode(hs["gpu_pub_b64"]), base64.b64decode(hs["salt_b64"]))

        cmd = "grep -c '^bug=' config.ini && awk -F= '/retries/{print $2 * 2}' config.ini"
        gpu_plain_us, wall_plain_ms = [], []
        for _ in range(a.iters):
            r = svc.exec(base, cmd)
            assert r["exit"] == 0
            gpu_plain_us.append(r["gpu_us"])
            wall_plain_ms.append(r["wall_ms"])

        gpu_enc_us, wall_enc_ms = [], []
        for _ in range(a.iters):
            seq, ct, tag = enc.seal_cmd(cmd)
            t0 = time.monotonic()
            r = svc.cc_exec_sealed(base, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
            rc, _ = enc.open_cmd_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
            assert rc == 0
            gpu_enc_us.append(r["gpu_us"])
            wall_enc_ms.append((time.monotonic() - t0) * 1000.0)

        tmp_root = tempfile.mkdtemp(prefix="gcpu_bench_host_")
        try:
            host_base = os.path.join(tmp_root, "base")
            _write_host_repo(host_base, files)
            host_exec_ms = []
            for _ in range(a.iters):
                t0 = time.monotonic()
                _run_host_cmd(host_base, cmd, use_bwrap)
                host_exec_ms.append((time.monotonic() - t0) * 1000.0)

            # ---- 2. K-way workspace fork + isolated edit + verify + diff ----
            # 2a. GCPU O(1) CoW VRAM fork
            t0 = time.monotonic()
            children = []
            fork_gpu_us = []
            for i in range(a.branches):
                ch = svc.fork("bench", base.id, max_sessions=a.branches + 16)
                fork_gpu_us.append(ch.fork_us)
                children.append(ch)
            gcpu_fork_total_ms = (time.monotonic() - t0) * 1000.0

            t1 = time.monotonic()
            for i, ch in enumerate(children):
                r = svc.exec(ch, f"sed -i 's/bug=YES/bug=FIXED_{i}/' config.ini && grep -q FIXED_{i} config.ini")
                assert r["exit"] == 0
                d = svc.diff(ch)
                assert f"+bug=FIXED_{i}" in d["diff"]
            gcpu_edit_diff_ms = (time.monotonic() - t1) * 1000.0
            for ch in children:
                svc.destroy("bench", ch.id)

            # 2b. Host copytree + isolated exec + git diff --no-index
            t0 = time.monotonic()
            host_branches = []
            for i in range(a.branches):
                dst = os.path.join(tmp_root, f"branch_{i}")
                shutil.copytree(host_base, dst)
                host_branches.append(dst)
            host_copy_total_ms = (time.monotonic() - t0) * 1000.0

            t1 = time.monotonic()
            for i, dst in enumerate(host_branches):
                _run_host_cmd(dst, f"sed -i 's/bug=YES/bug=FIXED_{i}/' config.ini && grep -q FIXED_{i} config.ini",
                              use_bwrap)
                subprocess.run(
                    ["git", "diff", "--no-index", os.path.join(host_base, "config.ini"),
                     os.path.join(dst, "config.ini")],
                    capture_output=True, text=True,
                )
            host_edit_diff_ms = (time.monotonic() - t1) * 1000.0

            # 2c. Host git worktree (init repo once, then time K worktree adds)
            git_repo = os.path.join(tmp_root, "git_base")
            shutil.copytree(host_base, git_repo)
            subprocess.run(["git", "init", "-q"], cwd=git_repo, check=True)
            subprocess.run(["git", "config", "user.email", "bench@gcpu"], cwd=git_repo, check=True)
            subprocess.run(["git", "config", "user.name", "bench"], cwd=git_repo, check=True)
            subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=git_repo, check=True)
            t0 = time.monotonic()
            for i in range(a.branches):
                wt = os.path.join(tmp_root, f"wt_{i}")
                subprocess.run(["git", "worktree", "add", "-q", "--detach", wt], cwd=git_repo, check=True)
            git_wt_total_ms = (time.monotonic() - t0) * 1000.0

            # ---- 3. Optional GPU Python3 benchmark (plain & encrypted) ----
            py_stats = None
            if svc.python_enabled:
                py_cmd = "python3 -c 'import json; d=json.load(open(\"orders.json\")); print(sum(x[\"amt\"] for x in d))'"
                # warmup
                r0 = svc.exec(base, py_cmd)
                assert r0["exit"] == 0 and r0["output"].strip() == "2100", f"bad py output: {r0}"
                py_plain_ms, py_enc_ms, py_host_ms = [], [], []
                for _ in range(5):
                    r = svc.exec(base, py_cmd)
                    py_plain_ms.append(r["gpu_us"] / 1000.0)
                    seq, ct, tag = enc.seal_cmd(py_cmd)
                    re = svc.cc_exec_sealed(base, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                    rc, out = enc.open_cmd_result(seq, base64.b64decode(re["ct_b64"]), base64.b64decode(re["tag_b64"]))
                    assert rc == 0 and out.strip() == "2100"
                    py_enc_ms.append(re["gpu_us"] / 1000.0)
                    th = time.monotonic()
                    _run_host_cmd(host_base, py_cmd, use_bwrap)
                    py_host_ms.append((time.monotonic() - th) * 1000.0)
                py_stats = {
                    "gpu_plain_ms": round(statistics.median(py_plain_ms), 2),
                    "gpu_encrypted_ms": round(statistics.median(py_enc_ms), 2),
                    "host_ms": round(statistics.median(py_host_ms), 2),
                }
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        svc.destroy("bench", base.id)

        # ---- 4. Optional 256-way 128 MiB CoW fork microbench ----
        cow_256_ms = None
        bench_bin = os.path.join(ROOT, "sandbox", "csrc", "vfs_fork_bench")
        if os.path.isfile(bench_bin):
            rb = subprocess.run([bench_bin, "256", "7168", "1", "128"], capture_output=True, text=True)
            for ln in rb.stdout.splitlines():
                if "1 -> 256 parallel VRAM fork:" in ln:
                    cow_256_ms = ln.strip()

        results.update({
            "exec_gpu_plain_us": round(statistics.median(gpu_plain_us), 1),
            "exec_wall_plain_ms": round(statistics.median(wall_plain_ms), 3),
            "exec_gpu_encrypted_us": round(statistics.median(gpu_enc_us), 1),
            "exec_wall_encrypted_ms": round(statistics.median(wall_enc_ms), 3),
            "exec_host_ms": round(statistics.median(host_exec_ms), 3),
            "fork_gpu_per_branch_us": round(statistics.median(fork_gpu_us), 2),
            "fork_gcpu_api_total_ms": round(gcpu_fork_total_ms, 2),
            "fork_host_copy_total_ms": round(host_copy_total_ms, 2),
            "fork_git_worktree_total_ms": round(git_wt_total_ms, 2),
            "edit_diff_gcpu_total_ms": round(gcpu_edit_diff_ms, 2),
            "edit_diff_host_total_ms": round(host_edit_diff_ms, 2),
            "cow_256_128mib": cow_256_ms,
            "python3": py_stats,
        })
    finally:
        svc.close_all()

    fork_speedup_copy = results["fork_host_copy_total_ms"] / max(0.001, results["fork_gcpu_api_total_ms"])
    fork_speedup_wt = results["fork_git_worktree_total_ms"] / max(0.001, results["fork_gcpu_api_total_ms"])
    exec_speedup = results["exec_host_ms"] / max(0.001, results["exec_wall_plain_ms"])
    e2e_speedup = results["edit_diff_host_total_ms"] / max(0.001, results["edit_diff_gcpu_total_ms"])

    print("=" * 78)
    print(f"  GCPU GPU SANDBOX vs. HOST LINUX ({host_label})")
    print(f"  GPU: {results['gpu']}  |  Repo: {results['repo_files']} files ({results['repo_kib']} KiB)  |  Branches: {a.branches}")
    print("=" * 78)
    print(f"{'Operation':<42} {'GCPU GPU':>14} {'Host Baseline':>14} {'Speedup':>8}")
    print("-" * 78)
    print(f"{'Shell exec (median, plain)':<42} {results['exec_wall_plain_ms']:>11.3f} ms {results['exec_host_ms']:>11.3f} ms {exec_speedup:>7.1f}x")
    print(f"{'Shell exec (E2E X25519+ChaCha20 enclave)':<42} {results['exec_wall_encrypted_ms']:>11.3f} ms {'(N/A plain)':>14} {'0B host':>8}")
    print(f"{f'{a.branches}-way repo fork (CoW VRAM vs copytree)':<42} {results['fork_gcpu_api_total_ms']:>11.2f} ms {results['fork_host_copy_total_ms']:>11.2f} ms {fork_speedup_copy:>7.1f}x")
    print(f"{f'{a.branches}-way repo fork (CoW VRAM vs git worktree)':<42} {results['fork_gcpu_api_total_ms']:>11.2f} ms {results['fork_git_worktree_total_ms']:>11.2f} ms {fork_speedup_wt:>7.1f}x")
    print(f"{f'{a.branches}x isolated edit + verify + diff':<42} {results['edit_diff_gcpu_total_ms']:>11.2f} ms {results['edit_diff_host_total_ms']:>11.2f} ms {e2e_speedup:>7.1f}x")
    print(f"{'GPU CoW fork kernel time (per branch)':<42} {results['fork_gpu_per_branch_us']:>11.2f} us {'-':>14} {'O(1)':>8}")
    if py_stats:
        print(f"{'Python 3.12 JSON sum (plain / encrypted)':<42} {py_stats['gpu_plain_ms']:>5.1f}/{py_stats['gpu_encrypted_ms']:<5.1f} ms {py_stats['host_ms']:>11.2f} ms {'HBM-only':>8}")
    if cow_256_ms:
        print("-" * 78)
        print("  256-way 128 MiB CoW microbench: " + cow_256_ms)
    print("=" * 78)

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {a.json_out}")


if __name__ == "__main__":
    main()
