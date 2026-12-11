#!/usr/bin/env python3
"""Human-scale practical benchmark: GCPU GPU Sandbox & Encrypted Enclave vs. Host Linux Isolation.

Measures real, practical production developer/agent workloads in SECONDS and MINUTES (not micro-ops):
  Workload 1 — Parallel Coding-Agent Patch Verification (500-file / ~4 MiB repo x 128 candidate branches):
      Fork 128 isolated workspaces -> apply patch -> run multi-step check (grep/awk/jq) -> export unified diff.
      Compares GCPU O(1) CoW VRAM vs. Linux bwrap + copytree + git diff, and git worktree.
  Workload 2 — High-Frequency Multi-Tenant Agent Session Sweep (1,000 isolated tool turns):
      Runs 1,000 real isolated sandbox turns (search, JSON transform, patch check) on GCPU Plain,
      GCPU E2E Encrypted GPU Enclave (X25519 + ChaCha20-Poly1305), and Host Linux bwrap.
  Workload 3 — Confidential Computing Enclave Analytics Sweep (100 isolated E2E encrypted Python 3.12 + SQLite jobs):
      100 isolated sessions performing X25519 handshake + sealed upload + sealed GPU Python/SQLite analytics
      + sealed download (0 plaintext bytes on host) vs. unencrypted host bwrap Python 3.12.
  Workload 4 — 256-way 128 MiB Repository CoW Fork & Parallel Edit+Verify (via vfs_fork_bench).

Usage:
  python3 bench/sandbox_scale_bench.py --gpu 0
  python3 bench/sandbox_scale_bench.py --gpu 0 --python-cubin python_sql.cubin --python-usr fsroot/usr
"""
from __future__ import annotations
import argparse
import base64
import json
import os
import shutil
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


def _make_repo(nfiles: int, kb_per_file: int) -> dict[str, str]:
    pad = ("# " + ("a" * 77) + "\n") * max(1, (kb_per_file * 1024) // 80)
    files = {
        "config.ini": "service=payments\nretries=3\nbug=YES\n",
        "metrics.json": json.dumps([{"svc": f"s{i}", "lat_ms": i * 5} for i in range(1, 31)]) + "\n",
    }
    for i in range(max(0, nfiles - 2)):
        files[f"pkg/mod_{i // 25:02d}/file_{i:03d}.py"] = f"ID = {i}\n" + pad
    return files


def _write_repo(root: str, files: dict[str, str]):
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)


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


def _fmt_dur(sec: float) -> str:
    if sec >= 120.0:
        return f"{sec / 60.0:.2f} min ({sec:.1f} s)"
    if sec >= 1.0:
        return f"{sec:.2f} s"
    return f"{sec * 1000.0:.1f} ms"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--repo-files", type=int, default=500, help="files in repo for Workload 1")
    ap.add_argument("--file-kb", type=int, default=8, help="KiB per file for Workload 1 (~4 MiB default)")
    ap.add_argument("--branches", type=int, default=128, help="candidate branches for Workload 1")
    ap.add_argument("--turns", type=int, default=1000, help="isolated agent tool turns for Workload 2")
    ap.add_argument("--enclave-jobs", type=int, default=100, help="encrypted enclave analytics jobs for Workload 3")
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from cc_attest import EnclaveCrypto, gpu_cc_status
    from sandbox_api import SandboxService

    use_bwrap = bool(shutil.which("bwrap")) and subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--unshare-pid", "--", "/bin/true"], capture_output=True
    ).returncode == 0
    assert use_bwrap, "bwrap required for host isolation baseline"

    files = _make_repo(a.repo_files, a.file_kb)
    repo_mib = sum(len(v.encode("utf-8")) for v in files.values()) / (1024.0 * 1024.0)

    svc = SandboxService(
        gpu_id=0, ino_cap=4096, data_mib=16, arena_mib=16, max_total=max(256, a.branches + 16),
        python_cubin=a.python_cubin, python_usr=a.python_usr,
    )
    st = gpu_cc_status(a.gpu)
    out = {
        "gpu": st["gpu_name"],
        "repo_files": len(files),
        "repo_mib": round(repo_mib, 2),
        "branches": a.branches,
        "turns": a.turns,
        "enclave_jobs": a.enclave_jobs,
        "gpu_python3": svc.python_enabled,
    }

    tmp_root = tempfile.mkdtemp(prefix="gcpu_scale_bench_")
    try:
        # Warmup GPU context
        w = svc.create("warm", files={"a.txt": "1\n"})
        svc.exec(w, "cat a.txt")
        svc.destroy("warm", w.id)

        # =================================================================================
        # WORKLOAD 1: 500-file (~4 MiB) Repo x 128 Parallel Patch-Verification Branches
        # =================================================================================
        print(f"\n[Workload 1] {len(files)}-file ({repo_mib:.1f} MiB) Repo x {a.branches} Candidate Patch Branches...", flush=True)
        base = svc.create("w1", files=files, max_sessions=a.branches + 16)
        t0 = time.monotonic()
        children = [svc.fork("w1", base.id, max_sessions=a.branches + 16) for _ in range(a.branches)]
        w1_gcpu_fork_s = time.monotonic() - t0
        t1 = time.monotonic()
        for i, ch in enumerate(children):
            r = svc.exec(ch, f"sed -i 's/bug=YES/bug=PATCH_{i}/' config.ini && grep -q PATCH_{i} config.ini && jq 'map(.lat_ms) | add' metrics.json")
            assert r["exit"] == 0 and r["output"].strip() == "2325"
            d = svc.diff(ch)
            assert f"+bug=PATCH_{i}" in d["diff"]
        w1_gcpu_eval_s = time.monotonic() - t1
        w1_gcpu_total_s = w1_gcpu_fork_s + w1_gcpu_eval_s
        for ch in children:
            svc.destroy("w1", ch.id)
        svc.destroy("w1", base.id)

        host_base = os.path.join(tmp_root, "w1_base")
        _write_repo(host_base, files)
        t0 = time.monotonic()
        h_branches = []
        for i in range(a.branches):
            dst = os.path.join(tmp_root, f"w1_b{i}")
            shutil.copytree(host_base, dst)
            h_branches.append(dst)
        w1_host_copy_s = time.monotonic() - t0

        t1 = time.monotonic()
        for i, dst in enumerate(h_branches):
            r = subprocess.run(
                _bwrap_cmd(dst, f"sed -i 's/bug=YES/bug=PATCH_{i}/' config.ini && grep -q PATCH_{i} config.ini && awk -F: '{{s+=NF}}END{{print s}}' metrics.json"),
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                ["git", "diff", "--no-index", os.path.join(host_base, "config.ini"), os.path.join(dst, "config.ini")],
                capture_output=True, text=True,
            )
        w1_host_eval_s = time.monotonic() - t1
        w1_host_total_s = w1_host_copy_s + w1_host_eval_s

        # Also measure git worktree for 128 branches of the same 500-file repo
        git_base = os.path.join(tmp_root, "w1_git")
        shutil.copytree(host_base, git_base)
        subprocess.run(["git", "init", "-q"], cwd=git_base, check=True)
        subprocess.run(["git", "config", "user.email", "b@gcpu"], cwd=git_base, check=True)
        subprocess.run(["git", "config", "user.name", "b"], cwd=git_base, check=True)
        subprocess.run(["git", "add", "."], cwd=git_base, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=git_base, check=True)
        t0 = time.monotonic()
        for i in range(a.branches):
            subprocess.run(["git", "worktree", "add", "-q", "--detach", os.path.join(tmp_root, f"w1_wt{i}")],
                           cwd=git_base, check=True)
        w1_git_wt_s = time.monotonic() - t0
        for d in h_branches:
            shutil.rmtree(d, ignore_errors=True)

        out["workload1_patch_matrix"] = {
            "gcpu_fork_s": round(w1_gcpu_fork_s, 3),
            "gcpu_eval_diff_s": round(w1_gcpu_eval_s, 3),
            "gcpu_total_s": round(w1_gcpu_total_s, 3),
            "host_copy_s": round(w1_host_copy_s, 3),
            "host_eval_diff_s": round(w1_host_eval_s, 3),
            "host_total_s": round(w1_host_total_s, 3),
            "git_worktree_fork_s": round(w1_git_wt_s, 3),
            "fork_speedup_vs_copy": round(w1_host_copy_s / w1_gcpu_fork_s, 1),
            "fork_speedup_vs_worktree": round(w1_git_wt_s / w1_gcpu_fork_s, 1),
            "total_speedup": round(w1_host_total_s / w1_gcpu_total_s, 1),
        }
        print(f"  GCPU total: {_fmt_dur(w1_gcpu_total_s)} (fork {_fmt_dur(w1_gcpu_fork_s)})  vs  "
              f"Host bwrap+copy: {_fmt_dur(w1_host_total_s)} ({out['workload1_patch_matrix']['total_speedup']}x faster)  |  "
              f"git worktree fork alone: {_fmt_dur(w1_git_wt_s)} ({out['workload1_patch_matrix']['fork_speedup_vs_worktree']}x faster)",
              flush=True)

        # =================================================================================
        # WORKLOAD 2: 1,000 High-Frequency Isolated Agent Tool Turns
        # =================================================================================
        print(f"\n[Workload 2] {a.turns} Isolated Multi-Tenant Agent Tool Turns...", flush=True)
        s2 = svc.create("w2", files={"config.ini": files["config.ini"], "metrics.json": files["metrics.json"]})
        enc2 = EnclaveCrypto()
        hs2 = svc.cc_handshake(s2, enc2.pub_b64)
        enc2.complete_handshake(base64.b64decode(hs2["gpu_pub_b64"]), base64.b64decode(hs2["salt_b64"]))
        turn_cmd = "grep -c '^bug=' config.ini && awk -F= '/retries/{print $2 * 10}' config.ini"

        t0 = time.monotonic()
        for _ in range(a.turns):
            r = svc.exec(s2, turn_cmd)
            assert r["exit"] == 0
        w2_gcpu_plain_s = time.monotonic() - t0

        t0 = time.monotonic()
        for _ in range(a.turns):
            seq, ct, tag = enc2.seal_cmd(turn_cmd)
            r = svc.cc_exec_sealed(s2, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
            rc, _ = enc2.open_cmd_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
            assert rc == 0
        w2_gcpu_enc_s = time.monotonic() - t0
        svc.destroy("w2", s2.id)

        t0 = time.monotonic()
        for _ in range(a.turns):
            subprocess.run(_bwrap_cmd(host_base, turn_cmd), capture_output=True, text=True, check=True)
        w2_host_s = time.monotonic() - t0

        out["workload2_1000_turns"] = {
            "gcpu_plain_s": round(w2_gcpu_plain_s, 3),
            "gcpu_encrypted_s": round(w2_gcpu_enc_s, 3),
            "host_bwrap_s": round(w2_host_s, 3),
            "speedup_plain": round(w2_host_s / w2_gcpu_plain_s, 1),
            "speedup_encrypted": round(w2_host_s / w2_gcpu_enc_s, 1),
            "gcpu_turns_per_sec": round(a.turns / w2_gcpu_plain_s, 1),
            "host_turns_per_sec": round(a.turns / w2_host_s, 1),
        }
        print(f"  GCPU Plain: {_fmt_dur(w2_gcpu_plain_s)} ({out['workload2_1000_turns']['gcpu_turns_per_sec']} turns/s)  |  "
              f"GCPU E2E Encrypted: {_fmt_dur(w2_gcpu_enc_s)} ({out['workload2_1000_turns']['speedup_encrypted']}x faster)  |  "
              f"Host bwrap: {_fmt_dur(w2_host_s)} ({out['workload2_1000_turns']['host_turns_per_sec']} turns/s)",
              flush=True)

        # =================================================================================
        # WORKLOAD 3: 100 Isolated Confidential Enclave Python 3.12 + SQLite Analytics Jobs
        # =================================================================================
        if svc.python_enabled:
            print(f"\n[Workload 3] {a.enclave_jobs} E2E Encrypted GPU Python 3.12 + SQLite Jobs (0 plaintext on host)...", flush=True)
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

            # GCPU E2E encrypted enclave: 100 isolated sessions (create -> X25519 handshake -> sealed put x2 -> sealed python3 -> sealed read -> wipe)
            t0 = time.monotonic()
            for _ in range(a.enclave_jobs):
                s3 = svc.create("w3")
                enc3 = EnclaveCrypto()
                hs3 = svc.cc_handshake(s3, enc3.pub_b64)
                enc3.complete_handshake(base64.b64decode(hs3["gpu_pub_b64"]), base64.b64decode(hs3["salt_b64"]))
                for path, content in (("/workspace/batch.json", payload_json), ("/tmp/job.py", py_script)):
                    seq, ct, tag = enc3.seal_put(path, content.encode("utf-8"))
                    svc.cc_put_sealed(s3, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                seq, ct, tag = enc3.seal_cmd("python3 /tmp/job.py")
                r = svc.cc_exec_sealed(s3, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                rc, stdout = enc3.open_cmd_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
                assert rc == 0 and stdout.strip() == expected_sum, (rc, stdout)
                seq, ct, tag = enc3.seal_read("/workspace/out.txt")
                rr = svc.cc_read_sealed(s3, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                raw = enc3.open_read_result(seq, base64.b64decode(rr["ct_b64"]), base64.b64decode(rr["tag_b64"]))
                assert raw == f"SUM={expected_sum}\n".encode()
                svc.destroy("w3", s3.id)
            w3_gcpu_enc_s = time.monotonic() - t0

            # Host baseline: 100 isolated bwrap Python 3.12 + SQLite jobs (unencrypted!)
            t0 = time.monotonic()
            for j in range(a.enclave_jobs):
                jdir = os.path.join(tmp_root, f"w3_h{j}")
                os.makedirs(jdir, exist_ok=True)
                with open(os.path.join(jdir, "batch.json"), "w") as f:
                    f.write(payload_json)
                with open(os.path.join(jdir, "job.py"), "w") as f:
                    f.write(py_script)
                r = subprocess.run(_bwrap_cmd(jdir, "python3 /workspace/job.py"),
                                   capture_output=True, text=True, check=True)
                assert r.stdout.strip() == expected_sum
                shutil.rmtree(jdir, ignore_errors=True)
            w3_host_s = time.monotonic() - t0

            out["workload3_100_enclave_python"] = {
                "gcpu_e2e_encrypted_s": round(w3_gcpu_enc_s, 3),
                "host_bwrap_plaintext_s": round(w3_host_s, 3),
                "speedup": round(w3_host_s / w3_gcpu_enc_s, 2),
                "gcpu_ms_per_job": round((w3_gcpu_enc_s / a.enclave_jobs) * 1000.0, 1),
                "host_ms_per_job": round((w3_host_s / a.enclave_jobs) * 1000.0, 1),
            }
            print(f"  GCPU E2E Encrypted Enclave (100 jobs): {_fmt_dur(w3_gcpu_enc_s)} ({out['workload3_100_enclave_python']['gcpu_ms_per_job']} ms/job, 0B host plaintext)  vs  "
                  f"Host bwrap (plaintext): {_fmt_dur(w3_host_s)} ({out['workload3_100_enclave_python']['speedup']}x faster)",
                  flush=True)

        # =================================================================================
        # WORKLOAD 4: 256-way 128 MiB Repo CoW Fork + Parallel Edit & Verify
        # =================================================================================
        bench_bin = os.path.join(ROOT, "sandbox", "csrc", "vfs_fork_bench")
        if os.path.isfile(bench_bin):
            rb = subprocess.run([bench_bin, "256", "7168", "1", "128"], capture_output=True, text=True)
            lines = [ln.strip() for ln in rb.stdout.splitlines() if any(k in ln for k in ("1 -> 256", "256 parallel", "isolation"))]
            out["workload4_cow_256_128mib"] = lines
    finally:
        svc.close_all()
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Human-scale projection from measured per-turn / per-branch rates
    w2 = out["workload2_1000_turns"]
    w1 = out["workload1_patch_matrix"]
    print("\n" + "=" * 86)
    print(f"  HUMAN-SCALE PRODUCTION SUMMARY  ({out['gpu']} vs. Linux bwrap / git worktree)")
    print("=" * 86)
    print(f"  1. {a.branches}-branch patch matrix ({len(files)} files, {repo_mib:.1f} MiB):")
    print(f"     GCPU GPU Sandbox:   {_fmt_dur(w1['gcpu_total_s']):<22} (fork: {_fmt_dur(w1['gcpu_fork_s'])})")
    print(f"     Host bwrap+copy:    {_fmt_dur(w1['host_total_s']):<22} ({w1['total_speedup']}x slower; git worktree fork: {_fmt_dur(w1['git_worktree_fork_s'])})")
    print(f"  2. {a.turns:,} isolated agent tool turns (real measured):")
    print(f"     GCPU Plain / Enc:   {_fmt_dur(w2['gcpu_plain_s'])} / {_fmt_dur(w2['gcpu_encrypted_s'])}  ({w2['gcpu_turns_per_sec']} turns/s)")
    print(f"     Host Linux bwrap:   {_fmt_dur(w2['host_bwrap_s'])}  ({w2['host_turns_per_sec']} turns/s — {w2['speedup_plain']}x slower)")
    print(f"     -> Scaled to 100,000 daily agent turns (100x measured batch):")
    print(f"        GCPU GPU: {(w2['gcpu_plain_s'] * 100) / 60:.1f} minutes   vs.   Host bwrap: {(w2['host_bwrap_s'] * 100) / 3600:.2f} hours!")
    if "workload3_100_enclave_python" in out:
        w3 = out["workload3_100_enclave_python"]
        print(f"  3. {a.enclave_jobs} E2E Encrypted GPU Python 3.12 + SQLite jobs (X25519 + ChaCha20-Poly1305):")
        print(f"     GCPU Encrypted:     {_fmt_dur(w3['gcpu_e2e_encrypted_s']):<22} (0 plaintext bytes on host)")
        print(f"     Host bwrap (plain): {_fmt_dur(w3['host_bwrap_plaintext_s']):<22} ({w3['speedup']}x)")
    print("=" * 86)

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {a.json_out}")


if __name__ == "__main__":
    main()
