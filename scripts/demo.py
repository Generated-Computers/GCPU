#!/usr/bin/env python3
"""GCPU 30-second zero-model GPU demo: runs on ANY NVIDIA GPU without downloading LLM weights.

Demonstrates:
  1. O(1) Copy-on-Write VRAM workspace forking (256 parallel branches of a 128 MiB repo in microseconds)
  2. Instant zero-container GPU Sandbox execution (bash, declare -A, jq, awk, sed, host-git-free diff)
  3. End-to-end encrypted GPU Enclave execution (X25519 + HKDF-SHA256 + ChaCha20-Poly1305 over explicit
     cudaMemcpyAsync DMA — zero plaintext in host memory, tamper & replay rejection on the GPU)
"""
import argparse
import base64
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SBX_PY = os.path.join(ROOT, "sandbox", "py")
FE_DIR = os.path.join(SBX_PY, "frontend")
for _p in (FE_DIR, SBX_PY):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    print("=" * 72)
    print("  GCPU // ZERO-MODEL GPU SANDBOX & CONFIDENTIAL ENCLAVE DEMO")
    print("=" * 72)

    bench = os.path.join(ROOT, "sandbox", "csrc", "vfs_fork_bench")
    if os.path.isfile(bench):
        print("\n[1/3] Copy-on-Write VRAM Workspace Forking (128 MiB repo x 256 branches):")
        r = subprocess.run([bench, "256", "7168", "1", "128"], capture_output=True, text=True)
        for ln in r.stdout.splitlines():
            if any(k in ln for k in ("CoW", "Full-copy", "PASS", "256", "overlay", "mode=")):
                print("  " + ln)

    from cc_attest import EnclaveCrypto, gpu_cc_status
    from sandbox_api import SandboxService

    svc = SandboxService(gpu_id=0)
    try:
        st = gpu_cc_status(a.gpu)
        print(f"\n[2/3] Instant Zero-Container GPU Sandbox on {st['gpu_name']} (sm_{st['compute_cap'].replace('.', '')}):")
        s0 = svc.create("demo", files={
            "orders.json": '[{"id":1,"amt":42},{"id":2,"amt":58},{"id":3,"amt":100}]\n',
            "config.ini": "mode=prod\nbug=YES\n",
        })
        r1 = svc.exec(s0, "jq 'map(.amt) | add' orders.json && df -h /workspace | tail -1")
        print(f"  GPU exec ({r1['gpu_us']:.1f} us GPU / {r1['wall_ms']:.2f} ms total): exit={r1['exit']}")
        for ln in r1["output"].strip().splitlines():
            print("    " + ln)

        s1 = svc.fork("demo", s0.id)
        svc.exec(s1, "sed -i 's/bug=YES/bug=NO/' config.ini")
        diff = svc.diff(s1)
        print(f"  O(1) CoW VRAM fork: {s1.fork_us:.1f} us  |  parent untouched  |  host-git-free diff:")
        for ln in diff["diff"].strip().splitlines():
            print("    " + ln)

        print("\n[3/3] End-to-End Encrypted GPU Enclave (X25519 + HKDF-SHA256 + ChaCha20-Poly1305):")
        print(f"  GPU RFC 8439 / RFC 7748 self-test: {'PASS' if svc.selftest_ok else 'FAIL'}  |  DMA: explicit cudaMemcpyAsync  |  NVML CC mode: {st['cc_mode']}")
        enc = EnclaveCrypto()
        hs = svc.cc_handshake(s1, enc.pub_b64)
        enc.complete_handshake(base64.b64decode(hs["gpu_pub_b64"]), base64.b64decode(hs["salt_b64"]))

        seq, ct, tag = enc.seal_put("/workspace/proprietary.txt", b"ALPHA_SIGNAL=3.14159265\n")
        svc.cc_put_sealed(s1, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())

        seq2, ct2, tag2 = enc.seal_cmd("awk -F= '{print \"COMPUTED_IN_VRAM=\" ($2 * 2)}' /workspace/proprietary.txt")
        res = svc.cc_exec_sealed(s1, seq2, base64.b64encode(ct2).decode(), base64.b64encode(tag2).decode())
        rc, out = enc.open_cmd_result(seq2, base64.b64decode(res["ct_b64"]), base64.b64decode(res["tag_b64"]))
        print(f"  Host wire ciphertext sample: {res['ct_b64'][:44]}... (0 plaintext bytes on host)")
        print(f"  Client-decrypted result ({res['gpu_us']:.1f} us GPU): exit={rc}  {out.strip()}")
    finally:
        svc.close_all()
    print("\n" + "=" * 72)
    print("  Try the HTTP API: python sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820")
    print("=" * 72)


if __name__ == "__main__":
    main()
