#!/usr/bin/env python3
"""Example 03 — Middle Circle: Zero-Plaintext Confidential Finance / Healthcare Audit Agent.

Target buyer: Regulated enterprises (finance, healthcare, defense) that cannot send sensitive
customer data, SQL queries, or agent tool outputs through a host CPU or third-party sandbox.

Demonstrates end-to-end encrypted GPU HBM execution via GcpuSandbox(..., encrypted=True):
  1. Verifies /v1/cc/attestation (RFC 8439/7748 GPU self-test, explicit cudaMemcpyAsync DMA, NVML CC mode)
  2. Performs ephemeral X25519 + HKDF-SHA256 key exchange directly with GPU HBM
  3. Uploads a sensitive trading/claims CSV SEALED (0 plaintext bytes on the HTTP wire or host RAM)
  4. Executes a sealed audit script (native GPU Python 3.12 + SQLite if loaded, else GPU awk) inside HBM
  5. Proves live tamper rejection (1-bit flip -> HTTP 403) & replay rejection (HTTP 400) inside GPU kernels
  6. Decrypts only the authorized summary on the client and wipes keys from HBM on close

Usage:
  python3 examples/03_confidential_enclave_agent.py --gpu 0
  python3 examples/03_confidential_enclave_agent.py --gpu 0 --python-cubin python_sql.cubin --python-usr fsroot/usr
"""
from __future__ import annotations
import argparse
import base64
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "sandbox", "py", "frontend"), os.path.join(ROOT, "sandbox", "py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SENSITIVE_LEDGER = (
    "account_id,client_tier,notional_usd,risk_flag\n"
    "ACCT-90182,PRIVATE_BANK,1450000,REVIEW\n"
    "ACCT-44210,INSTITUTIONAL,820000,OK\n"
    "ACCT-77301,PRIVATE_BANK,2350000,REVIEW\n"
    "ACCT-11904,RETAIL,45000,OK\n"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"))
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from fastapi.testclient import TestClient
    from gcpu_sandbox_serve import create_sandbox_app
    from gcpu_sdk import GcpuClient, GcpuSandbox

    app = create_sandbox_app(
        gpu_id=0,
        api_keys="bank-risk:sk-bank-prod-key",
        python_cubin=a.python_cubin,
        python_usr=a.python_usr,
    )
    try:
        tc = TestClient(app)
        cli = GcpuClient("http://enclave", api_key="sk-bank-prod-key", _test_client=tc)

        print("=" * 76)
        print("  GCPU EXAMPLE 03 // ZERO-PLAINTEXT CONFIDENTIAL FINANCE ENCLAVE AGENT")
        print("=" * 76)

        att = cli.attestation()
        assert att["gpu_aead_selftest"] == "pass" and att["explicit_copy_dma"] is True
        print(f"[1/4] Attestation verified: {att['gpu_name']} | AEAD self-test={att['gpu_aead_selftest']} "
              f"| DMA=explicit cudaMemcpyAsync | GPU Python3={att['gpu_python3']}")

        with GcpuSandbox(_client=cli, encrypted=True, files={"book.csv": SENSITIVE_LEDGER}) as sbx:
            print("[2/4] Ephemeral X25519 + HKDF-SHA256 handshake complete; sensitive ledger uploaded SEALED (0 plaintext bytes on host)")

            if att["gpu_python3"]:
                res = sbx.run_python(
                    "import csv, sqlite3\n"
                    "con = sqlite3.connect(':memory:')\n"
                    "con.execute('CREATE TABLE book(acct TEXT, tier TEXT, usd INT, flag TEXT)')\n"
                    "for r in csv.DictReader(open('/workspace/book.csv')):\n"
                    "    con.execute('INSERT INTO book VALUES (?,?,?,?)', (r['account_id'], r['client_tier'], int(r['notional_usd']), r['risk_flag']))\n"
                    "cnt, tot = con.execute(\"SELECT COUNT(*), SUM(usd) FROM book WHERE flag='REVIEW'\").fetchone()\n"
                    "print(f'REVIEW_ACCOUNTS={cnt} TOTAL_EXPOSURE_USD={tot}')\n"
                )
            else:
                res = sbx.exec(
                    "awk -F, 'NR>1 && $4==\"REVIEW\" {c++; s+=$3} END {print \"REVIEW_ACCOUNTS=\" c \" TOTAL_EXPOSURE_USD=\" s}' book.csv"
                )
            assert res.exit_code == 0 and "REVIEW_ACCOUNTS=2 TOTAL_EXPOSURE_USD=3800000" in res.output, res
            print(f"[3/4] Sealed GPU HBM audit result ({res.gpu_us:.0f} us GPU): {res.output.strip()}")

            # Demonstrate live tamper & replay rejection directly inside the GPU kernel
            seq, ct, tag = sbx._enc.seal_cmd("cat book.csv")
            bad_ct = bytearray(ct); bad_ct[0] ^= 0x01
            r_tamper = tc.post(
                f"/v1/sandbox/sessions/{sbx.id}/cc/exec_sealed",
                headers={"Authorization": "Bearer sk-bank-prod-key"},
                json={"seq": seq, "ct_b64": base64.b64encode(bytes(bad_ct)).decode(), "tag_b64": base64.b64encode(tag).decode()},
            )
            assert r_tamper.status_code == 403, r_tamper.text
            r_replay = tc.post(
                f"/v1/sandbox/sessions/{sbx.id}/cc/exec_sealed",
                headers={"Authorization": "Bearer sk-bank-prod-key"},
                json={"seq": 1, "ct_b64": base64.b64encode(ct).decode(), "tag_b64": base64.b64encode(tag).decode()},
            )
            assert r_replay.status_code == 400, r_replay.text
            print(f"[4/4] Live attack checks in GPU HBM: 1-bit tamper -> HTTP {r_tamper.status_code} | replay -> HTTP {r_replay.status_code} | keys wiped on exit")
    finally:
        app.state.sandbox_svc.close_all()


if __name__ == "__main__":
    main()
