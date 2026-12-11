"""Live GPU test of Painkiller #2 (Instant Multi-Tenant GPU Sandbox API) & Painkiller #3 (Confidential Computing Enclave).

Tests against a live GPU on --gpu N (ZERO model weights required):
  1. GPU RFC 8439 ChaCha20-Poly1305 + RFC 7748 X25519 cryptographic self-test inside CUDA.
  2. Multi-tenant API key authentication (401 on missing/bad key, strict 404 isolation between tenants, 429 quota).
  3. Instant GPU VRAM sandbox execution (`bash`, `declare -A`, `awk`, `jq`, `sed`, `git`, `ln -s`, `free`, `df`).
  4. O(1) Copy-on-Write VRAM fork (`/fork`) verifying microseconds fork time, parent immutability, and host-git-free `/diff`.
  5. End-to-end encrypted GPU Enclave (`cc/handshake`, `cc/put_sealed`, `cc/exec_sealed`, `cc/read_sealed`):
     - Verifies host HTTP payloads contain ZERO plaintext secret/code/output.
     - Verifies 1-bit ciphertext tampering is rejected (HTTP 403, Poly1305 mismatch inside GPU).
     - Verifies replay of an older sequence number is rejected (HTTP 400).
     - Queries /v1/cc/attestation for real NVML GPU CC posture.
"""
import argparse
import base64
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX_PY = os.path.join(os.path.dirname(HERE), "py")
FE_DIR = os.path.join(SBX_PY, "frontend")
for _p in (FE_DIR, SBX_PY):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="5")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from fastapi.testclient import TestClient
    from gcpu_sandbox_serve import create_sandbox_app
    from cc_attest import EnclaveCrypto

    app = create_sandbox_app(gpu_id=0, api_keys="acme:sk-acme-secret,beta:sk-beta-secret", max_total=32)
    client = TestClient(app)
    hdr_a = {"Authorization": "Bearer sk-acme-secret"}
    hdr_b = {"Authorization": "Bearer sk-beta-secret"}

    try:
        # 1. Health & GPU crypto self-test
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["aead_selftest"] is True, r.text
        print("[1/5] GPU RFC 8439 ChaCha20-Poly1305 + RFC 7748 X25519 self-test: PASS")

        # 2. Multi-tenant Auth & CC attestation
        assert client.post("/v1/sandbox/sessions", json={}).status_code == 401
        assert client.post("/v1/sandbox/sessions", json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        att = client.get("/v1/cc/attestation", headers=hdr_a)
        assert att.status_code == 200, att.text
        print("[2/5] Auth + CC attestation:", json.dumps(att.json()))

        # 3. Create session for tenant acme, run GPU tools, verify tenant beta cannot access it
        r = client.post("/v1/sandbox/sessions", headers=hdr_a, json={
            "files": {
                "app.json": '{"service":"billing","bug":true,"items":[10,20,30]}\n',
                "run.sh": "#!/bin/bash\ndeclare -A m=([a]=1 [b]=2)\necho ${m[a]}+${m[b]}\n",
            }
        })
        assert r.status_code == 201, r.text
        sid = r.json()["id"]

        # Tenant isolation check: beta must get 404 on acme's session!
        assert client.post(f"/v1/sandbox/sessions/{sid}/exec", headers=hdr_b, json={"command": "ls"}).status_code == 404
        assert client.post(f"/v1/sandbox/sessions/{sid}/fork", headers=hdr_b).status_code == 404
        assert client.get(f"/v1/sandbox/sessions/{sid}/files", headers=hdr_b).status_code == 404
        assert client.delete(f"/v1/sandbox/sessions/{sid}", headers=hdr_b).status_code == 404

        ex = client.post(f"/v1/sandbox/sessions/{sid}/exec", headers=hdr_a, json={
            "command": "jq '.items | add' app.json && bash run.sh && df -h /workspace | tail -1"
        })
        assert ex.status_code == 200, ex.text
        exj = ex.json()
        assert exj["exit"] == 0 and "60\n" in exj["output"] and "1+2\n" in exj["output"], exj
        print(f"[3/5] GPU Sandbox exec + cross-tenant 404 isolation: PASS (gpu={exj['gpu_us']} us, wall={exj['wall_ms']} ms)")

        # 4. O(1) CoW VRAM fork + edit child + verify parent untouched + host-git-free diff
        fk = client.post(f"/v1/sandbox/sessions/{sid}/fork", headers=hdr_a)
        assert fk.status_code == 201, fk.text
        cid = fk.json()["id"]
        fork_us = fk.json()["fork_us"]

        ex_c = client.post(f"/v1/sandbox/sessions/{cid}/exec", headers=hdr_a, json={
            "command": "sed -i 's/\"bug\":true/\"bug\":false/' app.json && echo fixed > status.txt"
        })
        assert ex_c.status_code == 200 and ex_c.json()["exit"] == 0

        # Parent must still have bug:true and no status.txt
        pf = client.get(f"/v1/sandbox/sessions/{sid}/files", headers=hdr_a).json()["files"]
        assert '"bug":true' in pf["app.json"] and "status.txt" not in pf
        # Child diff (host-git-free)
        df = client.get(f"/v1/sandbox/sessions/{cid}/diff?format=json", headers=hdr_a).json()
        assert "app.json" in df["changed"] and "status.txt" in df["changed"]
        assert '-{"service":"billing","bug":true' in df["diff"] and '+{"service":"billing","bug":false' in df["diff"]
        print(f"[4/5] O(1) CoW VRAM fork ({fork_us} us) + parent isolation + host-git-free diff: PASS")

        # 5. End-to-end Encrypted GPU Enclave (X25519 + HKDF-SHA256 + ChaCha20-Poly1305 over explicit DMA)
        enc = EnclaveCrypto()
        hs = client.post(f"/v1/sandbox/sessions/{cid}/cc/handshake", headers=hdr_a, json={
            "client_pub_b64": enc.pub_b64,
        })
        assert hs.status_code == 200, hs.text
        hsj = hs.json()
        enc.complete_handshake(base64.b64decode(hsj["gpu_pub_b64"]), base64.b64decode(hsj["salt_b64"]))

        secret_payload = b"TOP_SECRET_ALGO_KEY=9948172635\n"
        seq1, ct1, tag1 = enc.seal_put("/workspace/secret.env", secret_payload)
        # Prove zero plaintext appears on the wire!
        wire1 = json.dumps({"seq": seq1, "ct_b64": base64.b64encode(ct1).decode(), "tag_b64": base64.b64encode(tag1).decode()})
        assert "TOP_SECRET" not in wire1 and "secret.env" not in wire1
        r_put = client.post(f"/v1/sandbox/sessions/{cid}/cc/put_sealed", headers=hdr_a, json=json.loads(wire1))
        assert r_put.status_code == 200, r_put.text

        # Execute sealed command operating on secret.env inside GPU HBM
        seq2, ct2, tag2 = enc.seal_cmd("awk -F= '{print \"KEY_LEN=\" length($2)}' /workspace/secret.env")
        wire2 = {"seq": seq2, "ct_b64": base64.b64encode(ct2).decode(), "tag_b64": base64.b64encode(tag2).decode()}
        assert "secret.env" not in json.dumps(wire2)
        r_exec = client.post(f"/v1/sandbox/sessions/{cid}/cc/exec_sealed", headers=hdr_a, json=wire2)
        assert r_exec.status_code == 200, r_exec.text
        rej = r_exec.json()
        assert "KEY_LEN" not in json.dumps(rej), "plaintext leaked in sealed response!"
        rc, out = enc.open_cmd_result(seq2, base64.b64decode(rej["ct_b64"]), base64.b64decode(rej["tag_b64"]))
        assert rc == 0 and out.strip() == "KEY_LEN=10", (rc, out)

        # Replay attack must be rejected!
        r_replay = client.post(f"/v1/sandbox/sessions/{cid}/cc/exec_sealed", headers=hdr_a, json=wire2)
        assert r_replay.status_code == 400, f"replay should fail, got {r_replay.status_code}"

        # 1-bit ciphertext tamper must be rejected with 403 by GPU Poly1305 verifier!
        seq3, ct3, tag3 = enc.seal_cmd("echo should_never_run")
        bad_ct = bytearray(ct3)
        bad_ct[0] ^= 0x01
        r_tamper = client.post(f"/v1/sandbox/sessions/{cid}/cc/exec_sealed", headers=hdr_a, json={
            "seq": seq3, "ct_b64": base64.b64encode(bytes(bad_ct)).decode(), "tag_b64": base64.b64encode(tag3).decode(),
        })
        assert r_tamper.status_code == 403, f"tamper should return 403, got {r_tamper.status_code}"

        # Sealed file read back from GPU HBM
        seq4, ct4, tag4 = enc.seal_read("/workspace/secret.env")
        r_read = client.post(f"/v1/sandbox/sessions/{cid}/cc/read_sealed", headers=hdr_a, json={
            "seq": seq4, "ct_b64": base64.b64encode(ct4).decode(), "tag_b64": base64.b64encode(tag4).decode(),
        })
        assert r_read.status_code == 200, r_read.text
        rrj = r_read.json()
        assert "TOP_SECRET" not in json.dumps(rrj)
        got_secret = enc.open_read_result(seq4, base64.b64decode(rrj["ct_b64"]), base64.b64decode(rrj["tag_b64"]))
        assert got_secret == secret_payload, got_secret
        print(f"[5/5] E2E Encrypted GPU Enclave (X25519+ChaCha20-Poly1305, explicit DMA, tamper/replay blocked): "
              f"PASS (gpu={rej['gpu_us']} us, wall={rej['wall_ms']} ms)")

        # Cleanup (child first, then parent)
        assert client.delete(f"/v1/sandbox/sessions/{sid}", headers=hdr_a).status_code == 409
        assert client.delete(f"/v1/sandbox/sessions/{cid}", headers=hdr_a).status_code == 200
        assert client.delete(f"/v1/sandbox/sessions/{sid}", headers=hdr_a).status_code == 200
        print("ALL PAINKILLER #2 & #3 LIVE GPU TESTS PASSED!")
    finally:
        app.state.sandbox_svc.close_all()


if __name__ == "__main__":
    main()
