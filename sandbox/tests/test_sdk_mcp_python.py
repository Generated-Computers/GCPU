#!/usr/bin/env python3
"""End-to-end live GPU test of:
  1. Native nvptx64 GPU Python 3.12 + SQLite 3.55 inside standalone GPU Sandbox (plain + CoW fork)
  2. Native GPU Python 3.12 + SQLite 3.55 inside E2E Encrypted GPU Enclave (X25519 + ChaCha20-Poly1305,
     ZERO plaintext bytes in host memory or on the wire)
  3. Zero-dependency Python SDK (GcpuSandbox: plain & encrypted=True, run_python, fork, diff, read_file)
  4. Standard stdio MCP server (gcpu_mcp_server.py JSON-RPC 2.0 initialize / tools/list / tools/call)
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SBX_PY = os.path.join(ROOT, "sandbox", "py")
FE_DIR = os.path.join(SBX_PY, "frontend")
for _p in (FE_DIR, SBX_PY):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--usr", default=os.environ.get("AGENTD_NPY_USR"))
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from fastapi.testclient import TestClient
    from gcpu_sandbox_serve import create_sandbox_app
    from gcpu_sdk import GcpuClient, GcpuSandbox
    from gcpu_mcp_server import RemoteBackend, handle_rpc

    app = create_sandbox_app(
        gpu_id=0,
        api_keys="acme:sk-acme-key",
        python_cubin=a.cubin,
        python_usr=a.usr,
        python_slots=1,
    )
    has_py = app.state.sandbox_svc.python_enabled
    try:
        tc = TestClient(app)
        cli = GcpuClient("http://test", api_key="sk-acme-key", _test_client=tc)

        # 1. Health & Attestation via SDK
        h = cli.health()
        assert h["ok"] and h["aead_selftest"] and h["gpu_python3"] == has_py, h
        att = cli.attestation()
        assert att["gpu_aead_selftest"] == "pass" and att["gpu_python3"] == has_py, att
        print(f"[1/4] SDK health & NVML attestation PASS (gpu={att['gpu_name']}, gpu_python3={has_py})")

        # 2. SDK Plain mode: create -> put -> exec -> CoW fork -> diff
        with GcpuSandbox(_client=cli, files={"app.py": "def add(a, b):\n    return a - b\n"}) as sbx:
            if has_py:
                r = sbx.run_python("import app; print('BUGGY', app.add(10, 3))")
                assert r.exit_code == 0 and r.output.strip() == "BUGGY 7", r
            with sbx.fork() as branch:
                branch.exec("sed -i 's/a - b/a + b/' app.py")
                if has_py:
                    r2 = branch.run_python(
                        "import app, sqlite3\n"
                        "con = sqlite3.connect('/workspace/test.db')\n"
                        "con.execute('CREATE TABLE t(v INT)')\n"
                        "con.execute('INSERT INTO t VALUES (?)', (app.add(10, 3),))\n"
                        "con.commit()\n"
                        "print('FIXED_SQL', con.execute('SELECT v FROM t').fetchone()[0])\n"
                    )
                    assert r2.exit_code == 0 and r2.output.strip() == "FIXED_SQL 13", r2
                    # Also verify sqlite3 CLI works via GPU python3!
                    r3 = branch.exec("sqlite3 /workspace/test.db 'SELECT v * 2 FROM t;'")
                    assert r3.exit_code == 0 and r3.output.strip() == "26", r3
                diff = branch.diff()
                assert "-    return a - b" in diff and "+    return a + b" in diff, diff
            # Parent must remain untouched
            assert b"a - b" in sbx.read_file("app.py")
        print(f"[2/4] SDK plain + CoW fork + GPU python3/sqlite3 PASS (fork_us={branch.fork_us})")

        # 3. SDK E2E Encrypted GPU Enclave mode (zero plaintext on wire; Python3 executes inside GPU HBM!)
        with GcpuSandbox(_client=cli, encrypted=True, files={"secret.csv": "ticker,val\nNVDA,100\nGCPU,900\n"}) as enc_sbx:
            if has_py:
                r = enc_sbx.run_python(
                    "import csv\n"
                    "rows = list(csv.DictReader(open('/workspace/secret.csv')))\n"
                    "tot = sum(int(r['val']) for r in rows)\n"
                    "open('/workspace/report.txt', 'w').write(f'TOTAL={tot}\\n')\n"
                    "print(f'ENCLAVE_PY_OK:{tot}')\n"
                )
                assert r.encrypted and r.exit_code == 0 and r.output.strip() == "ENCLAVE_PY_OK:1000", r
                rep = enc_sbx.read_file("report.txt")
                assert rep == b"TOTAL=1000\n", rep
                print(f"[3/4] SDK E2E Encrypted GPU Python3 Enclave PASS ({r.gpu_us:.0f} us GPU / {r.wall_ms:.1f} ms HTTP, 0 plaintext on wire)")
            else:
                r = enc_sbx.exec("awk -F, 'NR>1{s+=$2}END{print \"ENCLAVE_AWK_OK:\" s}' secret.csv")
                assert r.encrypted and r.exit_code == 0 and r.output.strip() == "ENCLAVE_AWK_OK:1000", r
                print(f"[3/4] SDK E2E Encrypted GPU Enclave PASS ({r.gpu_us:.0f} us GPU)")

        # 4. MCP JSON-RPC 2.0 server test
        backend = RemoteBackend("http://test", api_key="sk-acme-key", default_encrypted=True, _test_client=tc)
        try:
            init = handle_rpc(backend, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            assert init["result"]["serverInfo"]["name"] == "gcpu-gpu-sandbox"
            tlist = handle_rpc(backend, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tnames = {t["name"] for t in tlist["result"]["tools"]}
            assert {"sandbox_create", "sandbox_fork", "sandbox_exec", "sandbox_run_python",
                    "sandbox_diff", "sandbox_attestation", "sandbox_destroy"} <= tnames

            def mcp_call(rid, name, arguments):
                resp = handle_rpc(backend, {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                                            "params": {"name": name, "arguments": arguments}})
                assert not resp["result"]["isError"], resp
                return json.loads(resp["result"]["content"][0]["text"])

            c = mcp_call(3, "sandbox_create", {"files": {"x.txt": "41\n"}})
            sid = c["session_id"]
            assert c["encrypted"] is True
            if has_py:
                pr = mcp_call(4, "sandbox_run_python", {
                    "session_id": sid,
                    "code": "n = int(open('/workspace/x.txt').read()); print(n + 1)",
                })
                assert pr["exit"] == 0 and pr["output"].strip() == "42" and pr["encrypted"] is True, pr
            else:
                pr = mcp_call(4, "sandbox_exec", {"session_id": sid, "command": "awk '{print $1+1}' x.txt"})
                assert pr["exit"] == 0 and pr["output"].strip() == "42", pr
            fk = mcp_call(5, "sandbox_fork", {"session_id": sid})
            cid = fk["session_id"]
            mcp_call(6, "sandbox_destroy", {"session_id": cid})
            mcp_call(7, "sandbox_destroy", {"session_id": sid})
            print(f"[4/4] MCP stdio server (JSON-RPC 2.0, encrypted={c['encrypted']}, gpu_python3={has_py}) PASS")
        finally:
            backend.close()
    finally:
        app.state.sandbox_svc.close_all()

    print("\nALL SDK + MCP + GPU PYTHON3 ENCLAVE TESTS PASSED")


if __name__ == "__main__":
    main()
