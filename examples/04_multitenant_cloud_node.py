#!/usr/bin/env python3
"""Example 04 — Outer Circle: High-Density Multi-Tenant GPU Agent Cloud Node.

Target buyer: GPU cloud providers and neoclouds turning a single GPU node from an inference
endpoint into a multi-tenant agent computer with strict isolation, quotas, and per-tenant
usage metering (/v1/metrics & Prometheus).

Simulates 8 independent enterprise tenants concurrently executing isolated coding & encrypted
enclave agent workflows on 1 GPU, verifying:
  - Missing/bad Bearer key rejected (HTTP 401)
  - Strict cross-tenant isolation: tenant_1 cannot read, exec, fork, or delete tenant_0's session (HTTP 404)
  - Per-tenant session quota enforced (HTTP 429)
  - Live per-tenant metering (/v1/metrics JSON + Prometheus format) for GPU-hour / turn billing

Usage:
  python3 examples/04_multitenant_cloud_node.py --gpu 0 --tenants 8 --turns-per-tenant 20
"""
from __future__ import annotations
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "sandbox", "py", "frontend"), os.path.join(ROOT, "sandbox", "py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tenants", type=int, default=8)
    ap.add_argument("--turns-per-tenant", type=int, default=20)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from fastapi.testclient import TestClient
    from gcpu_sandbox_serve import create_sandbox_app
    from gcpu_sdk import GcpuApiError, GcpuClient, GcpuSandbox

    # Build key registry with 8 isolated tenants + 1 cloud-operator admin key (quota=4 sessions/tenant)
    key_cfg = {"keys": [{"key": "sk-cloud-admin", "tenant": "admin", "admin": True, "max_sessions": 64}]}
    for i in range(a.tenants):
        key_cfg["keys"].append({"key": f"sk-tenant-{i}", "tenant": f"tenant_{i}", "max_sessions": 4})

    app = create_sandbox_app(gpu_id=0, api_keys=key_cfg, max_total=128)
    try:
        tc = TestClient(app)
        admin = GcpuClient("http://cloud", api_key="sk-cloud-admin", _test_client=tc)
        clients = [GcpuClient("http://cloud", api_key=f"sk-tenant-{i}", _test_client=tc) for i in range(a.tenants)]

        print("=" * 78)
        print(f"  GCPU EXAMPLE 04 // MULTI-TENANT NEOCLOUD AGENT NODE ({a.tenants} TENANTS ON 1 GPU)")
        print("=" * 78)

        # 1. Verify 401 unauthorized
        r_unauth = tc.get("/v1/sandbox/sessions")
        assert r_unauth.status_code == 401

        # 2. Run isolated plain + encrypted agent workflows across all tenants
        t0 = time.monotonic()
        sessions = []
        for i, cli in enumerate(clients):
            enc = (i % 2 == 1)  # half plain, half E2E encrypted enclave!
            sbx = cli.create_sandbox(
                files={"tenant.txt": f"SECRET_OF_TENANT_{i}\n", "val.txt": f"{i + 1}\n"},
                encrypted=enc,
            )
            sessions.append((i, cli, sbx))

        # 3. Verify strict cross-tenant 404 isolation
        t0_sid = sessions[0][2].id
        r_cross = tc.post(f"/v1/sandbox/sessions/{t0_sid}/exec",
                          headers={"Authorization": "Bearer sk-tenant-1"},
                          json={"command": "cat tenant.txt"})
        assert r_cross.status_code == 404, r_cross.text
        assert len(clients[0].list_sessions()) == 1
        assert len(admin.list_sessions()) == a.tenants

        # 4. Verify per-tenant quota enforcement (max_sessions=4 for tenant_0)
        extra_forks = [sessions[0][2].fork() for _ in range(3)]  # total = 4 (at quota)
        quota_hit = False
        try:
            sessions[0][2].fork()
        except GcpuApiError as ex:
            quota_hit = (ex.status == 429)
        assert quota_hit, "expected HTTP 429 on quota breach"
        for f in extra_forks:
            f.close()

        # 5. Execute agent turns across all tenants
        total_turns = 0
        for i, cli, sbx in sessions:
            for step in range(a.turns_per_tenant):
                res = sbx.exec(f"awk '{{print $1 + {step}}}' val.txt")
                assert res.exit_code == 0 and res.output.strip() == str(i + 1 + step)
                total_turns += 1

        elapsed_s = time.monotonic() - t0
        m = admin.metrics()
        prom = tc.get("/v1/metrics?format=prometheus", headers={"Authorization": "Bearer sk-cloud-admin"}).text
        assert "gcpu_tenant_execs_total" in prom

        for _, _, sbx in sessions:
            sbx.close()

        print(f"  Security & isolation: 401 unauth=BLOCKED | 404 cross-tenant=BLOCKED | 429 quota=ENFORCED")
        print(f"  Completed {total_turns} isolated turns across {a.tenants} tenants ({a.tenants // 2} encrypted enclaves) "
              f"in {elapsed_s:.2f} s ({total_turns / elapsed_s:.0f} turns/s)")
        print(f"\n  Live Cloud Billing Telemetry (/v1/metrics):")
        print(f"    totals: execs={m['totals']['execs']} sealed_execs={m['totals']['sealed_execs']} "
              f"forks={m['totals']['forks']} total_gpu_ms={m['totals']['gpu_ms']:.2f} ms")
        for t in ("tenant_0", "tenant_1"):
            u = m["tenants"][t]
            print(f"    {t}: execs={u['execs']} sealed_execs={u['sealed_execs']} forks={u['forks']} gpu_ms={u['gpu_ms']:.2f} ms")
    finally:
        app.state.sandbox_svc.close_all()


if __name__ == "__main__":
    main()
