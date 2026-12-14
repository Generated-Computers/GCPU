#!/usr/bin/env python3
"""gcpu_sandbox_serve: standalone zero-container GPU Sandbox & Confidential Enclave API server.

Runs on ANY NVIDIA GPU with ZERO LLM model weights required:
  - Instant VRAM workspaces (/v1/sandbox/sessions) with 100% GPU bash/awk/jq/sed/git/tar/gzip/ln/df/free
  - O(1) Copy-on-Write VRAM forking (/v1/sandbox/sessions/{id}/fork) in microseconds
  - Host-git-free unified diffs (/v1/sandbox/sessions/{id}/diff)
  - Multi-tenant API key auth & per-tenant isolation (--api-keys / GCPU_API_KEYS)
  - End-to-end X25519 + HKDF-SHA256 + ChaCha20-Poly1305 GPU Enclave execution over explicit cudaMemcpyAsync
    DMA (/v1/sandbox/sessions/{id}/cc/*) + NVML Confidential Computing posture (/v1/cc/attestation)

Usage:
  python sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820
  python sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --port 8820 --api-keys "acme:sk-acme,beta:sk-beta"
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SBX_PY = os.path.dirname(HERE)
for _p in (HERE, SBX_PY):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def create_sandbox_app(gpu_id=0, api_keys=None, ino_cap=4096, data_mib=16, arena_mib=16, max_total=128,
                       python_cubin=None, python_usr=None, python_slots=1):
    from fastapi import FastAPI
    from auth import AuthRegistry
    from sandbox_api import SandboxService, mount_sandbox_routes

    app = FastAPI(title="GCPU GPU Sandbox & Enclave", docs_url=None, redoc_url=None, openapi_url=None)
    auth = AuthRegistry(api_keys)
    svc = SandboxService(gpu_id=gpu_id, ino_cap=ino_cap, data_mib=data_mib, arena_mib=arena_mib, max_total=max_total,
                         python_cubin=python_cubin, python_usr=python_usr, python_slots=python_slots)
    mount_sandbox_routes(app, svc, auth, gpu_index=gpu_id)

    @app.get("/health")
    async def health():
        return {"ok": True, "gpu": gpu_id, "sessions": len(svc.sessions), "aead_selftest": svc.selftest_ok,
                "gpu_python3": svc.python_enabled, "auth_enabled": auth.enabled}

    app.state.sandbox_svc = svc
    app.state.auth = auth
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU IDs (e.g. '0,1,2,3') for multi-GPU pool router")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8820)
    ap.add_argument("--api-keys", default=os.environ.get("GCPU_API_KEYS"),
                    help="comma-separated 'tenant:key,...' or path to JSON key config")
    ap.add_argument("--data-mib", type=int, default=16, help="VRAM workspace size per session (MiB)")
    ap.add_argument("--arena-mib", type=int, default=16, help="VRAM scratch arena per session (MiB)")
    ap.add_argument("--max-sessions", type=int, default=128)
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"),
                    help="path to native nvptx64 CPython cubin (enables GPU python3 + sqlite3)")
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"),
                    help="path to CPython /usr directory for native GPU python3")
    ap.add_argument("--python-slots", type=int, default=1, help="concurrent native GPU python3 slots")
    a = ap.parse_args(argv)

    import uvicorn
    if a.gpus:
        from multi_gpu_pool import create_multi_gpu_app
        gpu_list = [int(x.strip()) for x in a.gpus.split(",") if x.strip()]
        app = create_multi_gpu_app(
            gpus=gpu_list, api_keys=a.api_keys, data_mib=a.data_mib, arena_mib=a.arena_mib,
            max_sessions=a.max_sessions, python_cubin=a.python_cubin, python_usr=a.python_usr,
            python_slots=a.python_slots,
        )
        try:
            print(f"GCPU_SANDBOX_POOL_READY url=http://{a.host}:{a.port} gpus={gpu_list} "
                  f"python_slots_per_gpu={a.python_slots}", flush=True)
            uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
        finally:
            app.state.multi_gpu_pool.close_all()
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    app = create_sandbox_app(gpu_id=0, api_keys=a.api_keys, data_mib=a.data_mib, arena_mib=a.arena_mib,
                             max_total=a.max_sessions, python_cubin=a.python_cubin, python_usr=a.python_usr,
                             python_slots=a.python_slots)
    try:
        print(f"GCPU_SANDBOX_READY url=http://{a.host}:{a.port} gpu={a.gpu} auth={app.state.auth.enabled} "
              f"python3={app.state.sandbox_svc.python_enabled} aead_selftest={app.state.sandbox_svc.selftest_ok}",
              flush=True)
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    finally:
        app.state.sandbox_svc.close_all()


if __name__ == "__main__":
    main()
