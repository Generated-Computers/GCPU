"""Multi-GPU Sandbox & Confidential Enclave Pool Router.

Spawns one isolated `gcpu_sandbox_serve.py` process per physical GPU (zero GIL contention,
dedicated CUDA context and 8-slot native nvptx64 Python pool per GPU) and fronts them with
a single unified FastAPI router:
  - Least-loaded GPU placement for new sessions
  - Locality-preserving O(1) CoW VRAM fork routing (children always land on parent's GPU)
  - Strict multi-tenant Bearer auth & ownership isolation across the whole node
  - Aggregated /v1/metrics (JSON + Prometheus) and /v1/cc/attestation across all GPUs
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def _pick_free_ports(n):
    socks, ports = [], []
    for _ in range(n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


class _GpuWorker:
    def __init__(self, gpu_id, port, proc):
        self.gpu_id = gpu_id
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.proc = proc
        self.active = 0

    def req(self, method, path, headers, body=None, timeout=120.0):
        r = urllib.request.Request(self.url + path, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                return resp.status, resp.headers.get("Content-Type", "application/json"), resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", "application/json"), e.read()


class MultiGpuSandboxPool:
    def __init__(self, gpus, api_keys=None, data_mib=16, arena_mib=16, max_sessions=128,
                 python_cubin=None, python_usr=None, python_slots=1, python_exe=None):
        self.gpus = [int(g) for g in gpus]
        self.workers = []
        self.sid_map = {}
        self._lock = threading.Lock()
        ports = _pick_free_ports(len(self.gpus))
        py = python_exe or sys.executable
        serve_script = os.path.join(HERE, "gcpu_sandbox_serve.py")

        # Launch all GPU workers in parallel
        for gpu, port in zip(self.gpus, ports):
            cmd = [
                py, serve_script,
                "--gpu", str(gpu), "--host", "127.0.0.1", "--port", str(port),
                "--data-mib", str(data_mib), "--arena-mib", str(arena_mib),
                "--max-sessions", str(max_sessions),
            ]
            if api_keys:
                cmd += ["--api-keys", api_keys if isinstance(api_keys, str) else json.dumps(api_keys)]
            if python_cubin and python_usr:
                cmd += ["--python-cubin", python_cubin, "--python-usr", python_usr, "--python-slots", str(python_slots)]
            env = dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="32")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
            self.workers.append(_GpuWorker(gpu, port, p))

        # Wait for all workers to emit GCPU_SANDBOX_READY
        for w in self.workers:
            ready = False
            for line in w.proc.stdout:
                if "GCPU_SANDBOX_READY" in line:
                    ready = True
                    break
            if not ready:
                err = w.proc.stderr.read() if w.proc.stderr else ""
                self.close_all()
                raise RuntimeError(f"GPU {w.gpu_id} worker failed to start:\n{err[-2000:]}")
            # Drain stdout/stderr in background so pipe never blocks
            threading.Thread(target=lambda f=w.proc.stdout: [None for _ in f], daemon=True).start()
            threading.Thread(target=lambda f=w.proc.stderr: [None for _ in f], daemon=True).start()

    def pick_worker(self, parent_sid=None):
        with self._lock:
            if parent_sid and parent_sid in self.sid_map:
                return self.sid_map[parent_sid]
            return min(self.workers, key=lambda w: w.active)

    def register(self, sid, w):
        with self._lock:
            self.sid_map[sid] = w
            w.active += 1

    def lookup(self, sid):
        with self._lock:
            return self.sid_map.get(sid)

    def unregister(self, sid):
        with self._lock:
            w = self.sid_map.pop(sid, None)
            if w and w.active > 0:
                w.active -= 1

    def close_all(self):
        for w in self.workers:
            if w.proc.poll() is None:
                w.proc.terminate()
        for w in self.workers:
            try:
                w.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                w.proc.kill()
        self.workers.clear()


def create_multi_gpu_app(gpus, api_keys=None, data_mib=16, arena_mib=16, max_sessions=128,
                         python_cubin=None, python_usr=None, python_slots=1):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse, Response

    app = FastAPI(title="GCPU Multi-GPU Sandbox & Enclave Node", docs_url=None, redoc_url=None, openapi_url=None)
    pool = MultiGpuSandboxPool(
        gpus=gpus, api_keys=api_keys, data_mib=data_mib, arena_mib=arena_mib, max_sessions=max_sessions,
        python_cubin=python_cubin, python_usr=python_usr, python_slots=python_slots,
    )

    def fwd_headers(req: Request) -> dict:
        h = {"Content-Type": req.headers.get("content-type", "application/json")}
        if "authorization" in req.headers:
            h["Authorization"] = req.headers["authorization"]
        if "x-api-key" in req.headers:
            h["X-API-Key"] = req.headers["x-api-key"]
        return h

    @app.get("/health")
    async def health():
        per_gpu = []
        for w in pool.workers:
            st, _, raw = w.req("GET", "/health", {})
            d = json.loads(raw.decode()) if st == 200 else {"ok": False}
            d["gpu"] = w.gpu_id
            per_gpu.append(d)
        return {
            "ok": all(g.get("ok") for g in per_gpu),
            "gpus": pool.gpus,
            "gpu_count": len(pool.gpus),
            "sessions": sum(g.get("sessions", 0) for g in per_gpu),
            "gpu_python3": all(g.get("gpu_python3") for g in per_gpu),
            "aead_selftest": all(g.get("aead_selftest") for g in per_gpu),
            "per_gpu": per_gpu,
        }

    @app.get("/v1/cc/attestation")
    async def cc_attestation(request: Request):
        hdrs = fwd_headers(request)
        reports = []
        for w in pool.workers:
            st, ct, raw = w.req("GET", "/v1/cc/attestation", hdrs)
            if st != 200:
                return Response(raw, status_code=st, media_type=ct)
            d = json.loads(raw.decode())
            d["gpu_index"] = w.gpu_id
            reports.append(d)
        return {
            "node_gpus": len(reports),
            "explicit_copy_dma": all(r.get("explicit_copy_dma") for r in reports),
            "gpu_aead_selftest": "pass" if all(r.get("gpu_aead_selftest") == "pass" for r in reports) else "fail",
            "gpu_python3": all(r.get("gpu_python3") for r in reports),
            "gpus": reports,
        }

    @app.get("/v1/metrics")
    async def metrics(request: Request, format: str = "json"):
        hdrs = fwd_headers(request)
        totals = {"active_sessions": 0, "sessions_created": 0, "forks": 0, "execs": 0,
                  "sealed_execs": 0, "gpu_ms": 0.0, "aead_rejects": 0}
        tenants = {}
        per_gpu = {}
        for w in pool.workers:
            st, ct, raw = w.req("GET", "/v1/metrics?format=json", hdrs)
            if st != 200:
                return Response(raw, status_code=st, media_type=ct)
            m = json.loads(raw.decode())
            per_gpu[f"gpu_{w.gpu_id}"] = m["totals"]
            for k in totals:
                totals[k] = round(totals[k] + m["totals"][k], 4) if k == "gpu_ms" else totals[k] + m["totals"][k]
            for t, u in m["tenants"].items():
                agg = tenants.setdefault(t, {k: 0.0 if k == "gpu_ms" else 0 for k in totals})
                for k in totals:
                    agg[k] = round(agg[k] + u[k], 4) if k == "gpu_ms" else agg[k] + u[k]
        if format == "prometheus":
            lines = [
                f"gcpu_node_gpus {len(pool.workers)}",
                f"gcpu_sandbox_active_sessions {totals['active_sessions']}",
                f"gcpu_sandbox_execs_total {totals['execs']}",
                f"gcpu_sandbox_sealed_execs_total {totals['sealed_execs']}",
                f"gcpu_sandbox_forks_total {totals['forks']}",
                f"gcpu_sandbox_gpu_ms_total {totals['gpu_ms']}",
            ]
            for t, u in tenants.items():
                lines.append(f'gcpu_tenant_execs_total{{tenant="{t}"}} {u["execs"]}')
                lines.append(f'gcpu_tenant_sealed_execs_total{{tenant="{t}"}} {u["sealed_execs"]}')
            return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
        return {"gpus": pool.gpus, "totals": totals, "per_gpu": per_gpu, "tenants": tenants}

    @app.get("/v1/sandbox/sessions")
    async def list_sessions(request: Request):
        hdrs = fwd_headers(request)
        all_s = []
        for w in pool.workers:
            st, ct, raw = w.req("GET", "/v1/sandbox/sessions", hdrs)
            if st != 200:
                return Response(raw, status_code=st, media_type=ct)
            for s in json.loads(raw.decode()).get("sessions", []):
                s["gpu"] = w.gpu_id
                all_s.append(s)
        return {"sessions": all_s}

    @app.post("/v1/sandbox/sessions")
    async def create_session(request: Request):
        raw_body = await request.body()
        body = json.loads(raw_body.decode()) if raw_body else {}
        w = pool.pick_worker(parent_sid=body.get("fork_from"))
        st, ct, raw = await asyncio.to_thread(w.req, "POST", "/v1/sandbox/sessions", fwd_headers(request), raw_body or b"{}")
        if st in (200, 201):
            d = json.loads(raw.decode())
            pool.register(d["id"], w)
            d["gpu"] = w.gpu_id
            return JSONResponse(d, status_code=st)
        return Response(raw, status_code=st, media_type=ct)

    @app.api_route("/v1/sandbox/sessions/{sid}/{subpath:path}", methods=["GET", "POST", "DELETE"])
    async def proxy_session_sub(sid: str, subpath: str, request: Request):
        w = pool.lookup(sid)
        if not w:
            return JSONResponse({"error": {"message": "no such sandbox session", "code": 404}}, status_code=404)
        qs = ("?" + request.url.query) if request.url.query else ""
        raw_body = await request.body() if request.method in ("POST", "PUT") else None
        st, ct, raw = await asyncio.to_thread(w.req, request.method, f"/v1/sandbox/sessions/{sid}/{subpath}{qs}", fwd_headers(request), raw_body)
        if subpath == "fork" and st in (200, 201):
            d = json.loads(raw.decode())
            pool.register(d["id"], w)
            d["gpu"] = w.gpu_id
            return JSONResponse(d, status_code=st)
        return Response(raw, status_code=st, media_type=ct)

    @app.delete("/v1/sandbox/sessions/{sid}")
    async def delete_session(sid: str, request: Request):
        w = pool.lookup(sid)
        if not w:
            return JSONResponse({"error": {"message": "no such sandbox session", "code": 404}}, status_code=404)
        st, ct, raw = await asyncio.to_thread(w.req, "DELETE", f"/v1/sandbox/sessions/{sid}", fwd_headers(request))
        if st == 200:
            pool.unregister(sid)
        return Response(raw, status_code=st, media_type=ct)

    app.state.multi_gpu_pool = pool
    return app
