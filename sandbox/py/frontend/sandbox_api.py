"""GPU-native instant sandbox service (zero containers, O(1) CoW VRAM forks, E2E encrypted enclave mode).

Wraps sandbox/csrc/libsbx_sandbox_gpu.so behind a clean thread-safe Python service + FastAPI router
mounted by BOTH standalone `gcpu_sandbox_serve.py` (works on any NVIDIA GPU with zero model weights)
and full `gcpu_serve.py` (co-located with the LLM).
"""
import asyncio
import base64
import ctypes
import os
import posixpath
import secrets
import struct
import threading
import time

import gpu_diff


class SandboxError(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


_TOO_BIG = "the workspace is larger than the 4 MiB export limit"
_CUDA_FAULT = -100   # kCudaFault in sbx_sandbox_gpu.cu: a CUDA error during the call (GPU fault, failed copy)


def _check_files(files):
    """{path: text} -> [(path under /workspace, bytes)], every path normalized as the GPU file system stores it.
    Raises SandboxError(400) before anything is allocated."""
    if files is None:
        return []
    if not isinstance(files, dict):
        raise SandboxError("files must be an object {path: text}", 400)
    out = []
    for path, content in files.items():
        if not isinstance(path, str) or not isinstance(content, str):
            raise SandboxError("files must map path strings to text: %r" % (path,), 400)
        rel = posixpath.normpath("/workspace/" + path.lstrip("/"))
        if not rel.startswith("/workspace/") or "\0" in rel:
            raise SandboxError("invalid file path: %r" % path, 400)
        try:
            out.append((rel[len("/workspace/"):], content.encode("utf-8")))
        except UnicodeEncodeError:
            raise SandboxError("file contents must be valid text: %r" % path, 400) from None
    return out


class GpuSandboxLib:
    def __init__(self, so_path=None):
        if so_path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            so_path = os.path.join(here, "..", "..", "csrc", "libsbx_sandbox_gpu.so")
        L = ctypes.CDLL(so_path)
        vp = ctypes.c_void_p
        u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32
        dp = ctypes.POINTER(ctypes.c_double)
        u32p = ctypes.POINTER(u32)
        i32p = ctypes.POINTER(i32)

        L.sbx_gpu_init.argtypes = [ctypes.c_int]
        L.sbx_gpu_init.restype = ctypes.c_int
        L.sbx_gpu_init_python.argtypes = [ctypes.c_char_p, ctypes.c_char_p, u32, u64]
        L.sbx_gpu_init_python.restype = ctypes.c_int
        L.sbx_gpu_python_enabled.argtypes = []
        L.sbx_gpu_python_enabled.restype = ctypes.c_int
        L.sbx_gpu_shutdown.argtypes = []
        L.sbx_gpu_shutdown.restype = None
        L.sbx_cc_selftest.argtypes = []
        L.sbx_cc_selftest.restype = ctypes.c_int
        L.sbx_gpu_create.argtypes = [u32, u64, u64]
        L.sbx_gpu_create.restype = vp
        L.sbx_gpu_fork_cow.argtypes = [vp, dp]
        L.sbx_gpu_fork_cow.restype = vp
        L.sbx_gpu_put.argtypes = [vp, ctypes.c_char_p, u32, vp, u32]
        L.sbx_gpu_put.restype = ctypes.c_int
        L.sbx_gpu_del.argtypes = [vp, ctypes.c_char_p, u32]
        L.sbx_gpu_del.restype = ctypes.c_int
        L.sbx_gpu_exec.argtypes = [vp, ctypes.c_char_p, u32, vp, u32, u32p, i32p, dp]
        L.sbx_gpu_exec.restype = ctypes.c_int
        L.sbx_gpu_export.argtypes = [vp, vp, u32, u32p]
        L.sbx_gpu_export.restype = ctypes.c_int
        L.sbx_gpu_export_dirty.argtypes = [vp, vp, u32, u32p]
        L.sbx_gpu_export_dirty.restype = ctypes.c_int
        L.sbx_gpu_destroy.argtypes = [vp]
        L.sbx_gpu_destroy.restype = None

        L.sbx_cc_handshake.argtypes = [vp, vp, vp, vp]
        L.sbx_cc_handshake.restype = ctypes.c_int
        L.sbx_cc_exec_sealed.argtypes = [vp, u64, vp, u32, vp, vp, u32, u32p, vp, dp]
        L.sbx_cc_exec_sealed.restype = ctypes.c_int
        L.sbx_cc_put_sealed.argtypes = [vp, u64, vp, u32, vp]
        L.sbx_cc_put_sealed.restype = ctypes.c_int
        L.sbx_cc_read_sealed.argtypes = [vp, u64, vp, u32, vp, vp, u32, u32p, vp]
        L.sbx_cc_read_sealed.restype = ctypes.c_int
        self.L = L


class SessionRecord:
    def __init__(self, sid, tenant, handle, base_files, parent_id=None, fork_us=0.0):
        self.id = sid
        self.tenant = tenant
        self.handle = handle
        self.base_files = dict(base_files)
        self.parent_id = parent_id
        self.fork_us = round(fork_us, 2)
        self.created_at = time.time()
        self.exec_count = 0
        self.sealed_exec_count = 0
        self.cc_ready = False
        self.children = set()


class SandboxService:
    """Multi-tenant manager of live GPU VRAM sandbox sessions."""

    def __init__(self, gpu_id=0, ino_cap=4096, data_mib=16, arena_mib=16, max_total=128,
                 python_cubin=None, python_usr=None, python_slots=1, python_budget=400_000_000):
        self.gpu_id = int(gpu_id)
        self.ino_cap = int(ino_cap)
        self.data_cap = int(data_mib) << 20
        self.arena_cap = int(arena_mib) << 20
        self.max_total = int(max_total)
        self.lib = GpuSandboxLib()
        rc = self.lib.L.sbx_gpu_init(self.gpu_id)
        if rc != 0:
            raise RuntimeError(f"sbx_gpu_init({gpu_id}) failed: {rc}")
        self.selftest_ok = (self.lib.L.sbx_cc_selftest() == 0)
        cubin = python_cubin or os.environ.get("AGENTD_PYTHON_NATIVE")
        usr = python_usr or os.environ.get("AGENTD_NPY_USR")
        if not (cubin and usr):
            # Auto-discover locally built native nvptx64 CPython cubin + /usr tree (retires rvvm emulator)
            repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
            for c_cand, u_cand in (
                (os.path.join(repo_root, "sandbox", "data", "python_sql.cubin"), os.path.join(repo_root, "sandbox", "data", "npy_usr")),
                (os.path.join(repo_root, "vm", "native", "out", "python_sql.cubin"), os.path.join(repo_root, "vm", "native", "fsroot", "usr")),
            ):
                if os.path.isfile(c_cand) and os.path.isdir(u_cand):
                    cubin, usr = c_cand, u_cand
                    break
        self.python_enabled = False
        self.python_slots = 0
        if cubin and usr:
            prc = self.lib.L.sbx_gpu_init_python(
                cubin.encode("utf-8"), usr.encode("utf-8"), int(python_slots), int(python_budget)
            )
            if prc != 0:
                raise RuntimeError(f"sbx_gpu_init_python({cubin!r}, {usr!r}) failed: {prc}")
            self.python_enabled = (self.lib.L.sbx_gpu_python_enabled() == 1)
            self.python_slots = int(python_slots) if self.python_enabled else 0
        self.sessions = {}
        self.usage = {}  # tenant -> dict(sessions_created, forks, execs, sealed_execs, gpu_ms, aead_rejects)
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._out_cap = 4 << 20
        self._tls = threading.local()

    def _out_buf(self):
        """This thread's output buffer (_out_cap bytes), reused by every call: allocating and zeroing 4 MiB per call
        cost ~0.8 ms, 5x the GPU time of a small command. Read results with ctypes.string_at(buf, n), never buf.raw
        (that copies all 4 MiB). The C calls copy exactly the n bytes they report and fail (kCudaFault) on a CUDA
        error, so no bytes of an earlier call are ever returned."""
        b = getattr(self._tls, "buf", None)
        if b is None:
            b = self._tls.buf = ctypes.create_string_buffer(self._out_cap)
        return b

    def _meter(self, tenant, **delta):
        u = self.usage.setdefault(tenant, {
            "sessions_created": 0, "forks": 0, "execs": 0, "sealed_execs": 0, "gpu_ms": 0.0, "aead_rejects": 0,
        })
        for k, v in delta.items():
            u[k] = round(u[k] + v, 4) if k == "gpu_ms" else u[k] + v

    def _count_tenant(self, tenant):
        return sum(1 for s in self.sessions.values() if s.tenant == tenant)

    def create(self, tenant, files=None, max_sessions=32):
        load = _check_files(files)                   # before any GPU memory is taken for the session
        with self._lock:
            if len(self.sessions) >= self.max_total:
                raise SandboxError("server sandbox capacity reached", 503)
            if self._count_tenant(tenant) >= max_sessions:
                raise SandboxError(f"tenant session quota exceeded ({max_sessions})", 429)
            h = self.lib.L.sbx_gpu_create(self.ino_cap, self.data_cap, self.arena_cap)
            if not h:
                raise SandboxError("GPU VRAM allocation failed", 503)
            sid = "sbx_" + secrets.token_hex(8)
            base_files = {}
            for rel, data in load:
                pb = ("/workspace/" + rel).encode("utf-8")
                rc = self.lib.L.sbx_gpu_put(h, pb, len(pb), data, len(data))
                if rc != 0:
                    self.lib.L.sbx_gpu_destroy(h)
                    raise SandboxError(f"failed to load file {rel!r} (rc={rc})", 400)
                base_files[rel] = data                # as the GPU file system names it, so diffs match
            rec = SessionRecord(sid, tenant, h, base_files)
            self.sessions[sid] = rec
            self._meter(tenant, sessions_created=1)
            return rec

    def fork(self, tenant, parent_id, max_sessions=32):
        with self._lock:
            parent = self.sessions.get(parent_id)
            if not parent or parent.tenant != tenant:
                raise SandboxError("no such sandbox session", 404)
            if len(self.sessions) >= self.max_total:
                raise SandboxError("server sandbox capacity reached", 503)
            if self._count_tenant(tenant) >= max_sessions:
                raise SandboxError(f"tenant session quota exceeded ({max_sessions})", 429)
            fork_us = ctypes.c_double(0.0)
            h = self.lib.L.sbx_gpu_fork_cow(parent.handle, ctypes.byref(fork_us))
            if not h:
                raise SandboxError("CoW VRAM fork failed", 500)
            sid = "sbx_" + secrets.token_hex(8)
            rec = SessionRecord(sid, tenant, h, parent.base_files, parent_id=parent_id, fork_us=fork_us.value)
            parent.children.add(sid)
            self.sessions[sid] = rec
            self._meter(tenant, sessions_created=1, forks=1, gpu_ms=fork_us.value / 1000.0)
            return rec

    def get(self, tenant, sid, admin=False):
        with self._lock:
            rec = self.sessions.get(sid)
            if not rec or (not admin and rec.tenant != tenant):
                raise SandboxError("no such sandbox session", 404)
            return rec

    def exec(self, rec: SessionRecord, command: str):
        t0 = time.monotonic()
        cb = command.encode("utf-8")
        out_buf = self._out_buf()
        out_len = ctypes.c_uint32(0)
        exit_code = ctypes.c_int32(-1)
        gpu_us = ctypes.c_double(0.0)
        rc = self.lib.L.sbx_gpu_exec(
            rec.handle, cb, len(cb), out_buf, self._out_cap,
            ctypes.byref(out_len), ctypes.byref(exit_code), ctypes.byref(gpu_us),
        )
        if rc != 0:
            raise SandboxError(f"GPU exec failed (rc={rc})", 500)
        rec.exec_count += 1
        with self._lock:
            self._meter(rec.tenant, execs=1, gpu_ms=gpu_us.value / 1000.0)
        return dict(
            exit=int(exit_code.value),
            output=ctypes.string_at(out_buf, out_len.value).decode("utf-8", "replace"),
            gpu_us=round(gpu_us.value, 1),
            wall_ms=round((time.monotonic() - t0) * 1000.0, 3),
        )

    def put_file(self, rec: SessionRecord, path: str, data):
        if not isinstance(path, str) or not isinstance(data, (str, bytes)):
            raise SandboxError("files must map path strings to text: %r" % (path,), 400)
        if isinstance(data, str):
            try:
                data = data.encode("utf-8")
            except UnicodeEncodeError:
                raise SandboxError("file contents must be valid text: %r" % path, 400) from None
        full = path if path.startswith(("/workspace/", "/tmp/")) else ("/workspace/" + path.lstrip("/"))
        pb = full.encode("utf-8")
        rc = self.lib.L.sbx_gpu_put(rec.handle, pb, len(pb), data, len(data))
        if rc != 0:
            raise SandboxError(f"failed to write {path!r} (rc={rc})", 400)

    def export_files(self, rec: SessionRecord):
        buf = self._out_buf()
        olen = ctypes.c_uint32(0)
        rc = self.lib.L.sbx_gpu_export(rec.handle, buf, self._out_cap, ctypes.byref(olen))
        if rc == 1:
            raise SandboxError(_TOO_BIG, 413)
        if rc != 0:
            raise SandboxError("GPU export failed", 500)
        raw = ctypes.string_at(buf, olen.value)
        if len(raw) < 4:
            return {}
        (nf,) = struct.unpack_from("<I", raw, 0)
        o = 4
        files = {}
        for _ in range(nf):
            if o + 4 > len(raw):
                break
            (pl,) = struct.unpack_from("<I", raw, o); o += 4
            path = raw[o:o + pl].decode("utf-8", "surrogateescape"); o += pl
            (dl,) = struct.unpack_from("<I", raw, o); o += 4
            data = raw[o:o + dl]; o += dl
            files[path] = data
        return files

    def diff(self, rec: SessionRecord):
        buf = self._out_buf()
        olen = ctypes.c_uint32(0)
        rc = self.lib.L.sbx_gpu_export_dirty(rec.handle, buf, self._out_cap, ctypes.byref(olen))
        if rc == 1:
            raise SandboxError(_TOO_BIG, 413)
        if rc != 0:
            raise SandboxError("GPU dirty export failed", 500)
        raw = ctypes.string_at(buf, olen.value)
        if len(raw) < 8:
            return dict(diff="", changed=[], deleted=[])
        mode, nf = struct.unpack_from("<II", raw, 0)
        o = 8
        if mode == 1:
            # O(dirty) CoW delta: only modified/added/deleted files crossed PCIe!
            changed, deleted = {}, []
            for _ in range(nf):
                if o + 12 > len(raw):
                    break
                fl, pl = struct.unpack_from("<II", raw, o); o += 8
                path = raw[o:o + pl].decode("utf-8", "surrogateescape"); o += pl
                (dl,) = struct.unpack_from("<I", raw, o); o += 4
                data = raw[o:o + dl]; o += dl
                if fl == 1:
                    if path in rec.base_files:
                        deleted.append(path)
                else:
                    if rec.base_files.get(path) != data:
                        changed[path] = data
            deleted.sort()
            return dict(
                diff=gpu_diff.unified_diff(rec.base_files, changed, deleted),
                changed=sorted(changed),
                deleted=deleted,
            )
        cur = {}
        for _ in range(nf):
            if o + 12 > len(raw):
                break
            fl, pl = struct.unpack_from("<II", raw, o); o += 8
            path = raw[o:o + pl].decode("utf-8", "surrogateescape"); o += pl
            (dl,) = struct.unpack_from("<I", raw, o); o += 4
            data = raw[o:o + dl]; o += dl
            if fl == 0:
                cur[path] = data
        deleted = sorted(set(rec.base_files) - set(cur))
        changed = {k: v for k, v in cur.items() if rec.base_files.get(k) != v}
        return dict(
            diff=gpu_diff.unified_diff(rec.base_files, changed, deleted),
            changed=sorted(changed),
            deleted=deleted,
        )

    # ---- Confidential Computing Enclave endpoints (server sees ONLY ciphertext + tags)

    def cc_handshake(self, rec: SessionRecord, client_pub_b64: str):
        cpub = base64.b64decode(client_pub_b64)
        if len(cpub) != 32:
            raise SandboxError("client_pub must be 32 bytes (X25519)", 400)
        gpub = ctypes.create_string_buffer(32)
        salt = ctypes.create_string_buffer(16)
        rc = self.lib.L.sbx_cc_handshake(rec.handle, cpub, gpub, salt)
        if rc != 0:
            raise SandboxError(f"GPU X25519 handshake failed (rc={rc})", 400)
        rec.cc_ready = True
        return dict(
            gpu_pub_b64=base64.b64encode(gpub.raw).decode("ascii"),
            salt_b64=base64.b64encode(salt.raw).decode("ascii"),
            cipher="ChaCha20-Poly1305",
            kex="X25519+HKDF-SHA256",
            dma="explicit_cudaMemcpyAsync",
        )

    def cc_exec_sealed(self, rec: SessionRecord, seq: int, ct_b64: str, tag_b64: str):
        t0 = time.monotonic()
        ct_in = base64.b64decode(ct_b64)
        tag_in = base64.b64decode(tag_b64)
        if len(tag_in) != 16:
            raise SandboxError("tag must be 16 bytes (Poly1305)", 400)
        ct_out = self._out_buf()
        ct_olen = ctypes.c_uint32(0)
        tag_out = ctypes.create_string_buffer(16)
        gpu_us = ctypes.c_double(0.0)
        rc = self.lib.L.sbx_cc_exec_sealed(
            rec.handle, int(seq), ct_in, len(ct_in), tag_in,
            ct_out, self._out_cap, ctypes.byref(ct_olen), tag_out, ctypes.byref(gpu_us),
        )
        if rc == -13:
            with self._lock:
                self._meter(rec.tenant, aead_rejects=1)
            raise SandboxError("AEAD authentication failed (tampered ciphertext or tag)", 403)
        if rc == _CUDA_FAULT:
            raise SandboxError("sealed GPU exec failed: CUDA error", 500)
        if rc != 0:
            raise SandboxError(f"sealed GPU exec rejected (rc={rc})", 400)
        rec.sealed_exec_count += 1
        with self._lock:
            self._meter(rec.tenant, sealed_execs=1, gpu_ms=gpu_us.value / 1000.0)
        return dict(
            seq=int(seq),
            ct_b64=base64.b64encode(ctypes.string_at(ct_out, ct_olen.value)).decode("ascii"),
            tag_b64=base64.b64encode(tag_out.raw).decode("ascii"),
            gpu_us=round(gpu_us.value, 1),
            wall_ms=round((time.monotonic() - t0) * 1000.0, 3),
        )

    def cc_put_sealed(self, rec: SessionRecord, seq: int, ct_b64: str, tag_b64: str):
        ct_in = base64.b64decode(ct_b64)
        tag_in = base64.b64decode(tag_b64)
        if len(tag_in) != 16:
            raise SandboxError("tag must be 16 bytes (Poly1305)", 400)
        rc = self.lib.L.sbx_cc_put_sealed(rec.handle, int(seq), ct_in, len(ct_in), tag_in)
        if rc == -13:
            raise SandboxError("AEAD authentication failed", 403)
        if rc != 0:
            raise SandboxError(f"sealed put failed (rc={rc})", 400)
        return dict(ok=True, seq=int(seq))

    def cc_read_sealed(self, rec: SessionRecord, seq: int, ct_b64: str, tag_b64: str):
        ct_in = base64.b64decode(ct_b64)
        tag_in = base64.b64decode(tag_b64)
        if len(tag_in) != 16:
            raise SandboxError("tag must be 16 bytes (Poly1305)", 400)
        ct_out = self._out_buf()
        ct_olen = ctypes.c_uint32(0)
        tag_out = ctypes.create_string_buffer(16)
        rc = self.lib.L.sbx_cc_read_sealed(
            rec.handle, int(seq), ct_in, len(ct_in), tag_in,
            ct_out, self._out_cap, ctypes.byref(ct_olen), tag_out,
        )
        if rc == -13:
            raise SandboxError("AEAD authentication failed", 403)
        if rc == _CUDA_FAULT:
            raise SandboxError("sealed read failed: CUDA error", 500)
        if rc != 0:
            raise SandboxError(f"sealed read failed (rc={rc})", 400)
        return dict(
            seq=int(seq),
            ct_b64=base64.b64encode(ctypes.string_at(ct_out, ct_olen.value)).decode("ascii"),
            tag_b64=base64.b64encode(tag_out.raw).decode("ascii"),
        )

    def list_sessions(self, tenant, admin=False):
        with self._lock:
            rows = []
            for rec in self.sessions.values():
                if not admin and rec.tenant != tenant:
                    continue
                rows.append(dict(
                    id=rec.id, tenant=rec.tenant, parent=rec.parent_id, fork_us=rec.fork_us,
                    cc_ready=rec.cc_ready, execs=rec.exec_count, sealed_execs=rec.sealed_exec_count,
                    children=len(rec.children), created_at=rec.created_at,
                ))
            return rows

    def metrics(self, tenant, admin=False):
        with self._lock:
            active_by_t = {}
            for rec in self.sessions.values():
                active_by_t[rec.tenant] = active_by_t.get(rec.tenant, 0) + 1
            tenants = sorted(set(self.usage) | set(active_by_t))
            if not admin:
                tenants = [tenant]
            per_t = {}
            totals = {"active_sessions": 0, "sessions_created": 0, "forks": 0, "execs": 0,
                      "sealed_execs": 0, "gpu_ms": 0.0, "aead_rejects": 0}
            for t in tenants:
                u = dict(self.usage.get(t, {
                    "sessions_created": 0, "forks": 0, "execs": 0, "sealed_execs": 0, "gpu_ms": 0.0, "aead_rejects": 0,
                }))
                u["active_sessions"] = active_by_t.get(t, 0)
                per_t[t] = u
                for k in totals:
                    totals[k] = round(totals[k] + u[k], 4) if k == "gpu_ms" else totals[k] + u[k]
            return dict(
                uptime_s=round(time.time() - self.started_at, 2),
                gpu_python3=self.python_enabled,
                aead_selftest=self.selftest_ok,
                max_total_sessions=self.max_total,
                totals=totals,
                tenants=per_t,
            )

    def destroy(self, tenant, sid, admin=False):
        with self._lock:
            rec = self.sessions.get(sid)
            if not rec or (not admin and rec.tenant != tenant):
                raise SandboxError("no such sandbox session", 404)
            if rec.children:
                raise SandboxError("cannot destroy parent while CoW children are still alive", 409)
            if rec.parent_id and rec.parent_id in self.sessions:
                self.sessions[rec.parent_id].children.discard(sid)
            self.lib.L.sbx_gpu_destroy(rec.handle)
            del self.sessions[sid]

    def close_all(self):
        with self._lock:
            # destroy children before parents
            order = sorted(self.sessions.values(), key=lambda r: 0 if r.parent_id else 1)
            for rec in order:
                self.lib.L.sbx_gpu_destroy(rec.handle)
            self.sessions.clear()
        self.lib.L.sbx_gpu_shutdown()


def mount_sandbox_routes(app, svc: SandboxService, auth, gpu_index=0):
    """Mount /v1/sandbox/* and /v1/cc/attestation onto a FastAPI app."""
    from fastapi import Request
    from fastapi.responses import JSONResponse, PlainTextResponse
    import cc_attest

    def err(code, msg):
        return JSONResponse({"error": {"message": msg, "code": code}}, status_code=code)

    def who(req: Request):
        return auth.authenticate(req.headers.get("authorization"), req.headers.get("x-api-key"))

    @app.get("/v1/cc/attestation")
    async def cc_attestation(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        st = cc_attest.gpu_cc_status(gpu_index)
        st["gpu_aead_selftest"] = "pass" if svc.selftest_ok else "fail"
        st["gpu_python3"] = svc.python_enabled
        return st

    @app.get("/v1/metrics")
    async def sbx_metrics(request: Request, format: str = "json"):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        m = svc.metrics(p.tenant, admin=p.admin)
        if format == "prometheus":
            lines = [
                f"gcpu_sandbox_uptime_seconds {m['uptime_s']}",
                f"gcpu_sandbox_active_sessions {m['totals']['active_sessions']}",
                f"gcpu_sandbox_execs_total {m['totals']['execs']}",
                f"gcpu_sandbox_sealed_execs_total {m['totals']['sealed_execs']}",
                f"gcpu_sandbox_forks_total {m['totals']['forks']}",
                f"gcpu_sandbox_gpu_ms_total {m['totals']['gpu_ms']}",
                f"gcpu_sandbox_aead_rejects_total {m['totals']['aead_rejects']}",
            ]
            for t, u in m["tenants"].items():
                lines.append(f'gcpu_tenant_active_sessions{{tenant="{t}"}} {u["active_sessions"]}')
                lines.append(f'gcpu_tenant_execs_total{{tenant="{t}"}} {u["execs"]}')
                lines.append(f'gcpu_tenant_sealed_execs_total{{tenant="{t}"}} {u["sealed_execs"]}')
                lines.append(f'gcpu_tenant_gpu_ms_total{{tenant="{t}"}} {u["gpu_ms"]}')
            return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
        return m

    @app.get("/v1/sandbox/sessions")
    async def sbx_list(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        return {"sessions": svc.list_sessions(p.tenant, admin=p.admin)}

    @app.post("/v1/sandbox/sessions")
    async def sbx_create(request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json() if (await request.body()) else {}
        try:
            if body.get("fork_from"):
                rec = await asyncio.to_thread(svc.fork, p.tenant, body["fork_from"], p.max_sessions)
            else:
                rec = await asyncio.to_thread(svc.create, p.tenant, body.get("files"), p.max_sessions)
        except SandboxError as ex:
            return err(ex.code, str(ex))
        return JSONResponse(
            dict(id=rec.id, tenant=rec.tenant, parent=rec.parent_id, fork_us=rec.fork_us, created_at=rec.created_at),
            status_code=201,
        )

    @app.post("/v1/sandbox/sessions/{sid}/fork")
    async def sbx_fork(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        try:
            rec = await asyncio.to_thread(svc.fork, p.tenant, sid, p.max_sessions)
        except SandboxError as ex:
            return err(ex.code, str(ex))
        return JSONResponse(
            dict(id=rec.id, tenant=rec.tenant, parent=rec.parent_id, fork_us=rec.fork_us, created_at=rec.created_at),
            status_code=201,
        )

    @app.post("/v1/sandbox/sessions/{sid}/exec")
    async def sbx_exec(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        cmd = body.get("command") or body.get("code")
        if not cmd:
            return err(400, "missing 'command'")
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            return await asyncio.to_thread(svc.exec, rec, cmd)
        except SandboxError as ex:
            return err(ex.code, str(ex))

    @app.get("/v1/sandbox/sessions/{sid}/files")
    async def sbx_files(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            files = await asyncio.to_thread(svc.export_files, rec)
            return {"files": {k: v.decode("utf-8", "replace") for k, v in sorted(files.items())}}
        except SandboxError as ex:
            return err(ex.code, str(ex))

    @app.post("/v1/sandbox/sessions/{sid}/files")
    async def sbx_put_files(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        files = body.get("files")
        if not isinstance(files, dict):
            if "path" in body and "content" in body:
                files = {body["path"]: body["content"]}
            else:
                return err(400, "missing 'files' dict or ('path', 'content')")
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            def _put_all():
                for path, content in files.items():
                    svc.put_file(rec, path, content)
            await asyncio.to_thread(_put_all)
            return {"ok": True, "count": len(files)}
        except SandboxError as ex:
            return err(ex.code, str(ex))

    @app.get("/v1/sandbox/sessions/{sid}/diff")
    async def sbx_diff(sid: str, request: Request, format: str = "text"):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            d = await asyncio.to_thread(svc.diff, rec)
        except SandboxError as ex:
            return err(ex.code, str(ex))
        return d if format == "json" else PlainTextResponse(d["diff"], media_type="text/x-diff")

    @app.post("/v1/sandbox/sessions/{sid}/cc/handshake")
    async def sbx_cc_hs(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            return await asyncio.to_thread(svc.cc_handshake, rec, body["client_pub_b64"])
        except (SandboxError, KeyError) as ex:
            return err(getattr(ex, "code", 400), str(ex))

    @app.post("/v1/sandbox/sessions/{sid}/cc/put_sealed")
    async def sbx_cc_put(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            return await asyncio.to_thread(svc.cc_put_sealed, rec, body["seq"], body["ct_b64"], body["tag_b64"])
        except (SandboxError, KeyError) as ex:
            return err(getattr(ex, "code", 400), str(ex))

    @app.post("/v1/sandbox/sessions/{sid}/cc/exec_sealed")
    async def sbx_cc_exec(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            return await asyncio.to_thread(svc.cc_exec_sealed, rec, body["seq"], body["ct_b64"], body["tag_b64"])
        except (SandboxError, KeyError) as ex:
            return err(getattr(ex, "code", 400), str(ex))

    @app.post("/v1/sandbox/sessions/{sid}/cc/read_sealed")
    async def sbx_cc_read(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        try:
            rec = svc.get(p.tenant, sid, admin=p.admin)
            return await asyncio.to_thread(svc.cc_read_sealed, rec, body["seq"], body["ct_b64"], body["tag_b64"])
        except (SandboxError, KeyError) as ex:
            return err(getattr(ex, "code", 400), str(ex))

    @app.delete("/v1/sandbox/sessions/{sid}")
    async def sbx_delete(sid: str, request: Request):
        p = who(request)
        if p is None:
            return err(401, "missing or invalid API key")
        try:
            await asyncio.to_thread(svc.destroy, p.tenant, sid, p.admin)
        except SandboxError as ex:
            return err(ex.code, str(ex))
        return {"id": sid, "deleted": True}
