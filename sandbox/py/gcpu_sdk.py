"""gcpu_sdk: zero-dependency Python SDK for GCPU GPU Sandbox & Confidential Enclave API.

Supports both plain GPU sandboxes (microsecond O(1) CoW VRAM forks, host-git-free diffs, GPU bash + python3)
and end-to-end encrypted GPU enclaves (`encrypted=True`: X25519 + HKDF-SHA256 + ChaCha20-Poly1305 inside GPU HBM,
zero plaintext bytes on the HTTP wire or host memory).

Example:
    from gcpu_sdk import GcpuSandbox

    with GcpuSandbox("http://127.0.0.1:8820", api_key="sk-acme", encrypted=True) as sbx:
        sbx.put_file("calc.py", "print(sum(range(100)))\\n")
        res = sbx.exec("python3 calc.py")
        print(res.output)
        with sbx.fork() as branch:
            branch.exec("sed -i 's/100/200/' calc.py")
            print(branch.diff())
"""
from __future__ import annotations
import base64
from dataclasses import dataclass
import json
import os
import shlex
import struct
import sys
import time
import urllib.error
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


class GcpuApiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


@dataclass
class ExecResult:
    exit_code: int
    output: str
    gpu_us: float = 0.0
    wall_ms: float = 0.0
    encrypted: bool = False


def _make_enclave_crypto():
    """Return an EnclaveCrypto instance using libsbx_sandbox_gpu.so, or fall back to `cryptography` on CPU-only laptops."""
    try:
        from cc_attest import EnclaveCrypto
        return EnclaveCrypto()
    except Exception:
        pass
    # Pure-Python / `cryptography` fallback for GPU-less remote clients
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    from cryptography.hazmat.primitives.hashes import SHA256
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    class _PyEnclaveCrypto:
        def __init__(self):
            self._priv = X25519PrivateKey.generate()
            self.pub = self._priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
            self.k_c2g = None
            self.k_g2c = None
            self.seq = 0

        @property
        def pub_b64(self):
            return base64.b64encode(self.pub).decode("ascii")

        def complete_handshake(self, gpu_pub: bytes, salt: bytes):
            shared = self._priv.exchange(X25519PublicKey.from_public_bytes(gpu_pub))
            self.k_c2g = HKDF(SHA256(), 32, salt, b"gcpu-cc-c2g").derive(shared)
            self.k_g2c = HKDF(SHA256(), 32, salt, b"gcpu-cc-g2c").derive(shared)

        def _next_seq(self):
            self.seq += 1
            return self.seq

        @staticmethod
        def _nonce(direction: int, seq: int) -> bytes:
            return bytes([direction, 0, 0, 0]) + struct.pack("<Q", seq)

        def _seal(self, aad: bytes, pt: bytes):
            seq = self._next_seq()
            ct_tag = ChaCha20Poly1305(self.k_c2g).encrypt(self._nonce(0, seq), pt, aad)
            return seq, ct_tag[:-16], ct_tag[-16:]

        def _open(self, seq: int, aad: bytes, ct: bytes, tag: bytes) -> bytes:
            return ChaCha20Poly1305(self.k_g2c).decrypt(self._nonce(1, seq), ct + tag, aad)

        def seal_cmd(self, cmd: str):
            return self._seal(b"GCPU-CC-CMD", cmd.encode("utf-8"))

        def open_cmd_result(self, seq: int, ct: bytes, tag: bytes):
            pt = self._open(seq, b"GCPU-CC-OUT", ct, tag)
            rc = struct.unpack_from("<i", pt, 0)[0]
            return rc, pt[4:].decode("utf-8", "replace")

        def seal_put(self, path: str, data: bytes):
            pb = path.encode("utf-8")
            pt = struct.pack("<I", len(pb)) + pb + struct.pack("<I", len(data)) + data
            return self._seal(b"GCPU-CC-PUT", pt)

        def seal_read(self, path: str):
            return self._seal(b"GCPU-CC-GET", path.encode("utf-8"))

        def open_read_result(self, seq: int, ct: bytes, tag: bytes):
            pt = self._open(seq, b"GCPU-CC-FIL", ct, tag)
            found = struct.unpack_from("<i", pt, 0)[0]
            return (pt[4:] if found else None)

    return _PyEnclaveCrypto()


class _HttpTransport:
    """Zero-dependency HTTP JSON transport using urllib (or a FastAPI TestClient for tests)."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 120.0, client=None):
        self.base_url = base_url.rstrip("/") if base_url else ""
        self.api_key = api_key
        self.timeout = timeout
        self._client = client  # optional httpx/FastAPI TestClient

    def _headers(self, extra=None):
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def request(self, method: str, path: str, body=None):
        if self._client is not None:
            r = self._client.request(method, path, headers=self._headers(), json=body)
            if r.status_code >= 400:
                try:
                    msg = r.json().get("error", {}).get("message", r.text)
                except Exception:
                    msg = r.text
                raise GcpuApiError(r.status_code, msg)
            ct = r.headers.get("content-type", "")
            return r.json() if "json" in ct else r.text

        url = self.base_url + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                ct = resp.headers.get("Content-Type", "")
                return json.loads(raw.decode("utf-8")) if "json" in ct else raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                msg = json.loads(raw).get("error", {}).get("message", raw)
            except Exception:
                msg = raw
            raise GcpuApiError(e.code, msg) from None


class GcpuClient:
    """Client for a GCPU GPU Sandbox & Enclave server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8820", api_key: str | None = None,
                 timeout: float = 120.0, _test_client=None):
        self.http = _HttpTransport(base_url, api_key=api_key, timeout=timeout, client=_test_client)

    def health(self) -> dict:
        return self.http.request("GET", "/health")

    def attestation(self) -> dict:
        return self.http.request("GET", "/v1/cc/attestation")

    def list_sessions(self) -> list[dict]:
        return self.http.request("GET", "/v1/sandbox/sessions")["sessions"]

    def metrics(self) -> dict:
        return self.http.request("GET", "/v1/metrics")

    # ---- Full GPU-resident Agent OS API (/v1/agent/tasks, incl. K-way parallel GPU branching) ----

    def create_agent_task(self, prompt: str, *, repo: str | None = None, files: dict[str, str] | None = None,
                          ref: str | None = None, branches: int = 1, temps: list[float] | None = None,
                          verify_cmd: str | None = None, verify_timeout_s: float = 30.0,
                          profile: str | None = None, max_new: int | None = None,
                          skills: dict[str, str] | None = None) -> dict:
        body: dict = {"prompt": prompt, "branches": int(branches)}
        if repo is not None:
            body["repo"] = repo
        if files is not None:
            body["files"] = files
        if ref is not None:
            body["ref"] = ref
        if temps is not None:
            body["temps"] = [float(x) for x in temps]
        if verify_cmd is not None:
            body["verify_cmd"] = verify_cmd
            body["verify_timeout_s"] = float(verify_timeout_s)
        if profile is not None:
            body["profile"] = profile
        if max_new is not None:
            body["max_new"] = int(max_new)
        if skills is not None:
            body["skills"] = skills
        return self.http.request("POST", "/v1/agent/tasks", body)

    def get_agent_task(self, task_id: str) -> dict:
        return self.http.request("GET", f"/v1/agent/tasks/{task_id}")

    def get_agent_diff(self, task_id: str, fmt: str = "text") -> str | dict:
        q = "?format=json" if fmt == "json" else ""
        return self.http.request("GET", f"/v1/agent/tasks/{task_id}/diff{q}")

    def cancel_agent_task(self, task_id: str) -> dict:
        return self.http.request("POST", f"/v1/agent/tasks/{task_id}/cancel")

    def run_agent_task(self, prompt: str, *, poll_s: float = 0.5, timeout: float = 300.0, **kw) -> dict:
        """Submit an autonomous GPU agent task (optionally with K-way GPU branching + verify_cmd), wait until done,
        and attach the winning branch's unified diff."""
        task = self.create_agent_task(prompt, **kw)
        tid = task["id"]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            cur = self.get_agent_task(tid)
            if cur.get("status") in ("finished", "failed", "cancelled"):
                try:
                    cur["diff"] = self.get_agent_diff(tid, fmt="text")
                except GcpuApiError:
                    cur["diff"] = ""
                return cur
            time.sleep(poll_s)
        self.cancel_agent_task(tid)
        raise TimeoutError(f"GCPU agent task {tid} timed out after {timeout:.0f}s")

    def create_sandbox(self, files: dict[str, str] | None = None, encrypted: bool = False) -> "GcpuSandbox":
        # When encrypted=True, create an empty session first, complete X25519 handshake, then upload files sealed!
        init_files = None if encrypted else files
        r = self.http.request("POST", "/v1/sandbox/sessions", {"files": init_files} if init_files else {})
        sbx = GcpuSandbox(
            base_url=self.http.base_url,
            api_key=self.http.api_key,
            encrypted=encrypted,
            _client=self,
            _session_id=r["id"],
            _fork_us=r.get("fork_us", 0.0),
        )
        if encrypted:
            sbx._handshake()
            for path, content in (files or {}).items():
                sbx.put_file(path, content)
        return sbx


class GcpuSandbox:
    """Context-managed GPU VRAM sandbox (with optional end-to-end ChaCha20-Poly1305 encryption)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8820", api_key: str | None = None,
                 files: dict[str, str] | None = None, encrypted: bool = False, timeout: float = 120.0,
                 _client: GcpuClient | None = None, _session_id: str | None = None, _fork_us: float = 0.0,
                 _test_client=None):
        self.client = _client or GcpuClient(base_url, api_key=api_key, timeout=timeout, _test_client=_test_client)
        self.encrypted = bool(encrypted)
        self.id = _session_id
        self.fork_us = float(_fork_us)
        self._enc = None
        self._closed = False
        if self.id is None:
            init_files = None if self.encrypted else files
            r = self.client.http.request("POST", "/v1/sandbox/sessions", {"files": init_files} if init_files else {})
            self.id = r["id"]
            if self.encrypted:
                self._handshake()
                for path, content in (files or {}).items():
                    self.put_file(path, content)

    def _handshake(self):
        self._enc = _make_enclave_crypto()
        hs = self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/cc/handshake",
                                      {"client_pub_b64": self._enc.pub_b64})
        self._enc.complete_handshake(base64.b64decode(hs["gpu_pub_b64"]), base64.b64decode(hs["salt_b64"]))

    def fork(self, encrypted: bool | None = None) -> "GcpuSandbox":
        """O(1) Copy-on-Write VRAM fork in microseconds (parent stays immutable)."""
        use_enc = self.encrypted if encrypted is None else bool(encrypted)
        r = self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/fork")
        child = GcpuSandbox(
            _client=self.client,
            _session_id=r["id"],
            _fork_us=r.get("fork_us", 0.0),
            encrypted=use_enc,
        )
        if use_enc:
            child._handshake()
        return child

    def put_file(self, path: str, content: str | bytes):
        data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        if self.encrypted:
            full_path = path if path.startswith("/") else "/workspace/" + path.lstrip("/")
            seq, ct, tag = self._enc.seal_put(full_path, data)
            self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/cc/put_sealed", {
                "seq": seq,
                "ct_b64": base64.b64encode(ct).decode("ascii"),
                "tag_b64": base64.b64encode(tag).decode("ascii"),
            })
        else:
            self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/files", {
                "path": path,
                "content": data.decode("utf-8", "replace"),
            })

    def read_file(self, path: str) -> bytes | None:
        if self.encrypted:
            full_path = path if path.startswith("/") else "/workspace/" + path.lstrip("/")
            seq, ct, tag = self._enc.seal_read(full_path)
            r = self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/cc/read_sealed", {
                "seq": seq,
                "ct_b64": base64.b64encode(ct).decode("ascii"),
                "tag_b64": base64.b64encode(tag).decode("ascii"),
            })
            return self._enc.open_read_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
        files = self.files()
        key = path.lstrip("/")
        if key.startswith("workspace/"):
            key = key[len("workspace/"):]
        val = files.get(key)
        return val.encode("utf-8") if val is not None else None

    def exec(self, command: str) -> ExecResult:
        if self.encrypted:
            seq, ct, tag = self._enc.seal_cmd(command)
            r = self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/cc/exec_sealed", {
                "seq": seq,
                "ct_b64": base64.b64encode(ct).decode("ascii"),
                "tag_b64": base64.b64encode(tag).decode("ascii"),
            })
            rc, out = self._enc.open_cmd_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
            return ExecResult(exit_code=rc, output=out, gpu_us=r.get("gpu_us", 0.0),
                              wall_ms=r.get("wall_ms", 0.0), encrypted=True)
        r = self.client.http.request("POST", f"/v1/sandbox/sessions/{self.id}/exec", {"command": command})
        return ExecResult(exit_code=r["exit"], output=r["output"], gpu_us=r.get("gpu_us", 0.0),
                          wall_ms=r.get("wall_ms", 0.0), encrypted=False)

    def run_python(self, code: str, script_path: str = "/tmp/_gcpu_run.py") -> ExecResult:
        """Execute arbitrary multi-line Python 3.12 code inside the GPU sandbox (sealed if encrypted=True)."""
        self.put_file(script_path, code)
        runner = (
            f"import sys; sys.path.insert(0, '/workspace'); "
            f"exec(compile(open({script_path!r}).read(), {script_path!r}, 'exec'), {{'__name__': '__main__', '__file__': {script_path!r}}})"
        )
        return self.exec(f"python3 -c {shlex.quote(runner)}")

    def files(self) -> dict[str, str]:
        return self.client.http.request("GET", f"/v1/sandbox/sessions/{self.id}/files")["files"]

    def diff(self) -> str:
        return self.client.http.request("GET", f"/v1/sandbox/sessions/{self.id}/diff?format=json")["diff"]

    def close(self):
        if not self._closed and self.id:
            self._closed = True
            self.client.http.request("DELETE", f"/v1/sandbox/sessions/{self.id}")

    def __enter__(self) -> "GcpuSandbox":
        return self

    def __exit__(self, *_):
        self.close()
