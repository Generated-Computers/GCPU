#!/usr/bin/env python3
"""gcpu_mcp_server: zero-dependency Model Context Protocol (MCP) stdio server for GCPU GPU Sandbox & Enclave.

Plug GCPU directly into Claude Code, Cursor, Antigravity, LangGraph, or any MCP client as an instant
zero-container GPU sandbox (sub-millisecond CoW VRAM forks, GPU bash + native GPU python3 + sqlite3)
or end-to-end encrypted GPU enclave (`--encrypted`: X25519 + ChaCha20-Poly1305 inside GPU HBM).

Usage (remote HTTP server):
  python sandbox/py/gcpu_mcp_server.py --url http://127.0.0.1:8820 --api-key sk-acme [--encrypted]

Usage (direct local GPU — zero HTTP server needed):
  python sandbox/py/gcpu_mcp_server.py --local-gpu 0 [--encrypted] [--python-cubin ... --python-usr ...]
"""
from __future__ import annotations
import argparse
import base64
import json
import os
import shlex
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_FE = os.path.join(_HERE, "frontend")
for _p in (_HERE, _FE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "sandbox_create",
        "description": "Create an instant zero-container GPU VRAM sandbox session (optionally E2E encrypted inside GPU HBM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "files": {"type": "object", "description": "Optional dict of relative file paths to text contents"},
                "encrypted": {"type": "boolean", "description": "Enable X25519 + ChaCha20-Poly1305 GPU enclave encryption"},
            },
        },
    },
    {
        "name": "sandbox_fork",
        "description": "O(1) Copy-on-Write VRAM fork of an existing GPU sandbox (~15 us); parent stays immutable.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "encrypted": {"type": "boolean"},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "sandbox_exec",
        "description": "Run a shell command (bash, python3, sqlite3, jq, awk, sed, git, etc.) inside the GPU sandbox.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "command": {"type": "string"},
            },
            "required": ["session_id", "command"],
        },
    },
    {
        "name": "sandbox_run_python",
        "description": "Run Python 3.12 code directly on the GPU inside the sandbox (sealed E2E encrypted if session is encrypted).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "code": {"type": "string"},
            },
            "required": ["session_id", "code"],
        },
    },
    {
        "name": "sandbox_put_file",
        "description": "Write a file into the GPU sandbox workspace (encrypted in transit & in HBM if enclave mode is active).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["session_id", "path", "content"],
        },
    },
    {
        "name": "sandbox_read_file",
        "description": "Read a file from the GPU sandbox workspace (sealed E2E encrypted if enclave mode is active).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["session_id", "path"],
        },
    },
    {
        "name": "sandbox_diff",
        "description": "Return a host-git-free unified diff of all changes made in the GPU sandbox workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
    },
    {
        "name": "sandbox_destroy",
        "description": "Wipe cryptographic keys and destroy a GPU sandbox session.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
    },
    {
        "name": "sandbox_attestation",
        "description": "Query GPU hardware Confidential Computing posture (NVML), RFC 8439/7748 GPU self-test, and GPU Python3 status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class LocalBackend:
    """Direct in-process GPU backend (zero HTTP server required)."""

    def __init__(self, gpu_id: int, default_encrypted: bool = False,
                 python_cubin=None, python_usr=None, python_slots: int = 1):
        import cc_attest
        from sandbox_api import SandboxService

        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        self.gpu_id = gpu_id
        self.default_encrypted = default_encrypted
        self.svc = SandboxService(gpu_id=0, python_cubin=python_cubin, python_usr=python_usr, python_slots=python_slots)
        self.cc_attest = cc_attest
        self.enclaves = {}  # sid -> EnclaveCrypto

    def _hs(self, rec):
        enc = self.cc_attest.EnclaveCrypto()
        hs = self.svc.cc_handshake(rec, enc.pub_b64)
        enc.complete_handshake(base64.b64decode(hs["gpu_pub_b64"]), base64.b64decode(hs["salt_b64"]))
        self.enclaves[rec.id] = enc
        return enc

    def call(self, name: str, args: dict) -> dict:
        if name == "sandbox_attestation":
            st = self.cc_attest.gpu_cc_status(self.gpu_id)
            st["gpu_aead_selftest"] = "pass" if self.svc.selftest_ok else "fail"
            st["gpu_python3"] = self.svc.python_enabled
            return st
        if name == "sandbox_create":
            enc_on = bool(args.get("encrypted", self.default_encrypted))
            files = args.get("files") or {}
            rec = self.svc.create("mcp", files=None if enc_on else files)
            if enc_on:
                enc = self._hs(rec)
                for p, c in files.items():
                    full = p if p.startswith("/") else "/workspace/" + p.lstrip("/")
                    seq, ct, tag = enc.seal_put(full, c.encode("utf-8"))
                    self.svc.cc_put_sealed(rec, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
            return {"session_id": rec.id, "encrypted": enc_on, "gpu_python3": self.svc.python_enabled}
        if name == "sandbox_fork":
            sid = args["session_id"]
            rec = self.svc.fork("mcp", sid)
            enc_on = bool(args.get("encrypted", sid in self.enclaves or self.default_encrypted))
            if enc_on:
                self._hs(rec)
            return {"session_id": rec.id, "parent_id": sid, "fork_us": rec.fork_us, "encrypted": enc_on}
        if name == "sandbox_exec":
            sid = args["session_id"]
            rec = self.svc.get("mcp", sid)
            enc = self.enclaves.get(sid)
            if enc:
                seq, ct, tag = enc.seal_cmd(args["command"])
                r = self.svc.cc_exec_sealed(rec, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                rc, out = enc.open_cmd_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
                return {"exit": rc, "output": out, "gpu_us": r["gpu_us"], "wall_ms": r["wall_ms"], "encrypted": True}
            r = self.svc.exec(rec, args["command"])
            r["encrypted"] = False
            return r
        if name == "sandbox_run_python":
            sid = args["session_id"]
            self.call("sandbox_put_file", {"session_id": sid, "path": "/tmp/_mcp_run.py", "content": args["code"]})
            runner = (
                "import sys; sys.path.insert(0, '/workspace'); "
                "exec(compile(open('/tmp/_mcp_run.py').read(), '/tmp/_mcp_run.py', 'exec'), {'__name__': '__main__', '__file__': '/tmp/_mcp_run.py'})"
            )
            return self.call("sandbox_exec", {"session_id": sid, "command": f"python3 -c {shlex.quote(runner)}"})
        if name == "sandbox_put_file":
            sid = args["session_id"]
            rec = self.svc.get("mcp", sid)
            enc = self.enclaves.get(sid)
            if enc:
                full = args["path"] if args["path"].startswith("/") else "/workspace/" + args["path"].lstrip("/")
                seq, ct, tag = enc.seal_put(full, args["content"].encode("utf-8"))
                self.svc.cc_put_sealed(rec, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                return {"ok": True, "encrypted": True}
            self.svc.put_file(rec, args["path"], args["content"])
            return {"ok": True, "encrypted": False}
        if name == "sandbox_read_file":
            sid = args["session_id"]
            rec = self.svc.get("mcp", sid)
            enc = self.enclaves.get(sid)
            if enc:
                full = args["path"] if args["path"].startswith("/") else "/workspace/" + args["path"].lstrip("/")
                seq, ct, tag = enc.seal_read(full)
                r = self.svc.cc_read_sealed(rec, seq, base64.b64encode(ct).decode(), base64.b64encode(tag).decode())
                raw = enc.open_read_result(seq, base64.b64decode(r["ct_b64"]), base64.b64decode(r["tag_b64"]))
                return {"found": raw is not None, "content": raw.decode("utf-8", "replace") if raw is not None else None,
                        "encrypted": True}
            files = self.svc.export_files(rec)
            key = args["path"].lstrip("/")
            if key.startswith("workspace/"):
                key = key[len("workspace/"):]
            raw = files.get(key)
            return {"found": raw is not None, "content": raw.decode("utf-8", "replace") if raw is not None else None,
                    "encrypted": False}
        if name == "sandbox_diff":
            rec = self.svc.get("mcp", args["session_id"])
            return self.svc.diff(rec)
        if name == "sandbox_destroy":
            sid = args["session_id"]
            self.svc.destroy("mcp", sid)
            self.enclaves.pop(sid, None)
            return {"deleted": True, "session_id": sid}
        raise ValueError(f"unknown tool: {name}")

    def close(self):
        self.svc.close_all()


class RemoteBackend:
    """HTTP client backend using GcpuClient / GcpuSandbox."""

    def __init__(self, url: str, api_key: str | None = None, default_encrypted: bool = False, _test_client=None):
        from gcpu_sdk import GcpuClient
        self.client = GcpuClient(url, api_key=api_key, _test_client=_test_client)
        self.default_encrypted = default_encrypted
        self.sessions = {}

    def call(self, name: str, args: dict) -> dict:
        if name == "sandbox_attestation":
            return self.client.attestation()
        if name == "sandbox_create":
            enc = bool(args.get("encrypted", self.default_encrypted))
            sbx = self.client.create_sandbox(files=args.get("files"), encrypted=enc)
            self.sessions[sbx.id] = sbx
            return {"session_id": sbx.id, "encrypted": enc}
        if name == "sandbox_fork":
            parent = self.sessions[args["session_id"]]
            child = parent.fork(encrypted=args.get("encrypted"))
            self.sessions[child.id] = child
            return {"session_id": child.id, "parent_id": parent.id, "fork_us": child.fork_us,
                    "encrypted": child.encrypted}
        if name == "sandbox_exec":
            sbx = self.sessions[args["session_id"]]
            r = sbx.exec(args["command"])
            return {"exit": r.exit_code, "output": r.output, "gpu_us": r.gpu_us, "wall_ms": r.wall_ms,
                    "encrypted": r.encrypted}
        if name == "sandbox_run_python":
            sbx = self.sessions[args["session_id"]]
            r = sbx.run_python(args["code"])
            return {"exit": r.exit_code, "output": r.output, "gpu_us": r.gpu_us, "wall_ms": r.wall_ms,
                    "encrypted": r.encrypted}
        if name == "sandbox_put_file":
            sbx = self.sessions[args["session_id"]]
            sbx.put_file(args["path"], args["content"])
            return {"ok": True, "encrypted": sbx.encrypted}
        if name == "sandbox_read_file":
            sbx = self.sessions[args["session_id"]]
            raw = sbx.read_file(args["path"])
            return {"found": raw is not None, "content": raw.decode("utf-8", "replace") if raw is not None else None,
                    "encrypted": sbx.encrypted}
        if name == "sandbox_diff":
            sbx = self.sessions[args["session_id"]]
            return {"diff": sbx.diff()}
        if name == "sandbox_destroy":
            sbx = self.sessions.pop(args["session_id"])
            sbx.close()
            return {"deleted": True, "session_id": sbx.id}
        raise ValueError(f"unknown tool: {name}")

    def close(self):
        for sbx in list(self.sessions.values()):
            try:
                sbx.close()
            except Exception:
                pass
        self.sessions.clear()


def handle_rpc(backend, msg: dict):
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "gcpu-gpu-sandbox", "version": "0.1.0"},
        }}
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            res = backend.call(name, targs)
            return {"jsonrpc": "2.0", "id": req_id, "result": {
                "content": [{"type": "text", "text": json.dumps(res)}],
                "isError": False,
            }}
        except Exception as ex:
            return {"jsonrpc": "2.0", "id": req_id, "result": {
                "content": [{"type": "text", "text": json.dumps({"error": str(ex)})}],
                "isError": True,
            }}
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("GCPU_SANDBOX_URL", "http://127.0.0.1:8820"))
    ap.add_argument("--api-key", default=os.environ.get("GCPU_API_KEY"))
    ap.add_argument("--local-gpu", type=int, default=None, help="run directly on a local GPU without HTTP server")
    ap.add_argument("--encrypted", action="store_true", help="default new sandboxes to E2E encrypted GPU enclave mode")
    ap.add_argument("--python-cubin", default=os.environ.get("AGENTD_PYTHON_NATIVE"))
    ap.add_argument("--python-usr", default=os.environ.get("AGENTD_NPY_USR"))
    ap.add_argument("--python-slots", type=int, default=1)
    a = ap.parse_args(argv)

    if a.local_gpu is not None:
        backend = LocalBackend(a.local_gpu, default_encrypted=a.encrypted,
                               python_cubin=a.python_cubin, python_usr=a.python_usr, python_slots=a.python_slots)
    else:
        backend = RemoteBackend(a.url, api_key=a.api_key, default_encrypted=a.encrypted)

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as ex:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(ex)}}
            else:
                resp = handle_rpc(backend, msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        backend.close()


if __name__ == "__main__":
    main()
