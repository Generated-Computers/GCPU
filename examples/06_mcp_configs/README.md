# Plugging GCPU into Claude Code, Cursor & Antigravity via MCP (60-Second Setup)

`sandbox/py/gcpu_mcp_server.py` is a zero-dependency standard JSON-RPC 2.0 **Model Context Protocol (MCP)** stdio server that gives any coding agent an instant zero-container GPU sandbox (or end-to-end encrypted GPU enclave with `--encrypted`).

## Prerequisite

Build the standalone GPU sandbox library once (no LLM model weights required):

```bash
make -j4 sandbox-gpu
```

## Option A — Direct Local GPU Enclave (Zero HTTP Server Needed)

Add this entry to your MCP client config (`~/.claude.json`, `.cursor/mcp.json`, or Antigravity MCP config):

```json
{
  "mcpServers": {
    "gcpu-sandbox": {
      "command": "python3",
      "args": [
        "/ABS/PATH/TO/gcpu-release/sandbox/py/gcpu_mcp_server.py",
        "--local-gpu", "0",
        "--encrypted"
      ]
    }
  }
}
```

To enable native GPU `python3` + `sqlite3` inside the encrypted enclave, add:

```json
"--python-cubin", "/ABS/PATH/TO/python_sql.cubin",
"--python-usr", "/ABS/PATH/TO/fsroot/usr"
```

## Option B — Shared Multi-Tenant Remote GPU Server

Start the server once on a GPU node:

```bash
python3 sandbox/py/frontend/gcpu_sandbox_serve.py --gpu 0 --host 0.0.0.0 --port 8820 \
  --api-keys "team-a:sk-team-a-secret"
```

Point any laptop MCP client at it (with `--encrypted`, zero plaintext leaves the client or touches the server's host CPU RAM):

```json
{
  "mcpServers": {
    "gcpu-sandbox": {
      "command": "python3",
      "args": [
        "/ABS/PATH/TO/gcpu-release/sandbox/py/gcpu_mcp_server.py",
        "--url", "http://GPU-HOST:8820",
        "--api-key", "sk-team-a-secret",
        "--encrypted"
      ]
    }
  }
}
```

## Exposed MCP Tools

| Tool | What it does |
|---|---|
| `sandbox_create` | Create an instant VRAM workspace (optional `files`, `encrypted`) |
| `sandbox_fork` | O(1) CoW VRAM fork in ~15 µs (parent stays immutable for instant rollback) |
| `sandbox_exec` | Run GPU `bash`, `awk`, `jq`, `sed`, `grep`, `git`, `sqlite3`, `python3` |
| `sandbox_run_python` | Run multi-line Python 3.12 directly inside GPU HBM |
| `sandbox_put_file` / `sandbox_read_file` | Read/write workspace files (sealed E2E encrypted in enclave mode) |
| `sandbox_diff` | Return a host-git-free unified diff (O(dirty) CoW delta) |
| `sandbox_attestation` | Query NVML Confidential Computing posture & RFC 8439/7748 GPU self-test |
| `sandbox_destroy` | Wipe cryptographic keys from HBM and free the session |
