# GCPU Sandbox MCP Bundle

Enables DeepSeek Harness to use GPU-accelerated sandboxes from the GCPU project via MCP (Model Context Protocol).

## What This Does

Adds the GCPU GPU sandbox server as an MCP tool source. After installation, the model can call:

- `mcp__gcpu__sandbox_create` — Create isolated GPU sandbox
- `mcp__gcpu__sandbox_fork` — O(1) copy-on-write fork (~15 µs)
- `mcp__gcpu__sandbox_exec` — Execute bash/git/awk/jq commands on GPU
- `mcp__gcpu__sandbox_run_python` — Native GPU Python3 (requires python_sql.cubin)
- `mcp__gcpu__sandbox_put_file` — Write file to sandbox workspace
- `mcp__gcpu__sandbox_read_file` — Read file from sandbox workspace
- `mcp__gcpu__sandbox_diff` — Generate diff between two sandboxes
- `mcp__gcpu__sandbox_destroy` — Clean up sandbox and free GPU memory
- `mcp__gcpu__sandbox_attestation` — Verify sandbox integrity (encrypted mode)

## Requirements

- **GPU:** NVIDIA GPU with CUDA support
- **Python:** Python 3.8+ with GCPU sandbox dependencies
- **GCPU:** Repository cloned locally (set `GCPU_ROOT` environment variable)
- **DSH:** DeepSeek Harness with `@deepseek-ai/dsh-mcp-client` package

## Setup

### 1. Set the GCPU_ROOT environment variable

Point to your GCPU repository location:

```bash
export GCPU_ROOT=/path/to/GCPU
```

Add this to your shell profile (`~/.bashrc`, `~/.zshrc`, etc.) to make it persistent.

### 2. Install the bundle

```bash
cd $GCPU_ROOT/gcpu-sandbox-bundle
dsh plugin --profile web add .
```

Or if published to npm:

```bash
dsh plugin --profile web add gcpu-sandbox-bundle
```

### 3. Restart DSH

Restart the DSH host to load the new configuration:

```bash
dsh web
```

## Configuration

The bundle configures the MCP client to launch the GCPU server:

```yaml
serverName: gcpu
transport: stdio
command: python3
args:
  - '${GCPU_ROOT}/sandbox/py/gcpu_mcp_server.py'
  - '--local-gpu'
  - '0'
cwd: '${GCPU_ROOT}'
```

The `${GCPU_ROOT}` variable is resolved from your environment at runtime.

## Usage

After installation, tools appear in the model's tool list as `mcp__gcpu__<tool>`. Example:

```
User: Create a GPU sandbox and run some git commands
Assistant: [calls mcp__gcpu__sandbox_create]
Assistant: [calls mcp__gcpu__sandbox_exec with git commands]
```

## Performance

Tested on RTX 5070 Ti (Blackwell, sm_120):

- **First exec:** 236 µs GPU, 50.7 ms wall (includes startup)
- **Forked exec:** 227 µs GPU, **0.404 ms wall** (125× faster)
- **Git workflow:** 2,077 µs GPU, 2.26 ms wall
- **File I/O:** <1 ms (pure memory operations)

## Limitations

- **Workspace path:** All file operations must use `/workspace/` prefix
- **Native GPU Python3:** Prebuilt cubin may not support all GPU architectures. Check `sandbox_attestation` for `gpu_python3` status.
- **Multi-threaded builds:** Native builds (`cargo`, `npm`) still belong on CPU hosts

## Troubleshooting

### GPU not accessible

Check that your GPU is visible:

```bash
nvidia-smi
```

If this fails, verify your NVIDIA driver is installed and the GPU is properly configured.

### Sandbox creation fails

Verify the sandbox library is built for your GPU architecture:

```bash
ls -lh $GCPU_ROOT/sandbox/csrc/libsbx_sandbox_gpu.so
```

Rebuild if necessary:

```bash
cd $GCPU_ROOT/sandbox/csrc
make clean && make
```

### MCP tools not appearing

Check DSH logs for MCP connection errors:

```bash
tail -f ~/.dsh/logs/*.log
```

Verify the MCP client package is installed:

```bash
ls ~/.dsh/profiles/node_modules/@deepseek-ai/dsh-mcp-client
```

### GCPU_ROOT not set

If you see errors about `GCPU_ROOT`, set the environment variable:

```bash
export GCPU_ROOT=/path/to/your/GCPU/repository
```

Then restart DSH.

## References

- GCPU Repository: https://github.com/Generated-Computers/GCPU
- DSH MCP Client Docs: `~/.dsh/profiles/node_modules/@deepseek-ai/dsh-mcp-client/README.md`

## License

See GCPU repository for license information.