# Zero-Plaintext GPU Data Boundary & Multi-Tenant Architecture

Conventional AI agent stacks stream sensitive prompts, customer files, SQL queries, and tool outputs across an untrusted chain: **HTTP → host CPU serving loop → host agent orchestrator → Docker/Firecracker/third-party sandbox → host disk → host CPU**.

GCPU collapses the inference control plane and the agent's computer into GPU HBM so **plaintext prompts, generated tokens, workspace files, shell commands, SQLite databases, and Python 3.12 code never have to touch host CPU RAM or a third-party sandbox**.

```text
  Client (Bank / Hospital / Tenant)
    │  Ephemeral X25519 + HKDF-SHA256 + ChaCha20-Poly1305 (RFC 7748 / RFC 8439)
    │  ONLY ciphertext + 16-byte Poly1305 tag crosses network & host RAM
    ▼
  Host CPU / HTTP Front End  ──  0 plaintext bytes, 0 cudaHostRegisterMapped pointers
    │  Explicit cudaMemcpyAsync DMA only (H100 / H200 / B200 CC-compliant)
    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  GPU HBM ENCLAVE                                                             │
│                                                                              │
│  1. Core LLM Engine (`GCPU_CC_EXPLICIT=1`, `core/csrc/engine.cu`)            │
│     • Decrypts prompt tokens in HBM -> resident CUDA graph -> seals tokens   │
│     • Per-lane KV prefix isolation (`GCPU_TENANT_ISOLATION=1`)               │
│                                                                              │
│  2. Anti-Injection Tool & Policy Layer (`sbx_agent.h`, `agentd.cu`)          │
│     • Tool calls parsed from model token IDs (`allow_special=false`)         │
│     • Output text cannot forge a tool call (72/72 red-team attacks blocked)  │
│                                                                              │
│  3. GPU Sandbox & Native Python 3.12 (`libsbx_sandbox_gpu.so`, `npyvm-mps`)  │
│     • Per-session VRAM VFS + O(1) CoW forks + bash/awk/jq/git/sqlite3/python │
│     • Hardware MMU memory separation for GPU Python via CUDA MPS (`npyvm-mps`)│
│     • Plaintext scratch zeroed after every op; keys wiped on session destroy │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Verified Security & Isolation Controls

| Control | Implementation | Live Verification (NVIDIA A100) |
|---|---|---|
| **Zero host zero-copy pointers** | `GCPU_CC_EXPLICIT=1` in [core/csrc/engine.cu](../core/csrc/engine.cu) + [sandbox/csrc/sbx_sandbox_gpu.cu](../sandbox/csrc/sbx_sandbox_gpu.cu) | `gcpu_engine_shm == nullptr`; explicit `cudaMemcpyAsync` DMA only (`test_cc_explicit_lane.cu` **5/5 PASS**) |
| **End-to-end HBM AEAD crypto** | Table-free X25519 (RFC 7748) + HKDF-SHA256 + ChaCha20-Poly1305 (RFC 8439) inside GPU kernels | Official RFC 8439 / RFC 7748 GPU self-test **PASS**; 1-bit tamper rejected (`-13` / `HTTP 403`); replay rejected (`-2` / `HTTP 400`) |
| **Prompt-injection & jail safety** | Token-ID tool parsing (`allow_special=false`), GPU capability policy, seccomp allow-list host jail | **72/72** red-team attacks blocked (**0 escapes**); **36.6 M** fuzz runs (**36 bugs fixed**, [security_report.md](../sandbox/results/security_report.md)) |
| **Multi-tenant API & KV isolation** | Constant-time Bearer auth + per-tenant quotas ([auth.py](../sandbox/py/frontend/auth.py)), per-lane KV prefix cache (`GCPU_TENANT_ISOLATION=1`), `/v1/metrics` Prometheus metering | Unauth `401`, cross-tenant read/exec/fork/delete `404`, quota breach `429` (`examples/04_multitenant_cloud_node.py` **PASS**) |
| **Memory isolation for GPU Python** | Isolated CUDA MPS sidecar (`npyvm-mps`, 4% SMs) + hardware MMU separation | **7/7 PASS** in `0.74 s`, **54×** lower stack VRAM (`13.6 GiB → 252–504 MiB`, `test_npyvm_mps.py`) |
| **CC hardware posture reporting** | NVML `nvmlSystemGetConfComputeState` + `nvidia-smi` via `GET /v1/cc/attestation` ([cc_attest.py](../sandbox/py/cc_attest.py)) | Reports exact GPU model, driver, MIG mode, `explicit_copy_dma`, and GPU AEAD self-test status |

---

## Performance Cost of Full HBM Encryption

Measured live on NVIDIA A100-SXM4-80GB ([docs/SANDBOX_BENCHMARK.md](SANDBOX_BENCHMARK.md)):
- **1,000 isolated agent tool turns:** **0.72 s** plain vs. **0.78 s** end-to-end encrypted (`X25519 + ChaCha20-Poly1305`) — **58 µs/turn** crypto overhead, still **120.8× faster** than unencrypted Linux `bwrap` (**93.96 s**).
- **100 isolated Python 3.12 + SQLite enclaves (full create → X25519 → sealed put → compute → sealed read → wipe):** **12.77 s** (`127.7 ms/job`, 1 GPU slot, **0 B host plaintext**) — matching unencrypted Linux `bwrap` (**12.03 s**).

---

## Honest Scope & Production Deployment Guidance

- **Multi-tenant hardware boundary:** Software isolation inside one CUDA context protects against API/path/tool-call leakage, while **one physical GPU or one MIG instance (`nvidia-smi mig`) remains the hardware fault and memory boundary** between mutually untrusted tenants. See [docs/SECURITY_DEPLOYMENT.md](SECURITY_DEPLOYMENT.md) for MIG sizing and Linux UID/cgroup isolation.
- **Hardware Confidential Computing (H100 / H200 / B200):** Explicit-copy DMA and in-GPU X25519/ChaCha20-Poly1305 are live-verified on A100 (`sm_80`). Because A100 has no hardware CC mode, running inside an H100/H200/B200 Confidential VM (SEV-SNP/TDX) and verifying NVIDIA's signed remote attestation token before releasing model weights or client keys is the final step for hardware-attested deployments.

## Runnable Proofs

```bash
# Zero-plaintext financial audit enclave (sealed Python 3.12 + SQLite, live 403 tamper & 400 replay proof)
python3 examples/03_confidential_enclave_agent.py --gpu 0

# 8-tenant cloud node (401/404/429 enforcement + /v1/metrics & Prometheus billing telemetry)
python3 examples/04_multitenant_cloud_node.py --gpu 0

# Core LLM resident CUDA graph in GCPU_CC_EXPLICIT=1 mode (zero cudaHostRegisterMapped)
make test-core-cc GPU=0
```
