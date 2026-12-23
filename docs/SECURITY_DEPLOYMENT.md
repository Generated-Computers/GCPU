# Deploying GCPU securely: tenants, MIG, confidential computing, and what the host is still trusted for

GCPU runs inference and agents on the GPU. Its threat model is **protect the host from the agents**: the model, its
tool calls and the content tools return are untrusted. This guide covers what changes when several *tenants*
(users, customers, trust levels) share hardware. It also says plainly what GCPU does not protect against today.

Facts checked on this machine are marked as such. Both the **LLM inference engine CC explicit-DMA encrypted lanes**
(`core/csrc/engine.cu`, `GCPU_CC_EXPLICIT=1`, zero `cudaHostRegisterMapped`) and the **standalone GPU sandbox &
end-to-end encrypted GPU enclave** (`libsbx_sandbox_gpu.so`, explicit `cudaMemcpyAsync` DMA + in-GPU X25519 /
HKDF-SHA256 / ChaCha20-Poly1305 + GPU Python 3.12) plus multi-tenant Bearer API key authentication (`auth.py`) were
implemented and live-verified on this machine's A100 GPUs. Hardware MIG and NVIDIA Confidential Computing (CC) hardware
mode come from NVIDIA's documentation and have **not** been tested on hardware with GCPU yet (this machine has A100s
with MIG disabled, and A100s have no hardware CC mode).

## 1. The isolation GCPU has today, and its limits

What GCPU isolates in software, inside one GPU and one CUDA context:

| Layer | What it isolates | What it is made of |
|---|---|---|
| VRAM file system (`sbx_vfs.h`) | An agent names only its own workspace, `/tmp` and read-only `/skills`. It cannot name another agent's files or any host file. | Per-agent tables, plus lexical path normalisation |
| Tool-call parsing from token ids (`sbx_agent.h`) | Text cannot forge a tool call or a control token. | Special-token ids; the tokenizer never produces special ids from text |
| Capability policy | Which calls may leave the GPU (jail, network, host files, devices), with budgets | Checks in the GPU code |
| Host jail (`py/jail.py`) | Real processes run under bwrap namespaces, the seccomp allow-list (now the default), rlimits and a tmpfs quota. | The Linux kernel |
| Egress proxy | Domain allow-list; refuses private, loopback and metadata addresses | A host process |

**Limits.** These limits decide how GCPU should be deployed:

- **All agents on a GPU share one CUDA context with the engine.**
  - Agents are separated only by the correctness of the GPU userland code: the shell, PowerShell, regex, glob and tokenizer.
  - Nothing in hardware separates them.
  - Fuzzing found memory-safety bugs in exactly that code (`sandbox/results/security_report.md`). Examples: arena overflows in `sed s///g` and in PowerShell variable expansion, and an out-of-bounds read in `Select-Object -Skip -5`.
  - In a shared context, a bug like these lets one agent read or corrupt another agent's workspace, KV cache or results.
- **A GPU fault is a context-wide denial of service.**
  - An illegal address or a stack overflow poisons the whole CUDA context: every agent and the engine on that GPU stop. MPS
    does not change that: it isolates memory, but a fault in the python3 process ends the engine's process too.
  - Before the fixes, a single bash call such as `mkdir -p a/a/.../a && tree` (more than about 16 levels) or `grep -E '((((((...a))))))'` did this.
  - The fixes bound every recursion the fuzzer found, but the risk class remains.
  - GPU python3 has memory protection of its own (2026-12-17; `vm/native/sandbox_pass.cpp`). Every memory access, indirect call
    and stack frame of the compiled interpreter stays inside that process's memory. A program that breaks CPython, for example
    with damaged bytecode, ends with "Segmentation fault" and nothing else on the GPU notices. Every process starts from a clean
    copy of that memory. Tests: `sandbox/tests/agentd_crash.py` and the fuzzers `vm/native/npy_fuzz.py` and
    `vm/tests/fuzz_syscalls.cpp`.
  - That protection covers python3. The GPU's own shell and tools are separate code, where the first point above applies.
  - `gcpu_serve.py` restarts itself after a fault (about two minutes with a 35B model). That limits the damage; it does not stop a
    tenant from doing it again. Tenants who do not trust each other need separate GPUs or MIG slices.
- **Time is shared.**
  - One GPU thread runs one tool call.
  - The step budgets added tonight (regex, glob, brace scanning) bound each call to a few seconds of GPU time.
  - Every tool call has a wall-clock limit that the GPU enforces (`AGENTD_CALL_DEADLINE_S`, default 300 s), and cancelling a
    task stops its running tool. One tool call occupies one worker until then.

**Rule:** treat one GPU context as **one trust domain**.
- Agents that act for the same principal (one user, one task tree) may share it.
- Agents of different tenants must not.

## 2. One tenant per GPU (the default deployment)

This is the simplest strong option. It works on any GPU.

1. **One boot process per GPU.** Each tenant gets its own Linux service user, for example `gcpu-t1`.
   - Expose only that tenant's GPU to its boot process with the container runtime's device list (nvidia-container-toolkit) or the device cgroup.
   - `CUDA_VISIBLE_DEVICES` alone is a convenience, not a security boundary: a process that can open `/dev/nvidia*` can use every GPU.
2. **Lanes are host shared memory, so restrict them per tenant.**
   - The engine creates its region with mode `0600` (checked in `core/csrc/engine.cu`).
   - Keep it that way and run each tenant's boot process, jail worker and clients under that tenant's uid.
   - Use a distinct `--shm` name per tenant.
   - Do not run two tenants' processes under the same uid: `/dev/shm` permissions are the only thing protecting the rings.
3. **RDMA lanes.**
   - Memory registered with the NIC is reachable by whoever holds the queue pair.
   - Use one protection domain and one set of queue pairs per tenant, and do not share NIC virtual functions between tenants.
4. **One jail worker per tenant, under the tenant's uid.**
   - It runs bwrap in unprivileged user namespaces and needs `kernel.unprivileged_userns_clone=1`.
   - On Ubuntu 23.10 and later, AppArmor also restricts them (`kernel.apparmor_restrict_unprivileged_userns=1`): bwrap
     ships a profile that allows it, but the jail's outer stage runs `unshare --user`, which has none. There the jail
     runs on bwrap alone (`jail.jail_mode()` is `bwrap`; `GCPU_JAIL_MODE=outer|bwrap` overrides the probe): bwrap mounts
     the workspace tmpfs with the byte limit, and the snapshot is unpacked and the changes packed inside the jail and
     sent back through a pipe the command does not inherit. Two things are weaker than the outer stage: bwrap sets no
     inode limit on that tmpfs (a snapshot over the limit is still refused, but a command can create files until the
     byte limit or its time runs out), and a process the command left running could write into the result stream (it
     can only report changes it could have made to its own workspace, at most the byte limit plus 64 MiB). For the
     full outer stage, allow user namespaces for `/usr/bin/unshare` with a profile (an `unshare` profile with the
     `userns,` rule in `/etc/apparmor.d/`) rather than setting that sysctl to 0 for every program.
     `sh scripts/test_cpu.sh` runs one jail call first and says which mode it uses.
   - Put the worker in a cgroup with CPU, memory and pids limits. RLIMIT_NPROC counts per uid, which is another reason for one uid per tenant.
   - Give each tenant its own egress proxy and allow-list.
5. **Seccomp.**
   - Keep the default `Jail(seccomp="allow")` profile.
   - Measured: 72 red-team attacks, 0 escapes, the same outcomes as the denylist. 543 of 545 recorded jail commands are identical; the other 2 print a random UUID.
   - Use `seccomp="deny"` only as a temporary fallback if a tool breaks. Then add the syscall it needs to `ALLOW_EXTRA` and rerun `tests/seccomp_compat.py` and the red team.
6. **Freeze and restrict the boot process.**
   - GCPU SIGSTOPs the boot process after boot.
   - Also set `kernel.yama.ptrace_scope` ≥ 1 (it is 1 on this machine), so other processes of the same uid cannot attach to it and rewrite device memory through the driver.
7. **Rebuild agentd with the fixed userland headers.** It compiles `sbx_*.h` into the kernel (see the report).
   - Keep `AGENTD_STACK` at 7168 or more. The recursion limits were validated to fit a 6144-byte stack in `sh_gpu_test` (compute-sanitizer, fuzz corpus), which is 1 KiB below agentd's 7168.
     On Blackwell (sm_100 and newer) agentd's static chain is larger (5008 B on sm_103), and its guard budgets 5120 B
     for it (`SBX_AGD_CHAIN`); check a build for a new GPU with `make stack-check ARCH=... LOG=...`.
8. **Bound the model's output per turn** (`max_new`). Command size bounds how much work a single tool call can request.

Several GPUs per tenant (tensor parallelism) are fine as long as no GPU is shared with another tenant.

## 3. MIG on A100 / H100 (and H200, B200): one trust domain per slice

Multi-Instance GPU splits one physical GPU into up to 7 *GPU instances*. Each instance has:
- its own streaming multiprocessors;
- its own L2 cache slices, memory controllers and DRAM range;
- its own copy engines.

Each instance appears to CUDA as a separate device (`CUDA_VISIBLE_DEVICES=MIG-<uuid>`).

**What MIG isolates** (per NVIDIA's MIG user guide):
- **Memory.** One instance's kernels cannot address another instance's DRAM. Each instance has its own address spaces, and its memory range is enforced in hardware.
- **Compute and bandwidth.**
  - Each instance has dedicated SMs and its own L2 and DRAM bandwidth.
  - One tenant's resident GCPU kernels (the engine loop and agentd occupy SMs permanently) cannot starve another tenant.
  - This makes MIG the only practical way to share a GPU with GCPU's persistent kernels. Time-sliced contexts would make the resident kernels of two tenants fight over SMs.
- **Faults.**
  - Most errors (illegal address, MMU faults, many Xids) are contained to the instance.
  - A GCPU agent that crashes its context, as the pre-fix stack overflows did, takes down only its own slice.

**What MIG does not isolate:**
- **The host side.** The kernel driver, the PCIe link, power and thermal limits, and the GPU's firmware are shared.
  - Host root can read and write every instance's memory.
  - Some fatal errors (for example uncorrectable ECC in shared structures, NVLink errors, or a hung GPU) require a full GPU reset, which takes down every instance.
- **Peer-to-peer and NVLink between instances.**
  - Not supported, so GCPU tensor parallelism cannot span MIG slices.
  - A tenant that needs TP=2 needs whole GPUs.
- **Side channels through shared resources.** Partitioning removes the obvious ones (the L2 is partitioned), but MIG is not documented as side-channel-free across slices. Do not put a tenant with secrets next to an adversarial one and assume MIG alone stops timing attacks.
- **Device-file access.**
  - A process that can open the parent GPU's device and the MIG capability files can use any instance.
  - Expose to each tenant only its own `/dev/nvidia-caps/nvidia-cap*` and GPU device, with the container runtime. Do not give tenants access to the whole `/dev/nvidia*`.
- **Configuration.** Creating or destroying instances (`nvidia-smi mig ...`) is a root action, and it resets the affected instances. Plan the layout before boot.

**Sizing for GCPU's model.** Qwen4-35B-A3B FP8 needs about 35 GB of weights plus KV cache.
- On an A100 80 GB or H100 80 GB, a useful slice is effectively `7g.80gb` (the whole GPU) or, tightly, `4g.40gb`. MIG gives little multi-tenancy for this model on 80 GB parts.
- On H200 (141 GB) and B200 (about 180 GB), 2 to 4 slices per GPU become realistic.
- `nvidia-smi mig -lgip` lists the profiles of a given GPU.

**Deployment per slice:**
- one boot process per MIG instance, with `CUDA_VISIBLE_DEVICES=MIG-<uuid>`;
- one tenant uid per instance, plus everything in section 2;
- `--gpu-mem` sized to the slice.

## 4. Confidential computing on H100 / H200 / B200

**What CC mode provides** (per NVIDIA's CC documentation):
- The GPU runs as part of a confidential VM: an AMD SEV-SNP or Intel TDX guest, with the GPU passed through.
- GPU memory is protected from the host and the hypervisor.
- All CPU↔GPU transfers go through encrypted, authenticated bounce buffers (AES-GCM), keyed per session.
- The GPU produces a signed **attestation report** of its identity, firmware and mode. A verifier checks it (NVIDIA's remote attestation service or a local verifier) before secrets or weights are released to the VM.

**What CC changes for GCPU:**
- The **hypervisor and host OS become untrusted**, which removes "host root can read GPU memory".
  - The trusted computing base becomes the CVM's kernel and userland (including GCPU's boot process and jail), the GPU firmware, and NVIDIA's and the CPU vendor's attestation keys.
- **Explicit-copy DMA & in-GPU AEAD across BOTH `core` inference lanes and the GPU sandbox (implemented & A100-verified).**
  - **Inference engine (`core/csrc/engine.cu`, `GCPU_CC_EXPLICIT=1`):** Allocates `GcpuCtrl`, `req_ring`, and `tok_ring` directly in pure GPU HBM via `cudaMalloc` (**zero `cudaHostRegisterMapped` zero-copy host pointers**). Dedicated `gcpu_cc_{selftest,handshake,submit_sealed,poll_sealed,stop}` endpoints run over an independent non-blocking stream (`cc_stream`) using **explicit `cudaMemcpyAsync` DMA only** and terminate **X25519 (RFC 7748) + HKDF-SHA256 + ChaCha20-Poly1305 (RFC 8439)** inside GPU HBM, stamping ring checksums in HBM and wiping plaintext scratch immediately. Live-verified on A100 with a resident CUDA graph (`core/tests/test_cc_explicit_lane.cu`, **5/5 PASS**: `gcpu_engine_shm == nullptr`, RFC 8439 self-test PASS, exact 8/8 sealed tokens, 1-bit tamper rejected with `-13`, replay rejected with `-2`, and sealed multi-turn `PARK`/`RESUME`).
  - **GPU sandbox & enclave (`sandbox/csrc/libsbx_sandbox_gpu.so`, `gcpu_sandbox_serve.py`):** Uses **explicit `cudaMemcpyAsync` DMA exclusively** and terminates X25519 + HKDF-SHA256 + ChaCha20-Poly1305 inside GPU HBM for sealed file uploads (`cc/put_sealed`), shell / GPU Python 3.12 / SQLite commands (`cc/exec_sealed`), and file reads (`cc/read_sealed`), verified live on A100 (`test_sandbox_cc.py` 5/5 PASS, `test_sdk_mcp_python.py` 4/4 PASS).
  - `/v1/cc/attestation` (`sandbox/py/cc_attest.py`) queries NVML (`nvmlSystemGetConfComputeState`) and `nvidia-smi` for hardware CC posture and reports honest `cc_mode` status alongside the GPU crypto self-test.
  - **What remains for hardware-attested CC:** Validating the explicit-DMA path inside an actual H100/H200/B200 Confidential VM (SEV-SNP/TDX) and verifying NVIDIA signed remote attestation reports before releasing weights or client keys.
- **RDMA lanes.** GPUDirect RDMA, with the NIC writing straight into GPU memory, is not available in CC mode on H100 according to NVIDIA's current documentation. Client traffic has to come through the CVM.
- **The jail still runs on the CPU, inside the CVM.**
  - It protects the CVM from the agents, as today.
  - CC does nothing for jail escapes: a jailed process that escapes owns the CVM, and with it the tenant's GPU.
- **Multi-GPU.**
  - H100 CC supports a single GPU per CVM, or multi-GPU with "protected PCIe" on HGX systems.
  - TP across GPUs inside one CVM needs that mode. Check the driver release notes.
- **Performance.** Encrypted bounce buffers cost PCIe bandwidth and CPU time. GCPU keeps per-token host traffic low (rings, no host work per token), so the impact should be small, but it has not been measured.

**Combining CC with MIG.**
- Hopper supports MIG inside CC only in specific modes.
- Treat "one CVM per tenant per GPU" as the supported layout, and check the current driver documentation before relying on CC+MIG.

## 5. What the host must still be trusted for

Without CC, the host (kernel, root and the GCPU operator) can do everything below. With CC, the CVM's kernel and
root take this role, and the hypervisor drops out.

1. **The NVIDIA driver and the Linux kernel.** They own the CUDA context, the GPU MMU page tables and the IOMMU.
2. **Boot integrity.**
   - The boot process loads the weights, the tokenizer tables (`data/qwen4.sbxt`), the policy profiles and the agentd image.
   - Tampered tables could, for example, let text map to special token ids and defeat the anti-injection layer. Today the tables are checked only for format.
   - Recommendation: pin hashes of weights and tables and check them at boot. In CC mode, include them in the attested measurement.
3. **Reading and writing device memory and lanes.** Host root can read every agent's workspace and KV, rewrite a policy in device memory, or inject tokens into a lane. A frozen (SIGSTOPped) boot process can be resumed and ptraced by root.
4. **The jail.**
   - Everything about real processes depends on the kernel's namespaces, seccomp, rlimits and tmpfs quota, plus bwrap.
   - The jail needs unprivileged user namespaces, which widens the host kernel's attack surface. The allow-list reduces the syscalls reachable from inside, but the host must be patched.
   - The jail worker itself (Python) parses jail output (tar, file lists). It drops `..` and absolute paths, and the GPU side re-normalises every path.
5. **The egress proxy.** It sees all allowed network traffic, enforces the allow-list and resolves DNS.
6. **Time, entropy and scheduling.**
   - GCPU has no trusted time on the GPU.
   - Budgets are counted in steps, not seconds, so a slower GPU means longer bounded calls.
7. **Availability.** The host can stop, reset or starve the GPU at any time. No configuration protects against a malicious operator's denial of service.

## 6. Checklist

- [ ] One tenant per GPU or per MIG instance. Never mix tenants in one CUDA context.
- [ ] Per-tenant uid, `0600` shm lanes, a per-tenant jail worker in a cgroup, a per-tenant egress allow-list.
- [ ] Device exposure limited to the tenant's GPU or MIG instance (container runtime or device cgroup).
- [ ] agentd rebuilt with tonight's header fixes; `AGENTD_STACK` ≥ 7168.
- [ ] Jail on the default seccomp allow-list. Rerun `tests/seccomp_compat.py` and `run_redteam.sh` after toolchain upgrades.
- [ ] `kernel.yama.ptrace_scope` ≥ 1; host kernel patched (user namespaces are exposed to the jail).
- [ ] Hashes of weights, tokenizer tables and policies pinned at boot.
- [x] Multi-tenant API key auth (`--api-keys` / `GCPU_API_KEYS`, constant-time `hmac.compare_digest`, per-tenant session/task ownership & quotas) enforced at HTTP front end (`sandbox/py/frontend/auth.py`).
- [x] Explicit-copy `cudaMemcpyAsync` DMA + in-GPU X25519/HKDF-SHA256/ChaCha20-Poly1305 encrypted lanes implemented and verified for BOTH `core/csrc/engine.cu` (`GCPU_CC_EXPLICIT=1`, `core/tests/test_cc_explicit_lane.cu`) and the GPU sandbox (`libsbx_sandbox_gpu.so`, `sandbox/tests/test_sandbox_cc.py`, `sandbox/tests/test_sdk_mcp_python.py`).
- [ ] For hardware-attested H100/H200/B200 CC: run inside a CVM with NVIDIA CC mode enabled and verify signed NVIDIA remote attestation reports before releasing keys or weights.
- [ ] `max_new` bounded per turn, which bounds the size of a single command.
