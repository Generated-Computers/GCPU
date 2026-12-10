<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>An operating system that runs on the GPU.</b><br>
  GCPU turns a GPU into a standalone computer for AI agents. The model, the scheduler, the agents, their
  file systems, their shell, git and Python all run inside one resident CUDA graph. After boot, the host
  CPU only watches.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#limits"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#what-runs-on-the-gpu"><b>What runs on the GPU</b></a> ·
  <a href="bench/agentic/REPORT.md"><b>Benchmark</b></a> ·
  <a href="#the-console"><b>Console</b></a> ·
  <a href="docs/RUNNING.md"><b>Documentation</b></a>
</p>

> **New: GPU-only mode.** `AGENTD_GPU_ONLY=1` (`run_gcpu.py --gpu-only`) switches the host jail off. A tool call
> runs on the GPU or gets the answer `not available on this GPU system: <program>`. It never falls back to the
> CPU. On our 100 test-verified coding tasks, GPU-only GCPU passed 64/100 in its first run, against 66.0/100
> (mean of 3) with the jail and 66.3/100 for vLLM with a host agent loop (same model, same agent). 95% of tool calls ran on the GPU; the
> other 5% were answered `not available`, and none ran on the CPU.

> **New: Python on the GPU.** `python3` is real, unmodified CPython 3.12, with its standard library and sqlite3.
> It runs in `rvvm`, our RISC-V virtual machine, inside the agent runtime on the GPU. Each call starts from a
> snapshot of a warmed-up interpreter. Its outputs match a native CPython 3.12 on 68 of 74 test commands from
> the benchmark repos (the rest are temp-file names, timing, ctypes and subprocesses). A `unittest` run that
> needs 12 M guest instructions takes 3.5 s on one A100 thread. A single GPU thread is a slow computer; we
> measured why, and halved the time (see [vm/README.md](vm/README.md)).

> **New: the GPU shell grew up.** The bash subset now has the whole language (functions, arrays, `[[ ]]`,
> arithmetic, here-docs, traps), plus `awk`, `jq`, `sed`, `od`/`xxd`, `md5sum`/`sha256sum` and `make`.
> 218 of the 241 non-Python commands that agents used to send to the host jail now run on the GPU, byte for
> byte the same as bash and GNU tools (make: 57/57 against GNU make 4.2).

> **Experimental: git and a C compiler on the GPU.** `git` is a native GPU implementation that writes real git
> repositories (`git fsck --strict` is clean). It matches git 2.50 on 129 of 131 differential cases; the other
> two are the intended refusal of `git clone` (no network). `cc`/`gcc` is TinyCC, running in a 64-bit RISC-V
> VM on the GPU: hello world compiles in 0.9 s, and the programs it builds run on the GPU too.

## Why

The goal is a bare-metal OS for GPUs: the GPU is the computer, and the host is a peripheral. After boot the host
process is frozen (SIGSTOP); over whole agent runs it used about 0.03 s of CPU. Today a discrete GPU still needs its
host for the driver, PCIe, power and boot. Everything else is moving onto the GPU, and in GPU-only mode a capability
the GPU does not have yet is switched off rather than run on the CPU:

- **On the GPU now:** the model, the scheduler, KV memory, agents and subagents, their file systems, the shell and
  its tools, `make`, `python3`, and (experimental) `git` and `cc`.
- **Off in GPU-only mode:** the network (`git clone`, `pip install`, `curl`) and programs the GPU does not have yet.
  Without GPU-only mode they run in a locked-down host jail.
- **Isolation:** agent code runs only inside GPU interpreters and virtual machines (the shell, rvvm), never as
  native GPU code. There is no MIG or confidential computing yet.

## What runs on the GPU

| OS concept | In GCPU | Where |
|---|---|---|
| Kernel / scheduler | One resident CUDA graph: sample, schedule, model step; admission, priorities, preemption, MTP speculation | `core/csrc/engine.cu` |
| Memory | Paged KV pool, prefix cache with recurrent-state checkpoints (the prompt cache for hybrid models) | `core/csrc/engine.cu` |
| Processes | Agents: requests that park on a tool call with their KV kept on the GPU and resume later; subagents | `sandbox/csrc/agentd.cu` |
| Process supervisor | agentd: a node of the same graph; one dispatcher block plus worker blocks that run agents in parallel | `sandbox/csrc/agentd.cu` |
| System calls | Tool calls, parsed from the model's token ids, so text cannot forge one | `sandbox/csrc/sbx_agent.h` |
| Capabilities | Per-agent policy (GPU, jail, network, host files, devices) with budgets and user approvals | `sandbox/csrc/sbx_agent.h`, `sandbox/py/policy.py` |
| File system | A VRAM file system per agent: `/workspace`, private `/tmp`, read-only `/skills`, garbage collection | `sandbox/csrc/sbx_vfs.h` |
| Userland | opencode tools; bash (the language, ~45 coreutils, awk, jq, sed, make), exact against bash and GNU tools; a PowerShell subset; regex; BPE tokenizer | `sandbox/csrc/sbx_*.h` |
| Programs | `python3`: CPython 3.12 in rvvm, a RISC-V VM on the GPU (`pyvm`). Experimental: `git` (native, real repositories) and `cc` (TinyCC in a 64-bit RISC-V VM, `cvm`) | `vm/`, `sandbox/csrc/pyvm.cu`, `sbx_git*.h`, `cvm.cu` |
| Devices | Client lanes in shared memory or registered with an RDMA NIC; an OpenAI-compatible HTTP front end | `core/csrc/abi.h`, `sandbox/py/frontend/` |
| Console | A live 160x50 text console (terminal, browser, text for agents, framebuffer PNG) | `sandbox/py/console/` |
| The host, as a peripheral | Off in GPU-only mode. Otherwise: other programs and network in a bubblewrap jail with a seccomp allow-list, rlimits, a disk quota and an egress allow-list | `sandbox/py/jail.py`, `sandbox/py/agentd_host.py` |

## Quick start

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for the environment and the model, and [docs/RUNNING.md](docs/RUNNING.md) for a step-by-step walkthrough. In short:

```
make && make tokenizer MODEL=~/qwen4-fp8-view
python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8
python sandbox/py/gcpu_console.py                    # the console (or http://127.0.0.1:8811/console)
```

Then:
- **The model:** `POST /v1/chat/completions` (OpenAI-compatible; tools become `tool_calls`).
- **An agent on the GPU:** `POST /v1/agent/tasks {"prompt": "...", "repo": "<path or git URL>"}`, then
  `GET /v1/agent/tasks/<id>/diff` for the changes as a `git diff`.
- **From the console:** `gcpu_console.py --cmd "submit --repo ~/proj fix the failing test"`. Agents can drive the
  system through the console's text commands.

## The console

![GCPU console: live agent log](docs/img/console_log.png)

The console shows everything the system does, in a 1280x800 text screen: agent turns and tool calls, GPU, memory,
inference and agent runtime. People use it in a terminal or a browser; agents use the same commands as text
(`gcpu_console.py --cmd ...`, `POST /console/cmd`). See [sandbox/py/console/README.md](sandbox/py/console/README.md).

## Measured (A100-SXM4-80GB, Qwen4-35B-A3B FP8, one GPU)

- **GPU-only.** With the host jail off, GCPU passed 64/100 tasks (first run), with 95% of tool calls on the GPU and 0 on the CPU.
- **Python on the GPU.** CPython 3.12 matches native CPython on 68/74 test commands from the benchmark repos; a 12 M-instruction `unittest` call takes 3.5 s on one A100 thread.
- **Correctness.** On 100 test-verified coding tasks (`bench/agentic`), GCPU passed 66.0/100 on average against 66.3/100 for vLLM with a host agent loop, on the same model and agent code. The difference is not significant. GCPU used 3.6 s of host CPU per task against 12.2 s.
- **Agents.** 64 concurrent agents finished 64/64 tasks in 915 s; 128 agents finished 128/128. 55-72% of tool calls ran entirely on the GPU.
- **Prompt cache.** Time to first token on a 1.3k-token agent prompt went from 0.19 s to 0.055 s. With 64-token KV pages the same memory holds 4x the context.
- **Exactness.**
  - The tokenizer matches Hugging Face on 320k texts.
  - The GPU shell matches bash on 501/501 cases, and the GPU build matches the host build on 1,089/1,089 commands.
  - The agent core matches the model's chat template on 1,070/1,070 turns.
- **Security.**
  - 72 red-team attacks, 0 escapes.
  - Fuzzing (36.6 M executions) found and fixed 36 bugs in the GPU userland.
  - Tenant isolation: request ownership per lane, record validation, private regions.

Details and methods: [core/README.md](core/README.md), [sandbox/README.md](sandbox/README.md),
[sandbox/results/security_report.md](sandbox/results/security_report.md), [docs/SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md).

## Limits

- **Scope of testing.** One model family end to end (Qwen4-35B-A3B through vLLM 0.32; the older `vllm` adapter serves Qwen3 and Llama). Tested on A100 only.
- **Determinism.** Greedy decoding is not reproducible run to run on this model, as with vLLM itself.
- **The HTTP front end has no authentication.** It binds 127.0.0.1. Put an authenticating proxy in front before exposing it.
- **Confidential computing.** Not supported yet: the lanes are zero-copy host memory. See the deployment guide.
- **Experimental.** `git` (129/131 against git 2.50; no network) and `cc` (TinyCC; not yet differentially tested on the GPU). `python3` is slow next to a CPU (seconds per call): one GPU thread runs 3-6 M guest instructions/s.
- **Guest images.** `python3` needs a zygote snapshot and `cc` a toolchain image, built by `vm/guests/python/build.sh` and `vm/guests/cc/build.sh` (they download CPython, musl, SQLite, TinyCC and zig). Without them those commands answer `not available on this GPU system`.
- **Not included.** Model weights, tokenizer tables (built by `make tokenizer`) and agent traces. The trace-based tests take a `--traces` file built with `sandbox/py/traces.py`.

## Layout

- `core/`: the kernel. Resident engine, client lanes, RDMA, vLLM adapters, boot.
- `sandbox/`: the agent layer. agentd, GPU userland, policy, jail, front ends (`py/frontend`), console (`py/console`).
- `vm/`: rvvm, the RISC-V virtual machine (RV32IMA and RV64 for the C toolchain) with a Linux system-call layer: CPU, GPU-interpreter and JIT tiers.
- `bench/agentic/`: the correctness benchmark: 100 tasks with hidden graders, both harnesses, the report.
- `docs/`: setup ([QWEN4_SETUP.md](docs/QWEN4_SETUP.md)), running ([RUNNING.md](docs/RUNNING.md)), security deployment.
- `scripts/`: model view, CPU tests.

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
