<p align="center">
  <img src="docs/assets/logo.png#gh-light-mode-only" alt="Generated Computers" width="80%">
  <img src="docs/assets/logo-dark.png#gh-dark-mode-only" alt="Generated Computers" width="80%">
</p>

<h1 align="center">GCPU</h1>

<p align="center">
  <b>An operating system that runs on the GPU.</b><br>
  GCPU turns a GPU into a standalone computer for AI agents. The model, the scheduler, the agents, their
  file systems, their shell, git and Python all run inside one resident CUDA graph. The CPU only boots it.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8-76b900.svg" alt="CUDA 12.8"></a>
  <a href="#work-in-progress"><img src="https://img.shields.io/badge/GPU-NVIDIA%20A100-lightgrey.svg" alt="NVIDIA A100"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#what-runs-on-the-gpu"><b>What runs on the GPU</b></a> ·
  <a href="bench/agentic/REPORT.md"><b>Benchmark</b></a> ·
  <a href="#the-console"><b>Console</b></a> ·
  <a href="docs/RUNNING.md"><b>Documentation</b></a>
</p>

## The console

![GCPU console: live agent log (sample data)](docs/img/console_log.png)

The console shows everything the system does, in a 1280x800 text screen: agent turns and tool calls, GPU, memory,
inference and agent runtime. People use it in a terminal or a browser; agents use the same commands as text
(`gcpu_console.py --cmd ...`, `POST /console/cmd`). See [sandbox/py/console/README.md](sandbox/py/console/README.md).

## Why

For people who run coding agents, GCPU puts the model and the agents' computers on the same GPU:

- **No sandbox fleet.** Each agent's shell, file system, `git`, `make`, `python3` and `cc` run on the GPU next to the
  model, with no containers or VMs.
- **Agents stay warm.** While a tool call runs, the agent's KV cache stays on the GPU and the next turn resumes from
  it. Tool calls are dispatched inside the same CUDA graph as the model, with no round trip to an agent loop.
- **A smaller attack surface.** Agent code runs only inside GPU interpreters and virtual machines. Each agent gets its own VRAM file system, budgets and a capability policy, and tool calls are parsed from token
  ids, so model text cannot forge one. 72 red-team attacks, 0 escapes.
- **Same results.** On 100 coding tasks GCPU passed 72 and 69 in its two latest runs, against 66.3 on average for
  vLLM with a conventional agent loop, on the same model and agent code.
- **One thing to run.** One process, an OpenAI-compatible API, an agent API that returns a `git diff`, and a console
  that people and agents share.

What is still being built: [Work in progress](#work-in-progress).

## What runs on the GPU

Everything an agent does runs on the GPU. A capability the GPU does not have yet is switched off: the network
(`git clone`, `pip install`, `curl`) and a few programs answer `not available on this GPU system`.

| OS concept | In GCPU | Where |
|---|---|---|
| Kernel / scheduler | One resident CUDA graph: sample, schedule, model step; admission, priorities, preemption, MTP speculation | `core/csrc/engine.cu` |
| Memory | Paged KV pool, prefix cache with recurrent-state checkpoints (the prompt cache for hybrid models) | `core/csrc/engine.cu` |
| Processes | Agents: requests that park on a tool call with their KV kept on the GPU and resume later; subagents | `sandbox/csrc/agentd.cu` |
| Process supervisor | agentd: a node of the same graph; one dispatcher block plus worker blocks that run agents in parallel | `sandbox/csrc/agentd.cu` |
| System calls | Tool calls, parsed from the model's token ids, so text cannot forge one | `sandbox/csrc/sbx_agent.h` |
| Capabilities | Per-agent policy with budgets and user approvals | `sandbox/csrc/sbx_agent.h`, `sandbox/py/policy.py` |
| File system | A VRAM file system per agent: `/workspace`, private `/tmp`, read-only `/skills`, garbage collection | `sandbox/csrc/sbx_vfs.h` |
| Userland | opencode tools; bash (the language, ~45 coreutils, awk, jq, sed, make), exact against bash and GNU tools; a PowerShell subset; regex; BPE tokenizer | `sandbox/csrc/sbx_*.h` |
| Programs | `python3`: CPython 3.12 in rvvm, a RISC-V VM on the GPU (`pyvm`). Experimental: `git` (native, real repositories) and `cc` (TinyCC in a 64-bit RISC-V VM, `cvm`) | `vm/`, `sandbox/csrc/pyvm.cu`, `sbx_git*.h`, `cvm.cu` |
| Devices | Client lanes in shared memory or registered with an RDMA NIC; an OpenAI-compatible HTTP front end | `core/csrc/abi.h`, `sandbox/py/frontend/` |
| Console | A live 160x50 text console (terminal, browser, text for agents, framebuffer PNG) | `sandbox/py/console/` |

## Quick start

See [docs/QWEN4_SETUP.md](docs/QWEN4_SETUP.md) for the environment and the model, and [docs/RUNNING.md](docs/RUNNING.md) for a step-by-step walkthrough. In short:

```
make && make tokenizer MODEL=~/qwen4-fp8-view
python sandbox/py/frontend/gcpu_serve.py --model ~/qwen4-fp8-view --gpu 0 --port 8811 --agents 8 --gpu-only
python sandbox/py/gcpu_console.py                    # the console (or http://127.0.0.1:8811/console)
```

`python3` and `cc` need guest images built by `vm/guests/python/build.sh` and `vm/guests/cc/build.sh`. Model weights
are not included.

Then:
- **The model:** `POST /v1/chat/completions` (OpenAI-compatible; tools become `tool_calls`).
- **An agent on the GPU:** `POST /v1/agent/tasks {"prompt": "...", "repo": "<path or git URL>"}`, then
  `GET /v1/agent/tasks/<id>/diff` for the changes as a `git diff`.
- **From the console:** `gcpu_console.py --cmd "submit --repo ~/proj fix the failing test"`. Agents can drive the
  system through the console's text commands.

## Measured (A100-SXM4-80GB, Qwen4-35B-A3B FP8, one GPU)

- **Correctness.** On 100 test-verified coding tasks (`bench/agentic`), GCPU passed 72/100 and 69/100 in its two
  latest runs, against 66.3/100 on average for vLLM with a conventional agent loop, on the same model and agent
  code. 96.5% and 97.8% of tool calls ran on the GPU; the rest asked for something the GPU does not have yet and
  were declined.
- **Python on the GPU.** CPython 3.12 matches native CPython on 68/74 test commands from the benchmark repos; a
  `unittest` call (7.9 M guest instructions) takes 2.1 s on one A100 thread, 1.25 s with the JIT.
- **Prompt cache.** Time to first token on a 1.3k-token agent prompt went from 0.19 s to 0.055 s. With 64-token KV pages the same memory holds 4x the context.
- **Exactness.**
  - The tokenizer matches Hugging Face on 320k texts.
  - The GPU shell matches bash on 501/501 cases.
  - The agent core matches the model's chat template on 1,070/1,070 turns.
- **Security.**
  - 72 red-team attacks, 0 escapes.
  - Fuzzing (36.6 M executions) found and fixed 36 bugs in the GPU userland.
  - Tenant isolation: request ownership per lane, record validation, private regions.

Details and methods: [core/README.md](core/README.md), [sandbox/README.md](sandbox/README.md),
[sandbox/results/security_report.md](sandbox/results/security_report.md), [docs/SECURITY_DEPLOYMENT.md](docs/SECURITY_DEPLOYMENT.md).

## Work in progress

Current state, results and next steps: [docs/STATUS.md](docs/STATUS.md).

- **Native `python3` on the GPU.** CPython 3.12.16 + SQLite 3.55.0 compiled natively to `nvptx64` (no emulator) now runs
  15x–28x faster than `rvvm` (`unittest` in 0.14 s vs 2.1 s), passes 70/74 benchmark repos (beating `rvvm`'s 68/74), and
  passes `agentd_py` 7/7 in 0.75 s. Next: CUDA MPS per-slot address-space isolation and swapping `pyvm` to `npyvm` in
  `agentd`.
- **Every tool call on the GPU.** Shell round 3, associative arrays (`declare -A`, `${!a[@]}`), `tar --mtime=@EPOCH` /
  `--transform`, and `sh -c` inside `xargs` / `find -exec` are now on `main` (566/566 differential cases, 0 failures;
  12x–14x faster GPU builds via parallel `-dc` units). Next: `ln -s`, `sqlite3` CLI, and retiring the host jail so
  `--gpu-only` is the only mode.
- **Network from the GPU.** The GPU TCP/IP, TLS 1.3, HTTP/1.1, `curl` and `git clone` stack is built and tested over a
  test link. Next: wire `python3` sockets/`ssl` for `pip install` and enable DOCA GPUNetIO + `nvidia-peermem` (needs
  admin setup) so CUDA kernels drive the NIC directly.
- **Clients over RDMA lanes only**, eliminating `gcpu_serve.py` from the host CPU (moving `git diff` export onto native
  GPU `git`); API authentication.
- **`git` and `cc` out of experimental** (401/403 against git 2.50; 85/85 against gcc and make today).
- **More hardware and models.** Tested on A100 with Qwen4-35B-A3B; H100 and more model families next.
- **Confidential computing.**

## Layout

- `core/`: the kernel. Resident engine, client lanes, RDMA, vLLM adapters, boot.
- `sandbox/`: the agent layer. agentd, GPU userland, policy, front ends (`py/frontend`), console (`py/console`).
- `vm/`: rvvm, the RISC-V virtual machine (RV32IMA and RV64 for the C toolchain) with a Linux system-call layer: GPU interpreter and JIT tiers.
- `bench/agentic/`: the correctness benchmark: 100 tasks with hidden graders, both harnesses, the report.
- `docs/`: setup ([QWEN4_SETUP.md](docs/QWEN4_SETUP.md)), running ([RUNNING.md](docs/RUNNING.md)), security deployment.
- `scripts/`: model view, tests.

## License

Copyright 2026 Generated Computers. Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
