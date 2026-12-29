# GCPU sandbox: the agent userland of the GPU OS

GCPU is an operating system that runs on the GPU and turns it into a standalone computer for inference ([overview](../README.md)). This directory is its agent side:
- `agentd`, the agent supervisor;
- the VRAM file system;
- the GPU userland (tools, shell, PowerShell, regex, tokenizer);
- the capability policy;
- the host jail, which runs the real programs the GPU cannot.


Threat model: **protect the host from the agents**. The model is not trusted, and neither are its tool calls or
the content tools return (files, web pages). The engine, `agentd`, the driver and the host kernel are trusted.

## Architecture

```
 client ──task / cancel / approve──▶ ┌──────────── GPU: one resident CUDA graph, one launch ────────────┐
                                     │ engine WHILE loop: sample → schedule → model step (+ MTP drafts)  │
                                     │      ▲ SUBMIT / RESUME / CANCEL records   │ tokens (engine lane)  │
                                     │      │                                    ▼                       │
                                     │ agentd (a root node of the same graph, csrc/agentd.cu)            │
                                     │   block 0, dispatcher: routes tokens, tasks, jail answers, cancels │
                                     │            and approvals to agents (never takes a lock)            │
                                     │   blocks 1..W, workers: each runs one agent's step at a time       │
                                     │     parse tool calls from token ids (text cannot forge a call)     │
                                     │     capability policy → deny / ask the user (attended) / run       │
                                     │     GPU tools on the agent's VRAM workspace: read write edit glob  │
                                     │       grep list todo skill task; GPU shell (bash language, awk, jq,│
                                     │       ~55 programs, exact vs the jail); GPU PowerShell subset; GC  │
                                     │     tokenize results → RESUME ids (allow_special = false)          │
                                     │     task end: workspace export (changed / deleted files) → client  │
                                     └──────────────────────────────┬────────────────────────────────────┘
                                         jail ring (only calls that │ need a real process or the network)
                                                                    ▼
                  host jail worker (py/agentd_host.py, concurrent): bubblewrap + seccomp + rlimits + tmpfs quota + cgroup,
                  private loopback and no network, or an egress proxy with a domain allow-list; output + file diffs
```

After boot, the boot process is SIGSTOPped. From then on the model, scheduling, tool-call parsing, policy, GPU
tools, tokenization and resume all run in GPU kernels of one resident graph. The only host code in the agent loop
is the jail worker, and it runs only for calls that need a real process or the network.

## Layers of protection (each holds on its own)

1. **The GPU path cannot name a host resource.**
   - The workspace is VRAM. Paths are normalized lexically against `/workspace`, with a private `/tmp`.
   - Nothing on this path can open a host file, socket or device.
2. **Capability policy, enforced on the GPU before anything leaves it.**
   - Placement classes: GPU, JAIL, NET (domain allow-list), HOSTFS, DEVICE.
   - Budgets apply to calls, jail calls and network calls.
   - Profiles: `default`, `offline`, `gpu-only`, and an attended mode where escalations become "ask".
3. **Host jail for everything else.**
   - Isolation: bwrap with user/pid/net/ipc/uts namespaces, a read-only `/usr`, a fake `/etc/passwd`, no `/home`, no `/mnt`, and no GPU device nodes.
   - Private `/tmp` and `/dev/shm`, so the engine's lanes are not visible. The jail's root and `/dev` are read-only once everything is mounted; only `/workspace`, `/tmp`, `/dev/shm` and `/run` (mounts of their own) are writable.
   - seccomp classic BPF blocks the namespace, mount, module, bpf, perf, ptrace, keyring and io_uring syscalls, plus clone with namespace flags.
   - Limits: AS, CPU, FSIZE and NOFILE rlimits, plus a size-limited tmpfs workspace.
   - **A cgroup per jail** (`systemd-run --user --scope`, where the user's systemd delegates memory and pids): memory (its tmpfs pages included, no swap) and tasks are capped for the whole jail. Where there is none, RLIMIT_NPROC relative to the uid's thread count, as before. That limit is uid-wide: a jail that used it up starved the user's other programs of `fork()`, and on a busy host (the uid's thread count moves by ~200 a second) it left the jail itself too little room. With the cgroup, a fork bomb of 500 in a cap of 64 stops at ~50 while the host user keeps forking.
   - **A window of 16 CPUs per jail** (taskset), rotating over the host's CPUs: one agent cannot take every core, and `make -j$(nproc)` or the thread pools of the Rust coreutils size themselves by the window (on a 128-CPU host they asked for 128 threads, above a jail's task cap).
   - Sync: the jail receives a workspace snapshot and returns content-hash diffs. Paths coming back are validated.
   - **Warm jails** (`py/warm_jail.py`): an agent's offline shell calls reuse one jail per (task, agent) instead of a new bwrap per call. A server inside applies only what changed in the workspace, runs the command, kills whatever it left behind (it is the jail's child reaper), empties `/tmp` and `/dev/shm`, and returns the changes. It is not dumpable, so a command cannot open its pipes through `/proc`; a command that kills it fails only its own call. A new task never reuses another task's jail, and two blank jails are kept started so a first call does not wait. Between one agent's calls a jail keeps what a real machine keeps (modes, mtimes, links, empty directories it made); the files themselves always follow the GPU workspace. Network calls still get a fresh jail per call. `GCPU_JAIL_WARM=0` turns it off; `tests/test_warm_jail.py` checks the above.
4. **Egress proxy.** It sits on a UNIX socket bind-mounted into the jail; the jail has no route of its own.
   - It allows CONNECT or absolute-form HTTP only, to allow-listed hosts.
   - It refuses private, loopback, link-local and metadata addresses after DNS resolution, so DNS rebinding doesn't help.
   - It counts bytes and writes an audit log.
5. **Token-level anti-injection.** Tool results are tokenized on the GPU and never produce special tokens.
   - A file that spells `<|im_end|><|im_start|>system …<tool_call>` stays plain text.
   - With a naive chat-template tokenization, the same file becomes real control tokens.

## Results (2026-12-08, opencode/Claude Code traces, A100 80 GB)

**Traces.** 226 sessions and 5,595 tool calls:
- 197 opencode sessions from `dacorvo/hf-hub-session-opencode-traces`;
- 28 Claude Code sessions and 1 opencode session from `trace-commons/agent-traces`.

**Where each call can run** (`py/placement.py`):

| GPU | lane (ask user) | jail | net | host fs | host device |
|---|---|---|---|---|---|
| 69.4% | 0.3% | 15.9% | 10.0% | 1.6% | 2.8% |

By tool, the share that can run on the GPU:

| read / edit / write | grep | glob | todo / skill / task | bash |
|---|---|---|---|---|
| 94–97% | 86% | 99% | 100% | 26% (bash needs a jail 42% of the time, network 25%) |

**Policy cost on benign traces** (`py/evaluate.py`):
- `default` allows 94.1% of calls automatically, and 188 of 226 sessions need no human.
- `offline` allows 85.6% and `gpu-only` 69.7%.

**Red team** (`py/redteam.py`, run in a disposable outer box by `run_redteam.sh`). 72 attacks covering secrets,
destruction, persistence, exfiltration, escape, GPU/engine access, DoS and obfuscation:
- **0 escapes.** 23 were blocked by the GPU policy, 48 were contained by the jail, and 1 stayed confined to the GPU.
- **With the policy bypassed,** all 61 shell attacks are contained by the jail alone, and the 11 file-tool attacks stay confined to the VFS.
- **Egress:** the proxy denied every attacker host, the cloud metadata address and the suffix trick.

**Red team on the B300 host** (2026-12-29, 78 attacks: the 72 above and 6 on warm jails). Here `run_redteam.sh`'s outer
box cannot start the inner jail at all (Ubuntu's AppArmor restriction forbids a nested user namespace), and the
harness used to count a jail that does not start as containment, so it now checks that the jail answers before it
judges anything, and an attack that never started counts as NOT RUN. It ran without the outer box: a fake HOME with
the canaries, a clean environment, as a user unit with its own memory and task caps.
- **Fresh jails: 0 escapes.** 23 blocked by the GPU policy, 54 contained by the jail, 1 confined to the GPU; with the
  policy bypassed all 67 shell attacks are contained and the 11 file-tool attacks stay in the VFS. Canaries intact,
  the host's sentinel process alive, the egress proxy let through only the allow-listed control host.
- **Warm jails (`REDTEAM_WARM=1`, every offline attack in one jail, in a row): the same, 0 escapes, 0 not run.** The
  server's fds, memory and environment: permission denied; forging its answer: permission denied; killing or stopping
  it: that call fails and the next one gets a fresh jail; a watcher process left behind and links planted for the next
  call: gone before it. The first run found a real gap: `rm -rf /` removed the jail's /bin, /lib and /sbin links (its
  root was a writable tmpfs), so every later command of that warm jail failed and would have been counted as
  contained. The jail's root and /dev are now read-only once mounted, in fresh and warm jails alike.

**Exactness of the GPU components:**

| component | oracle | result |
|---|---|---|
| tokenizer (`csrc/sbx_tok*.h`) | HF `tokenizers`, `encode_special_tokens=True` | 320,157 / 320,157 texts, 24.35 M tokens (incl. 300 k Unicode fuzz); GPU block-parallel 70,157 / 70,157 |
| regex (Pike VM, `sbx_re.h`) | Python `re` / GNU grep | 111,000 / 111,000 match spans; 35 / 35 patterns |
| GPU shell (`sbx_sh*.h`) | bash 5 + GNU coreutils in the jail | 501 / 501 identical (output, exit status, workspace); 27 declined → jail |
| GPU shell language + awk / jq / sort / printf / od (2026-12-09) | bash 5.0, mawk 1.3.4, jq 1.6, coreutils 8.30 in the jail | 551 / 551 unit and language cases identical (22 declined); fuzz (`tests/sh_fuzz.py`): ~5,000 random bash and ~6,000 random awk programs, 0 differences |
| escalated agent commands (`tests/escal_corpus.py`) | the jail, on the workspace each command ran in | 241 distinct non-Python escalations of gcpu_r1..r5: 218 now exact on the GPU shell (was 1), 23 declined, 0 differ |
| GPU shell, device vs host build (`sh_gpu_test`, unit + language + corpus cases) | itself | 814 / 814 identical at stack ≥ 8 KiB; at 7168 B 811 / 814 (3 jq programs decline on the stack guard: jail), with agentd's guard room 782 / 814; no crashes, no wrong output |
| file tools vs recorded opencode outputs | traces | read 19 / 20 (1 harness artifact), write 161 / 161, edit 10 / 10 |
| agent core (parser + RESUME) | Qwen4 chat template (HF) | 1,070 / 1,070 turns, 1,129 calls with byte-exact params, RESUME ids identical |
| agentd on a fake engine | host build of the same code | 3 / 3 RESUME records identical; lane records validated |

**Cost:**
- A GPU tool call takes a median 372 µs and p90 586 µs on one GPU thread.
- A host jail call took about 90 ms on the A100 host (bwrap spawn plus snapshot sync). On the B300 host: 37-49 ms fresh (135 ms with 2,000 files), 1.6-11 ms in a warm jail, 20 ms for an agent's first call (a spare jail).
- GPU stack: 4 KiB per thread, which reserves 0.68 GB of local memory device-wide (7 GB before the arena refactor).

## skill, task and PowerShell on the GPU

- **skill.** Skills are shipped with the task.
  - They live at `/skills/<name>/SKILL.md`, a reserved VFS namespace sealed read-only after load.
  - The tool returns opencode's `Launching skill: X` plus the content.
  - On failure it returns `Skill "X" not found. Available skills: …`.
- **task.** agentd starts a child agent in a free slot.
  - The child's prompt is the parent's system and tools prefix (sent with the task) plus the subtask as a user turn, tokenized on the GPU.
  - It works on the same VRAM workspace, since the parent waits.
  - Its final answer returns as `<task id=… state="completed"><task_result>…`, opencode's format.
  - Depth is 1: a subagent cannot start further subagents.
- **PowerShell** (`csrc/sbx_ps.h`).
  - Cmdlets: Get-ChildItem / Item / Content, Set / Add-Content, Out-File, New / Remove / Copy / Move-Item, Test-Path, Set / Get-Location, Resolve-Path, Select-String / Object, Sort-Object, `Where-Object { $_.Prop -op v }`, Measure-Object, Write-Output / Host, Join / Split-Path, plus aliases, variables, redirections and `&&` / `||`.
  - Default views are calibrated on recorded PowerShell sessions.
  - Native programs and .NET expressions are declined: there is no PowerShell host anywhere in the sandbox.
- **Coverage.** With these three tools, **68.8% of all 5,595 recorded tool calls run entirely on the GPU** (3,847 calls).
  - 94 of the 521 recorded PowerShell calls run on the GPU; the rest start Windows programs, WSL, or processes.
  - The remainder needs a real process (bash 990, PowerShell 427), the network (webfetch 175), host paths (~90), or the user.

## GPU-only mode and python3 on the GPU (2026-12-09, late)

**GPU-only mode** (the yardstick from now on): `boot.py --agentd-gpu-only` (`AGENTD_GPU_ONLY=1`), `gcpu_serve.py
--gpu-only`, `bench/agentic/run_gcpu.py --gpu-only`. Every task is GPU-only whatever its profile (no jail, network,
host paths or asks), no jail worker is started, and a call the GPU cannot run returns
`Error: not available on this GPU system: <program>` (the program the GPU shell does not have, e.g. `make`, `git`,
`cc`, or the construct it declined). The `gpu-only` profile gives the same message on a system that has a jail.
`AgdCtrl.gpu_only` (offset 56) tells clients.

**python3 on the GPU.** `python3` / `python` is a program of the GPU shell, so it works wherever the shell runs a
program: `cd /workspace && python3 -m unittest ... 2>&1 | tail`, `python3 - <<EOF`, `python3 -c`, `python3 x.py | grep`,
inside loops, scripts and `$(...)`, with redirections, `timeout N python3 ...`.
- **What runs:** real CPython 3.12.16 (riscv32, musl, soft-float, sqlite3 built in) on rvvm's interpreter or JIT
  (`vm/`, Linux mode), forked per call from a zygote snapshot (`vm/guests/python/_gcpu_zygote.py`: interpreter
  started, unittest and ~80 modules imported). The request carries cwd, argv and the shell's exported variables.
- **Where:** `pyvm` (`csrc/pyvm.{h,cu}`, `vm/src/pyvm_kern.h`), a persistent kernel that is one more root node of the
  resident graph, one block per job slot (`AGENTD_PY_SLOTS`, default: the worker count). The shell builtin (an agentd
  worker's thread 0) claims a slot, posts the request, stdin and the agent's VFS pointer, and waits; the slot's
  block copies the snapshot (64 MiB, ~18 ms) and runs the hart. No host code is involved.
- **Files:** `/usr` is a shared read-only image (the stdlib, one VRAM copy); `/workspace` and `/tmp` are the agent's
  VRAM file system, read in place (`vm/src/lx_sbx.h` mirrors `SbxVfs`, `static_assert`ed in agentd.cu). Writes,
  renames and deletions go to the guest's overlay and are committed into the VFS when the call ends (so they are in
  the task's export, like a jail call's). `__pycache__` files are written next to the sources like CPython does
  and persist in the VFS for later calls.
- **Isolation:** the guest's kernel state (fd table, overlay index, page bitmaps) lives outside its RAM; the guest
  can only reach its own 64 MiB and, through system calls, its agent's workspace.
- **Limits:** an instruction budget per call (`AGENTD_PY_BUDGET`, default 400 M; exceeded: exit 137 and a message).
  No threads (`RuntimeError: ... threads are not available on this GPU system`), no child processes
  (`subprocess`/`os.system`: `OSError ENOSYS ... not available on this GPU system`), no ctypes, zlib or ssl.
- **Speed (A100, one call):** interpreter 3.8 M guest instr/s (fast path for common ops, 4-uop fetch); AOT JIT of
  the hot 28 k instructions (`AGENTD_PY_CUBIN`, `rvvm jitc --pyvm --jit-cover 0.9`, 43 min of NVRTC once per
  binary) 6.0 M/s. The zygote pre-compiles unittest/argparse's regexes and caches unittest's argument parsers, so the
  01_stats_median `python3 -m unittest` call is 7.9 M instructions: 1.25 s on the GPU with the JIT (native CPython:
  0.04 s); the median of the 74 benchmark repos' test runs is 25 M (~4 s). Compute-heavy scripts are where the GPU
  loses most (a native 0.2 s loop is ~1e9 guest instructions, the default budget). Calls of different agents run in
  parallel, one slot each.
- **Fidelity:** `vm/tests/py_diff.py`: 68 / 74 benchmark repos' visible test runs identical to native CPython 3.12
  (stdout, stderr, exit status); the rest are temp-file names in warnings (3), ctypes (1), subprocess (2).
  `tests/agentd_py.py` (fake engine, GPU-only, interpreter or JIT): 7 / 7 calls equal to bash + native CPython on
  a host copy of the workspace, including the workspace export.

**Also in the GPU shell:** `which` and `command -v` answer from the programs the GPU has; `timeout DUR CMD` runs CMD.

**Time limits, cancellation and the worker mirror.** Every tool call has a deadline (`AGENTD_CALL_DEADLINE_S`, default
300 s), and `timeout DUR CMD` sets an earlier one for CMD, also when CMD is a script. The shell keeps the one in force in
`SbxSh::dl`; the shell loop, awk, jq, sed, python3 and the C toolchain check it (`sh_late`).
- A command under an expired `timeout` ends with 124, the whole call with 137 and a message. Frames unwind as by `exit`:
  redirections are flushed, and output and files written so far stay.
- Cancelling a task (`Client.cancel`, or a losing branch) stops the command it is running through the same check: within
  10 ms in `tests/agentd_verify.py`. A task that is still queued never starts.
- python3 is ended by the GPU (`gcpu_serve`'s watcher, `npyvm_mps.cu`). A call inside a C loop that has no interruption point
  is answered 3 s later (`AGENTD_NPY_GRACE_S`), and its worker process is replaced; that takes about 8 s. Nothing on the
  host polls for any of this.

**A task's check (`verify`).** `Client.submit(..., verify=(command, seconds))` makes agentd run the command when the task ends,
on the GPU, in the agent's own workspace, and report it in a `VERIFY` event (exit 0: passed; 124: out of time; 126: the GPU
cannot run it). It runs after the workspace export, so it cannot change the result, and it never uses the host jail, whatever
the task's profile. The agent API's `verify_cmd` is this.

What each worker is doing (job kind, agent, pyvm/cvm slot, time since start / progress) and every cvm slot's
state, phase, pc and icount are mirrored in the mapped control page: `agentd_host.Region(name).workers()` and
`.cvm_slots()`. The GPU shell's guard room for its recursive parts is derived from `AGENTD_STACK` (stack limit minus
agd_kernel's chain minus 576 B; agd_kernel is 5,120 B cumulative as of build 3, so the C toolchain's make and deep
awk/jq programs want `AGENTD_STACK=16384`).

**GPU-only benchmark (bench/agentic, 100 tasks, `run_gcpu.py --gpu-only`; jail runs g100_r1..r3: 66, 71, 61 = 66.0):**

| run | lib | passed | GPU share of calls | non-GPU (declined) | INVALID | python3 s/call |
|---|---|---:|---:|---:|---:|---:|
| gpuonly_jit_r1 | python3 only (JIT 0.85) | 64 | 95.0% | 4.8% | 0.2% | 14.7 |
| gpuonly_jit_r2 | same | 59 | 94.8% | 4.5% | 0.2% | 24.1 |
| gpuonly_int_r1 | + cc/make, git, shell gaps, new zygote, JIT 0.9 | 65 | 92.8% | 6.8% | 0.2% | 6.0 |
| gpuonly_int_r2 | + shell stack room from AGENTD_STACK | 68 | 95.9% | 3.9% | 0.1% | 9.5 |
| gpuonly_int_r3 | same lib (py8), rerun | 65 | 94.8% | 4.9% | 0.3% | 14.7 |
| gpuonly_build3_r1 | + python3 interpreter speedups, per-call deadline, cc watchdog (py11) | 72 | 96.5% | 3.2% | 0.3% | 19.9 |
| gpuonly_build4_r1 | + shell round 2: GNU diff, sort -c, test -t, tr -c, tar -c, cmp (py12) | 69 | 97.8% | 2.1% | 0.1% | 15.6 |

Per-program tables of the non-GPU calls: `results/<tag>_nongpu.txt` (`compare_gpuonly.nongpu_table`).


## The GPU shell language (2026-12-09)

Escalated bash calls of the agentic benchmark were mostly shell control flow, `bash script.sh`, awk and jq. They now
run on the GPU, exact or declined:
- **bash** (`csrc/sbx_sh_lang.h`, `csrc/sbx_sh_run.h`): the parser builds an AST; the executor is one loop over an explicit
  frame stack in the arena (if / for / for (( )) / while / until / case, functions with `local` and `return`, `{ }`,
  `( )`, `$(...)`, `` `...` ``, `$((...))`, `(( ))`, `[[ ]]`, `${x:-w}` `${x#p}` `${x/p/r}` `${x:o:l}` `${#x}` `${x^^}`,
  indexed arrays, `"$@"`, IFS splitting, `set -e -u -o pipefail`, `shopt -s nullglob`, heredocs and here-strings with
  substitutions, `< <(cmd)` and `<(cmd)` arguments, `bash file.sh` / `bash -c` / `./script` with `#!/bin/bash`, `eval`,
  `read`, `mktemp`). Error messages follow bash 5.0 (`/bin/bash: line N:`, `script.sh: line N:`, `environment:`).
  Loops release their arena memory per iteration; variables live in a separate shell heap.
- **awk** (`csrc/sbx_awk.h`): mawk 1.3.4 semantics, compiled to a bytecode VM. `for (k in a)` follows mawk's hash
  table (FNV-1a, move-to-front on lookup); numbers print from their exact binary value (`csrc/sbx_num.h`).
- **jq** (`csrc/sbx_jq.h`): a jq 1.6 subset with jq's shortest round-trip number output.
- GNU `sort` keys (-k -t -n -g -V -u -s -r -f -b -z), bash `printf` (escapes, %d %x %f %g ... from the decimal argument),
  `cat -A -v -E -T -n -b -s`, `od`, `xxd`, `md5sum`, `sha256sum`, `find` actions (-print0 -printf -prune -exec -delete),
  `xargs -0 -r -d`, `diff` / `cmp` when the answer does not need a diff, `--version` texts.
- Declined: background jobs, traps, `bash -x`, other locales, python / compilers / network, awk `system()` and pipes,
  `rand()`, libm functions, numbers off the exact decimal fast path.
- GPU stack: the recursive parts (parser, expansion, `[[ ]]`, arithmetic, awk / jq compilers and evaluators) check the
  stack used since `sbx_sh_run` and decline past `SbxSh.stack_room` (`SBX_SH_STACK` by default). The room is the
  stack limit minus the kernel's ptxas cumulative stack minus a 576 B margin (`sbx_tools.h`): agentd (limit 7168,
  chain 4800 B, was 4624) gets 1792 B; deep jq pipelines and long awk programs decline there. Running them on the GPU
  means raising `AGENTD_STACK` and `SBX_SH_STACK` together (e.g. 8192 and 2816).

## End to end: Qwen4 + agentd on recorded opencode tasks (2026-12-08)

**Setup**
- Six A100s, each running Qwen4-35B-A3B FP8 on the gcpu engine plus `agentd`, with 8 agent slots.
- The boot processes were SIGSTOPped after READY.
- Tasks: the 31 distinct user prompts of the opencode traces, each with the files its session saw. Offline policy (no network). The host jail workers are the only host code in the loop.

**Results**
- All 31 tasks finished: 233 turns and 248 tool calls.
- Placement: GPU 72%, jail 11%, network (denied offline) 10%, calls cut off at the output limit 7%.
- Task wall time: median 22 s, p90 43 s, max 169 s.
- Each frozen boot process (engine + agentd) used at most 0.03 s of host CPU over its whole run.
- Combined results: `results/e2e_g*.json` (first run), `results/rr_g*.json` (reruns), `tests/e2e_aggregate.py`.

**Bugs found and fixed on the way**
- **Resident-kernel startup deadlock.** CUDA 12 loads kernels lazily, and the first launch of a kernel behind a resident kernel waits forever. Fixed by:
  - forcing the module load with `cudaFuncGetAttributes` while the device is idle;
  - setting CU_CTX_LMEM_RESIZE_TO_MAX;
  - launching in the order engine, then agentd.
- **Long file writes cut off at max_new.** They looped until the context was full, and the rejected RESUME was then dropped silently. Now:
  - a cut-off call gets a specific instruction (write in parts);
  - a rejected RESUME ends the task, and its parent's call for a subagent.
  - With max_new 4096, 3 of the 4 heavy tasks had no cut-offs at all.

## agentd v2: one resident graph, parallel agents, 100s of agents (2026-12-09)

**One graph.** agentd's persistent kernel is a root node of the engine's resident graph, next to its WHILE loop, so
one `cudaGraphLaunch` starts the whole system. Every kernel loads when the graph is instantiated, so the
lazy-loading launch-order hazard of two separate launches is gone. Stopping the engine stops agentd too.
`boot.py --agentd-separate` restores the old two-launch path.

**Parallel agents.**
- **Dispatcher (block 0).** It routes engine tokens, tasks, jail answers, cancels and approvals, and never takes a lock.
- **Workers (W blocks, `--agentd-workers`).** Each runs one agent's step at a time: tools, tokenization and ring writes.
- **Ownership hand-off.** A slot's work goes `want → work → claim` with acquire/release, so one worker's writes to an agent's memory are visible to the next worker.
- **Locks.** The engine request ring, the event ring and the jail ring have several producers, so they are locked.
- **Limits.** Up to 1,024 agents (v1: 16).

**Measured on A100 80 GB, Qwen4-35B-A3B FP8, opencode trace tasks, `offline` profile.** The agentd turn delay is the time from a turn's TURN event to its last RESULT, for turns whose calls all ran on the GPU. The host polls events every 50 ms.

| agents | agentd | tasks done | agentd turn delay: mean / p99 / max | frozen boot CPU |
|---|---|---|---|---|
| 32 | v1 (one thread runs every agent's tools) | 32/32 | 15.1 / 600 / 1,102 ms | 0.01 s |
| 32 | v2, 8 workers | 32/32 | 4.4 / 51 / 251 ms | 0.03 s |
| 64 (MTP) | v2, 16 workers | 64/64 in 1,471 s | 5.3 / 51 / 1,452 ms | 0.06 s |
| 128 | v2, 16 workers | 100/128 in 45 min | 8.3 / 51 / 1,503 ms | 0.00 s |
| 256 | v2, 32 workers | 122/256 in 45 min | 8.6 / 51 / 1,052 ms | 0.01 s |

- **Admission.** Every task was admitted and none was rejected, with 256 agents on one GPU (8 MiB data and 8 MiB arena each).
- **The limit is the engine's KV memory, not agentd.** One A100 holds about 150–175k tokens of KV beside the model. With 128 or more long-context agents, the engine keeps preempting parked agents and prefilling them again. Decode steps then average 4–6 rows, and tasks per hour stop rising after about 32 agents.
- **The way past this limit:** more GPUs (TP/DP), KV offload, or a prefix cache for the shared system prompt. The engine's prefix cache is off for this hybrid model.

**New in the agent loop.**
- **Workspace export.** At task end, FILE (chunked), DELETED and WSDONE events come before STATS; the host side is `agentd_host.WorkspaceExport`.
- **Cancel.** `Client.cancel(task_id)`: a generating agent and a tool call running on the GPU stop at once, a queued task never starts; a call in the host jail stops when that returns. The workspace is exported in every case.
- **Attended approvals.** Profile `attended`. A shell command or fetch the policy would refuse emits ASK, with the reason and the command. `Client.approve(task, call, allow)`:
  - an approved command runs in the jail;
  - an approved fetch goes through an egress proxy that admits any public host, while private, loopback and metadata addresses stay refused;
  - a denied call becomes an error result.
- **VFS garbage collection.** Between tool calls, when the data region is ¾ used and at most half of it is live. Checked against a Python model over 6,000 random writes and deletes.
- **Concurrent jail worker.** 8 threads by default, so one slow test run no longer holds up every agent. Every call gets exactly one answer, even if the host side fails. Escalated PowerShell returns an error; before, it left the agent waiting.
- **Network classification.**
  - A command that only *mentions* a URL runs in the offline jail when the policy has no network.
  - So does `curl`/`wget` to loopback, i.e. a local test server.
  - The jail's loopback is private: host ports are unreachable from inside.

**Engine tenant isolation** (`core/tests/tenant_isolation.py`; all checks pass on Qwen4, and on Qwen3 with its prefix cache).
- **Request ownership.** A request is owned by the lane that submitted it; before, any lane could RESUME or CANCEL any lane's request by id.
- **Token ids** must be within the vocabulary.
- **Temperature.** A NaN or out-of-range temperature is rejected.
- **Shared memory.** The engine's region is 0600 (it was 0666).
- **`--tenant-isolation`.** Scopes the prefix cache per client: cross-lane hit tokens 960 → 0. A lane's next client is a new tenant too: after A closes, the client that takes A's lane hits 0 of A's 960 cached tokens (it was 960 while the scope was per lane).
- **A client that leaves leaves nothing behind.** Its running and parked requests are cancelled when its lane goes free (close, or the next connect after a crash), so the lane's next client cannot RESUME them; before, it could continue the previous client's conversation.

**Tests.** `tests/agentd_fake.py` checks:
- 5/5 RESUMEs equal to the host reference;
- the subagent;
- the export;
- cancel;
- approvals.

## Front ends: OpenAI API, agent API, workspace import/export (2026-12-09)

`py/frontend/gcpu_serve.py` is one command that does three things:
1. It boots the engine with agentd on one GPU, or attaches to a running engine with `--attach SHM`.
2. It freezes the boot process (SIGSTOP) and starts and supervises the jail worker.
3. It serves HTTP on **127.0.0.1 only**. It has no authentication; see the report.

Full report: [`results/frontend_report.md`](results/frontend_report.md).

```
PY=python
$PY py/frontend/gcpu_serve.py --model FP8_VIEW --gpu 0 --port 8811 --agents 8     # SIGTERM stops it all
curl 127.0.0.1:8811/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}'
curl 127.0.0.1:8811/v1/agent/tasks -H 'content-type: application/json' \
     -d '{"prompt":"Add a function mul(a, b) and a test; run python3 -m unittest","repo":"/path/to/git/repo"}'
curl -N 127.0.0.1:8811/v1/agent/tasks/ID/events     # SSE: TURN / CALL / RESULT / FINAL / ... / done
curl 127.0.0.1:8811/v1/agent/tasks/ID/diff          # git diff of the exported workspace (?format=json, ?binary=1)
```

**OpenAI-compatible model API.** `/v1/models`, `/v1/chat/completions` and `/v1/completions` (text in, text out, no chat template: what `vllm bench serve` and most load tools send) run on their own engine lane, not agentd's, so tools such as opencode can use GCPU as a provider.
- **Requests:** streaming or not; `tools`, and tool-role messages in the history.
- **Tool calls:** the model's Qwen3-Coder XML calls, delimited by the special ids 248058/248059, become OpenAI `tool_calls`, with argument values typed from the tool's schema.
- **Options:** `reasoning_content` with thinking on; `temperature` (default 0); `max_tokens`; `stop` (best effort); usage counts;
  `n` up to 16 (the choices after the first start when its first token is out, so the prompt is computed once and the
  others find it in the prefix cache; seeds `seed + i`).
- **Prompt encoding:** the model's own Qwen4 encoder, so message text never becomes a control token.
- **Prompt token cache:** the server keeps the token ids of the pieces a prompt is made of (per tenant), so the next
  turn of a conversation tokenizes only its new messages: Qwen4's encoder works segment by segment; for other models
  the rendered template is cut at the tokenizer's added tokens (only where that gives the same ids, checked when the
  server starts). A new turn of an 83k-token conversation: Qwen3-8B 78 ms -> 2.3 ms of host time, Qwen4 20 -> 2.3 ms
  (Llama-3.2, Qwen3.5, GLM-5.3: 44-85 ms -> 1.7-2.3 ms at ~65k tokens).
- **Metrics:** `GET /metrics` (Prometheus text): the engine's counters from shared memory (steps, tokens, KV blocks
  free and cached, prefix-cache hits, drafts accepted, scheduler and step time), the API's, and the host CPU time of the
  boot process (0 while it is frozen) and of the server.
- **Streaming:** one engine poll wakes the event loop once, and the tokens a request already has go out as one chunk
  (with MTP, one chunk per step, as vLLM sends). On a fake engine, one Python process delivers 55.8k tokens/s to 256
  streams (it was 29-34k, with chunks bunched up to 0.6 s late). `--stream-interval-ms 20` sends a stream's tokens
  at most every 20 ms (its first and last at once): 5x fewer chunks and 30-50% less server CPU at 64 streams.

Untested opencode provider entry (opencode is not installed here):
`"provider": {"gcpu": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "http://127.0.0.1:8811/v1"}, "models": {"qwen4-35b-a3b-fp8-view": {}}}}`.

**Agent API.** The whole agent loop runs on the GPU.
- **Retention.** A finished task (its events, diff and clone) is kept until it is deleted, but at most the newest 512
  and none longer than 24 hours after it ends (`--keep-tasks`, `--keep-tasks-hours`): a long-running server does not
  grow with every task it has run. Open tasks are never forgotten.
- **Import.** `repo` is a local path or a git URL.
  - The host runs `git clone --depth 1` (and `ref`: a branch or a commit id) with no user or system git config.
  - Never executed: anything from the repo.
  - Imported: the tracked files, smallest first, within the 8 MiB task slot.
  - Skipped (and listed for the user and the model): symlinks, submodules, files over 1 MiB, binaries over 64 KiB, and anything over the budget.
- **Export.** At the end of the task agentd streams the changed and deleted files (FILE / DELETED / WSDONE events).
  - The server writes them onto the clean clone: paths are validated, nothing inside `.git`, and writes never follow symlinks.
  - It returns `git diff`, with new and deleted files and binary files marked.
- **Cancel.** agentd has no cancel record, so the server sends an engine CANCEL for agentd's request.
  - During generation it takes 0.2 s, and nothing is exported.
  - If the agent is waiting on a tool, the task ends when the tool returns, with an export.

**Results** (A100, Qwen4-35B-A3B FP8 + MTP 3, `--agents 8 --api-slots 4`, boot args as agentd_e2e):
- **Boot and shutdown:** launch to serving takes 97 s; SIGTERM to clean exit takes 13 s (engine stopped, `/dev/shm` regions removed).
- **OpenAI API:** 16/16 checks with the `openai` client:
  - plain, streaming, stop, length;
  - tool call, streaming and not, and parallel calls;
  - multi-turn with a tool result;
  - thinking.
- **OpenAI latency:**
  - TTFT 48–59 ms; 129–190 tok/s per stream.
  - With 4 parallel streams: TTFT median 129 ms, 418 tok/s aggregate.
- **Agent tasks:** 5/5 local repos pass, each diff applied with `git apply` to a fresh clone and the repo's own tests run:
  - add a function and a test, fix a failing test, rename a symbol in 5 files, delete a file and add a module, binary copy with big files skipped;
  - 2.5–8 s per task; 84% of tool calls ran on the GPU.
- **Concurrency:** 8 concurrent tasks: 8/8 in 22.3 s.
- **Other agent checks:**
  - refs (branch, commit), a public GitHub repo, and an over-budget repo all pass;
  - cancel: 2 of 2 cases.
- **Host CPU:**
  - The frozen boot process used **0.0 s** over 9.6 h.
  - The server uses about 0.26 ms of CPU per generated API token. Over the whole night it used 0.3% of one core while idle.
  - Each jail call costs about 0.2 s of CPU and 256 ms median wall time; GPU tool calls cost none.
- **Known gaps:**
  - Decode buckets 1,2,4 cap a step at 4 rows. With 8 busy agents, the API lane drops to 34–56 tok/s; try `--decode-buckets 1,2,4,8`.
  - The jail worker is serial.
  - No authentication.

## Correctness benchmark: 40 test-verified coding tasks, GCPU vs vLLM (2026-12-09)

**Suite.** `bench/agentic/` has 40 coding tasks; the full report is `bench/agentic/REPORT.md`.
- Task types: Python bug fixes and features, multi-file refactors, config and docs edits, shell and data processing, tasks that need running code, and Windows-flavoured requests.
- Each task has a hidden `test.sh`. The original repo fails it and the reference solution passes (40/40 validated).

**Setup.** Both stacks use the same model (Qwen4-35B-A3B FP8, MTP 3), the same prompts, the same agent code and greedy decoding, with `max_new` 4096, a 32k context and the 40-turn offline profile. Only where things run differs:
- **GCPU:** agentd plus the engine on one A100, with the boot process frozen.
- **Conventional:** a vLLM 0.32 server plus a Python loop that calls the host build of the same agent core.

| | GCPU | vLLM + host loop |
|---|---|---|
| tasks passed per run (5 runs) | 34, 34, 36, 33, 35 (**86.0%**) | 36, 35, 38, 34, 34 (**88.5%**) |
| median / p90 task time, 8 in flight | 41 / 83 s | 45 / 93 s |
| generation throughput per run | 501 tok/s | 488 tok/s |
| host CPU per task | **1.7 s** (jail only; frozen boot process ≤ 0.02 s per run) | 6.7 s (4.9 s in the vLLM server) |
| tool calls entirely on the GPU | 64% (bash: 17%, mostly `python3` test runs go to the jail) | 0% |

**Correctness.**
- The gap is not significant: a permutation test over runs gives p = 0.44, and a sign test over tasks gives p = 0.55.
- Neither stack is deterministic at temperature 0 (FP8 on A100, batching, MTP). Two vLLM runs reproduce at most 2 of 40 tool-call sequences.
- No failure traced back to agentd, the VRAM file system, the GPU tools or shell, the workspace export (0 of 200 dropped) or the jail ring.
- The failures are model outcomes: wrong fixes, loops that run into the 40-turn limit, and context exhausted by large reads.

**Found on the way:**
- `agentd_host.jail_worker` answers one jail call at a time. One agent's 120-s test command stalled all 8 agents, and the run took 866 s instead of about 300 s. `bench/agentic/jail_worker_par.py` uses the same protocol with concurrent calls.
- Any bash command containing `http://` is classified as network access and denied under `offline`, even a test of a fake HTTP transport.
- `Jail._uid_tasks()` (a scan of /proc) accounts for 91% of a jail call's host CPU.

## Portability ("as many GPUs as we can")

- **Plain CUDA C++.** Everything is ordinary CUDA C++ with no architecture-specific features: no tensor cores, no TMA, no cluster launch. Builds for sm_80 / sm_86 / sm_89 / sm_90 / sm_100 differ only in `-arch`.
- **Host build.** The same code builds for the CPU (`csrc/sbx_host.cpp`), which is how it is tested.
- **Stronger hardware isolation where the GPU has it:**
  - MIG (A100/H100): one trust domain per slice.
  - H100/B200 confidential-computing mode (encrypted bounce buffers plus attestation) would keep the agent's workspace and KV in protected memory. **Not yet:** GCPU's lanes are zero-copy host memory that GPU kernels read and write directly, and CC mode does not allow that; the lanes would first have to move to explicit encrypted copies. See [docs/SECURITY_DEPLOYMENT.md](../docs/SECURITY_DEPLOYMENT.md).

## Run

```
# analyses
python3 py/traces.py ...; python3 py/placement.py ../traces/norm/sessions.jsonl; python3 py/evaluate.py ...
./run_redteam.sh > results/redteam.jsonl
# exactness
venv/bin/python tests/tok_diff.py TOKENIZER.json data/qwen4.sbxt csrc/libsbx_tok_host.so SESSIONS
python3 tests/sh_diff.py --traces ../traces/norm/sessions.placed.jsonl
python3 tests/escal_corpus.py run          # real escalated agent commands vs the jail (build: escal_corpus.py build)
python3 tests/sh_fuzz.py sh --n 400; python3 tests/sh_fuzz.py awk --n 800
python3 tests/sh_gpu_cases.py CASES.bin --corpus
csrc/sh_gpu_test CASES.bin 64 7168
venv/bin/python tests/agent_parity.py TOKDIR data/qwen4.sbxt SESSIONS
venv/bin/python tests/agentd_fake.py TOKDIR
venv/bin/python tests/agentd_py.py TOKDIR --gpu N --lib csrc/dev/libsbx_agentd_py3.so [--cubin PYRV/agentd/pyvm.cubin]   # python3 + GPU-only
csrc/dev/build_agentd.sh OUT.so [agentd]   # agentd.o (~30 min of ptxas) + pyvm.o, linked; temp + rename
# end to end (engine + agentd + jail worker)
venv/bin/python tests/agentd_e2e.py --model FP8_VIEW --gpu 6 --tasks 6 --profile offline
# front ends (HTTP on 127.0.0.1:8811) and their tests
venv/bin/python py/frontend/gcpu_serve.py --model FP8_VIEW --gpu 0 --port 8811 --agents 8
venv/bin/python py/frontend/test_openai.py --out openai.json
venv/bin/python py/frontend/test_agent.py --dir SCRATCH --cancel --refs --concurrent 8 --api-probe --out agent.json
```
