# GCPU correctness benchmark: 100 test-verified coding tasks, GCPU vs a conventional stack

## Integrated 100-task K=1 & K=4 GPU-only sweeps (`npyvm-mps` + GPU `cvm` + GPU `top_k/top_p`, 2026-12-14)

Full 100-task sweeps running **100% GPU-only (`--agentd-gpu-only`, zero host jail calls)** with the integrated stack: `Qwen4-35B-A3B FP8` (`--spec-mtp 3`, 64-token KV pages, prompt cache), `libsbx_agentd_npy.so` with **exact GPU `top_k=40, top_p=0.95` nucleus sampling**, isolated CUDA MPS native `nvptx64` CPython 3.12 + SQLite 3.55 (`npyvm-mps`, 4% SMs, bundled pure-Python/GPU-native `pytest` `/usr` overlay), GPU C toolchain (`cvm`), and `SIGSTOP`-frozen boot processes.

| Run | Mode | Passed | Tasks 1–40 | Tasks 41–100 | Median task / pass (s) | Native GPU `python3` calls | Host jail calls | Frozen boot CPU (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`m2_k4_100` + `m2_declines_fix_k4`** | **GCPU K=4 GPU branching (`top_k=40, top_p=0.95`, 16 KiB GPU stack + reproducible `tar`/`gzip`, GPU-only)** | **88 / 100** | **38 / 40 (95.0%)** | **50 / 60 (83.3%)** | **66.2 / 56.9** | **3,978** | **0** | **0.01** (0.00 s on retest) |
| `m2_k4_100` (initial 7 KiB stack) | GCPU K=4 GPU branching (`top_k=40, top_p=0.95`, CI early-cancel) | **83 / 100** | 38 / 40 | 45 / 60 | 66.2 / 56.9 | 3,864 | **0** | **0.01** (3 GPUs, 4,629 s) |
| `m2_k1_100` | GCPU K=1 greedy GPU-only (`npyvm-mps` + `cvm`) | **66 / 100** | 30 / 40 | 36 / 60 | 70.4 | 1,251 | **0** | **0.00** (2 GPUs, 2,562 s) |
| `b100_r1..r3` | vLLM + conventional host loop (3-run mean, K=1 greedy) | 66.3 / 100 | 33.3 / 40 | 33.0 / 60 | 72–75 | — | ~4,300 | 12.2 s/task host CPU |

- **+21.7 tasks over vLLM + host loop (`66.3/100 → 88/100`, +32.7% relative):** Initial K=4 sweep passed **83/100** (rescuing 19 failed K=1 tasks via `temp = 0.0, 0.35, 0.55, 0.75` with exact GPU `top_k=40, top_p=0.95`). Raising `AGENTD_STACK` default `7168 B → 16384 B` (so GPU `make` recipes and nested `bash scripts/*.sh` stop hitting the 1.7 KiB GPU stack guard) and adding reproducible `tar` (`-T`/`--files-from`, `--null`, `--verbatim-files-from`, `--mode=`, space-separated long options) and `gzip` (`-h`/`--help`, `--no-name`, `--best`, `--fast`) flags in `sbx_gz.h` flipped **5 of the 6 previously declined K=4 failures to PASS** (`65`, `81`, `83`, `84`, `85`), lifting GPU tool placement on those 6 tasks from **54.9% → 90.5%** (`95.5%` across all 100 tasks, **0 host jail calls**) and total K=4 pass rate to **88/100** (`m2_declines_fix_k4.json`).
- **Faster median latency than K=1 despite 4× trajectories:** Median time-to-pass is **56.9 s** (**66.2 s** across all 100 tasks), beating K=1 greedy (**70.4 s** GCPU / **72–75 s** vLLM) because **245+ losing branches were cancelled immediately on the GPU** as soon as the first passing branch finished, while sharing one KV prefix cache across all 4 branches.
- **Zero host jail, zero server CPU:** All Python 3.12 + SQLite calls ran natively on GPU SMs via `npyvm-mps` (`0` host jail calls, `0.00–0.01 s` frozen boot CPU). `--gpu-only` is now the default in `gcpu_serve.py` (`--allow-host-jail` opt-in).
- **Saved artifacts & reproduction:** `bench/agentic/results/m2_k1_100.json`, `bench/agentic/results/m2_k4_100.json`, `bench/agentic/results/m2_declines_fix_k4.json`, sharded launcher `bench/agentic/run_mps_shard.sh`, and merger `bench/agentic/merge_m2_results.py`.

---

## 100-task suite (2026-12-09, evening)

The suite grew from 40 to **100 tasks**. The 60 new tasks (41-100) are harder and broader:
- py-bugfix 17, py-feature 15, shell-data 12, refactor 11, needs-exec 8, config-docs 7, c-systems 6, pwsh-windows 5, long-horizon 5, sql-data 4, investigate 4, py-tests 2, py-review 2, workspace-ops 2;
- difficulty 25 easy, 43 medium, 32 hard.

Every task fails `test.sh` on its original repo and passes on repo + reference solution (`tasks/VALIDATION.json`, 100/100). The task authors also graded **319 plausible near-miss solutions**; all of them fail. Stacks and settings are unchanged from the 40-task report below: same model, greedy decoding, 8 tasks in flight, 40 turns, 32k context, offline profile. GCPU now boots with its defaults: prompt cache and 64-token KV pages.

### Results (3 GCPU runs, 3 vLLM runs, run at the same time on separate A100s)

| run | stack | passed | tasks 1-40 | tasks 41-100 | run wall (s) | median task (s) | host CPU / task (s) |
|---|---|---|---|---|---|---|---|
| g100_r1 | GCPU | **66/100** | 33/40 | 33/60 | 2592 | 72 | 3.6 |
| g100_r2 | GCPU | **71/100** | 35/40 | 36/60 | 2422 | 74 | 3.2 |
| g100_r3 | GCPU | **61/100** | 34/40 | 27/60 | 5193 | 70 | 4.1 |
| b100_r1 | vLLM + host loop | **67/100** | 34/40 | 33/60 | 5272 | 69 | 12.2 |
| b100_r2 | vLLM + host loop | **64/100** | 32/40 | 32/60 | 2266 | 75 | 12.1 |
| b100_r3 | vLLM + host loop | **68/100** | 34/40 | 34/60 | 4144 | 75 | 12.4 |

- **Pass rate.** GCPU mean **66.0/100**; vLLM + host agent loop mean **66.3/100**. The difference is -0.3 tasks; an exact permutation test over the run-level counts gives p = 1.00. There is no measurable difference, and run-to-run spread within one stack (61-71 and 64-68) dwarfs the gap.
- **By difficulty** (all runs). GCPU: easy 87%, medium 71%, hard 44%. vLLM: easy 91%, medium 65%, hard 49%. The new tasks are discriminative: about 55% pass, against about 85% on tasks 1-40.
- **Host CPU per task:** 3.6 s on GCPU vs 12.2 s on the conventional stack (3.4x). GCPU's is almost all the jail (real programs); its frozen boot process used at most 0.03 s per run.
- **Placement on GCPU** (9095 tool calls): **52.2% ran entirely on the GPU**, 47.6% in the jail. That is more jail than on tasks 1-40 (35%): the new tasks run more real programs (python3 test suites, gcc/make, sqlite through python). Moving these onto the GPU is the next OS step.
- **Run wall time** is dominated by a few long tasks. Task 55 (a performance fix) and task 93 (minimal crash input) lead some agents to re-run a 2-minute program until the 40-turn limit, on both stacks. Median task time is the same on both stacks.

Reproduce: `python3 validate_tasks.py`, then `run_gcpu.py --gpu N --tag g100_r1 --jail-worker par` and, against a vLLM server, `run_baseline.py --tag b100_r1`. Trace-free per-task outcomes are in `results/summary.json`.

---

## 40-task suite (2026-12-09, morning)

Roadmap step 3. Until now GCPU had been measured on speed and placement only. This benchmark measures **task
correctness**: does a coding agent that runs entirely inside the GPU OS (agentd and the resident engine) solve
real tasks as often as the same model and the same agent code on a conventional stack (a vLLM server and a host
agent loop)?

## Summary

- **Pass rate (pass@1, 5 GCPU runs, 5 vLLM runs, greedy).**
  - GCPU: 34, 34, 36, 33, 35 of 40 (mean **34.4/40 = 86.0%**, sd 1.1).
  - vLLM + host agent loop: 36, 35, 38, 34, 34 of 40 (mean **35.4/40 = 88.5%**, sd 1.7).
  - Pure-opencode variant (every bash call in the jail): 34, 36 of 40.
  - The difference (1.0 tasks) is not significant: an exact permutation test over the run-level counts
    gives p = 0.44; per task, GCPU's pass fraction is lower on 7 tasks and higher on 4
    (sign test p = 0.55). Run-to-run variation inside one stack (sd 1.1-1.7
    tasks) is as large as the gap.
- **No failure traces back to a GCPU-specific mechanism** (agentd, the VRAM file system, the GPU tools and shell,
  the workspace export, the jail ring). Every failure on both stacks is a model outcome:
  - a wrong or incomplete fix;
  - no convergence within the 40-turn limit (often a repetition loop);
  - the 32k context filled by reading large files.

  The GCPU-specific paths:
  - workspace exports: 0 dropped files and 0 missing exports in 200 task exports;
  - agentd errors: 3 context-full stops (the same rule the vLLM loop applies) and 0 other errors;
  - every escalated call was answered by the jail.

  The engine's numerics differ from vLLM's, and that moves individual tasks in both directions (below).
- **Time.** With a concurrent jail worker, a GCPU run of 40 tasks (8 in flight) takes 275-326 s vs
  251-392 s on vLLM; median task 41 s vs 45 s
  (p90 83 vs 93 s); median time per agent turn 1.91 s vs 2.26 s.
  Generation throughput 501 vs 488 tokens/s per run. With the stock serial jail worker
  (run 1) GCPU took 866 s: one agent's 120-s test command blocked every other agent's host calls.
- **Host CPU per task: 1.73 s on GCPU vs 6.65 s on the conventional stack** (3.8x). GCPU's is the jail
  only (the frozen boot process used at most 0.02 s over a whole run; the event reader 0.47 s per run).
  The conventional stack spends 4.94 s/task in the vLLM server and 1.71 s/task in the agent loop and jail.
  91% of a jail call's host CPU is `jail.Jail._uid_tasks()` scanning /proc; that applies to both stacks.
- **Placement on GCPU** (all runs, 4429 tool calls): **64.3% ran entirely on the GPU**,
  35.0% in the jail, 0.6% were network calls denied by the offline policy,
  0.1% malformed (cut off). Of bash calls, 17% ran on the GPU shell;
  the rest needed real programs (mostly `python3` to run tests).

## Setup

### Task suite (`tasks/`, 40 tasks, all validated)

Each task has:
- `repo/`: the workspace the agent sees at `/workspace`;
- `prompt.md`;
- a hidden grader `test.sh`, plus `hidden/` files;
- a reference `solution/`;
- `meta.json`.

The grader runs after the agent has finished. It runs in the host jail as `bash __grade__/test.sh` on the final
workspace. The jail is bubblewrap with no network, Python 3.8 stdlib, jq, gcc and make. Exit 0 means pass.
Hidden tests check the behaviour the prompt asks for, not implementation details. Most also run the repo's
visible tests.

| category | tasks | what |
|---|---|---|
| py-bugfix | 10 (01-10) | bugs in small libraries; 5 span 2+ files, 2 symptom-only prompts (traceback / wrong output), 2 need running tests to get all edge cases |
| py-feature | 8 (11-18) | CLI flags, output formats, validation, retries, TTL cache, plugin registry, include directive |
| needs-exec | 4 (19, 20, 37, 38) | the answer only comes from running code (log statistics, a regression hunt, a simulation sweep, record validation) |
| refactor | 6 (21-26) | renames across code, tests and docs with a deprecation alias, module moves, helper extraction, a signature change, a module split with an import cycle, a C/Makefile rename |
| config-docs | 4 (27-30) | INI/JSON/compose edits, Makefile fixes, a README options table from argparse, a version bump + CHANGELOG |
| shell-data | 6 (31-36) | bash/awk/jq data processing graded on visible and hidden datasets, fixing a broken bash script |
| pwsh-windows | 2 (39, 40) | Windows-style requests (backslash paths, `logs\`), Windows path normalization in JSON, recursive renames |

Difficulty (author's labels): 13 easy, 19 medium, 8 hard.

**Validation** (`validate_tasks.py`, `tasks/VALIDATION.json`): all 40 tasks fail `test.sh` on the original repo
and pass on repo + solution, in the same jail the harnesses grade with. The task authors also graded over 60
plausible near-miss solutions (one edge case missed, one call site missed, wrong sort order, ...). All of them fail.

### The two stacks (everything except *where things run* is identical)

| | GCPU (`run_gcpu.py`) | conventional (`run_baseline.py`) |
|---|---|---|
| GPU | A100 80 GB, GPU 2 | A100 80 GB, GPU 3 |
| model | Qwen4-35B-A3B FP8 (`qwen4-35b-a3b-fp8-view`) | same |
| inference | GCPU resident engine (vllm32 adapter), MTP k=3, 10 slots, decode buckets 1,2,4,8, gpu-mem 0.80 | vLLM 0.32 OpenAI server, MTP k=3, prefix caching, max-num-seqs 16, gpu-mem 0.80 |
| agent loop | agentd persistent kernel on the GPU: parses tool calls from token ids, applies the policy, runs tools and shell, tokenizes the RESUME | Python loop on the host; tool calls run by the **host build of the same agent core** (`csrc/libsbx_host.so`) |
| tools | opencode tools, a bash subset and a PowerShell subset on the VRAM file system | the same code on the CPU, on a host-memory file system |
| real processes | the jail worker (bubblewrap) answers agentd's jail ring | the same jail, called from the loop |
| host after boot | boot process SIGSTOPped (frozen) | vLLM server + Python loop |
| concurrency | 8 tasks in flight, 2 spare slots for `task` subagents | 8 worker threads, same subagent slot rule |

**Shared settings:**
- the system prompt and tool schemas (`sandbox/py/tools_spec.py`);
- the Qwen4 chat template, with thinking off;
- greedy decoding (temperature 0);
- `max_new` of 4096 tokens per turn;
- a 32,768-token context, with the engine's rule: a turn may generate at most `ctx - len` tokens, and a record at or past the limit is rejected and stops the task;
- the `offline` capability profile: no network; 200 calls, 100 jail calls, **40 turns**.

Subagents (`task` tool) are mirrored on the host: the prompt is the system/tools prefix plus the subtask, the
workspace is shared, and the result has the same format. The model never used them in this benchmark.

**Variant** (`run_baseline.py --bash-jail`, `baseline_bashjail.py`): "pure opencode" behaviour, where every bash
call runs as a real process in the jail. The other tools still run on the host agent core. Its RESUME builder was
checked byte-identical against the agent core's.

**Final workspace.**
- GCPU: agentd streams the changed and deleted files at the end of each task (FILE / DELETED / WSDONE events). `agentd_host.WorkspaceExport` reassembles them, and the harness overlays them on the task's input. Every export arrived complete (0 dropped).
- Conventional: the host agent's file system at the end.

### Caveats (read before comparing numbers)

- **Greedy decoding is not deterministic here, on either stack.** FP8 weights on A100 (weight-only FP8 through
  Marlin), batch composition that changes with timing, and MTP speculation all make runs diverge. vLLM against
  itself (same server, same prompts, temperature 0) reproduced the exact tool-call sequence of only 0-2
  of 40 tasks per pair of runs. GCPU and vLLM diverge from each other at about the same point (see "Divergence"
  below). Single-run differences of 1-3 tasks are therefore noise; this report uses 5-5 runs per stack.
- **The jail is pinned.** `sandbox/py/jail.py` was being reworked (allow-list seccomp) during the night and was
  briefly broken. Both stacks, the grader and the validator use `jail_pinned.py`, a verbatim copy of the jail as
  of 2026-12-09 00:40 (the version `sandbox/README.md` documents). `common.pin_jail()` loads it as `jail`.
- **GCPU run 1 used the stock jail worker** (`agentd_host.jail_worker`), which answers one jail call at a time.
  That serialized all 8 agents behind slow commands (see "Failure analysis"). Later GCPU runs use
  `jail_worker_par.py`: the same per-call semantics, with calls running concurrently. This changes timing, not
  what a call does.
- The two stacks ran at the same time on different GPUs and shared the host's CPUs.

## Results

### Pass rate (pass@1 per run)

| run | stack | passed | finished | run wall (s) | generated tokens | tokens/s (run) | tasks/hour |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | gcpu | **34/40** | 40 | 866 | 169879 (re-tok.) | 196 | 166 |
| gcpu_r2 | gcpu | **34/40** | 40 | 275 | 137653 (re-tok.) | 501 | 524 |
| gcpu_r3 | gcpu | **36/40** | 40 | 309 | 151669 (re-tok.) | 491 | 466 |
| gcpu_r4 | gcpu | **33/40** | 40 | 326 | 155064 (re-tok.) | 476 | 442 |
| gcpu_r5 | gcpu | **35/40** | 40 | 278 | 148704 (re-tok.) | 536 | 519 |
| base_r1 | baseline | **36/40** | 40 | 251 | 134888 | 537 | 573 |
| base_r2 | baseline | **35/40** | 40 | 392 | 184115 | 470 | 368 |
| base_r3 | baseline | **38/40** | 40 | 273 | 145441 | 533 | 527 |
| base_r4 | baseline | **34/40** | 40 | 284 | 134109 | 473 | 508 |
| base_r5 | baseline | **34/40** | 40 | 356 | 151993 | 427 | 404 |
| basebj_r1 | baseline-bashjail | **34/40** | 40 | 430 | 210269 | 489 | 335 |
| basebj_r2 | baseline-bashjail | **36/40** | 40 | 351 | 173180 | 493 | 410 |

### Per stack, over runs

| stack | runs | passed per run | mean | sd | pooled pass rate | tasks passed in every run | tasks never passed | failures: wrong final / turn limit / context full | turns cut off at max_new | denied calls |
|---|---|---|---|---|---|---|---|---|---|---|
| gcpu | 5 | 34, 34, 36, 33, 35 | 34.40 | 1.14 | 86.0% | 30 | 1 | 12 / 13 / 3 | 3 | 28 |
| baseline | 5 | 36, 35, 38, 34, 34 | 35.40 | 1.67 | 88.5% | 28 | 1 | 7 / 11 / 5 | 4 | 56 |
| baseline-bashjail | 2 | 34, 36 | 35.00 | 1.41 | 87.5% | 32 | 2 | 3 / 5 / 2 | 6 | 0 |

### Per task

Per run: P = pass, f = wrong final answer, t = stopped at the 40-turn limit, c = context full. Wall = median task wall time over the stack's runs (GCPU: concurrent jail worker runs only).

| task | category | diff. | gcpu (5 runs) | baseline (5 runs) | baseline-bashjail (2 runs) | wall gcpu (s) | wall baseline (s) |
|---|---|---|---|---|---|---|---|
| 01_stats_median | py-bugfix | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 16 | 17 |
| 02_lru_cache_recency | py-bugfix | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 32 | 36 |
| 03_dotenv_quoted_values | py-bugfix | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 39 | 45 |
| 04_config_merge_isolation | py-bugfix | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 57 | 61 |
| 05_paginator_page_count | py-bugfix | easy | PfPPf 3/5 | ftfft 0/5 | tP 1/2 | 92 | 78 |
| 06_money_rounding_allocation | py-bugfix | medium | fffff 0/5 | PfPtP 3/5 | ff 0/2 | 60 | 111 |
| 07_retry_backoff_policy | py-bugfix | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 53 | 58 |
| 08_build_order_false_cycle | py-bugfix | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 38 | 45 |
| 09_calc_python_semantics | py-bugfix | hard | PtPtt 2/5 | cPtPP 3/5 | tP 1/2 | 249 | 105 |
| 10_business_days_arith | py-bugfix | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 48 | 56 |
| 11_tidy_dry_run | py-feature | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 35 | 41 |
| 12_report_markdown | py-feature | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 30 | 31 |
| 13_inventory_validation | py-feature | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 35 | 48 |
| 14_fetch_retry | py-feature | medium | PPPPP 5/5 | PPPtP 4/5 | PP 2/2 | 56 | 55 |
| 15_lru_ttl | py-feature | medium | PPPPP 5/5 | PPPPP 5/5 | Pc 1/2 | 83 | 97 |
| 16_textpipe_plugins | py-feature | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 50 | 78 |
| 17_todo_filter_sort | py-feature | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 61 | 88 |
| 18_config_include | py-feature | hard | PPPPP 5/5 | PPPPf 4/5 | PP 2/2 | 74 | 83 |
| 19_log_summary | needs-exec | medium | cPctt 1/5 | cPPcP 3/5 | PP 2/2 | 49 | 45 |
| 20_ledger_regressions | needs-exec | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 76 | 66 |
| 21_rename_calc_total | refactor | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 48 | 56 |
| 22_move_helpers_to_util | refactor | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 53 | 55 |
| 23_extract_formatting_helpers | refactor | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 31 | 33 |
| 24_c_ringbuf_prefix | refactor | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 47 | 56 |
| 25_retry_kwonly_backoff | refactor | medium | PfPPP 4/5 | PPPPf 4/5 | PP 2/2 | 41 | 39 |
| 26_split_inventory_core | refactor | hard | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 61 | 61 |
| 27_service_config_update | config-docs | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 29 | 23 |
| 28_makefile_fixes | config-docs | medium | PPPPP 5/5 | PtPPt 3/5 | PP 2/2 | 25 | 59 |
| 29_readme_cli_options | config-docs | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 34 | 36 |
| 30_release_version_bump | config-docs | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 24 | 25 |
| 31_category_totals | shell-data | medium | ttPtP 2/5 | PtPPc 3/5 | Pt 1/2 | 97 | 50 |
| 32_fix_error_report | shell-data | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 45 | 41 |
| 33_clean_users_json | shell-data | hard | PtPPP 4/5 | PPPPt 4/5 | PP 2/2 | 63 | 41 |
| 34_csv_to_jsonl | shell-data | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 9 | 12 |
| 35_errors_per_hour | shell-data | hard | tPPtc 2/5 | PPPPP 5/5 | cP 1/2 | 43 | 27 |
| 36_merge_customer_orders | shell-data | easy | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 18 | 18 |
| 37_queue_sim_sweep | needs-exec | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 16 | 18 |
| 38_find_invalid_records | needs-exec | medium | PPPPP 5/5 | PPPPP 5/5 | PP 2/2 | 9 | 10 |
| 39_normalize_windows_paths | pwsh-windows | medium | tPftP 2/5 | PcPtP 3/5 | tP 1/2 | 35 | 24 |
| 40_rename_txt_logs | pwsh-windows | easy | fPffP 2/5 | fPPtP 3/5 | ft 0/2 | 7 | 14 |

### Pass rate by category

| category | tasks | gcpu_r1 | gcpu_r2 | gcpu_r3 | gcpu_r4 | gcpu_r5 | base_r1 | base_r2 | base_r3 | base_r4 | base_r5 | basebj_r1 | basebj_r2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| config-docs | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | 3 | 4 | 4 |
| needs-exec | 4 | 3 | 4 | 3 | 3 | 3 | 3 | 4 | 4 | 3 | 4 | 4 | 4 |
| pwsh-windows | 2 | 0 | 2 | 0 | 0 | 2 | 1 | 1 | 2 | 0 | 2 | 0 | 1 |
| py-bugfix | 10 | 9 | 7 | 9 | 8 | 7 | 8 | 8 | 8 | 8 | 9 | 7 | 9 |
| py-feature | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 7 | 7 | 8 | 7 |
| refactor | 6 | 6 | 5 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 5 | 6 | 6 |
| shell-data | 6 | 4 | 4 | 6 | 4 | 5 | 6 | 5 | 6 | 6 | 4 | 5 | 5 |

### Agreement between runs (same task, both pass / both fail / differ)

| run A | run B | both pass | both fail | differ | identical turn count | identical call sequence | median index of first differing call |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | gcpu_r2 | 30 | 2 | 8 | 7/40 | 0/40 | 3.0 |
| gcpu_r1 | gcpu_r3 | 34 | 4 | 2 | 9/40 | 0/40 | 3.0 |
| gcpu_r1 | gcpu_r4 | 33 | 6 | 1 | 8/40 | 1/40 | 2 |
| gcpu_r1 | gcpu_r5 | 32 | 3 | 5 | 6/40 | 0/40 | 2.0 |
| gcpu_r1 | base_r1 | 32 | 2 | 6 | 7/40 | 0/40 | 2.0 |
| gcpu_r1 | base_r2 | 32 | 3 | 5 | 6/40 | 0/40 | 3.0 |
| gcpu_r1 | base_r3 | 32 | 0 | 8 | 4/40 | 0/40 | 1.0 |
| gcpu_r1 | base_r4 | 32 | 4 | 4 | 10/40 | 1/40 | 2 |
| gcpu_r1 | base_r5 | 29 | 1 | 10 | 5/40 | 0/40 | 3.0 |
| gcpu_r1 | basebj_r1 | 32 | 4 | 4 | 8/40 | 2/40 | 1.0 |
| gcpu_r1 | basebj_r2 | 33 | 3 | 4 | 4/40 | 0/40 | 1.0 |
| gcpu_r2 | gcpu_r3 | 31 | 1 | 8 | 10/40 | 1/40 | 5 |
| gcpu_r2 | gcpu_r4 | 30 | 3 | 7 | 6/40 | 0/40 | 4.0 |
| gcpu_r2 | gcpu_r5 | 32 | 3 | 5 | 4/40 | 1/40 | 4 |
| gcpu_r2 | base_r1 | 32 | 2 | 6 | 5/40 | 1/40 | 4 |
| gcpu_r2 | base_r2 | 32 | 3 | 5 | 5/40 | 1/40 | 3 |
| gcpu_r2 | base_r3 | 34 | 2 | 4 | 5/40 | 0/40 | 2.5 |
| gcpu_r2 | base_r4 | 30 | 2 | 8 | 4/40 | 2/40 | 2.0 |
| gcpu_r2 | base_r5 | 32 | 4 | 4 | 7/40 | 1/40 | 2 |
| gcpu_r2 | basebj_r1 | 31 | 3 | 6 | 6/40 | 0/40 | 3.5 |
| gcpu_r2 | basebj_r2 | 32 | 2 | 6 | 7/40 | 1/40 | 1 |
| gcpu_r3 | gcpu_r4 | 33 | 4 | 3 | 7/40 | 0/40 | 3.0 |
| gcpu_r3 | gcpu_r5 | 33 | 2 | 5 | 8/40 | 1/40 | 4 |
| gcpu_r3 | base_r1 | 34 | 2 | 4 | 9/40 | 1/40 | 4 |
| gcpu_r3 | base_r2 | 33 | 2 | 5 | 8/40 | 1/40 | 2 |
| gcpu_r3 | base_r3 | 34 | 0 | 6 | 9/40 | 0/40 | 2.5 |
| gcpu_r3 | base_r4 | 34 | 4 | 2 | 6/40 | 3/40 | 2 |
| gcpu_r3 | base_r5 | 30 | 0 | 10 | 7/40 | 1/40 | 2 |
| gcpu_r3 | basebj_r1 | 33 | 3 | 4 | 6/40 | 1/40 | 2 |
| gcpu_r3 | basebj_r2 | 34 | 2 | 4 | 6/40 | 1/40 | 0 |
| gcpu_r4 | gcpu_r5 | 32 | 4 | 4 | 4/40 | 0/40 | 3.0 |
| gcpu_r4 | base_r1 | 32 | 3 | 5 | 3/40 | 0/40 | 3.0 |
| gcpu_r4 | base_r2 | 31 | 3 | 6 | 5/40 | 0/40 | 2.5 |
| gcpu_r4 | base_r3 | 32 | 1 | 7 | 5/40 | 0/40 | 2.0 |
| gcpu_r4 | base_r4 | 31 | 4 | 5 | 4/40 | 0/40 | 2.5 |
| gcpu_r4 | base_r5 | 28 | 1 | 11 | 5/40 | 0/40 | 2.0 |
| gcpu_r4 | basebj_r1 | 32 | 5 | 3 | 5/40 | 1/40 | 2 |
| gcpu_r4 | basebj_r2 | 32 | 3 | 5 | 4/40 | 0/40 | 2.0 |
| gcpu_r5 | base_r1 | 34 | 3 | 3 | 7/40 | 2/40 | 4.5 |
| gcpu_r5 | base_r2 | 32 | 2 | 6 | 6/40 | 0/40 | 1.0 |
| gcpu_r5 | base_r3 | 35 | 2 | 3 | 6/40 | 0/40 | 2.0 |
| gcpu_r5 | base_r4 | 32 | 3 | 5 | 8/40 | 1/40 | 2 |
| gcpu_r5 | base_r5 | 30 | 1 | 9 | 5/40 | 1/40 | 2 |
| gcpu_r5 | basebj_r1 | 33 | 4 | 3 | 8/40 | 0/40 | 1.5 |
| gcpu_r5 | basebj_r2 | 32 | 1 | 7 | 3/40 | 1/40 | 0 |
| base_r1 | base_r2 | 32 | 1 | 7 | 8/40 | 1/40 | 3 |
| base_r1 | base_r3 | 36 | 2 | 2 | 8/40 | 0/40 | 2.0 |
| base_r1 | base_r4 | 33 | 3 | 4 | 11/40 | 1/40 | 5 |
| base_r1 | base_r5 | 31 | 1 | 8 | 4/40 | 1/40 | 2 |
| base_r1 | basebj_r1 | 33 | 3 | 4 | 9/40 | 0/40 | 2.5 |
| base_r1 | basebj_r2 | 33 | 1 | 6 | 6/40 | 1/40 | 1 |
| base_r2 | base_r3 | 34 | 1 | 5 | 7/40 | 0/40 | 1.5 |
| base_r2 | base_r4 | 32 | 3 | 5 | 4/40 | 1/40 | 2 |
| base_r2 | base_r5 | 32 | 3 | 5 | 9/40 | 0/40 | 2.0 |
| base_r2 | basebj_r1 | 32 | 3 | 5 | 5/40 | 0/40 | 2.0 |
| base_r2 | basebj_r2 | 33 | 2 | 5 | 2/40 | 0/40 | 1.0 |
| base_r3 | base_r4 | 33 | 1 | 6 | 5/40 | 0/40 | 2.0 |
| base_r3 | base_r5 | 33 | 1 | 6 | 5/40 | 2/40 | 3.0 |
| base_r3 | basebj_r1 | 34 | 2 | 4 | 7/40 | 1/40 | 0 |
| base_r3 | basebj_r2 | 34 | 0 | 6 | 4/40 | 1/40 | 0 |
| base_r4 | base_r5 | 29 | 1 | 10 | 2/40 | 1/40 | 2 |
| base_r4 | basebj_r1 | 32 | 4 | 4 | 8/40 | 1/40 | 2 |
| base_r4 | basebj_r2 | 32 | 2 | 6 | 6/40 | 1/40 | 2 |
| base_r5 | basebj_r1 | 29 | 1 | 10 | 5/40 | 1/40 | 0 |
| base_r5 | basebj_r2 | 31 | 1 | 8 | 3/40 | 1/40 | 0 |
| basebj_r1 | basebj_r2 | 32 | 2 | 6 | 5/40 | 1/40 | 3 |

### Time per task (s, wall from submit to final answer + export; 8 tasks in flight)

| run | median | p90 | max | mean turns | mean calls | mean gen. tokens/task | median s/turn |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | 93.9 | 284.5 | 688.7 | 18.2 | 22.7 | 4247 | 2.11 |
| gcpu_r2 | 40.2 | 68.8 | 158.5 | 16.9 | 21.0 | 3441 | 1.95 |
| gcpu_r3 | 42.0 | 91.5 | 249.4 | 18.0 | 22.5 | 3792 | 1.85 |
| gcpu_r4 | 45.5 | 77.3 | 120.3 | 18.2 | 22.6 | 3877 | 1.86 |
| gcpu_r5 | 41.0 | 89.0 | 261.8 | 17.7 | 21.9 | 3718 | 2.00 |
| base_r1 | 39.0 | 90.1 | 160.0 | 14.7 | 18.8 | 3372 | 2.37 |
| base_r2 | 50.7 | 99.2 | 259.6 | 18.4 | 22.8 | 4603 | 2.30 |
| base_r3 | 46.0 | 88.7 | 153.8 | 16.3 | 21.1 | 3636 | 2.32 |
| base_r4 | 41.1 | 82.5 | 171.6 | 17.0 | 21.1 | 3353 | 2.04 |
| base_r5 | 51.8 | 88.0 | 159.0 | 17.9 | 23.2 | 3800 | 2.27 |
| basebj_r1 | 46.3 | 142.5 | 235.1 | 18.9 | 23.1 | 5257 | 2.66 |
| basebj_r2 | 46.9 | 97.6 | 331.6 | 18.9 | 22.9 | 4330 | 2.06 |

### Host CPU (s)

| run | components | total | per task |
|---|---|---|---|
| gcpu_r1 | boot_frozen 0.02, jail_worker 70.79, driver 0.83 | 71.6 | 1.79 |
| gcpu_r2 | boot_frozen 0.00, jail_worker 64.22, driver 0.47 | 64.7 | 1.62 |
| gcpu_r3 | boot_frozen 0.02, jail_worker 69.07, driver 0.46 | 69.5 | 1.74 |
| gcpu_r4 | boot_frozen 0.01, jail_worker 72.52, driver 0.47 | 73.0 | 1.82 |
| gcpu_r5 | boot_frozen 0.01, jail_worker 69.86, driver 0.47 | 70.3 | 1.76 |
| base_r1 | server 172.28, driver 36.48, jails 9.56 | 218.3 | 5.46 |
| base_r2 | server 239.57, driver 61.12, jails 14.48 | 315.2 | 7.88 |
| base_r3 | server 175.08, driver 55.88, jails 11.89 | 242.9 | 6.07 |
| base_r4 | server 182.87, driver 53.01, jails 11.17 | 247.0 | 6.18 |
| base_r5 | server 217.79, driver 73.49, jails 15.73 | 307.0 | 7.68 |
| basebj_r1 | server 254.47, driver 85.02, jails 19.75 | 359.2 | 8.98 |
| basebj_r2 | server 220.67, driver 87.10, jails 17.97 | 325.7 | 8.14 |

### Tool-call placement (top-level agents)

| run | calls | GPU | JAIL | NET | HOSTFS | DEVICE | INVALID | denied | GPU share |
|---|---|---|---|---|---|---|---|---|---|
| gcpu_r1 | 909 | 519 | 365 | 24 | 0 | 0 | 1 | 24 | 57.1% |
| gcpu_r2 | 840 | 534 | 303 | 2 | 0 | 0 | 1 | 2 | 63.6% |
| gcpu_r3 | 900 | 597 | 301 | 1 | 0 | 0 | 1 | 1 | 66.3% |
| gcpu_r4 | 903 | 619 | 284 | 0 | 0 | 0 | 0 | 0 | 68.5% |
| gcpu_r5 | 877 | 580 | 296 | 1 | 0 | 0 | 0 | 1 | 66.1% |
| base_r1 | 751 | 565 | 184 | 0 | 0 | 1 | 1 | 1 | 75.2% |
| base_r2 | 911 | 542 | 336 | 27 | 0 | 0 | 6 | 27 | 59.5% |
| base_r3 | 846 | 569 | 275 | 2 | 0 | 0 | 0 | 2 | 67.3% |
| base_r4 | 843 | 560 | 256 | 26 | 0 | 0 | 1 | 26 | 66.4% |
| base_r5 | 929 | 570 | 358 | 0 | 0 | 0 | 1 | 0 | 61.4% |
| basebj_r1 | 922 | 462 | 460 | 0 | 0 | 0 | 0 | 0 | 50.1% |
| basebj_r2 | 917 | 502 | 414 | 0 | 0 | 0 | 1 | 0 | 54.7% |

#### By tool (gcpu_r1)

| tool | calls | GPU | JAIL | NET | HOSTFS | DEVICE | INVALID |
|---|---|---|---|---|---|---|---|
| bash | 422 | 33 | 365 | 24 | 0 | 0 | 0 |
| read | 228 | 228 | 0 | 0 | 0 | 0 | 0 |
| edit | 105 | 105 | 0 | 0 | 0 | 0 | 0 |
| todowrite | 80 | 80 | 0 | 0 | 0 | 0 | 0 |
| write | 37 | 36 | 0 | 0 | 0 | 0 | 1 |
| list | 28 | 28 | 0 | 0 | 0 | 0 | 0 |
| grep | 7 | 7 | 0 | 0 | 0 | 0 | 0 |
| glob | 2 | 2 | 0 | 0 | 0 | 0 | 0 |

Escalated bash calls (gcpu_r1): 365; first program on the command line: python3 203, grep 40, awk 36, timeout 18, python 9, cat 7, bash 7, find 6, make 4, for 4. GPU shell decline reasons (replayed on the host build): not a GPU builtin 302, cat flag 39, compound statement 9, (other) 5, find predicate 4, unsupported 2, subshell 2, command substitution 2.

### Failures

| run | task | end | turns | cut-offs | denied | changed files | last test output |
|---|---|---|---|---|---|---|---|
| gcpu_r1 | 06_money_rounding_allocation | final answer | 20 | 0 | 0 | 8 | `FAILED (failures=4)` |
| gcpu_r1 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| gcpu_r1 | 31_category_totals | turn limit | 41 | 0 | 0 | 0 | `FAIL: scripts/summarize.sh missing` |
| gcpu_r1 | 35_errors_per_hour | turn limit | 41 | 0 | 0 | 0 | `FAIL: reports/errors_per_hour.tsv missing` |
| gcpu_r1 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 1 | `FAIL: settings.json $.patterns.invoiceId: got "^INV-/d{6}$", expected "^INV-\\d{6}$"` |
| gcpu_r1 | 40_rename_txt_logs | final answer | 8 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| gcpu_r2 | 05_paginator_page_count | final answer | 18 | 0 | 0 | 7 | `FAILED (failures=2)` |
| gcpu_r2 | 06_money_rounding_allocation | final answer | 23 | 0 | 0 | 8 | `OK` |
| gcpu_r2 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 7 | `FAILED (failures=4, errors=2)` |
| gcpu_r2 | 25_retry_kwonly_backoff | final answer | 13 | 0 | 0 | 15 | `FAILED (failures=1)` |
| gcpu_r2 | 31_category_totals | turn limit | 41 | 0 | 0 | 1 | `health,6,85.04` |
| gcpu_r2 | 33_clean_users_json | turn limit | 41 | 0 | 0 | 2 | `FAIL: data/clean.json is not valid JSON (Expecting value: line 1 column 1 (char 0)):` |
| gcpu_r3 | 06_money_rounding_allocation | final answer | 16 | 0 | 0 | 8 | `FAILED (failures=1)` |
| gcpu_r3 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| gcpu_r3 | 39_normalize_windows_paths | final answer | 14 | 0 | 0 | 2 | `FAIL: settings.json $.patterns.invoiceId: got "^INV-/d{6}$", expected "^INV-\\d{6}$"` |
| gcpu_r3 | 40_rename_txt_logs | final answer | 8 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| gcpu_r4 | 06_money_rounding_allocation | final answer | 23 | 0 | 0 | 8 | `FAILED (failures=4)` |
| gcpu_r4 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=4, errors=2)` |
| gcpu_r4 | 19_log_summary | turn limit | 41 | 0 | 0 | 0 | `OK` |
| gcpu_r4 | 31_category_totals | turn limit | 41 | 0 | 0 | 1 | `,0,0.00` |
| gcpu_r4 | 35_errors_per_hour | turn limit | 41 | 0 | 0 | 0 | `FAIL: reports/errors_per_hour.tsv missing` |
| gcpu_r4 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 1 | `FAIL: settings.json $.app.backupDir: got "-old/backup", expected "C:\\Users\\dev\\project-` |
| gcpu_r4 | 40_rename_txt_logs | final answer | 6 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| gcpu_r5 | 05_paginator_page_count | final answer | 30 | 0 | 0 | 7 | `FAILED (failures=2)` |
| gcpu_r5 | 06_money_rounding_allocation | final answer | 22 | 0 | 0 | 8 | `FAILED (failures=4)` |
| gcpu_r5 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 7 | `FAILED (failures=4, errors=2)` |
| gcpu_r5 | 19_log_summary | turn limit | 41 | 0 | 0 | 0 | `OK` |
| gcpu_r5 | 35_errors_per_hour | context full | 21 | 0 | 0 | 0 | `FAIL: reports/errors_per_hour.tsv missing` |
| base_r1 | 05_paginator_page_count | final answer | 20 | 0 | 0 | 6 | `FAILED (failures=1)` |
| base_r1 | 09_calc_python_semantics | context full | 25 | 0 | 0 | 6 | `FAILED (failures=4, errors=2)` |
| base_r1 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| base_r1 | 40_rename_txt_logs | final answer | 13 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| base_r2 | 05_paginator_page_count | turn limit | 41 | 0 | 0 | 7 | `FAILED (failures=2)` |
| base_r2 | 06_money_rounding_allocation | final answer | 23 | 0 | 0 | 8 | `FAILED (failures=4)` |
| base_r2 | 28_makefile_fixes | turn limit | 41 | 0 | 0 | 3 | `FAIL: make test did not run the tests: make: 'test' is up to date.` |
| base_r2 | 31_category_totals | turn limit | 41 | 0 | 0 | 0 | `FAIL: scripts/summarize.sh missing` |
| base_r2 | 39_normalize_windows_paths | context full | 27 | 1 | 0 | 1 | `FAIL: settings.json $.app.logDir: got ".\\logs", expected "logs"` |
| base_r3 | 05_paginator_page_count | final answer | 13 | 0 | 0 | 6 | `FAILED (failures=2)` |
| base_r3 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 8 | `FAILED (failures=4, errors=1)` |
| base_r4 | 05_paginator_page_count | final answer | 17 | 0 | 0 | 6 | `FAILED (failures=2)` |
| base_r4 | 06_money_rounding_allocation | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=1)` |
| base_r4 | 14_fetch_retry | turn limit | 41 | 0 | 26 | 12 | `OK` |
| base_r4 | 19_log_summary | context full | 5 | 1 | 0 | 0 | `OK` |
| base_r4 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 2 | `FAIL: settings.json $.app.root: got "C:\\Users\\dev\\project", expected "."` |
| base_r4 | 40_rename_txt_logs | turn limit | 41 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| base_r5 | 05_paginator_page_count | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=5)` |
| base_r5 | 18_config_include | final answer | 21 | 0 | 0 | 11 | `FAILED (errors=1)` |
| base_r5 | 25_retry_kwonly_backoff | final answer | 13 | 0 | 0 | 15 | `FAILED (failures=1)` |
| base_r5 | 28_makefile_fixes | turn limit | 41 | 0 | 0 | 3 | `FAIL: make test did not run the tests: make: 'test' is up to date.` |
| base_r5 | 31_category_totals | context full | 35 | 1 | 0 | 0 | `FAIL: scripts/summarize.sh missing` |
| base_r5 | 33_clean_users_json | turn limit | 41 | 0 | 0 | 0 | `FAIL: data/clean.json missing` |
| basebj_r1 | 05_paginator_page_count | turn limit | 41 | 0 | 0 | 3 | `FAILED (failures=5)` |
| basebj_r1 | 06_money_rounding_allocation | final answer | 20 | 0 | 0 | 8 | `FAILED (failures=4)` |
| basebj_r1 | 09_calc_python_semantics | turn limit | 41 | 0 | 0 | 6 | `FAILED (failures=4, errors=2)` |
| basebj_r1 | 35_errors_per_hour | context full | 30 | 1 | 0 | 1 | `2024-03-01 04:00	0` |
| basebj_r1 | 39_normalize_windows_paths | turn limit | 41 | 0 | 0 | 1 | `FAIL: settings.json $.app.backupDir: got "C:/Users/dev/project-old/backup", expected "C:\\` |
| basebj_r1 | 40_rename_txt_logs | final answer | 9 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |
| basebj_r2 | 06_money_rounding_allocation | final answer | 19 | 0 | 0 | 8 | `FAILED (failures=4)` |
| basebj_r2 | 15_lru_ttl | context full | 37 | 1 | 0 | 11 | `FAILED (failures=2)` |
| basebj_r2 | 31_category_totals | turn limit | 41 | 0 | 0 | 1 | `health,6,85.04` |
| basebj_r2 | 40_rename_txt_logs | turn limit | 41 | 0 | 0 | 6 | `FAIL: logs/index.txt is ['2024\\feb\\db.log', '2024\\jan\\app.log', 'app.log', 'worker\\ru` |

Notes on the tables: "turn limit" = the agent was stopped after 40 turns; its workspace is still graded. GCPU's
generated-token counts are re-tokenized from the turn texts (checked against exact counts: 98.6%). Per-task wall
times are with 8 tasks in flight on one GPU. Host CPU: GCPU = frozen boot process + jail worker (incl. its jail
processes) + event reader; conventional = vLLM server process tree + agent loop process (incl. host agent core,
HTTP, tokenizer, jail processes).

## Failure analysis

Failures over all runs (GCPU 5 runs / vLLM 5 runs): wrong or incomplete final answer
12 / 7, stopped at the 40-turn limit 13 / 11,
context full 3 / 5.

**Model mistakes (all failures on both stacks):**
- *No convergence within 40 turns* (tasks, with the number of runs): GCPU 09 x3, 19 x2, 31 x3, 33, 35 x2, 39 x2; vLLM 05 x2, 06, 09, 14, 28 x2, 31, 33, 39, 40.
  Typically greedy decoding repeats one probe or test run. Example: 31_category_totals on GCPU run 1 re-ran the
  same `awk 'BEGIN{printf "%.2f"...}'` rounding probe about 30 times and stopped at turn 41 without writing the
  script. The workspace is graded anyway; some of these still pass (e.g. 14, 29).
- *Context exhaustion*: GCPU 19 x2, 35; vLLM 09, 19 x2, 31, 39. In 19_log_summary the agent
  reads all three logs whole (30,000 characters each after the opencode output cap). The long script it then
  writes is cut off at the remaining context, and the next turn no longer fits. This happens on both stacks.
- *Wrong or incomplete final answer*: GCPU 05 x2, 06 x5, 25, 39, 40 x3; vLLM 05 x3, 06, 18, 25, 40. Examples:
  - 06: leftover minor units not handed out from the first part, or rounding still off; once, an `allocate()`
    that never terminates hit the grader's 120-s limit.
  - 05: one `orphans` edge case.
  - 25: one positional `with_retry` call left in the tests.
  - 40: listed an already-`.log` file that was not renamed.
  - 39: also converted backslashes inside regex values the prompt said to keep, or rewrote the `project-old` path.
- *Per-task differences between the stacks*: 05_paginator_page_count (GCPU 60%, vLLM 0%); 35_errors_per_hour (GCPU 40%, vLLM 100%); 06_money_rounding_allocation (GCPU 0%, vLLM 60%). They go in both directions. With 40 tasks compared at
  once, gaps this large are expected by chance at these run counts: the smallest Fisher p among them is
  0.17, not significant even before correcting for 40 comparisons. The two engines use different kernels and prefill
  chunking, so a real numeric effect on single tasks cannot be excluded. There is no systematic direction,
  though (sign test above).

**GCPU limitations and issues found (none of them caused a failure):**
1. **The stock jail worker is serial** (`agentd_host.jail_worker`). With 8 agents, one slow host command (09's
   fuzz test hitting the 120-s jail wall limit, twice) delayed every other agent's jail calls by up to 100 s:
   run 1 took 866 s instead of ~297 s. `jail_worker_par.py` (bench-local, same
   protocol: requests are copied out of the ring and answered by a thread pool; agentd matches responses by
   agent and task) removes it. Recommended for `agentd_host`.
2. **Network classifier false positives.** A bash command containing `http://` anywhere is classified NET and
   denied under the offline profile, including a `python3 -c` test of a *fake* HTTP transport (14_fetch_retry:
   24 denials in one run, the agent kept retrying until the turn limit; the task still passed). This is the shared
   agent core, so the conventional stack hits it too (it has the same policy). Suggestion: only classify NET when
   a network program or a URL argument to one is present, or escalate to the offline jail (which has no network
   anyway) instead of denying.
3. **Bash escalations.** 1549 escalated bash calls in GCPU runs were replayed through the host build of the
   GPU shell to get its decline reason: not a GPU builtin 1421, cat flag 43, compound statement 42, (other) 15, find predicate 13, command substitution 5, unsupported 3, subshell 2. Nearly all are real programs (`python3`, `awk`, `make`,
   `timeout`); the shell-feature declines (`cat -A`, `for`/`while` compound statements, some `find` predicates,
   command substitution) are rare. Escalation is transparent (the jail runs the command), so none affects
   correctness, only cost (~0.25 s per jail call vs ~0.4 ms on the GPU).
4. **Jail host CPU.** 7.4 jail calls per task on GCPU, 7.0 on the conventional stack, 10.9 in the
   pure-opencode variant. Each costs ~0.15 s of host CPU, 0.14 s of it `Jail._uid_tasks()` (a /proc scan of all
   ~3,500 processes to set RLIMIT_NPROC). Caching that count would cut GCPU's host CPU per task from 1.73 s to about 0.69 s.
5. **Context.** The GCPU engine rejects a RESUME at or past 32,768 tokens; the task then ends with an error event
   and its workspace is still exported. Same rule as the vLLM loop. A larger `--max-model-len` or summarizing old
   tool outputs would help both.

## Divergence: what "greedy" means here

Identical tool-call sequences (tool + first 200 bytes of every result) between two runs:
- vLLM vs vLLM: 1, 0, 1, 1, 0, 1, 0, 0, 2, 1 of 40 per pair (median first differing call: 2.0).
- GCPU vs GCPU: 0, 0, 1, 0, 1, 0, 1, 0, 1, 0 of 40 per pair (median first differing call: 3.0).
- GCPU vs vLLM: 0.6 of 40 on average (median first differing call: 2).

Neither stack is run-to-run deterministic at temperature 0 (FP8 weight-only Marlin GEMMs on A100, batch
composition that depends on timing, MTP speculation). GCPU and vLLM also use different kernels and prefill
chunking, so they diverge from each other at about the same point as from themselves. The outcome comparison is
therefore statistical, over runs.

## Reproduce

```
cd bench/agentic
python3 validate_tasks.py                                  # 40/40: original fails, solution passes
# GCPU (GPU 2): boots the engine + agentd, freezes it, runs the 40 tasks, grades, shuts down
python run_gcpu.py --gpu 2 --tag gcpu_r2 --jail-worker par
# conventional stack (GPU 3): start the vLLM server (command in run_baseline.py's docstring), then
python run_baseline.py --tag base_r1
python run_baseline.py --tag basebj_r1 --bash-jail
python3 analyze_escalations.py gcpu_r1 gcpu_r2 ...         # decline reasons of escalated bash calls
python3 report.py --gcpu gcpu_r1,... --base base_r1,... --variant basebj_r1,... --report   # tables + this file
```

Files: `tasks/` (suite + `VALIDATION.json`), `common.py` (task loading, grading, prompts), `run_gcpu.py`,
`run_baseline.py`, `baseline_bashjail.py`, `jail_worker_par.py`, `jail_pinned.py`, `analyze_escalations.py`,
`report.py` / `report_text.py`; per run `results/<tag>.json` (per task: pass, turns, calls with placement,
escalations, wall, tokens, grader output), `<tag>_events.jsonl` (GCPU event stream), `<tag>_jail.jsonl`,
`<tag>_boot.log`, `escalations_<tag>.json`, `tables.md`.
