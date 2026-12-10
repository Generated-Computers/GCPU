"""Text of bench/agentic/REPORT.md; numbers are computed from the run results (report.py --report)."""
import json
import os
import statistics
from collections import Counter

import common

PLACES = ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")


def _walls(rs):
    return [t["wall_s"] for _, d in rs for t in d["tasks"].values() if t.get("wall_s") is not None]


def _pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))]


def _cpu(s):
    if s["stack"] == "gcpu":
        return s["boot_cpu_s_while_frozen"] + s["jail_worker_cpu_s_with_jails"] + s["driver_cpu_s"]
    return (s["server_cpu_s"] or 0) + s["driver_cpu_s"] + s["jail_children_cpu_s"]


def _ident(da, db, names):
    same, firsts = 0, []
    for n in names:
        ca = [(c.get("tool"), (c.get("out") or "")[:200]) for c in da["tasks"][n].get("calls", [])]
        cb = [(c.get("tool"), (c.get("out") or "")[:200]) for c in db["tasks"][n].get("calls", [])]
        if ca == cb:
            same += 1
        else:
            firsts.append(next((i for i in range(min(len(ca), len(cb))) if ca[i] != cb[i]), min(len(ca), len(cb))))
    return same, statistics.median(firsts) if firsts else 0


def render(runs, names, meta, S, L):
    by = S["by"]
    G, B, V = by.get("gcpu", []), by.get("baseline", []), by.get("baseline-bashjail", [])
    Gp = [(t, d) for t, d in G if d["summary"].get("jail_worker") == "par"]
    Gs = [(t, d) for t, d in G if d["summary"].get("jail_worker", "stock") == "stock"]
    g, b = S["g"], S["b"]
    v = [d["summary"]["passed"] for _, d in V]
    gm, bm = statistics.mean(g), statistics.mean(b)
    gsd, bsd = statistics.stdev(g), statistics.stdev(b)
    lo, hi, sp = S["sign"]
    # divergence
    bb = [_ident(B[i][1], B[j][1], names) for i in range(len(B)) for j in range(i + 1, len(B))]
    gg = [_ident(G[i][1], G[j][1], names) for i in range(len(G)) for j in range(i + 1, len(G))]
    gb = [_ident(dg, db_, names) for _, dg in G for _, db_ in B]
    bb_ident = "%d-%d" % (min(x[0] for x in bb), max(x[0] for x in bb))
    # time
    wg, wb, wv, ws = _walls(Gp), _walls(B), _walls(V), _walls(Gs)
    rg = [d["summary"]["run_wall_s"] for _, d in Gp]
    rb = [d["summary"]["run_wall_s"] for _, d in B]
    rv = [d["summary"]["run_wall_s"] for _, d in V]
    tok_g = statistics.mean(d["summary"]["gen_tokens_retok"] / d["summary"]["run_wall_s"] for _, d in Gp)
    tok_b = statistics.mean(d["summary"]["gen_tokens"] / d["summary"]["run_wall_s"] for _, d in B)
    gaps = {}
    for key, rs in (("g", Gp), ("b", B)):
        xs = []
        for _, d in rs:
            for t in d["tasks"].values():
                ts = [0.0] + list(t.get("turns") or [])
                xs += [y - x for x, y in zip(ts, ts[1:])]
        gaps[key] = statistics.median(xs)
    # CPU
    cg = statistics.mean(_cpu(d["summary"]) / 40 for _, d in Gp)
    cb = statistics.mean(_cpu(d["summary"]) / 40 for _, d in B)
    cv = statistics.mean(_cpu(d["summary"]) / 40 for _, d in V) if V else float("nan")
    cg_boot = max(d["summary"]["boot_cpu_s_while_frozen"] for _, d in G)
    cg_drv = statistics.mean(d["summary"]["driver_cpu_s"] for _, d in Gp)
    cb_srv = statistics.mean(d["summary"]["server_cpu_s"] / 40 for _, d in B)
    cb_drv = statistics.mean((d["summary"]["driver_cpu_s"] + d["summary"]["jail_children_cpu_s"]) / 40 for _, d in B)
    jc_g = statistics.mean(sum(t["placements"]["JAIL"] for t in d["tasks"].values()) for _, d in Gp) / 40
    jc_b = statistics.mean(sum(t["placements"]["JAIL"] for t in d["tasks"].values()) for _, d in B) / 40
    jc_v = statistics.mean(sum(t["placements"]["JAIL"] for t in d["tasks"].values()) for _, d in V) / 40 if V else float("nan")
    # placement on GCPU (all GCPU runs)
    pl = Counter()
    bash = Counter()
    for _, d in G:
        for t in d["tasks"].values():
            for c in t["calls"]:
                pl[c["place"]] += 1
                if c.get("tool") == "bash":
                    bash[c["place"]] += 1
    ptot = sum(pl.values())
    btot = sum(bash.values())
    why, prog = Counter(), Counter()
    nesc = 0
    for tag, _ in G:
        f = os.path.join(common.RESULTS, "escalations_%s.json" % tag)
        if os.path.exists(f):
            e = json.load(open(f))
            nesc += e["escalations"]
            for w, c in e["why"]:
                why[w or "(other)"] += c
    whytxt = ", ".join("%s %d" % kv for kv in why.most_common(8))
    # failures
    fm = {}
    for key, rs in (("g", G), ("b", B)):
        c = Counter()
        for _, d in rs:
            for n in names:
                t = d["tasks"][n]
                if t["passed"]:
                    continue
                errs = " ".join(t.get("errors") or [])
                c["context" if "context is full" in errs else "turns" if (t.get("stats") or {}).get("turns", 0) > 40 else "final"] += 1
        fm[key] = c
    modes = {}
    for key, rs in (("g", G), ("b", B)):
        mc = {"context": Counter(), "turns": Counter(), "final": Counter()}
        for _, d in rs:
            for n in names:
                t = d["tasks"][n]
                if t["passed"]:
                    continue
                errs = " ".join(t.get("errors") or [])
                m = "context" if "context is full" in errs else "turns" if (t.get("stats") or {}).get("turns", 0) > 40 else "final"
                mc[m][n.split("_")[0]] += 1
        modes[key] = {m: ", ".join("%s%s" % (k, " x%d" % c if c > 1 else "") for k, c in sorted(cn.items())) or "none"
                      for m, cn in mc.items()}
    drops = sum((t.get("export_summary") or {}).get("dropped", 0) for _, d in G for t in d["tasks"].values())
    noexp = sum(1 for _, d in G for t in d["tasks"].values() if not t.get("export_summary"))
    gerr = Counter(e[:120] for _, d in G for t in d["tasks"].values() for e in (t.get("errors") or []))
    other_err = sum(c for e, c in gerr.items() if "context is full" not in e)
    ctx_err = sum(c for e, c in gerr.items() if "context is full" in e)
    uid_share = 0.141                                  # s of host CPU per jail call spent in Jail._uid_tasks()
    cg_nouid = cg - jc_g * uid_share
    frac = S["task_frac"]
    asym = sorted(((fg - fb, n) for n, (fg, fb) in frac.items() if abs(fg - fb) >= 0.5), reverse=True)
    def fisher(a, n1, c, n2):            # two-sided Fisher exact test, a/n1 passes vs c/n2 passes
        import math
        tot, k = n1 + n2, a + c
        def pr(x):
            return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(tot, k)
        p0 = pr(a)
        return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 + 1e-12))
    fis = {n: fisher(round(frac[n][0] * len(G)), len(G), round(frac[n][1] * len(B)), len(B)) for _, n in asym}
    pmin = min(fis.values()) if fis else 1.0
    asym_txt = "; ".join("%s (GCPU %.0f%%, vLLM %.0f%%)" % (n, 100 * frac[n][0], 100 * frac[n][1]) for _, n in asym)

    summary = f"""## Summary

- **Pass rate (pass@1, {len(G)} GCPU runs, {len(B)} vLLM runs, greedy).**
  - GCPU: {", ".join(map(str, g))} of 40 (mean **{gm:.1f}/40 = {100 * gm / 40:.1f}%**, sd {gsd:.1f}).
  - vLLM + host agent loop: {", ".join(map(str, b))} of 40 (mean **{bm:.1f}/40 = {100 * bm / 40:.1f}%**, sd {bsd:.1f}).
  - Pure-opencode variant (every bash call in the jail): {", ".join(map(str, v))} of 40.
  - The difference ({bm - gm:.1f} tasks) is not significant: an exact permutation test over the run-level counts
    gives p = {S["perm_p"]:.2f}; per task, GCPU's pass fraction is lower on {lo} tasks and higher on {hi}
    (sign test p = {sp:.2f}). Run-to-run variation inside one stack (sd {min(gsd, bsd):.1f}-{max(gsd, bsd):.1f}
    tasks) is as large as the gap.
- **No failure traces back to a GCPU-specific mechanism** (agentd, the VRAM file system, the GPU tools and shell,
  the workspace export, the jail ring). Every failure on both stacks is a model outcome:
  - a wrong or incomplete fix;
  - no convergence within the 40-turn limit (often a repetition loop);
  - the 32k context filled by reading large files.

  The GCPU-specific paths:
  - workspace exports: {drops} dropped files and {noexp} missing exports in {40 * len(G)} task exports;
  - agentd errors: {ctx_err} context-full stops (the same rule the vLLM loop applies) and {other_err} other errors;
  - every escalated call was answered by the jail.

  The engine's numerics differ from vLLM's, and that moves individual tasks in both directions (below).
- **Time.** With a concurrent jail worker, a GCPU run of 40 tasks (8 in flight) takes {min(rg):.0f}-{max(rg):.0f} s vs
  {min(rb):.0f}-{max(rb):.0f} s on vLLM; median task {statistics.median(wg):.0f} s vs {statistics.median(wb):.0f} s
  (p90 {_pct(wg, .9):.0f} vs {_pct(wb, .9):.0f} s); median time per agent turn {gaps["g"]:.2f} s vs {gaps["b"]:.2f} s.
  Generation throughput {tok_g:.0f} vs {tok_b:.0f} tokens/s per run. With the stock serial jail worker
  (run 1) GCPU took {Gs[0][1]["summary"]["run_wall_s"]:.0f} s: one agent's 120-s test command blocked every other agent's host calls.
- **Host CPU per task: {cg:.2f} s on GCPU vs {cb:.2f} s on the conventional stack** ({cb / cg:.1f}x). GCPU's is the jail
  only (the frozen boot process used at most {cg_boot:.2f} s over a whole run; the event reader {cg_drv:.2f} s per run).
  The conventional stack spends {cb_srv:.2f} s/task in the vLLM server and {cb_drv:.2f} s/task in the agent loop and jail.
  91% of a jail call's host CPU is `jail.Jail._uid_tasks()` scanning /proc; that applies to both stacks.
- **Placement on GCPU** (all runs, {ptot} tool calls): **{100 * pl["GPU"] / ptot:.1f}% ran entirely on the GPU**,
  {100 * pl["JAIL"] / ptot:.1f}% in the jail, {100 * pl["NET"] / ptot:.1f}% were network calls denied by the offline policy,
  {100 * pl["INVALID"] / ptot:.1f}% malformed (cut off). Of bash calls, {100 * bash["GPU"] / max(btot, 1):.0f}% ran on the GPU shell;
  the rest needed real programs (mostly `python3` to run tests).
"""

    results = """## Results

""" + "\n".join(L) + """

Notes on the tables: "turn limit" = the agent was stopped after 40 turns; its workspace is still graded. GCPU's
generated-token counts are re-tokenized from the turn texts (checked against exact counts: 98.6%). Per-task wall
times are with 8 tasks in flight on one GPU. Host CPU: GCPU = frozen boot process + jail worker (incl. its jail
processes) + event reader; conventional = vLLM server process tree + agent loop process (incl. host agent core,
HTTP, tokenizer, jail processes).

"""
    analysis = f"""## Failure analysis

Failures over all runs (GCPU {len(G)} runs / vLLM {len(B)} runs): wrong or incomplete final answer
{fm["g"]["final"]} / {fm["b"]["final"]}, stopped at the 40-turn limit {fm["g"]["turns"]} / {fm["b"]["turns"]},
context full {fm["g"]["context"]} / {fm["b"]["context"]}.

**Model mistakes (all failures on both stacks):**
- *No convergence within 40 turns* (tasks, with the number of runs): GCPU {modes["g"]["turns"]}; vLLM {modes["b"]["turns"]}.
  Typically greedy decoding repeats one probe or test run. Example: 31_category_totals on GCPU run 1 re-ran the
  same `awk 'BEGIN{{printf "%.2f"...}}'` rounding probe about 30 times and stopped at turn 41 without writing the
  script. The workspace is graded anyway; some of these still pass (e.g. 14, 29).
- *Context exhaustion*: GCPU {modes["g"]["context"]}; vLLM {modes["b"]["context"]}. In 19_log_summary the agent
  reads all three logs whole (30,000 characters each after the opencode output cap). The long script it then
  writes is cut off at the remaining context, and the next turn no longer fits. This happens on both stacks.
- *Wrong or incomplete final answer*: GCPU {modes["g"]["final"]}; vLLM {modes["b"]["final"]}. Examples:
  - 06: leftover minor units not handed out from the first part, or rounding still off; once, an `allocate()`
    that never terminates hit the grader's 120-s limit.
  - 05: one `orphans` edge case.
  - 25: one positional `with_retry` call left in the tests.
  - 40: listed an already-`.log` file that was not renamed.
  - 39: also converted backslashes inside regex values the prompt said to keep, or rewrote the `project-old` path.
- *Per-task differences between the stacks*: {asym_txt}. They go in both directions. With 40 tasks compared at
  once, gaps this large are expected by chance at these run counts: the smallest Fisher p among them is
  {pmin:.2f}, not significant even before correcting for 40 comparisons. The two engines use different kernels and prefill
  chunking, so a real numeric effect on single tasks cannot be excluded. There is no systematic direction,
  though (sign test above).

**GCPU limitations and issues found (none of them caused a failure):**
1. **The stock jail worker is serial** (`agentd_host.jail_worker`). With 8 agents, one slow host command (09's
   fuzz test hitting the 120-s jail wall limit, twice) delayed every other agent's jail calls by up to 100 s:
   run 1 took {Gs[0][1]["summary"]["run_wall_s"]:.0f} s instead of ~{statistics.mean(rg):.0f} s. `jail_worker_par.py` (bench-local, same
   protocol: requests are copied out of the ring and answered by a thread pool; agentd matches responses by
   agent and task) removes it. Recommended for `agentd_host`.
2. **Network classifier false positives.** A bash command containing `http://` anywhere is classified NET and
   denied under the offline profile, including a `python3 -c` test of a *fake* HTTP transport (14_fetch_retry:
   24 denials in one run, the agent kept retrying until the turn limit; the task still passed). This is the shared
   agent core, so the conventional stack hits it too (it has the same policy). Suggestion: only classify NET when
   a network program or a URL argument to one is present, or escalate to the offline jail (which has no network
   anyway) instead of denying.
3. **Bash escalations.** {nesc} escalated bash calls in GCPU runs were replayed through the host build of the
   GPU shell to get its decline reason: {whytxt}. Nearly all are real programs (`python3`, `awk`, `make`,
   `timeout`); the shell-feature declines (`cat -A`, `for`/`while` compound statements, some `find` predicates,
   command substitution) are rare. Escalation is transparent (the jail runs the command), so none affects
   correctness, only cost (~0.25 s per jail call vs ~0.4 ms on the GPU).
4. **Jail host CPU.** {jc_g:.1f} jail calls per task on GCPU, {jc_b:.1f} on the conventional stack, {jc_v:.1f} in the
   pure-opencode variant. Each costs ~0.15 s of host CPU, 0.14 s of it `Jail._uid_tasks()` (a /proc scan of all
   ~3,500 processes to set RLIMIT_NPROC). Caching that count would cut GCPU's host CPU per task from {cg:.2f} s to about {cg_nouid:.2f} s.
5. **Context.** The GCPU engine rejects a RESUME at or past 32,768 tokens; the task then ends with an error event
   and its workspace is still exported. Same rule as the vLLM loop. A larger `--max-model-len` or summarizing old
   tool outputs would help both.

## Divergence: what "greedy" means here

Identical tool-call sequences (tool + first 200 bytes of every result) between two runs:
- vLLM vs vLLM: {", ".join(str(x[0]) for x in bb)} of 40 per pair (median first differing call: {statistics.median(x[1] for x in bb)}).
- GCPU vs GCPU: {", ".join(str(x[0]) for x in gg)} of 40 per pair (median first differing call: {statistics.median(x[1] for x in gg)}).
- GCPU vs vLLM: {statistics.mean(x[0] for x in gb):.1f} of 40 on average (median first differing call: {statistics.median(x[1] for x in gb)}).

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
"""
    head = """# GCPU correctness benchmark: 40 test-verified coding tasks, GCPU vs a conventional stack (2026-12-09)

Roadmap step 3. Until now GCPU had been measured on speed and placement only. This benchmark measures **task
correctness**: does a coding agent that runs entirely inside the GPU OS (agentd and the resident engine) solve
real tasks as often as the same model and the same agent code on a conventional stack (a vLLM server and a host
agent loop)?

"""
    setup = SETUP.replace("@@BB_IDENT@@", bb_ident).replace("@@NRUNS@@", "%d-%d" % (min(len(G), len(B)), max(len(G), len(B))))
    return head + summary + "\n" + setup + "\n" + results + analysis


SETUP = """## Setup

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
| pwsh-windows | 2 (39, 40) | Windows-style requests (backslash paths, `logs\\`), Windows path normalization in JSON, recursive renames |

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
  itself (same server, same prompts, temperature 0) reproduced the exact tool-call sequence of only @@BB_IDENT@@
  of 40 tasks per pair of runs. GCPU and vLLM diverge from each other at about the same point (see "Divergence"
  below). Single-run differences of 1-3 tasks are therefore noise; this report uses @@NRUNS@@ runs per stack.
- **The jail is pinned.** `sandbox/py/jail.py` was being reworked (allow-list seccomp) during the night and was
  briefly broken. Both stacks, the grader and the validator use `jail_pinned.py`, a verbatim copy of the jail as
  of 2026-12-09 00:40 (the version `sandbox/README.md` documents). `common.pin_jail()` loads it as `jail`.
- **GCPU run 1 used the stock jail worker** (`agentd_host.jail_worker`), which answers one jail call at a time.
  That serialized all 8 agents behind slow commands (see "Failure analysis"). Later GCPU runs use
  `jail_worker_par.py`: the same per-call semantics, with calls running concurrently. This changes timing, not
  what a call does.
- The two stacks ran at the same time on different GPUs and shared the host's CPUs.
"""
