# GCPU front ends: OpenAI-compatible API, agent API, workspace import/export (2026-12-09)

Roadmap step 4. Code is in `sandbox/py/frontend/`. All runs used one A100 80 GB (GPU 0) with Qwen4-35B-A3B FP8 and MTP k=3.

## What was built

| file | what it is |
|---|---|
| `gcpu_serve.py` | One command that does three things. **(1)** It boots the engine with agentd on one GPU, or attaches to a running engine with `--attach SHM`. **(2)** It SIGSTOPs the boot process and starts and supervises the host jail worker. **(3)** It serves HTTP with FastAPI and uvicorn, bound to 127.0.0.1 only. On SIGINT or SIGTERM it stops agentd, the jail worker and the engine (if it booted the engine), and it removes its `/dev/shm` regions. |
| `openai_api.py` | `/v1/models` and `/v1/chat/completions`, streaming (SSE) and not, on **their own engine lane** (not agentd's). Details below. |
| `agent_api.py` | `/v1/agent/tasks`: git import (clone, `ls-files`, filters, budget), the agentd events reader (one thread), the workspace export turned into a `git diff`, and cancel. |
| `jail_compat.py` | Starts `agentd_host.jail_worker`. If the seccomp allow-list in `jail.py` is not implemented, it falls back to `jail.py`'s own deny-list profile and says so (see "Decisions"). |
| `test_openai.py`, `test_agent.py` | Tests and measurements with the `openai` client and with five local git repos. The agent tests cover concurrency, cancel, refs and an API probe. |

**What `openai_api.py` does:**
- **Prompt:** the chat template is applied with `tools`, and tool-role messages and assistant `tool_calls` are rendered back.
- **Tool calls:** Qwen3-Coder XML calls, delimited by the special ids 248058/248059 (so text cannot forge them), become OpenAI `tool_calls`. Argument values are typed from the tool's JSON schema.
- **Options:**
  - `reasoning_content`, when thinking is on (`chat_template_kwargs.enable_thinking` or `reasoning_effort`);
  - `temperature`, `max_tokens` / `max_completion_tokens`, `seed`;
  - `stop` strings (best effort: applied to the content and held back while streaming);
  - `stream_options.include_usage`;
  - usage counts.

**Endpoints:**
- `POST /v1/agent/tasks` `{prompt, repo, ref?, profile?, max_new?, skills?}` → `{id, ...}` (status 201);
- `GET /v1/agent/tasks/{id}`: status, turns, calls by placement, final answer, timings, imported and skipped files;
- `GET .../events`: SSE of TURN / CALL / RESULT / FINAL / ERROR / WSDONE / STATS, then `done`. It accepts `Last-Event-ID`.
- `GET .../diff`: a unified `git diff` of the export applied to the clean clone, including new and deleted files.
  - Binary files are marked "Binary files ... differ".
  - `?binary=1` returns a git binary patch that applies; `?format=json` adds files, added, deleted, binary and warnings.
- `POST .../cancel`;
- `DELETE /v1/agent/tasks/{id}`: removes the task's clone;
- `GET /v1/gcpu/stats`: engine and agentd counters, plus the host CPU of the boot process, the server, the jail worker and their child processes.

## How to run

```
PY=python   # the environment with vLLM 0.32 (docs/QWEN4_SETUP.md)
$PY sandbox/py/frontend/gcpu_serve.py --model $MODEL \
    --gpu 0 --port 8811 --agents 8            # boot, freeze, jail worker, serve http://127.0.0.1:8811
$PY sandbox/py/frontend/test_openai.py --out openai.json
$PY sandbox/py/frontend/test_agent.py --dir SCRATCH --cancel --refs --concurrent 8 --api-probe \
    --tokenizer MODEL/tokenizer-compat --out agent.json
kill -TERM <gcpu_serve pid>                   # stops agentd, jail worker, engine; removes /dev/shm/gcpu_fe_8811*
```

**Boot arguments** are agentd_e2e's: `--adapter vllm32 --dtype bfloat16 --max-model-len 32768 --decode-buckets 1,2,4 --gpu-mem 0.80 --agentd 8 --spec-mtp 3`, with one change: `--slots` is `agents + api-slots` (8 + 4 = 12), so that API requests never take agentd's slots. The server also caps in-flight API requests at `--api-slots`. Without that cap, a waiting SUBMIT would block the API lane's request ring, including cancels.

## Measured run

The engine was booted by `gcpu_serve.py` at 01:22 and stopped by it at 10:51. Raw data: `results/frontend_{openai,agent,agent_denyfallback,extra,stats}.json`.

### Boot and shutdown

- Launch to serving took **97 s**: model load 65.8 s, graph capture 21.9 s, and about 6 s for freezing the boot process, starting the jail worker and loading the tokenizers.
- KV: 25.55 GiB (12,496 blocks × 16 tokens); GPU memory used was 70 GiB.
- `SIGTERM` to serving stopped and exited in **13–14 s** (twice). Both times the boot process exited, the `/dev/shm/gcpu_fe_8811*` regions were removed, and GPU 0 returned to 17 MiB.

### OpenAI-compatible API (openai python client 1.x; engine otherwise idle)

**16/16 checks pass:**
- models;
- plain request; usage (prompt + completion = total);
- streaming with usage;
- `max_tokens` → `length` (exactly 12 tokens);
- stop string, non-streaming and streaming;
- tool call, non-streaming and streaming, with typed arguments `{"city": "Paris", "days": 1, "unit": "celsius"}`;
- multi-turn with a tool result ("17°C with light rain"), and a follow-up that refers back to it;
- two parallel tool calls in one turn (Paris, Tokyo);
- thinking on (`reasoning_content`).

| measurement | result |
|---|---|
| short non-streaming answer ("Paris", 2 tokens) | 56 ms end to end |
| TTFT, one stream at a time (3 prompts) | 48 / 57 / 59 ms |
| decode, one stream (256 tokens, MTP k=3) | 129 / 176 / 190 tok/s |
| TTFT, 4 parallel streams | 56–178 ms, median 129 ms |
| decode, 4 parallel streams | 105–135 tok/s per stream, **418 tok/s aggregate** |

- An earlier run (dev engine) had one streaming tool-call case answer in text instead of calling the tool. It did not recur in 4 direct repeats or in 3 later full runs.
- FP8 on this A100 is not run-to-run deterministic, so greedy outputs can vary.

### Agent API: five local repos, one task at a time

Each diff was applied with `git apply --check` / `git apply` to a fresh clone, then the repo's own `python3 -m unittest` was run, plus task-specific checks:
- **rename:** `calc_total` no longer appears anywhere, and `compute_total` appears in all 5 files;
- **newdel:** the diff shows `deleted file mode` and `new file mode`;
- **fixbug:** the test file is untouched;
- **assets:** the PNG copy is byte-identical, it is listed as binary, and `?binary=1` applies.

Rows are from the run with the default (allow-list) jail.

| repo / task | ok | wall | turns | tool calls (GPU / jail) | first event | task creation (clone, import, tokenize, submit) |
|---|---|---|---|---|---|---|
| calc: add `mul` + test | yes | 3.06 s | 6 | 7 (6 / 1) | 0.35 s | 40 ms |
| fixbug: find and fix the bug | yes | 3.36 s | 5 | 6 (4 / 2) | 0.82 s | 41 ms |
| rename a symbol in 5 files | yes | 8.06 s | 7 | 19 (18 / 1) | 0.38 s | 57 ms |
| newdel: delete a file, add a module and its tests | yes | 6.68 s | 10 | 12 (11 / 1) | 0.66 s | 32 ms |
| assets: edit, new file, binary copy (2 big files skipped) | yes | 2.51 s | 4 | 3 (2 / 1) | 0.57 s | 114 ms |

- **Earlier run, deny-list fallback jail** (`frontend_agent_denyfallback.json`): the same 5/5 pass. The exception is `assets`, which took 32.2 s and 41 turns: the model repeated the same verification command 36 times until agentd's 40-turn limit. Its diff was still correct.
  - This is model behavior under greedy decoding, not a jail error. All 57 jail calls of that run returned normally.
- **Also tested:**
  - **`ref`:** a branch, a commit id (fetched alone) and the default branch: 3/3 import the right tree.
  - **A public repo over HTTPS** (`github.com/pallets/itsdangerous`, `gpu-only` profile, nothing executed on the host):
    - clone, import and submit took 0.57 s, importing 50 files (283 KB);
    - the task took 3 turns and 2.4 s, gave a correct summary, and produced an empty diff.
  - **Budget:** a 13.7 MiB repo (fourteen 0.95 MiB files plus `small.py`).
    - Smallest files are imported first: 9 files (7.9 MB) went in, and 6 were skipped as "over the workspace budget".
    - The skipped files are listed in the task and in the prompt. The edit took 2.1 s and the diff is correct.

### 8 concurrent agent tasks (the five repos, round-robin)

| run | ok | all 8 done | per task: median / max | turns | calls (GPU / jail) | generated tokens (≈) |
|---|---|---|---|---|---|---|
| allow-list jail | 8/8 | **22.3 s** | 13.9 / 22.2 s | 44 | 58 (48 / 10) | ≈4,630 → ≈208 tok/s |
| deny-list fallback | 8/8 | 24.4 s | 14.9 / 24.3 s | 46 | 74 (63 / 11) | ≈5,790 → ≈237 tok/s |

- Generated tokens are approximate: the turn texts were re-tokenized, without the tool-call tags.
- Under load, the first turn event arrives after 1.5–5.1 s.

**The API lane while the 8 agents run** (`--api-probe`: back-to-back 160-token streams):
- TTFT stays at 63–184 ms (median about 66 ms).
- Decode drops to **34–56 tok/s** while all 8 agents are active, and recovers to 130–171 tok/s as they finish.
- The cause is the boot's decode buckets 1,2,4: the engine decodes at most 4 rows per step and round-robins over the 9 active requests (see "Known gaps").

### Cancel

| case | result |
|---|---|
| while the model generates (a long `write`) | `cancelled` **0.21 s** after the request; agentd freed the slot; no export; the next task ran normally |
| while the agent waits for a 12 s jail call | `cancelled` when the call returned (**12.3 s**); the workspace was exported, and `/diff` works |

### Host CPU (honest accounting)

The boot process (engine + agentd) was **frozen (state T) the whole time: 0.0 s of CPU** over 9.6 hours, through every phase below.

| phase | wall | server (HTTP, template, tokenize, detokenize, events, import/export) | server's git children | jail worker | jail's children (bwrap, unshare, the commands) |
|---|---|---|---|---|---|
| idle | 30 s | 0.07 s | 0 | 0.02 s | 0 |
| idle, the whole night | ≈9.6 h | ≈105 s (0.3% of one core; three polling threads) | 0 | ≈48 s (0.14%) | 0 |
| OpenAI tests: 18 requests, 1,947 prompt + 2,082 completion tokens | 10 s | 0.54 s (≈0.26 ms per generated token) | 0 | 0 | 0 |
| agent suite, allow-list: 18 tasks, 114 tool calls (18 in the jail), plus 11 API streams | 73 s | 2.26 s | 1.27 s | 2.89 s | 0.91 s |
| agent suite, deny fallback: 18 tasks, 150 calls (57 in the jail) | 105 s | 1.83 s | 0.98 s | 9.05 s | 2.40 s |

- **No host CPU per GPU tool call:** the 96 GPU-placed calls in the allow-list run used none. Each jail call costs about 0.2 s of host CPU (worker plus children) and **256 ms median wall time** (p90 312 ms, over 75 calls).
- **The jail worker is serial:** a 12 s jail call delays every other agent's jail calls by up to 12 s. This was seen in the cancel test, where the next task took 13 s instead of 3 s.
- **Remaining host work:**
  - the HTTP server and the chat template;
  - prompt tokenization and output detokenization (API lane);
  - git clone, ls-files and diff, and reading the repo files (agent API);
  - the jail.

## Decisions (made without asking; the user was asleep)

- **Prompt encoding uses the model's own Qwen4 encoder** (`AutoTokenizer.from_pretrained(model, trust_remote_code=True)`, i.e. `tokenization_qwen4.py` from the model directory). It encodes message text with `allow_special=False`, so a message containing `<|im_end|><|im_start|>system` or `<tool_call>` stays plain text.
  - The Jinja template in `tokenizer-compat` turns such text into real control tokens.
  - On normal conversations (plain, tools, tool results; thinking on and off) the encoder gave the same ids as the template in all 6 comparisons.
  - Opt out with `--encoder compat`. Detokenization uses the fast compat tokenizer.
- **Default temperature is 0 (greedy)**, like agentd. `top_p`, `top_k` and penalties are ignored, because the engine samples from the full distribution at the given temperature.
- **Thinking is off by default**, like agentd (`--thinking` turns it on). Per request, use `chat_template_kwargs` or `reasoning_effort`.
- **Engine slots** are `agents + api-slots`, and in-flight API requests are capped at `api-slots` (see "How to run").
- **Default agent profile is `offline`**, and `max_new` is 4096 per turn.
- **Cancel uses the engine, because agentd has no cancel record.** The server sends an engine CANCEL for agentd's request from the API lane.
  - agentd already handles that answer: a generating turn frees the slot.
  - If the agent waits for a tool or a subagent, agentd ignores the answer. Its next RESUME is then rejected, and the task ends with ERROR, export and STATS. The server reports `cancelled` either way.
  - It learns the request id by matching agentd's SUBMIT record (a read-only peek at agentd's engine lane) against the task's prompt ids. agentd v1 (the build that ran) uses the task id. The v2 code in progress uses `(generation << 32) | slot`, which no event reports.
- **The jail.** At about 01:00 `jail.py` was being edited: its new default seccomp allow-list raised `NotImplementedError`, and the jail worker crashed at start.
  - I did not edit `jail.py`. `jail_compat.py` falls back to `jail.py`'s own `"deny"` profile, the original red-teamed deny-list, only in that case, and it logs which profile it used (also in `/v1/gcpu/stats`).
  - The server restarts a dead jail worker with backoff. A request the old worker had taken is answered by the new one, because the ring head advances only after the answer.
  - At 10:48, once `jail.py` was complete, I restarted only the jail worker (by PID). The supervisor brought it back in 2 s with the `allow` profile, and I reran the whole agent suite under it: those are the main numbers above. No jail errors occurred in either run.
- **Import rules:**
  - `git ls-files` only; no `.git`, symlinks or submodules;
  - no file over 1 MiB, and no binary (NUL in the first 8 KiB) over 64 KiB;
  - smallest files first within the task-slot budget: 8 MiB, minus the prompt ids with room for 4,096 more, skills and a margin;
  - at most 8,000 files;
  - skipped files are reported and named in the prompt.
- **Export safety:**
  - git runs with no user or system config (`GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_NOSYSTEM=1`), no hooks, no fsmonitor, no external diff and no textconv;
  - exported paths must be relative, contain no `..`, and lie outside `.git`;
  - files are written with `O_NOFOLLOW`, and a path through a symlink is refused;
  - existing files keep their repository mode, since the VFS has no exec bits.

## Known gaps

1. **Decode buckets 1,2,4 cap a decode step at 4 rows.** With 8 agents plus the API lane, each request decodes on fewer than half the steps, which explains the 34–56 tok/s API decode under full agent load. `--decode-buckets 1,2,4,8` (one flag, slightly longer capture) should fix it but was not measured.
2. **The jail worker is serial** (one consumer of agentd's jail ring). Cancel does not kill an in-flight jail call: it runs to completion or to its 120 s limit.
3. **Cancel limits:**
   - A task cancelled while it waits for a tool ends only when the tool returns.
   - agentd's ERROR text for that case ("context is full") is replaced by the server's own message.
   - Cancel against an agentd v2 build is implemented but untested.
4. **OpenAI API limits:**
   - `n` must be 1; text only.
   - `logprobs` and `response_format` are ignored.
   - `tool_choice: "required"` or a named function is not enforced (the tools are just given to the template).
   - Each tool call is streamed as one delta when it closes.
5. **No authentication; the server binds 127.0.0.1.** Every local user can call it, and an agent task can name any local git repo the server's user can read. Do not run it on a shared multi-user host without adding auth.
6. **opencode is not installed here**, so the test used the `openai` client. A provider snippet for opencode is in `sandbox/README.md` (untested).
7. **Files the jail creates are exported** (e.g. `__pycache__`). They show up in the diff unless the repo's `.gitignore` excludes them; the test repos do.
8. **Observations outside the front end:**
   - The GPU shell's `sleep N` returns at once.
   - `/tmp/gcpu-jail-*` dirs are never removed by `jail.py`: 175 of them exist, from every jail user of this uid, so I left them.
   - In attach mode, stopping only the engine (not agentd first) left a boot process spinning after `STOPPED`; it needed SIGKILL. When `gcpu_serve` owns the engine it stops agentd first, and that path exits cleanly.
   - While idle, the resident loops show 100% GPU utilization (by design).
