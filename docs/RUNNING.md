# Running GCPU

First set up the environment, the model view and the build with [QWEN4_SETUP.md](QWEN4_SETUP.md).

```bash
cd gcpu                       # the release tree
PY=~/gcpu-env/bin/python      # the vLLM 0.32 environment
MODEL=~/qwen4-fp8-view        # made by scripts/make_qwen4_view.py
nvidia-smi --query-gpu=index,memory.used --format=csv     # pick an idle GPU
```

## 1. Boot the system (about 2 minutes)

```bash
$PY sandbox/py/frontend/gcpu_serve.py --model $MODEL --gpu 0 --port 8811 --agents 8
```

Wait for `{"event": "serving", ...}`. From then on the boot process is frozen (SIGSTOP). The GPU runs the model,
the scheduler and the agents itself.

Options worth knowing:
- `--agents 64`: more agents. Each agent needs about 160 MiB of GPU memory, so lower `--gpu-mem` (default 0.80)
  or add `--boot-extra "--agentd-data-mib 32 --agentd-arena-mib 32"`.
  - The 120-agent demo used `--agents 128 --spec-mtp 0 --gpu-mem 0.75 --decode-buckets 1,2,4,8,16,32,64` with
    that `--boot-extra`.
- `--spec-mtp 3`: on by default (faster single-agent decoding). Turn it off with 0 for 100+ agents.
- Other models: `--model` takes a directory or a Hugging Face name. The GPU agents work on the model's token ids, so they
  need the tokens and tool-call format of Qwen3.5 and Qwen4; the server builds and checks their tokenizer tables at the
  first start. With any other model it serves the chat API only: it logs why, `/health` shows `"agents": false`, and
  `POST /v1/agent/tasks` returns 501.
- Stop with Ctrl-C, or `kill <pid of gcpu_serve.py>`. It shuts the engine down and removes its /dev/shm files.

## 2. Watch it: the console

In a second terminal (plain `python3` is enough):

```bash
python3 sandbox/py/gcpu_console.py               # finds the running system by itself
```

| Keys | Action |
|---|---|
| F1 / F2 / F3 | log / chat / tasks |
| PgUp, PgDn, Home, End | scroll |
| type, then Enter | run a command |

Commands: `help`, `status`, `submit ...`, `tasks run`, `task <id>`, `grep pytest`, `theme amber`, `chat hello`.

**In a browser:** open `http://127.0.0.1:8811/console`. From your laptop, forward the port first with
`ssh -L 8811:127.0.0.1:8811 <this server>`; VS Code Remote does this by itself.

**One image:** `python3 sandbox/py/gcpu_console.py --png screen.png` saves a 1280x800 capture.

## 3. Give it work

```bash
# an agent on the GPU, working on a git repo (a local path or a URL)
python3 sandbox/py/gcpu_console.py --cmd "submit --repo ~/some/git/repo fix the failing test and run the tests"

# the same over HTTP; then fetch the result as a patch
curl -s -H 'Content-Type: application/json' localhost:8811/v1/agent/tasks -d '{"prompt":"add a --verbose flag","repo":"/path/to/repo"}'
curl -s 'localhost:8811/v1/agent/tasks/<id>/diff?binary=1' > change.patch

# the model through the OpenAI API (any OpenAI client works: base_url=http://127.0.0.1:8811/v1)
curl -s -H 'Content-Type: application/json' localhost:8811/v1/chat/completions -d '{"model":"gcpu","messages":[{"role":"user","content":"hi"}]}'
curl -s -H 'Content-Type: application/json' localhost:8811/v1/completions -d '{"model":"gcpu","prompt":"The capital of France is","max_tokens":8}'
```

### Many requests at once

- `--api-slots N`: requests the chat API runs at once (with GPU agents on, the default leaves 4 for the API).
- `--decode-buckets ...,128,256`: steps of up to 256 rows (the default stops at 32).
- `--kv-chunk 256`: give each request KV 256 tokens at a time instead of its whole `max_tokens` at once. Many more
  requests fit; when the pool runs short a running request waits and continues later from the prefix cache (the
  same tokens). In a small pool: 1.6x (Qwen3-0.6B) to 3x (Qwen3.5-0.8B) the throughput, first tokens in ms not s.
  With plenty of KV, 512-token chunks cost nothing measurable.
- `--stream-interval-ms 20`: fewer, larger stream chunks, less server CPU.

### Several GPUs: one endpoint

One server per GPU behind one router; clients use the router's address (here :8811, the servers 8812-8815):

```bash
./gcpu run Qwen3-8B --dp 4 --gpu 0,1,2,3     # or --gpu auto (idle GPUs); with --tp 2: --gpu lists 8 GPUs
./gcpu ps                                     # the router and its servers;  ./gcpu stop 8811 stops them all
```

The same by hand: start the servers (`gcpu run ... --port P -d`), then
`python3 sandbox/py/frontend/gcpu_router.py --port 8800 --backends http://127.0.0.1:8811,...`.

- **Conversations stay where their prefix is cached.** The router picks a server from the API key, the model and the
  start of the conversation, so the next turn (and other requests with the same instructions) finds its KV there. A
  server with more than `--slack` (default 8) requests in flight beyond the least busy one passes them on.
- **Agent tasks** go to the least busy server; their ids are unique across servers and every call about a task reaches
  its server.
- **A server that is down is skipped**, and `/metrics` shows every server's metrics with a `server` label.
- **One router process relays about 150k tokens/s of streams** (fake engines, 768 streams, 0.8 of a CPU core), more
  than eight B300s produce with Qwen3-8B at 64 rows.

## 4. Let an agent use the interface

The console is text all the way down, so an agent (Claude Code, a script, an agent inside GCPU) can drive it:

```bash
python3 sandbox/py/gcpu_console.py --cmd status            # one-paragraph summary
python3 sandbox/py/gcpu_console.py --cmd "json tasks"      # machine-readable task states
python3 sandbox/py/gcpu_console.py --snapshot              # the screen as text
curl -s localhost:8811/console/screen.txt                  # same over HTTP
curl -s -H 'Content-Type: application/json' localhost:8811/console/cmd -d '{"cmd":"approve 1234 0"}'
```

## 5. Run the correctness benchmark

```bash
cd bench/agentic
export GCPU_MODEL=$MODEL
python3 validate_tasks.py                                   # 100/100 tasks valid
$PY run_gcpu.py --gpu 0 --tag my_run --jail-worker par      # boots, runs 100 tasks (8 at a time), grades, stops
python3 check_task.py 41 --overlay /path/to/my/fix          # grade any workspace against one task
```
