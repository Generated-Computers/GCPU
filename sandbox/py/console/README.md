# GCPU console

A live view of a running GCPU system and a command line, for people and for agents. One screen model (160 x 50
cells, 1280 x 800 with an 8 x 16 font) drives every front end:

- **Terminal:** `python sandbox/py/gcpu_console.py` (curses; F1 log, F2 chat, F3 tasks, PgUp / PgDn / Home / End
  scroll).
- **Browser:** `gcpu_serve.py` mounts it at `http://127.0.0.1:<port>/console` (hacker-mode HUD, `F1`–`F3` panes, `F4` CRT scanlines, theme cycler, inline command drawer). Standalone: `gcpu_console.py --web`.
- **Agents:** text and commands, with no screen scraping needed:
  - `gcpu_console.py --snapshot` prints the screen;
  - `gcpu_console.py --cmd status --cmd "submit ..."` runs commands;
  - over HTTP: `GET /console/screen.txt`, `POST /console/cmd {"cmd": "..."}`.
- **Framebuffer:** `gcpu_console.py --png FILE`, or `GET /console/screen.png`, gives a 1280 x 800 capture.

What it shows:
- **Left pane:** a live log of every agent turn and tool call: where each ran (GPU / JAIL / NET / DENY), its exit
  code and output, asks, final answers, workspace exports. It switches to a chat with the model, or to the tasks
  view: an **agent map** (one cell per task: `G` generating, `H` waiting on a host call, `S` running a subagent,
  `?` waiting for approval, `.` done, `X` error), state counts, and a task table that can be filtered by state.
- **Right column:**
  - **GPU:** link, power, temperature (NVML).
  - **Busy chart:** the share of time the resident loop spends in model steps. NVML always reads 100% because the
    loop never leaves the GPU.
  - **Memory:** weights, KV pool and agents, KV pages (free / cached / in use), prompt-cache hit rate.
  - **Inference:** tok/s with peak, steps/s, MTP acceptance, slots.
  - **agentd:** workers, agents, tool calls by placement, jail queue, pending asks.
  - **Runtime:** the frozen boot process and the host CPU it used since READY, lanes, API address.

The console only reads. It maps the engine and agentd regions read-only, claims no lane, and follows agentd's event
ring without consuming it. Actions go through the front end's API (`submit`, `cancel`, `chat`). The exception is
`approve` / `deny`, which write agentd's approval ring; nothing else writes that ring.

## Commands

```
help | status | screen | log | chat
tasks [all|run|gen|host|sub|ask|done|error]     agent map + task table, optionally one state only
task <id> | grep <text>                         log of one task / log lines containing text
up [n] | down [n] | top | end                   scroll ('end' = back to the live log)
submit [--repo PATH|URL] [--profile P] <prompt>
chat <message>                                  (in the chat pane, plain text is a message)
approve <id> <call> | deny <id> <call>
cancel <task> | theme hacker|cyber|mono|unix|amber|green|bios | clear | quit
json status | json tasks | json log [n]         machine-readable state for agents
```

Task ids may be given as the last digits the log shows.

## Scale

- **Agents:** the map shows up to 10 rows of cells (about 1,000 tasks at 160 columns); the task table keeps the
  last 1,000 tasks and scrolls; `tasks ask` or `tasks error` finds the few that need attention among hundreds.
- **Log:** the last 20,000 lines, scrollable and searchable with `grep`. The console follows agentd's event ring
  without consuming it; if it falls more than a ring behind (4,096 events), the AGENTD panel counts the lost events.
- **Cost:** one sample and one render per 250 ms, read-only memory maps and NVML; no lane and no GPU work. Every
  viewer of a front end shares one console (one view, one theme), so what one person or agent sets, all see.

## For agents

A minimal loop that drives GCPU through the console:

```
gcpu_console.py --cmd status                       # what is running, what waits for approval
gcpu_console.py --cmd "submit --repo ~/proj fix the failing test"
gcpu_console.py --cmd "task 058049" --snapshot     # that task's log on the screen
gcpu_console.py --cmd "approve 1234 0"             # answer an ASK (attended profile)
```

When a front end is running, CLI commands go to its console, so a theme or view an agent sets is what every viewer
sees. `--local` keeps a private view instead.
