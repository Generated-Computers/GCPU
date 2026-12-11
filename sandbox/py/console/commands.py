"""The console's command language: the same commands for a person at the terminal or the web page, and for an
agent (`python -m console --cmd "..."`, or POST /console/cmd). Every command returns plain text."""
import json
import mmap
import os
import shlex
import struct
import threading
import urllib.request

from .screen import THEMES, render

HELP = """commands (also usable by agents: --cmd "..." or POST /console/cmd):
  help                          this text
  status                        one-paragraph summary of the system
  screen                        the whole screen as text
  log | chat                    switch the left pane (F1 / F2); 'log' also clears the filters
  tasks [all|run|gen|host|sub|ask|done|error]
                                the agent map and task table (F3), optionally only tasks in one state
  task <id>                     the log of one task ('task' alone: all)
  grep <text>                   the log lines that contain text ('grep' alone: all)
  up [n] | down [n] | top | end scroll the pane (PgUp / PgDn / Home / End); 'end' returns to the live log
  json status|tasks|log [n]     machine-readable state for agents
  submit [--repo PATH] [--profile P] <prompt>
                                start an agent task on the GPU (agent API; --repo: git repo or path to import)
  chat <message>                talk to the model (OpenAI API lane); in the chat pane plain text is a message
  approve <id> <call> | deny <id> <call>
                                answer an ASK of an attended task (ids as shown in the log)
  cancel <task>                 end a task (its workspace is still exported)
  theme hacker|cyber|mono|unix|amber|green|bios   screen colors
  clear                         clear the log or the chat
  quit                          leave the console (the system keeps running)"""

APPROVE_TAIL, APPROVE_HEAD, APPROVE = 536, 544, 552
COMMANDS = ("help", "log", "chat", "tasks", "task", "grep", "theme", "quit", "status", "screen", "submit", "approve", "deny",
            "cancel", "clear", "up", "down", "top", "end", "json")
TASK_STATES = ("all", "run", "gen", "host", "sub", "ask", "done", "error")


class Console:
    def __init__(self, obs, api=None, theme="hacker"):
        self.obs = obs
        self.api = (api or obs.front.get("url") or "").rstrip("/")
        self.ui = dict(view="log", theme=theme if theme in THEMES else "hacker", input="", msg="", task_filter=None, grep=None,
                       tfilter="all", scroll=0, page=40, api=self.api)
        self.lock = threading.Lock()
        self.history = []                 # chat messages for the model
        self.quit = False

    # ---- helpers
    def _http(self, method, path, body=None, timeout=30):
        if not self.api:
            raise RuntimeError("no API: start gcpu_serve, or pass --api URL")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.api + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def _approve(self, task_id, call, allow):
        if not self.obs.agentd:
            raise RuntimeError("no agentd")
        name = (self.obs.info.get("agentd") or {}).get("shm") or self.obs.shm + "-agentd"
        fd = os.open("/dev/shm/" + name, os.O_RDWR)
        try:
            mm = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        tail, head = struct.unpack_from("<QQ", mm, APPROVE_TAIL)
        if tail - head >= 32:
            raise RuntimeError("approval ring full")
        struct.pack_into("<QII", mm, APPROVE + 16 * (tail % 32), task_id, call, 1 if allow else 0)
        struct.pack_into("<Q", mm, APPROVE_TAIL, tail + 1)
        mm.close()

    def _chat(self, text):
        self.obs.chat.append(("you", text))
        self.history.append({"role": "user", "content": text})
        self.history[:] = self.history[-12:]

        def run():
            reply = ""
            try:
                body = dict(model="gcpu", messages=list(self.history), stream=True, max_tokens=512, temperature=0)
                req = urllib.request.Request(self.api + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             method="POST", headers={"Content-Type": "application/json"})
                with self.lock:
                    self.obs.chat.append(("model", ""))
                with urllib.request.urlopen(req, timeout=300) as r:
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:") or line == "data: [DONE]":
                            continue
                        d = json.loads(line[5:])
                        for c in d.get("choices", []):
                            piece = (c.get("delta") or {}).get("content") or ""
                            if piece:
                                reply += piece
                                with self.lock:
                                    self.obs.chat[-1] = ("model", reply)
                self.history.append({"role": "assistant", "content": reply})
            except Exception as ex:  # noqa: BLE001
                self.obs.chat.append(("sys", "chat failed: %s" % ex))
        threading.Thread(target=run, daemon=True).start()
        return "sent"

    def status(self):
        s = self.obs.last or self.obs.sample()
        e, a, g, r = s["engine"], s["agentd"], s["gpu"], s["rates"]
        es = e["stats"]
        parts = ["GCPU %s, %s" % ({1: "running", 2: "stopped"}.get(e["state"], "booting"), self.obs.info.get("model", "?")),
                 "%.1f tok/s (peak %.1f), %d active requests, %d KV pages free of %d" % (
                     r.get("tok_s", 0), self.obs.peak_tps, es.get("active", 0), es.get("kv_free_blocks", 0),
                     self.obs.engine.geom["nblocks"]),
                 "GPU %s: %d%% util, %s / %s MiB, %d C, %d W" % (self.obs.gpu.index, g["util"], g["mem_used"] >> 20,
                                                              g["mem_total"] >> 20, g["temp"], g["power"])]
        if a:
            st = a["stats"]
            running = [str(t.id) for t in self.obs.tasks.values() if t.status in ("run", "ask")]
            asks = ["%s:%s %s" % (k[0], k[1], v[:60]) for t in self.obs.tasks.values() for k, v in t.asks.items()]
            parts.append("agentd: %d tasks done, running [%s], %d calls (gpu %d jail %d net %d denied %d)%s" % (
                st["tasks_done"], ",".join(running[-20:]), st["calls"], st["gpu"], st["jail"], st["net"], st["denied"],
                ("; ASKS waiting: " + "; ".join(asks)) if asks else ""))
        if s["boot"]:
            since = s["boot"]["cpu_s"] - float(self.obs.info.get("cpu_at_ready", s["boot"]["cpu_s"]))
            parts.append("host: boot process %s state %s (T = frozen), %.2f s CPU since READY" % (
                self.obs.info.get("pid"), s["boot"]["state"], max(0.0, since)))
        return "\n".join(parts)

    def json(self, args):
        """Machine-readable state: json status | json tasks | json log [n]."""
        from .screen import task_state
        what = args[0] if args else "status"
        s = self.obs.last or self.obs.sample()
        if what == "tasks":
            out = [dict(id=t.id, state=task_state(t), turns=t.turns, calls=t.calls, gpu=t.gpu, jail=t.jail, net=t.net,
                        denied=t.denied, files=t.files, wall_s=round((t.t1 or s["now"]) - t.t0, 1), last_call=t.last,
                        asks=[dict(id=k[0], call=k[1], cmd=v) for k, v in t.asks.items()]) for t in self.obs.tasks.values()]
        elif what == "log":
            n = int(args[1]) if len(args) > 1 else 50
            out = [dict(t=round(t, 3), task=tid, kind=kind, text=text) for t, tid, text, kind in list(self.obs.log)[-n:]]
        elif what == "status":
            e, a, g, r = s["engine"], s["agentd"], s["gpu"], s["rates"]
            out = dict(state={1: "running", 2: "stopped"}.get(e["state"], "booting"), model=self.obs.info.get("model"),
                       tok_s=round(r.get("tok_s", 0.0), 1), peak_tok_s=round(self.obs.peak_tps, 1),
                       model_steps_busy_pct=round(r.get("busy", 0.0), 1), engine=e["stats"], kv=self.obs.engine.geom,
                       gpu=dict(index=self.obs.gpu.index, util=g["util"], mem_used=g["mem_used"], mem_total=g["mem_total"],
                                temp=g["temp"], power=g["power"]),
                       agentd=dict(a, stats=a["stats"]) if a else None,
                       host=dict(boot_pid=self.obs.info.get("pid"), state=(s["boot"] or {}).get("state"),
                                 cpu_since_ready=round(max(0.0, s["boot"]["cpu_s"] - float(self.obs.info.get(
                                     "cpu_at_ready", s["boot"]["cpu_s"]))), 3) if s["boot"] else None),
                       api=self.api or None)
        else:
            return "json status|tasks|log [n]"
        return json.dumps(out, default=str)

    def _tid(self, s):
        """A task id, or the suffix the log shows."""
        if s in (str(t) for t in self.obs.tasks):
            return int(s)
        m = [t for t in self.obs.tasks if str(t).endswith(s)]
        if len(m) == 1:
            return int(m[0])
        if len(m) > 1:
            raise ValueError("ambiguous task id %s" % s)
        return int(s)

    # ---- the command language
    def run(self, line):
        line = line.strip()
        if not line:
            return ""
        if self.ui["view"] == "chat" and not line.split()[0] in COMMANDS:
            return self._chat(line)
        try:
            argv = shlex.split(line)
        except ValueError as ex:
            return "error: %s" % ex
        cmd, args = argv[0].lower().lstrip("/"), argv[1:]
        try:
            if cmd == "help":
                return HELP
            if cmd == "status":
                return self.status()
            if cmd == "screen":
                return render(self.obs, self.ui).text()
            if cmd in ("log", "chat", "tasks"):
                if cmd == "tasks" and args and args[0] not in TASK_STATES:
                    return "states: %s" % " ".join(TASK_STATES)
                self.ui["view"], self.ui["scroll"] = cmd, 0
                if cmd == "log":
                    self.ui["task_filter"] = self.ui["grep"] = None
                if cmd == "tasks":
                    self.ui["tfilter"] = args[0] if args else "all"
                if cmd == "chat" and args:
                    return self._chat(" ".join(args))
                return "view %s%s" % (cmd, (" " + args[0]) if cmd == "tasks" and args else "")
            if cmd == "task":
                self.ui["view"], self.ui["scroll"] = "log", 0
                self.ui["task_filter"] = self._tid(args[0]) if args else None
                return "log of task %s" % (args[0] if args else "all")
            if cmd == "grep":
                self.ui["view"], self.ui["scroll"] = "log", 0
                self.ui["grep"] = " ".join(args) or None
                return "grep %s" % (" ".join(args) or "off")
            if cmd in ("up", "down", "top", "end"):
                page = int(args[0]) if args else int(self.ui.get("page") or 40)
                back = self.ui["view"] != "tasks"          # log / chat scroll back in time; tasks scroll down the list
                cur = int(self.ui.get("scroll") or 0)
                if cmd in ("top", "end"):
                    self.ui["scroll"] = (1 << 30) if (cmd == "top") == back else 0
                else:
                    self.ui["scroll"] = max(0, cur + (page if (cmd == "up") == back else -page))
                return "scroll %s" % cmd
            if cmd == "json":
                return self.json(args)
            if cmd == "theme":
                if not args or args[0] not in THEMES:
                    return "themes: %s" % " ".join(THEMES)
                self.ui["theme"] = args[0]
                return "theme %s" % args[0]
            if cmd == "clear":
                (self.obs.chat if self.ui["view"] == "chat" else self.obs.log).clear()
                return "cleared"
            if cmd == "submit":
                repo, profile, words = None, None, []
                it = iter(args)
                for w in it:
                    if w == "--repo":
                        repo = next(it, None)
                    elif w == "--profile":
                        profile = next(it, None)
                    else:
                        words.append(w)
                body = dict(prompt=" ".join(words))
                if repo:
                    body["repo"] = os.path.abspath(repo) if os.path.exists(repo) else repo
                if profile:
                    body["profile"] = profile
                r = self._http("POST", "/v1/agent/tasks", body)
                return "submitted task %s" % (r.get("id") or r)
            if cmd in ("approve", "deny"):
                self._approve(self._tid(args[0]) if int(args[0]) < (1 << 63) else int(args[0]), int(args[1]), cmd == "approve")
                return "%s %s call %s" % ("approved" if cmd == "approve" else "denied", args[0], args[1])
            if cmd == "cancel":
                r = self._http("POST", "/v1/agent/tasks/%s/cancel" % self._tid(args[0]))
                return "cancel %s: %s" % (args[0], r.get("status") or r)
            if cmd in ("quit", "exit"):
                self.quit = True
                return "bye"
            return "unknown command %r (help)" % cmd
        except Exception as ex:  # noqa: BLE001 - a console command never takes the console down
            return "error: %s" % ex
