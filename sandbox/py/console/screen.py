"""The console screen: a W x H character grid (default 160 x 50, i.e. 1280 x 800 with an 8 x 16 font) plus one style
code per cell. Styles: ' ' normal, 'b' bright, 'd' dim, 'a' accent, 'i' inverse. Themes map styles to colors; the
text alone is the agent-readable form of the screen."""
import os
import time

from .observe import short

SPARK = " ▁▂▃▄▅▆▇█"
FULL, LIGHT = "█", "·"
THEMES = {   # web palette: bg, fg (normal), bright, dim, accent; curses: (fg, bg, accent) color numbers
    "unix": dict(bg="#000000", fg="#b8b8b8", b="#ffffff", d="#5c5c5c", a="#ffffff", curses=(7, 0, 7)),
    "amber": dict(bg="#0b0800", fg="#ffb000", b="#ffd36b", d="#7a5400", a="#fff0c0", curses=(3, 0, 3)),
    "green": dict(bg="#000a02", fg="#33ff66", b="#b4ffc8", d="#137a32", a="#eaffef", curses=(2, 0, 2)),
    "bios": dict(bg="#0000aa", fg="#c0c0c0", b="#ffffff", d="#7f7fd0", a="#ffff55", curses=(7, 4, 3)),
}


class Grid:
    def __init__(self, w=160, h=50):
        self.w, self.h = w, h
        self.ch = [[" "] * w for _ in range(h)]
        self.st = [[" "] * w for _ in range(h)]

    def put(self, x, y, s, style=" ", w=None):
        if not 0 <= y < self.h:
            return
        s = str(s)
        if w is not None:
            s = s[:w].ljust(w)
        for i, c in enumerate(s):
            if 0 <= x + i < self.w:
                self.ch[y][x + i] = c if c.isprintable() else " "
                self.st[y][x + i] = style

    def fill(self, x, y, w, h, style):
        for yy in range(y, y + h):
            self.put(x, yy, " " * w, style)

    def box(self, x, y, w, h, title="", style="d", tstyle="a"):
        self.put(x, y, "┌" + "─" * (w - 2) + "┐", style)
        for yy in range(y + 1, y + h - 1):
            self.put(x, yy, "│", style)
            self.put(x + w - 1, yy, "│", style)
        self.put(x, y + h - 1, "└" + "─" * (w - 2) + "┘", style)
        if title:
            self.put(x + 2, y, " %s " % title, tstyle)

    def bar(self, x, y, w, frac, style=" "):
        frac = max(0.0, min(1.0, frac or 0.0))
        n = int(round(frac * w))
        self.put(x, y, FULL * n, style)
        self.put(x + n, y, LIGHT * (w - n), "d")

    def chart(self, x, y, w, h, values, vmax, style=" "):
        vals = list(values)[-w:]
        vals = [0.0] * (w - len(vals)) + vals
        for i, v in enumerate(vals):
            level = 0 if vmax <= 0 else max(0.0, min(1.0, v / vmax)) * h * 8
            for r in range(h):                               # r = 0: bottom row
                cell = max(0, min(8, int(level - r * 8)))
                self.put(x + i, y + h - 1 - r, SPARK[cell] if cell else (" " if r else "_"), style if cell else "d")

    def text(self):
        return "\n".join("".join(r).rstrip() for r in self.ch)

    def rows(self):
        return ["".join(r) for r in self.ch], ["".join(r) for r in self.st]


def _fmt_bytes(n):
    return "%.1f GiB" % (n / 2**30) if n >= 2**30 else "%d MiB" % (n >> 20)


def _dur(s):
    s = int(s or 0)
    return "%02d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def _wrap(text, w):
    out = []
    for para in text.split("\n"):
        while len(para) > w:
            out.append(para[:w])
            para = para[w:]
        out.append(para)
    return out


MAP = {"gen": ("G", "b"), "host": ("H", " "), "sub": ("S", " "), "ask": ("?", "a"), "done": (".", "d"), "error": ("X", "b")}
MAP_ROWS = 10


def task_state(t):
    """gen | host | sub | ask | done | error: what an agent task is doing now, from the events seen so far."""
    if t.status in ("done", "error"):
        return t.status
    if t.status == "ask":
        return "ask"
    return {"host": "host", "sub": "sub"}.get(t.wait, "gen")


def model_name(info):
    m = os.path.basename(str(info.get("model", "?")).rstrip("/"))
    return m.replace("-view", "").replace("qwen4-35b-a3b", "Qwen4-35B-A3B").replace("-fp8", " FP8")


def render(obs, ui, w=160, h=50):
    """obs: Observer (after sample()); ui: dict(view, theme, input, msg, task_filter, chat_scroll)."""
    s, info, front = obs.last, obs.info, obs.front
    g = Grid(w, h)
    e, a, gpu, gs, r, boot = s["engine"], s["agentd"], s["gpu"], s["gpu_static"], s["rates"], s["boot"]
    es, geom = e["stats"], obs.engine.geom
    RW = 58
    LX, LW, RX = 0, w - RW - 1, w - RW
    # ---- header
    g.fill(0, 0, w, 1, "i")
    g.put(1, 0, " GCPU ", "i")
    g.put(8, 0, "GPU-RESIDENT OS", "i")
    spec = "MODEL: %s : %s : MTP %s" % (model_name(info), "40L 256-MoE GDN+QSA" if "qwen4" in str(info.get("model", "")).lower()
                                       else info.get("adapter", ""), info.get("spec_k") or "off")
    g.put(26, 0, spec[:w - 50], "i")
    run = {1: "LOOP RUNNING", 2: "STOPPED"}.get(e["state"], "BOOTING")
    g.put(w - 20, 0, "[ %-14s ]" % run, "i")
    agd = info.get("agentd") or {}
    sub = ("ZERO HOST CPU AFTER BOOT * ONE RESIDENT CUDA GRAPH * agentd 1+%s blocks * KV %d pages x %d tok * prompt cache %s"
           % (a["workers"] if a else "-", geom["nblocks"], geom["block_size"], info.get("prompt_cache", "?")))
    g.put(1, 1, sub[:w - 2], "d")
    # ---- left pane
    view = ui.get("view", "log")
    titles = {"log": "AGENTS :: live log", "chat": "CHAT :: %s" % model_name(info), "tasks": "TASKS :: agent map"}
    title = titles.get(view, view)
    if view == "log" and ui.get("task_filter"):
        title += " :: task %s" % short(ui["task_filter"])
    if view == "log" and ui.get("grep"):
        title += " :: grep '%s'" % ui["grep"][:20]
    if view == "tasks" and ui.get("tfilter", "all") != "all":
        title += " :: %s only" % ui["tfilter"]
    g.box(LX, 2, LW, h - 3, title)
    inner_h, inner_w = h - 4 - 3, LW - 2
    scroll = max(0, int(ui.get("scroll") or 0))
    lines, head = [], []          # head: fixed lines above the scrolling part (tasks view)
    if view == "log":
        flt, pat = ui.get("task_filter"), (ui.get("grep") or "").lower()
        for t, tid, text, kind in obs.log:
            if flt and tid != flt:
                continue
            if pat and pat not in text.lower():
                continue
            ts = time.strftime("%H:%M:%S", time.localtime(t))
            sty = {"ask": "a", "error": "b", "final": "b", "done": "d", "say": "d", "file": "d"}.get(kind, " ")
            lines.append(("%s %s" % (ts, text), sty))
        if not lines:
            lines = [("(no agent activity yet: submit a task with 'submit <prompt>' or through the agent API)" if not (flt or pat)
                      else "(nothing matches the filter: 'log' clears it)", "d")]
    elif view == "chat":
        for who, text in obs.chat:
            pre = "you> " if who == "you" else ("gcpu> " if who == "sys" else "%s> " % "qwen4")
            for i, ln in enumerate(_wrap(pre + text, inner_w)):
                lines.append((ln, "a" if who == "you" else ("d" if who == "sys" else " ")))
        if not lines:
            lines = [("type a message and press Enter: it goes to the model through the OpenAI API lane", "d")]
    else:
        tasks = list(obs.tasks.values())
        cnt = dict(gen=0, host=0, sub=0, ask=0, done=0, error=0)
        cells = []
        for t in tasks:
            st = task_state(t)
            cnt[st] += 1
            cells.append(MAP[st])
        running = cnt["gen"] + cnt["host"] + cnt["sub"]
        head.append(("AGENTS %d   RUNNING %d (generating %d, host call %d, subagent %d)   ASK %d   DONE %d   ERROR %d" % (
            len(tasks), running, cnt["gen"], cnt["host"], cnt["sub"], cnt["ask"], cnt["done"], cnt["error"]), "b"))
        rows = min(MAP_ROWS, max(1, -(-len(cells) // inner_w)))
        cells = cells[-rows * inner_w:]
        for r0 in range(rows):
            head.append(cells[r0 * inner_w:(r0 + 1) * inner_w])
        head.append(("1 cell = 1 task, oldest first:  G generating  H host call  S subagent  ? approval  . done  X error",
                     "d"))
        head.append(("%-14s %-6s %5s %5s %4s %4s %4s %4s %5s %8s  %s" % ("TASK", "STATE", "TURNS", "CALLS", "GPU", "JAIL",
                                                                      "NET", "DENY", "FILES", "WALL", "LAST CALL"), "b"))
        want = ui.get("tfilter", "all")
        for t in reversed(tasks):
            st = task_state(t)
            if want != "all" and not (st == want or (want == "run" and st in ("gen", "host", "sub"))):
                continue
            wall = (t.t1 or s["now"]) - t.t0
            label = {"gen": "gen", "host": "host", "sub": "sub"}.get(st, st)
            lines.append(("%-14s %-6s %5d %5d %4d %4d %4d %4d %5d %8s  %s" % (short(t.id), label, t.turns, t.calls, t.gpu, t.jail,
                                                                            t.net, t.denied, t.files, _dur(wall), t.last[:40]),
                          "a" if st == "ask" else ("d" if st == "done" else ("b" if st == "error" else " "))))
        if not lines:
            lines = [("(no tasks%s)" % ("" if want == "all" else " in state " + want), "d")]
    body_h = inner_h - len(head)
    n = len(lines)
    if view == "tasks":                                  # scrolls down from the top (newest first)
        scroll = min(scroll, max(0, n - body_h))
        vis, first = lines[scroll:scroll + body_h], scroll
    else:                                                # scrolls up from the bottom (the live end)
        scroll = min(scroll, max(0, n - body_h))
        vis, first = lines[max(0, n - body_h - scroll):n - scroll], max(0, n - body_h - scroll)
    ui["scroll"], ui["page"] = scroll, max(1, body_h - 1)
    pos = "LIVE" if (scroll == 0 and view != "tasks") else "%d-%d/%d" % (first + 1 if n else 0, first + len(vis), n)
    hint = " [%s]  PgUp/PgDn  F1 log  F2 chat  F3 tasks " % pos
    g.put(LX + LW - 1 - len(hint), 2, hint, "d")
    for i, item in enumerate(head + vis):
        if isinstance(item, list):                       # a map row: one (char, style) per cell
            for j, (c, sty) in enumerate(item):
                g.put(LX + 1 + j, 3 + i, c, sty)
        else:
            g.put(LX + 1, 3 + i, item[0], item[1], inner_w)
    g.put(LX + 1, h - 4, "─" * inner_w, "d")
    prompt = "gcpu> " + ui.get("input", "")
    g.put(LX + 1, h - 3, prompt[-inner_w:], "b", inner_w)
    if ui.get("msg"):
        g.put(LX + 1, h - 4, " %s " % ui["msg"][:inner_w - 2], "a")
    # ---- right column
    y = 2
    g.box(RX, y, RW, 7, "GPU %s :: %s" % (obs.gpu.index, gs["name"].replace("NVIDIA ", "")))
    g.put(RX + 2, y + 1, "ARCH  : %s   PCI %s" % (gs["cc"], gs["pci"]), " ")
    g.put(RX + 2, y + 2, "LINK  : PCIe %s   PSTATE P%d   SM %d MHz" % (gpu["pcie"], gpu["pstate"], gpu["sm_clock"]), " ")
    g.put(RX + 2, y + 3, "TEMP  : %3d C " % gpu["temp"], " ")
    g.bar(RX + 17, y + 3, RW - 20, gpu["temp"] / 95.0)
    pl = gs["power_limit"] or 400
    g.put(RX + 2, y + 4, "POWER : %3d W " % gpu["power"], " ")
    g.bar(RX + 17, y + 4, RW - 20, gpu["power"] / pl)
    g.put(RX + 2, y + 5, "LIMIT : %d W" % pl, "d")
    y += 7
    g.box(RX, y, RW, 8, "GPU UTIL (nvtop)")
    g.put(RX + 2, y + 1, "MODEL STEPS %3.0f%%  NVML %3d%% (resident loop)  MEM %3d%%" % (
        r.get("busy", 0.0), gpu["util"], gpu["mem_util"]), "b", RW - 4)
    g.chart(RX + 2, y + 2, RW - 4, 5, obs.hist["busy"], 100)
    y += 8
    g.box(RX, y, RW, 8, "MEMORY (%s)" % _fmt_bytes(gpu["mem_total"]))
    g.put(RX + 2, y + 1, "VRAM  : %s / %s" % (_fmt_bytes(gpu["mem_used"]), _fmt_bytes(gpu["mem_total"])), " ")
    g.bar(RX + 2, y + 2, RW - 4, gpu["mem_used"] / max(1, gpu["mem_total"]))
    kv = float(info.get("kv_gib") or 0) * 2**30
    rsv = float(info.get("gpu_mem_gib") or 0) * 2**30
    g.put(RX + 2, y + 3, "MODEL %s  KV POOL %s  AGENTS+CTX %s" % (_fmt_bytes(max(0, rsv - kv)), _fmt_bytes(kv),
                                                              _fmt_bytes(max(0, gpu["mem_used"] - rsv))), "d", RW - 4)
    nb, bs = geom["nblocks"], geom["block_size"]
    free, cached = es.get("kv_free_blocks", 0), es.get("kv_cached_blocks", 0)
    g.put(RX + 2, y + 4, "KV    : %d pages x %d tok = %dk tok" % (nb, bs, nb * bs // 1000), " ")
    g.put(RX + 2, y + 5, "FREE %d  CACHED %d  IN USE %d" % (free, cached, max(0, nb - free - cached)), " ")
    q, hit = es.get("prefix_query_tokens", 0), es.get("prefix_hit_tokens", 0)
    g.put(RX + 2, y + 6, "PROMPT CACHE HITS %.1f%% of %dk prompt tok" % (100.0 * hit / q if q else 0, q // 1000), " ")
    y += 8
    g.box(RX, y, RW, 9, "INFERENCE")
    tps = r.get("tok_s", 0.0)
    g.put(RX + 2, y + 1, "%7.1f tok/s" % tps, "b")
    g.put(RX + 32, y + 1, "PEAK %7.1f" % obs.peak_tps, "d")
    g.chart(RX + 2, y + 2, RW - 4, 3, obs.hist["tok_s"], max(1.0, obs.peak_tps))
    acc = r.get("accept")
    g.put(RX + 2, y + 5, "STEPS/S %5.0f  ROWS/STEP %4.1f  MTP ACCEPT %s" % (r.get("steps_s", 0), r.get("rows_step", 0),
                                                                           "--" if acc is None else "%3.0f%%" % (100 * acc)), " ")
    g.put(RX + 2, y + 6, "PREFILL %6.0f tok/s   SLOTS %d   ACTIVE %d" % (r.get("prefill_s", 0), geom["nslots"],
                                                                         es.get("active", 0)), " ")
    g.put(RX + 2, y + 7, "ADMITTED %d  DONE %d  PREEMPT %d  REJECT %d" % (es.get("admitted", 0), es.get("finished", 0),
                                                                          es.get("preemptions", 0), es.get("rejected", 0)), "d")
    y += 9
    g.box(RX, y, RW, 8, "AGENTD (GPU agent runtime)")
    if a:
        st = a["stats"]
        running = sum(1 for t in obs.tasks.values() if t.status in ("run", "ask"))
        asks = sum(len(t.asks) for t in obs.tasks.values())
        g.put(RX + 2, y + 1, "WORKERS 1+%d  AGENTS %d  RUNNING %d  QUEUED %d" % (a["workers"], a["max_agents"], running,
                                                                                a["queued"]), " ")
        g.put(RX + 2, y + 2, "TASKS DONE %d   TURNS %d   CALLS %d" % (st["tasks_done"], st["turns"], st["calls"]), " ")
        live = [sum(getattr(t, k) for t in obs.tasks.values()) for k in ("gpu", "jail", "net", "denied")]
        cg, cj, cn, cd = live if sum(live) else (st["gpu"], st["jail"], st["net"], st["denied"])   # live, per call
        tot = max(1, cg + cj + cn + cd)
        g.put(RX + 2, y + 3, "ON GPU %3.0f%% " % (100.0 * cg / tot), "b")
        g.bar(RX + 16, y + 3, RW - 19, cg / tot)
        g.put(RX + 2, y + 4, "GPU %d  JAIL %d  NET %d  DENIED %d   (calls seen)" % (cg, cj, cn, cd), " ")
        g.put(RX + 2, y + 5, "JAIL QUEUE %d   ASKS %d   %s" % (a["jail_queue"], asks, "EVENTS LOST %d" % a["lost"] if a["lost"] else ""),
              "a" if asks else " ")
        g.put(RX + 2, y + 6, "STATE %s   HEARTBEAT %d" % ({1: "RUN", 2: "EXITED"}.get(a["state"], "?"), a["heartbeat"]), "d")
    else:
        g.put(RX + 2, y + 1, "no agentd region (boot without --agentd)", "d")
    y += 8
    g.box(RX, y, RW, h - 1 - y, "RUNTIME")
    if boot:
        since = boot["cpu_s"] - float(info.get("cpu_at_ready", boot["cpu_s"]))
        g.put(RX + 2, y + 1, "HOST  : boot pid %s, state %s%s" % (info.get("pid"), boot["state"],
                                                               " (frozen: GPU-only)" if boot["state"] == "T" else ""),
              "b" if boot["state"] == "T" else " ", RW - 4)
        g.put(RX + 2, y + 2, "        host CPU since READY %.2f s" % max(0.0, since), "d", RW - 4)
        g.put(RX + 2, y + 3, "UPTIME: %s   LANES %d/%d" % (_dur(boot["age_s"]), e["lanes_used"], geom["nlanes"]), " ")
    else:
        g.put(RX + 2, y + 1, "HOST  : boot process not found", "d")
    api = ui.get("api") or front.get("url") or "-"
    g.put(RX + 2, y + 4, "API   : %s" % api[:RW - 12], " ")
    # ---- footer
    g.fill(0, h - 1, w, 1, "i")
    g.put(1, h - 1, "GCPU | GPU-resident inference OS | theme %s | help  status  submit  chat  tasks  task N  grep  approve  deny  cancel  json  theme"
          % ui.get("theme", "unix"), "i")
    return g
