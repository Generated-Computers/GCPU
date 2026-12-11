"""The console screen: a W x H character grid (default 160 x 50, i.e. 1280 x 800 with an 8 x 16 font) plus one style
code per cell. Styles: ' ' normal, 'b' bright, 'd' dim, 'a' accent, 'i' inverse. Themes map styles to colors; the
text alone is the agent-readable form of the screen."""
import os
import re
import time

from .observe import short

SPARK = " ▁▂▃▄▅▆▇█"
FULL, LIGHT = "━", "─"
THEMES = {   # web palette: bg, fg (normal), bright, dim, accent; curses: (fg, bg, accent) color numbers
    "hacker": dict(bg="#040806", fg="#33f07a", b="#d6ffe6", d="#328758", a="#00f0ff", curses=(2, 0, 6)),
    "cyber": dict(bg="#05060f", fg="#4ef2ff", b="#eefbff", d="#376591", a="#ffb703", curses=(6, 0, 3)),
    "mono": dict(bg="#0b0c0c", fg="#a9adaa", b="#e4e6e4", d="#4b4f4d", a="#86b38a", curses=(7, 0, 2)),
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


def _kv(g, x, y, items, w=None):
    """items: (label, value[, style]) pairs on one line; labels dim, values normal (or the given style)."""
    for it in items:
        lab, val, sty = (it + (" ",))[:3]
        if lab:
            g.put(x, y, lab, "d")
            x += len(lab) + 1
        g.put(x, y, str(val), sty)
        x += len(str(val)) + 3


def _section(g, x, y, w, name, right=""):
    tag = "[ %s ]" % name.upper()
    g.put(x, y, tag, "b")
    n = w - len(tag) - 1 - (len(right) + 2 if right else 0)
    g.put(x + len(tag) + 1, y, "─" * max(0, n), "d")
    if right:
        g.put(x + w - len(right), y, right, "a" if "resident" in right or "run" in right else "d")


_PLACE = re.compile(r" (JAIL|NET|DENY|DEVICE|HOSTFS|INVALID|ASK) ")


def render(obs, ui, w=160, h=50):
    """obs: Observer (after sample()); ui: dict(view, theme, input, msg, task_filter, chat_scroll)."""
    s, info, front = obs.last, obs.info, obs.front
    g = Grid(w, h)
    e, a, gpu, gs, r, boot = s["engine"], s["agentd"], s["gpu"], s["gpu_static"], s["rates"], s["boot"]
    es, geom = e["stats"], obs.engine.geom
    M, RW = 2, 54                       # margin; right column width
    LX = M
    LW = w - RW - 2 * M - 4             # left pane LX .. LX+LW-1; separator at SX; right column RX .. w-M-1
    SX = LX + LW + 2
    RX = w - M - RW
    # ---- top line
    g.put(M, 0, "[GCPU://OS]", "a")
    spec = "%s  ::  %s  ::  mtp %s" % (model_name(info).lower(), "40L 256-moe gdn+qsa" if "qwen4" in str(info.get("model", "")).lower()
                                       else info.get("adapter", ""), info.get("spec_k") or "off")
    if a and a.get("gpu_only"):
        spec += "  ::  GPU-ONLY"
    g.put(M + 13, 0, spec[:w - 68], " ")
    run = {1: "ONLINE", 2: "HALTED"}.get(e["state"], "BOOTING")
    up = _dur(boot["age_s"]) if boot else "--:--:--"
    right = "gpu%s %s   %s  up %s" % (obs.gpu.index, gs["name"].replace("NVIDIA ", "").lower(), "  " + run, up)
    rx = w - M - len(right)
    g.put(rx, 0, right, "d")
    dot = rx + right.index(run) - 2
    g.put(dot, 0, "●" if run == "ONLINE" else "○", "a" if run == "ONLINE" else "d")
    g.put(dot + 2, 0, run, "b" if run == "ONLINE" else "d")
    g.put(M, 1, "─" * (w - 2 * M), "d")
    # ---- left pane: tabs, body, prompt
    view = ui.get("view", "log")
    x = LX
    for key, name in (("F1", "log"), ("F2", "chat"), ("F3", "tasks")):
        on = view == name
        lbl = "[%s] %s" % (key, name.upper())
        g.put(x, 2, "[%s]" % key, "a" if on else "d")
        g.put(x + len(key) + 3, 2, name.upper(), "b" if on else "d")
        if on:
            g.put(x, 3, "━" * len(lbl), "a")
        x += len(lbl) + 4
    filt = []
    if view == "log" and ui.get("task_filter"):
        filt.append("task %s" % short(ui["task_filter"]))
    if view == "log" and ui.get("grep"):
        filt.append("grep '%s'" % ui["grep"][:20])
    if view == "tasks" and ui.get("tfilter", "all") != "all":
        filt.append("%s only" % ui["tfilter"])
    if filt:
        g.put(x + 2, 2, " · ".join(filt), " ")
    for xx in range(LX, LX + LW):
        if g.st[3][xx] != "a":
            g.put(xx, 3, "─", "d")
    top, bottom = 4, h - 5             # body rows top .. bottom
    inner_h, inner_w = bottom - top + 1, LW
    scroll = max(0, int(ui.get("scroll") or 0))
    lines, head = [], []
    if view == "log":
        flt, pat = ui.get("task_filter"), (ui.get("grep") or "").lower()
        for t, tid, text, kind in obs.log:
            if flt and tid != flt:
                continue
            if pat and pat not in text.lower():
                continue
            ts = time.strftime("%H:%M:%S", time.localtime(t))
            sty = {"ask": "a", "error": "b", "final": "b", "done": "d", "say": "d", "file": "d"}.get(kind, " ")
            lines.append(("%s  %s" % (ts, text), sty))
        if not lines:
            lines = [("no agent activity yet. submit a task with 'submit <prompt>' or through the agent api." if not (flt or pat)
                      else "nothing matches the filter. 'log' clears it.", "d")]
    elif view == "chat":
        for who, text in obs.chat:
            pre = "you> " if who == "you" else ("gcpu> " if who == "sys" else "model> ")
            for ln in _wrap(pre + text, inner_w):
                lines.append((ln, "b" if who == "you" else ("d" if who == "sys" else " ")))
        if not lines:
            lines = [("type a message and press enter. it goes to the model through the openai api lane.", "d")]
    else:
        tasks = list(obs.tasks.values())
        cnt = dict(gen=0, host=0, sub=0, ask=0, done=0, error=0)
        cells = []
        for t in tasks:
            st = task_state(t)
            cnt[st] += 1
            cells.append(MAP[st])
        running = cnt["gen"] + cnt["host"] + cnt["sub"]
        head.append(("agents %d   running %d (generating %d, host call %d, subagent %d)   ask %d   done %d   error %d" % (
            len(tasks), running, cnt["gen"], cnt["host"], cnt["sub"], cnt["ask"], cnt["done"], cnt["error"]), "b"))
        rows = min(MAP_ROWS, max(1, -(-len(cells) // inner_w)))
        cells = cells[-rows * inner_w:]
        for r0 in range(rows):
            head.append(cells[r0 * inner_w:(r0 + 1) * inner_w])
        head.append(("1 cell = 1 task, oldest first:  G generating  H host call  S subagent  ? approval  . done  X error", "d"))
        head.append(("%-14s %-6s %5s %5s %4s %4s %4s %4s %5s %8s  %s" % ("task", "state", "turns", "calls", "gpu", "jail",
                                                                      "net", "deny", "files", "wall", "last call"), "d"))
        want = ui.get("tfilter", "all")
        for t in reversed(tasks):
            st = task_state(t)
            if want != "all" and not (st == want or (want == "run" and st in ("gen", "host", "sub"))):
                continue
            wall = (t.t1 or s["now"]) - t.t0
            lines.append(("%-14s %-6s %5d %5d %4d %4d %4d %4d %5d %8s  %s" % (short(t.id), st, t.turns, t.calls, t.gpu, t.jail,
                                                                            t.net, t.denied, t.files, _dur(wall), t.last[:40]),
                          "a" if st == "ask" else ("d" if st == "done" else ("b" if st == "error" else " "))))
        if not lines:
            lines = [("no tasks%s" % ("" if want == "all" else " in state " + want), "d")]
    body_h = inner_h - len(head)
    n = len(lines)
    if view == "tasks":                                  # scrolls down from the top (newest first)
        scroll = min(scroll, max(0, n - body_h))
        vis, first = lines[scroll:scroll + body_h], scroll
    else:                                                # scrolls up from the bottom (the live end)
        scroll = min(scroll, max(0, n - body_h))
        vis, first = lines[max(0, n - body_h - scroll):n - scroll], max(0, n - body_h - scroll)
    ui["scroll"], ui["page"] = scroll, max(1, body_h - 1)
    live = scroll == 0 and view != "tasks"
    pos = "live" if live else "%d-%d of %d" % (first + 1 if n else 0, first + len(vis), n)
    g.put(LX + LW - len(pos) - 13, 2, "pgup pgdn", "d")
    g.put(LX + LW - len(pos), 2, pos, "a" if live else " ")
    for i, item in enumerate(head + vis):
        yy = top + i
        if isinstance(item, list):                       # a map row: one (char, style) per cell
            for j, (c, sty) in enumerate(item):
                g.put(LX + j, yy, c, sty)
            continue
        g.put(LX, yy, item[0], item[1], inner_w)
        if view == "log" and item[1] == " ":             # placements off the GPU stand out; GPU stays plain
            m = _PLACE.search(item[0][:60])
            if m:
                g.put(LX + m.start(1), yy, m.group(1), "a")
    g.put(LX, h - 4, "─" * LW, "d")
    if ui.get("msg"):
        g.put(LX, h - 4, " %s " % ui["msg"][:inner_w - 2], "a")
    prompt = "gcpu@gpu%s:/#" % obs.gpu.index
    g.put(LX, h - 3, prompt, "a")
    px = len(prompt) + 1
    g.put(LX + px, h - 3, (ui.get("input", "") + "█")[-(inner_w - px):], "b", inner_w - px)
    for yy in range(2, h - 2):
        g.put(SX, yy, "│", "d")
    # ---- right column
    y = 2
    _section(g, RX, y, RW, "gpu", gs["cc"])
    _kv(g, RX, y + 1, (("link", "pcie %s" % gpu["pcie"]), ("pstate", "p%d" % gpu["pstate"]), ("sm", "%d mhz" % gpu["sm_clock"])))
    g.put(RX, y + 2, "temp", "d")
    g.put(RX + 7, y + 2, "%3d c" % gpu["temp"], " ")
    g.bar(RX + 16, y + 2, RW - 16, gpu["temp"] / 95.0)
    pl = gs["power_limit"] or 400
    g.put(RX, y + 3, "power", "d")
    g.put(RX + 7, y + 3, "%3d w" % gpu["power"], " ")
    g.bar(RX + 16, y + 3, RW - 16, gpu["power"] / pl)
    y += 5
    _section(g, RX, y, RW, "compute", "nvml %d%%, resident loop" % gpu["util"])
    g.put(RX, y + 1, "model steps", "d")
    g.put(RX + 12, y + 1, "%3.0f%%" % r.get("busy", 0.0), "b")
    g.put(RX + 20, y + 1, "mem bw", "d")
    g.put(RX + 27, y + 1, "%3d%%" % gpu["mem_util"], " ")
    g.chart(RX, y + 2, RW, 3, obs.hist["busy"], 100, " ")
    y += 6
    _section(g, RX, y, RW, "memory", "%s / %s" % (_fmt_bytes(gpu["mem_used"]), _fmt_bytes(gpu["mem_total"])))
    g.bar(RX, y + 1, RW, gpu["mem_used"] / max(1, gpu["mem_total"]))
    kv = float(info.get("kv_gib") or 0) * 2**30
    rsv = float(info.get("gpu_mem_gib") or 0) * 2**30
    _kv(g, RX, y + 2, (("model", _fmt_bytes(max(0, rsv - kv))), ("kv pool", _fmt_bytes(kv)),
                       ("agents", _fmt_bytes(max(0, gpu["mem_used"] - rsv)))))
    nb, bs = geom["nblocks"], geom["block_size"]
    free, cached = es.get("kv_free_blocks", 0), es.get("kv_cached_blocks", 0)
    _kv(g, RX, y + 3, (("kv", "%d x %d tok = %dk tok" % (nb, bs, nb * bs // 1000)),))
    _kv(g, RX, y + 4, (("free", free), ("cached", cached), ("in use", max(0, nb - free - cached))))
    q, hit = es.get("prefix_query_tokens", 0), es.get("prefix_hit_tokens", 0)
    _kv(g, RX, y + 5, (("prompt cache", "%.1f%% of %dk tok" % (100.0 * hit / q if q else 0, q // 1000)),))
    y += 7
    tps = r.get("tok_s", 0.0)
    _section(g, RX, y, RW, "inference", "peak %.0f tok/s" % obs.peak_tps)
    g.put(RX, y + 1, "%.1f" % tps, "b")
    g.put(RX + len("%.1f" % tps) + 1, y + 1, "tok/s", "d")
    g.chart(RX + 16, y + 1, RW - 16, 2, obs.hist["tok_s"], max(1.0, obs.peak_tps), " ")
    acc = r.get("accept")
    _kv(g, RX, y + 3, (("steps/s", "%.0f" % r.get("steps_s", 0)), ("rows/step", "%.1f" % r.get("rows_step", 0)),
                       ("mtp accept", "--" if acc is None else "%.0f%%" % (100 * acc))))
    _kv(g, RX, y + 4, (("prefill", "%.0f tok/s" % r.get("prefill_s", 0)), ("slots", geom["nslots"]),
                       ("active", es.get("active", 0))))
    _kv(g, RX, y + 5, (("admitted", es.get("admitted", 0)), ("done", es.get("finished", 0)),
                       ("preempt", es.get("preemptions", 0)), ("reject", es.get("rejected", 0))))
    y += 7
    if a:
        st = a["stats"]
        _section(g, RX, y, RW, "agentd", "%s  heartbeat %d" % ({1: "run", 2: "exited"}.get(a["state"], "?"), a["heartbeat"]))
        running = sum(1 for t in obs.tasks.values() if t.status in ("run", "ask"))
        asks = sum(len(t.asks) for t in obs.tasks.values())
        _kv(g, RX, y + 1, (("workers", "1+%d" % a["workers"]), ("agents", a["max_agents"]), ("running", running),
                           ("queued", a["queued"])))
        _kv(g, RX, y + 2, (("tasks done", st["tasks_done"]), ("turns", st["turns"]), ("calls", st["calls"])))
        live = [sum(getattr(t, k) for t in obs.tasks.values()) for k in ("gpu", "jail", "net", "denied")]
        cg, cj, cn, cd = live if sum(live) else (st["gpu"], st["jail"], st["net"], st["denied"])
        tot = max(1, cg + cj + cn + cd)
        g.put(RX, y + 3, "on gpu", "d")
        g.put(RX + 7, y + 3, "%5.1f%%" % (100.0 * cg / tot), "b")
        g.bar(RX + 16, y + 3, RW - 16, cg / tot, "a")
        _kv(g, RX, y + 4, (("gpu", cg), ("jail", cj, "a" if cj else " "), ("net", cn, "a" if cn else " "),
                           ("denied", cd, "a" if cd else " ")))
        _kv(g, RX, y + 5, (("jail queue", a["jail_queue"]), ("asks", asks, "a" if asks else " ")) +
            ((("events lost", a["lost"], "a"),) if a["lost"] else ()))
    else:
        _section(g, RX, y, RW, "agentd")
        g.put(RX, y + 1, "no agentd region (boot without --agentd)", "d")
    y += 7
    _section(g, RX, y, RW, "host")
    if boot:
        since = boot["cpu_s"] - float(info.get("cpu_at_ready", boot["cpu_s"]))
        frozen = boot["state"] == "T"
        _kv(g, RX, y + 1, (("boot pid", info.get("pid")), ("state", boot["state"] + (" frozen" if frozen else ""),
                                                           "b" if frozen else " ")))
        _kv(g, RX, y + 2, (("cpu since ready", "%.2f s" % max(0.0, since), "b"),))
        _kv(g, RX, y + 3, (("lanes", "%d/%d" % (e["lanes_used"], geom["nlanes"])),))
    else:
        g.put(RX, y + 1, "boot process not found", "d")
    api = ui.get("api") or front.get("url") or "-"
    _kv(g, RX, y + 4, (("api", api[:RW - 6]),))
    # ---- bottom line
    g.put(M, h - 2, "─" * (w - 2 * M), "d")
    cmds = "help  status  submit  chat  tasks  task N  grep  approve  deny  cancel  json  theme"
    g.put(M, h - 1, cmds, "d")
    tag = "GENERATED COMPUTERS :: GCPU"
    g.put(w - M - len(tag), h - 1, tag, "d")
    return g
