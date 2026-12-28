"""Web front end: the same screen in a browser (GET /console), as JSON (GET /console/screen), as text for agents
(GET /console/screen.txt), and the command line (POST /console/cmd {"cmd": "..."} -> {"out": "..."}).
Mounted into gcpu_serve's app (install), or served alone (serve) when no front end runs."""
import json
import threading
import time

from .screen import THEMES, render

PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GCPU://CONSOLE</title>
<style>
 *{box-sizing:border-box}
 html,body{margin:0;background:#020504;color:#33f07a;height:100%;font-family:"DejaVu Sans Mono","Liberation Mono","Courier New",monospace}
 #wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100%;padding:14px}
 #hud{width:1284px;display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;font-size:12px;letter-spacing:0.6px}
 .hud-l,.hud-r{display:flex;align-items:center;gap:8px}
 .badge{padding:3px 8px;border:1px solid #2c754d;background:#040a07;color:#33f07a;cursor:pointer;user-select:none;transition:all .12s}
 .badge:hover{border-color:#33f07a;color:#d6ffe6;box-shadow:0 0 10px rgba(51,240,122,0.22)}
 .badge.on{border-color:#00f0ff;color:#00f0ff}
 .pulse{display:inline-block;width:7px;height:7px;border-radius:50%;background:#00f0ff;box-shadow:0 0 8px #00f0ff;margin-right:4px;animation:p 1.8s infinite}
 @keyframes p{0%,100%{opacity:1}50%{opacity:.25}}
 #frame{position:relative;border:1px solid #2c754d;box-shadow:0 0 42px rgba(51,240,122,0.14),inset 0 0 24px rgba(0,0,0,0.65);background:#040806;padding:2px}
 #scr{margin:0;padding:0;font:13.34px/16px "DejaVu Sans Mono","Liberation Mono","Courier New",monospace;
      white-space:pre;width:1280px;height:800px;overflow:hidden;font-variant-ligatures:none;position:relative;z-index:1}
 #scr span{display:inline}
 #frame.crt::after{content:"";position:absolute;inset:0;pointer-events:none;z-index:2;
   background:repeating-linear-gradient(0deg,rgba(0,0,0,0.18) 0px,rgba(0,0,0,0.18) 1px,transparent 1px,transparent 3px)}
 #drawer{display:none;position:absolute;left:24px;right:24px;bottom:48px;max-height:360px;overflow:auto;z-index:5;
   background:rgba(4,10,7,0.96);border:1px solid #00f0ff;box-shadow:0 0 24px rgba(0,240,255,0.2);padding:12px 14px;color:#d6ffe6;font-size:12.5px;white-space:pre-wrap}
 #drawer-hdr{display:flex;justify-content:space-between;color:#00f0ff;border-bottom:1px solid #185435;padding-bottom:6px;margin-bottom:8px;font-weight:bold}
 #drawer-close{cursor:pointer;padding:0 6px;border:1px solid #185435}
 #drawer-close:hover{border-color:#00f0ff}
 #cmd{position:absolute;left:-9999px}
 .hint{width:1284px;display:flex;justify-content:space-between;font:11.5px monospace;color:#459668;margin-top:8px}
</style></head><body><div id="wrap">
<div id="hud">
  <div class="hud-l">
    <span class="badge on" id="b-link"><span class="pulse"></span>LINK:LIVE</span>
    <span class="badge" id="v-log" onclick="run('log')">[F1] LOG</span>
    <span class="badge" id="v-chat" onclick="run('chat')">[F2] CHAT</span>
    <span class="badge" id="v-tasks" onclick="run('tasks')">[F3] TASKS</span>
    <span class="badge" onclick="run('status')">STATUS</span>
  </div>
  <div class="hud-r">
    <span class="badge on" id="b-crt" onclick="toggleCrt()">[F4] CRT:ON</span>
    <span class="badge" id="b-theme" onclick="cycleTheme()">THEME:HACKER</span>
    <span class="badge" onclick="run('help')">HELP</span>
  </div>
</div>
<div id="frame" class="crt">
  <pre id="scr">booting gcpu console...</pre>
  <div id="drawer"><div id="drawer-hdr"><span>// COMMAND OUTPUT</span><span id="drawer-close" onclick="closeDrawer()">[ESC] CLOSE</span></div><div id="drawer-body"></div></div>
</div>
<input id="cmd" autocomplete="off">
<div class="hint"><span>TYPE COMMAND + ENTER &middot; PGUP/PGDN SCROLL &middot; ESC CLEAR &middot; F4 CRT</span><span>AGENTS: GET /console/screen.txt &middot; POST /console/cmd</span></div>
</div>
<script>
let buf = "", busy = false, pal = null, curTheme = "hacker";
const ORDER = ["hacker","cyber","green","amber","mono","unix","bios"];
const B = location.pathname.endsWith("/console") ? location.pathname + "/" : location.pathname.replace(/[^/]*$/, "");
const scr = document.getElementById("scr");
const frame = document.getElementById("frame");
const drawer = document.getElementById("drawer");
const drawerBody = document.getElementById("drawer-body");
function esc(s){return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}
function toggleCrt(){const on=frame.classList.toggle("crt");const b=document.getElementById("b-crt");b.textContent="[F4] CRT:"+(on?"ON":"OFF");b.classList.toggle("on",on);}
function showDrawer(t){drawerBody.textContent=t;drawer.style.display="block";}
function closeDrawer(){drawer.style.display="none";}
function cycleTheme(){const nxt=ORDER[(ORDER.indexOf(curTheme)+1)%ORDER.length];run("theme "+nxt);}
async function tick(){
  if (busy) return; busy = true;
  try {
    const r = await fetch(B + "screen?input=" + encodeURIComponent(buf)); const d = await r.json();
    pal = d.palette; curTheme = d.theme || "hacker";
    document.getElementById("b-theme").textContent = "THEME:" + curTheme.toUpperCase();
    for (const v of ["log","chat","tasks"]) document.getElementById("v-"+v).classList.toggle("on", (d.view||"log") === v);
    document.body.style.background = pal.bg;
    frame.style.borderColor = pal.d;
    const glow = (curTheme === "hacker" || curTheme === "green" || curTheme === "cyber") ? `text-shadow:0 0 6px ${pal.a}55;` : "";
    const css = {" ": `color:${pal.fg}`, "b": `color:${pal.b};font-weight:bold;${glow}`, "d": `color:${pal.d}`,
                 "a": `color:${pal.a};font-weight:bold;${glow}`, "i": `color:${pal.bg};background:${pal.fg}`};
    let html = "";
    for (let y = 0; y < d.rows.length; y++) {
      const row = d.rows[y], st = d.styles[y];
      let x = 0;
      while (x < row.length) { let x2 = x; while (x2 < row.length && st[x2] === st[x]) x2++;
        html += `<span style="${css[st[x]]||css[" "]}">${esc(row.slice(x, x2))}</span>`; x = x2; }
      html += "\n";
    }
    scr.style.background = pal.bg; scr.innerHTML = html;
  } catch (e) {} finally { busy = false; }
}
async function run(c){
  const r = await fetch(B + "cmd", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({cmd:c})});
  const d = await r.json(); if (d.out && d.out.split("\n").length > 1) showDrawer(d.out); tick();
}
document.addEventListener("keydown", e => {
  if (e.key === "F1") { e.preventDefault(); run("log"); return; }
  if (e.key === "F2") { e.preventDefault(); run("chat"); return; }
  if (e.key === "F3") { e.preventDefault(); run("tasks"); return; }
  if (e.key === "F4") { e.preventDefault(); toggleCrt(); return; }
  const nav = {PageUp: "up", PageDown: "down", Home: "top", End: "end"}[e.key];
  if (nav) { e.preventDefault(); run(nav); return; }
  if (e.key === "Enter") { const c = buf; buf = ""; run(c); return; }
  if (e.key === "Backspace") { buf = buf.slice(0, -1); e.preventDefault(); tick(); return; }
  if (e.key === "Escape") { if (drawer.style.display === "block") closeDrawer(); else { buf = ""; tick(); } return; }
  if (e.key.length === 1 && !e.ctrlKey && !e.metaKey) { buf += e.key; e.preventDefault(); tick(); }
});
setInterval(tick, 250); tick();
</script></body></html>"""


VIEW_S, IDLE_S = 30.0, 1.0    # a viewer counts for 30 s after its last screen or command; sampling without one: 1 s


def viewed(console):
    """Someone looks at the console: sample at full rate (at once, if the sampler was idling)."""
    console.last_view = time.time()
    if getattr(console, "wake", None) is not None and not getattr(console, "sampling_fast", False):
        console.wake.set()


class Sampler(threading.Thread):
    """Samples the system for the console: 4 times a second while someone looks at it; otherwise once a second and
    without the GPU query, which keeps the log and the task table up with agentd's events at almost no CPU. (It
    sampled 4 times a second from the server's start, nobody watching; without pynvml each sample ran nvidia-smi:
    36% of a CPU core.)"""

    def __init__(self, console, hz=4):
        super().__init__(daemon=True)
        self.console, self.dt = console, 1.0 / hz
        console.wake = threading.Event()
        console.last_view = getattr(console, "last_view", 0.0)

    def run(self):
        c = self.console
        while not c.quit:
            fast = c.sampling_fast = time.time() - c.last_view < VIEW_S
            try:
                with c.lock:
                    c.obs.sample(gpu=fast)
            except Exception:  # noqa: BLE001
                pass
            c.wake.wait(self.dt if fast else IDLE_S)
            c.wake.clear()


def screen_json(console, input_=""):
    viewed(console)
    with console.lock:
        ui = dict(console.ui, input=input_ if input_ is not None else console.ui.get("input", ""))
        g = render(console.obs, ui)
    rows, styles = g.rows()
    return dict(w=g.w, h=g.h, rows=rows, styles=styles, theme=ui["theme"], view=ui.get("view", "log"),
                palette=THEMES[ui["theme"]])


def screen_text(console):
    viewed(console)
    with console.lock:
        return render(console.obs, console.ui).text()


def command(console, cmd):
    viewed(console)
    out = console.run(cmd or "")
    console.ui["msg"] = out.splitlines()[0][:100] if out else ""
    return out


def install(app, console):
    """Mount the console on a FastAPI app (gcpu_serve)."""
    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
    Sampler(console).start()

    @app.get("/console", response_class=HTMLResponse)
    async def page():
        return PAGE

    @app.get("/console/screen")
    async def screen(input: str = ""):   # noqa: A002
        return JSONResponse(screen_json(console, input))

    @app.get("/console/screen.png")
    async def screen_png():
        from fastapi.responses import Response
        from .framebuffer import png
        viewed(console)
        with console.lock:
            g = render(console.obs, console.ui)
        return Response(png(g, console.ui["theme"]), media_type="image/png")

    @app.get("/console/screen.txt", response_class=PlainTextResponse)
    async def screen_txt():
        return screen_text(console)

    @app.post("/console/cmd")
    async def cmd(req: Request):
        import asyncio
        if req.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return JSONResponse(dict(error="Content-Type must be application/json"), status_code=415)   # no cross-site form posts
        body = await req.json()
        # in a thread: commands call this server's own API (submit, cancel, chat), which must stay responsive
        out = await asyncio.get_running_loop().run_in_executor(None, command, console, body.get("cmd", ""))
        return JSONResponse(dict(out=out))


def serve(console, host="127.0.0.1", port=8812):
    """Serve the console alone (no FastAPI needed)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse
    Sampler(console).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            p = u.path.rstrip("/")
            if p in ("", "/console"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif p in ("/screen", "/console/screen"):
                inp = parse_qs(u.query).get("input", [""])[0]
                self._send(200, json.dumps(screen_json(console, inp)), "application/json")
            elif p in ("/screen.png", "/console/screen.png"):
                from .framebuffer import png
                viewed(console)
                with console.lock:
                    g = render(console.obs, console.ui)
                self._send(200, png(g, console.ui["theme"]), "image/png")
            elif p in ("/screen.txt", "/console/screen.txt"):
                self._send(200, screen_text(console), "text/plain; charset=utf-8")
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            p = urlparse(self.path).path.rstrip("/")
            if p not in ("/cmd", "/console/cmd"):
                return self._send(404, "not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            self._send(200, json.dumps(dict(out=command(console, body.get("cmd", "")))), "application/json")

    srv = ThreadingHTTPServer((host, port), H)
    print("GCPU console on http://%s:%d/console" % (host, port), flush=True)
    srv.serve_forever()
