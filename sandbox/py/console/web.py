"""Web front end: the same screen in a browser (GET /console), as JSON (GET /console/screen), as text for agents
(GET /console/screen.txt), and the command line (POST /console/cmd {"cmd": "..."} -> {"out": "..."}).
Mounted into gcpu_serve's app (install), or served alone (serve) when no front end runs."""
import json
import threading
import time

from .screen import THEMES, render

PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GCPU console</title>
<style>
 html,body{margin:0;background:#000;height:100%}
 #wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100%}
 #scr{margin:0;padding:0;font:13.34px/16px "DejaVu Sans Mono","Liberation Mono","Courier New",monospace;
      white-space:pre;width:1280px;height:800px;overflow:hidden;font-variant-ligatures:none}
 #scr span{display:inline}
 #cmd{position:absolute;left:-9999px}
 .hint{font:12px monospace;color:#3c3f3d;margin-top:8px}
</style></head><body><div id="wrap"><pre id="scr">booting console...</pre>
<input id="cmd" autocomplete="off"><div class="hint">type to command &middot; enter runs &middot; f1 log &middot; f2 chat &middot; f3 tasks &middot; pgup/pgdn scroll &middot; esc clears &middot; agents: GET /console/screen.txt, POST /console/cmd</div></div>
<script>
let buf = "", busy = false, pal = null;
const B = location.pathname.endsWith("/console") ? location.pathname + "/" : location.pathname.replace(/[^/]*$/, "");
const scr = document.getElementById("scr");
function esc(s){return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}
async function tick(){
  if (busy) return; busy = true;
  try {
    const r = await fetch(B + "screen?input=" + encodeURIComponent(buf)); const d = await r.json();
    pal = d.palette; document.body.style.background = pal.bg;
    const css = {" ": `color:${pal.fg}`, "b": `color:${pal.b};font-weight:bold`, "d": `color:${pal.d}`,
                 "a": `color:${pal.a};font-weight:bold`, "i": `color:${pal.bg};background:${pal.fg}`};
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
  const d = await r.json(); if (d.out && d.out.split("\n").length > 1) alert(d.out); tick();
}
document.addEventListener("keydown", e => {
  if (e.key === "F1") { e.preventDefault(); run("log"); return; }
  if (e.key === "F2") { e.preventDefault(); run("chat"); return; }
  if (e.key === "F3") { e.preventDefault(); run("tasks"); return; }
  const nav = {PageUp: "up", PageDown: "down", Home: "top", End: "end"}[e.key];
  if (nav) { e.preventDefault(); run(nav); return; }
  if (e.key === "Enter") { const c = buf; buf = ""; run(c); return; }
  if (e.key === "Backspace") { buf = buf.slice(0, -1); e.preventDefault(); tick(); return; }
  if (e.key === "Escape") { buf = ""; tick(); return; }
  if (e.key.length === 1 && !e.ctrlKey && !e.metaKey) { buf += e.key; e.preventDefault(); tick(); }
});
setInterval(tick, 250); tick();
</script></body></html>"""


class Sampler(threading.Thread):
    """Samples the system a few times a second for every viewer."""

    def __init__(self, console, hz=4):
        super().__init__(daemon=True)
        self.console, self.dt = console, 1.0 / hz

    def run(self):
        while not self.console.quit:
            try:
                with self.console.lock:
                    self.console.obs.sample()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.dt)


def screen_json(console, input_=""):
    with console.lock:
        ui = dict(console.ui, input=input_ if input_ is not None else console.ui.get("input", ""))
        g = render(console.obs, ui)
    rows, styles = g.rows()
    return dict(w=g.w, h=g.h, rows=rows, styles=styles, theme=ui["theme"], palette=THEMES[ui["theme"]])


def screen_text(console):
    with console.lock:
        return render(console.obs, console.ui).text()


def command(console, cmd):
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
        with console.lock:
            g = render(console.obs, console.ui)
        return Response(png(g, console.ui["theme"]), media_type="image/png")

    @app.get("/console/screen.txt", response_class=PlainTextResponse)
    async def screen_txt():
        return screen_text(console)

    @app.post("/console/cmd")
    async def cmd(req: Request):
        import asyncio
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
