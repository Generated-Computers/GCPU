"""GCPU console.

  python -m console                    live screen in the terminal (finds the running system)
  python -m console --web [--port N]   the same screen in a browser: http://127.0.0.1:N/console
  python -m console --snapshot         print the screen once, as text (for agents and logs)
  python -m console --cmd "status"     run commands and print their output (for agents; repeatable)
  python -m console --list             running GCPU systems
Options: --shm NAME (engine region, e.g. gcpu_x), --gpu N (physical index for the HUD), --api URL, --theme T.
"""
import argparse
import glob
import json
import os
import sys
import time

from .commands import Console
from .observe import Observer


def systems():
    out = []
    for f in sorted(glob.glob("/dev/shm/*.info.json")):
        try:
            d = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        shm = os.path.basename(f)[:-len(".info.json")]
        if os.path.exists("/dev/shm/" + shm):
            out.append((shm, d))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gcpu-console", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm")
    ap.add_argument("--gpu")
    ap.add_argument("--api")
    ap.add_argument("--theme", default=os.environ.get("GCPU_THEME", "hacker"))
    ap.add_argument("--web", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8812)
    ap.add_argument("--snapshot", action="store_true")
    ap.add_argument("--png", metavar="FILE", help="save the screen as a 1280x800 framebuffer image")
    ap.add_argument("--cmd", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--local", action="store_true", help="--cmd/--snapshot on a local view, not the front end's console")
    a = ap.parse_args(argv)
    found = systems()
    if a.list:
        for shm, d in found:
            print("%-28s pid %-8s gpu %-6s model %s agentd %s" % (shm, d.get("pid"), d.get("gpu"), d.get("model"),
                                                                (d.get("agentd") or {}).get("agents")))
        return 0
    shm = a.shm
    if not shm:
        if len(found) != 1:
            print("%s running GCPU systems; choose one with --shm:" % ("no" if not found else len(found)), file=sys.stderr)
            for s, d in found:
                print("  %s  (gpu %s, %s)" % (s, d.get("gpu"), d.get("model")), file=sys.stderr)
            return 2
        shm = found[0][0]
    con = Console(Observer(shm, gpu=a.gpu), api=a.api, theme=a.theme)
    if a.png:
        import urllib.request
        try:
            data = urllib.request.urlopen(con.api + "/console/screen.png", timeout=60).read() if con.api and not a.local else None
        except Exception:  # noqa: BLE001
            data = None
        if data is None:
            from .framebuffer import png
            from .screen import render
            con.obs.sample()
            time.sleep(1.0)
            con.obs.sample()
            data = png(render(con.obs, con.ui), con.ui["theme"])
        open(a.png, "wb").write(data)
        print("saved", a.png)
        if not (a.cmd or a.snapshot):
            return 0
    if (a.cmd or a.snapshot) and con.api and not a.local:
        # a front end runs: use its console (shared state: what an agent changes, every viewer sees)
        import urllib.request
        try:
            for c in a.cmd:
                req = urllib.request.Request(con.api + "/console/cmd", data=json.dumps({"cmd": c}).encode(), method="POST",
                                             headers={"Content-Type": "application/json"})
                print(json.loads(urllib.request.urlopen(req, timeout=60).read())["out"])
            if a.snapshot:
                print(urllib.request.urlopen(con.api + "/console/screen.txt", timeout=30).read().decode())
            return 0
        except Exception as ex:  # noqa: BLE001
            print("(front end console unreachable: %s; local view)" % ex, file=sys.stderr)
    if a.cmd or a.snapshot:
        con.obs.sample()
        time.sleep(1.0)
        con.obs.sample()
        for c in a.cmd:
            print(con.run(c))
        if a.snapshot:
            print(con.run("screen"))
        return 0
    if a.web:
        from .web import serve
        serve(con, a.host, a.port)
        return 0
    from .tui import run
    run(con)
    return 0


if __name__ == "__main__":
    sys.exit(main())
