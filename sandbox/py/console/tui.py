"""Terminal front end (curses): the same 160 x 50 screen, cropped or padded to the terminal, a few colors."""
import curses
import time

from .screen import THEMES, render


def run(console, fps=4):
    curses.wrapper(_main, console, fps)


def _pairs(theme):
    fg, bg, acc = THEMES[theme]["curses"]
    curses.init_pair(1, fg, bg)
    curses.init_pair(2, acc, bg)
    curses.init_pair(3, bg if bg else 0, fg)


def _main(scr, console, fps):
    curses.curs_set(0)
    curses.start_color()
    try:
        curses.use_default_colors()
    except curses.error:
        pass
    scr.nodelay(True)
    scr.keypad(True)
    theme = None
    nxt = 0.0
    while not console.quit:
        if theme != console.ui["theme"]:
            theme = console.ui["theme"]
            _pairs(theme)
            scr.bkgd(" ", curses.color_pair(1))
        now = time.time()
        if now >= nxt:
            console.obs.sample()
            nxt = now + 1.0 / fps
        h, w = scr.getmaxyx()
        with console.lock:
            g = render(console.obs, console.ui, w=max(120, w), h=max(40, h))
        sty = {" ": curses.color_pair(1), "b": curses.color_pair(1) | curses.A_BOLD, "d": curses.color_pair(1) | curses.A_DIM,
               "a": curses.color_pair(2) | curses.A_BOLD, "i": curses.color_pair(3)}
        for y in range(min(h, g.h)):
            row, st = g.ch[y], g.st[y]
            x = 0
            while x < min(w, g.w):
                k = st[x]
                x2 = x
                while x2 < min(w, g.w) and st[x2] == k:
                    x2 += 1
                try:
                    scr.addstr(y, x, "".join(row[x:x2]), sty.get(k, sty[" "]))
                except curses.error:
                    pass
                x = x2
        scr.refresh()
        try:
            c = scr.get_wch()
        except curses.error:
            time.sleep(0.03)
            continue
        if c in ("\n", "\r", curses.KEY_ENTER):
            line, console.ui["input"] = console.ui["input"], ""
            out = console.run(line)
            console.ui["msg"] = out.splitlines()[0][:100] if out else ""
            if out and len(out.splitlines()) > 1:
                for ln in out.splitlines():
                    console.obs.log.append((time.time(), 0, ln, "say"))
        elif c in (curses.KEY_BACKSPACE, "\x7f", "\b"):
            console.ui["input"] = console.ui["input"][:-1]
        elif c == curses.KEY_F1:
            console.run("log")
        elif c == curses.KEY_F2:
            console.run("chat")
        elif c == curses.KEY_F3:
            console.run("tasks")
        elif c in (curses.KEY_PPAGE, curses.KEY_NPAGE, curses.KEY_HOME, curses.KEY_END):
            console.run({curses.KEY_PPAGE: "up", curses.KEY_NPAGE: "down", curses.KEY_HOME: "top", curses.KEY_END: "end"}[c])
        elif c == "\x1b":
            console.ui["input"] = ""
        elif isinstance(c, str) and c.isprintable():
            console.ui["input"] += c
