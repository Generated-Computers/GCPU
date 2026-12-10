"""Replay opencode file-tool calls (read/write/edit) from recorded sessions through the GPU tools (host build)
and compare with what opencode actually returned.

The workspace is rebuilt as the trace goes: files written in-session are known exactly; a file first seen
through a complete read ("(End of file - total N lines)") is reconstructed from that output. Every later read of
a known file must match the recorded output byte for byte (paths mapped from the recorder's project dir onto
/workspace), and every edit must succeed/fail as it did. Reads of files the replay cannot know are skipped.
usage: python tools_replay.py norm/sessions.jsonl
"""
import ctypes
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


class Tools:
    def __init__(self, lib):
        self.L = ctypes.CDLL(lib)
        self.L.sbx_ws_new.restype = ctypes.c_void_p
        self.L.sbx_ws_out.restype = ctypes.c_void_p

    def new(self):
        return ctypes.c_void_p(self.L.sbx_ws_new(1 << 14, 128 << 20, 256 << 20))

    def out(self, h):
        n = ctypes.c_uint32()
        p = self.L.sbx_ws_out(h, ctypes.byref(n))
        return ctypes.string_at(p, n.value).decode("utf-8", "replace")


def reconstruct(out):
    """File text from a complete opencode read output, or None."""
    m = re.search(r"<content>\n(.*)\n\n\(End of file - total (\d+) lines\)\n</content>$", out, re.S)
    if not m:
        return None
    body, total = m.group(1), int(m.group(2))
    lines = body.split("\n") if body else []
    if len(lines) != total:
        return None
    txt = []
    for i, l in enumerate(lines):
        pre = "%d: " % (i + 1)
        if not l.startswith(pre):
            return None
        t = l[len(pre):]
        if len(t) > 2000:      # a capped long line: content unknown
            return None
        txt.append(t)
    return "\n".join(txt) + ("\n" if txt else "")


def main(path, lib):
    T = Tools(lib)
    L = T.L
    st = {"read_cmp": 0, "read_ok": 0, "read_skip": 0, "write": 0, "write_ok": 0, "edit_cmp": 0, "edit_ok": 0,
          "edit_skip": 0, "reconstructed": 0}
    bad = []
    for line in open(path):
        s = json.loads(line)
        if s["src"] != "opencode":
            continue
        cwd = (s.get("cwd") or "").rstrip("/")
        h = T.new()
        known = set()

        def wpath(p):
            if p and cwd and p.startswith(cwd):
                return "/workspace" + p[len(cwd):]
            return p

        for c in s["calls"]:
            a, t = c["args"], c["tool"]
            rec = c["output"] or ""
            if t == "write" and a.get("path") and c["status"] == "ok":
                p = wpath(a["path"]).encode()
                d = (a.get("content") or "").encode()
                L.sbx_t_write(h, p, len(p), d, len(d))
                st["write"] += 1
                st["write_ok"] += T.out(h) == rec
                known.add(p)
            elif t == "read" and a.get("path") and c["status"] == "ok":
                p = wpath(a["path"]).encode()
                if p in known:
                    L.sbx_t_read(h, p, len(p), a.get("offset") or 0, a.get("limit") or 0)
                    got = T.out(h)
                    want = rec.replace(cwd, "/workspace") if cwd else rec
                    st["read_cmp"] += 1
                    if got == want:
                        st["read_ok"] += 1
                    else:
                        bad.append(("read", s["session"], a["path"], got[:300], want[:300]))
                else:
                    txt = reconstruct(rec)
                    if txt is not None and not a.get("offset") and not a.get("limit"):
                        d = txt.encode()
                        L.sbx_ws_put(h, p, len(p), d, len(d))
                        known.add(p)
                        st["reconstructed"] += 1
                    st["read_skip"] += 1
            elif t == "edit" and a.get("path"):
                p = wpath(a["path"]).encode()
                if p not in known:
                    st["edit_skip"] += 1
                    continue
                o = (a.get("old") or "").encode()
                n = (a.get("new") or "").encode()
                rc = L.sbx_t_edit(h, p, len(p), o, len(o), n, len(n), 1 if a.get("all") else 0)
                st["edit_cmp"] += 1
                ok = (rc == 0) == (c["status"] == "ok")
                st["edit_ok"] += ok
                if not ok:
                    bad.append(("edit", s["session"], a["path"], T.out(h)[:200], rec[:200]))
        L.sbx_ws_free(h)
    print(json.dumps(st))
    for b in bad[:6]:
        print("MISMATCH", b[0], b[1], b[2])
        print("   gpu :", repr(b[3]))
        print("   rec :", repr(b[4]))
    return st


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "csrc", "libsbx_host.so"))
