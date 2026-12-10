"""A small POSIX-shell lexer/parser and command classifier.

This is the reference for the on-GPU classifier, so it is written as a plain
state machine: quotes, escapes, operators, redirections, heredocs, $(..) and
backticks.  It never needs to be a full shell: anything it does not fully
understand is routed to the host jail, never to the GPU, and never allowed by
default.

classify(cmd, cwd) -> dict(place=GPU|JAIL|NET|DEVICE|DENY, reasons=[...],
                           cmds=[argv...])
"""
import re

OPS = ["&&", "||", ";;", "|&", ";", "|", "&", "\n", "(", ")"]
REDIR = re.compile(r"^(\d*)(>>|>&|<&|&>>|&>|<<<|<<-|<<|<>|>\||>|<)")
KEYWORDS = {"if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done",
            "case", "esac", "function", "{", "}", "select", "in", "!"}


class Word:
    __slots__ = ("text", "quoted", "subst", "var", "glob")

    def __init__(self):
        self.text = ""
        self.quoted = False   # any quoting
        self.subst = False    # $( ) or backticks
        self.var = False      # $NAME / ${..}
        self.glob = False     # unquoted * ? [

    def __repr__(self):
        return "W(%r%s%s%s)" % (self.text, " $()" if self.subst else "", " $" if self.var else "",
                                " *" if self.glob else "")


def lex(s):
    """-> list of ('w', Word) | ('op', str) | ('redir', fd, op, Word|None) | ('heredoc', body)"""
    toks, i, n = [], 0, len(s)
    pending_heredocs = []  # (delimiter, strip_tabs, index into toks)
    while i < n:
        c = s[i]
        if c in " \t":
            i += 1
            continue
        if c == "\\" and i + 1 < n and s[i + 1] == "\n":
            i += 2
            continue
        if c == "#" :
            while i < n and s[i] != "\n":
                i += 1
            continue
        if c == "\n" and pending_heredocs:
            i += 1
            for delim, strip, idx in pending_heredocs:
                body = []
                while i < n:
                    j = s.find("\n", i)
                    line = s[i:j if j >= 0 else n]
                    i = (j + 1) if j >= 0 else n
                    cmp = line.lstrip("\t") if strip else line
                    if cmp == delim:
                        break
                    body.append(line)
                toks[idx] = ("redir",) + toks[idx][1:3] + ("\n".join(body),)
            pending_heredocs = []
            toks.append(("op", "\n"))
            continue
        m = REDIR.match(s[i:]) if (c in "<>&" or c.isdigit()) else None
        if m and (c != "&" or s[i:i + 2] in ("&>",)):
            fd, op = m.group(1), m.group(2)
            if c.isdigit() and not fd:
                m = None
            if m is not None:
                i += m.end()
                while i < n and s[i] in " \t":
                    i += 1
                if op in ("<<", "<<-"):
                    w, i = _word(s, i)
                    pending_heredocs.append((w.text, op == "<<-", len(toks)))
                    toks.append(("redir", fd, op, None))
                elif op in (">&", "<&") and i < n and (s[i].isdigit() or s[i] == "-"):
                    j = i
                    while j < n and (s[j].isdigit() or s[j] == "-"):
                        j += 1
                    w = Word(); w.text = s[i:j]
                    toks.append(("redir", fd, op, w))
                    i = j
                else:
                    w, i = _word(s, i)
                    toks.append(("redir", fd, op, w))
                continue
        op = next((o for o in OPS if s.startswith(o, i)), None)
        if op:
            toks.append(("op", op))
            i += len(op)
            continue
        w, i = _word(s, i)
        toks.append(("w", w))
    return toks


def _word(s, i):
    w, n = Word(), len(s)
    buf = []
    while i < n:
        c = s[i]
        if c in " \t\n;|&()<>":
            break
        if c == "\\":
            if i + 1 < n:
                buf.append(s[i + 1])
            i += 2
            w.quoted = True
            continue
        if c == "'":
            j = s.find("'", i + 1)
            j = n if j < 0 else j
            buf.append(s[i + 1:j])
            w.quoted = True
            i = j + 1
            continue
        if c == '"':
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\":
                    j += 1
                elif s[j] == "`" or s.startswith("$(", j):
                    w.subst = True
                elif s[j] == "$":
                    w.var = True
                j += 1
            buf.append(s[i + 1:j])
            w.quoted = True
            i = j + 1
            continue
        if c == "`":
            j = s.find("`", i + 1)
            j = n if j < 0 else j
            buf.append(s[i:j + 1])
            w.subst = True
            i = j + 1
            continue
        if c == "$":
            if s.startswith("$(", i):
                depth, j = 0, i + 1
                while j < n:
                    if s[j] == "(":
                        depth += 1
                    elif s[j] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                buf.append(s[i:j + 1])
                w.subst = True
                i = j + 1
                continue
            w.var = True
        if c in "*?[" :
            w.glob = True
        buf.append(c)
        i += 1
    w.text = "".join(buf)
    return w, i


def parse(s):
    """-> list of simple commands: dict(argv=[Word], assigns=[str], redirs=[(fd,op,target)],
    compound=bool, sep=str).  Pipelines and lists are flattened (the classifier is
    per simple command; the place of a script is the worst of its commands)."""
    cmds, cur, compound = [], None, False
    for t in lex(s):
        if t[0] == "op":
            if t[1] in ("(", ")"):
                compound = True
            if cur is not None:
                cur["sep"] = t[1]
                cmds.append(cur)
                cur = None
            continue
        if cur is None:
            cur = {"argv": [], "assigns": [], "redirs": [], "compound": False, "sep": ""}
        if t[0] == "redir":
            cur["redirs"].append(t[1:])
        else:
            w = t[1]
            if not cur["argv"] and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w.text) and not w.quoted:
                cur["assigns"].append(w.text)
            elif not cur["argv"] and w.text in KEYWORDS and not w.quoted and not cur.get("header"):
                compound = True
                cur["compound"] = True
                if w.text in ("for", "select", "case"):
                    cur["header"] = True   # `for x in words` / `case w in`: no command here
            else:
                cur["argv"].append(w)
    if cur is not None:
        cmds.append(cur)
    for c in cmds:
        c["script_compound"] = compound
    return cmds


# ---------------------------------------------------------------- classes
# GPU shell: commands the GPU executes directly against the VRAM workspace.
GPU_BUILTINS = {
    "echo", "printf", "cd", "pwd", "ls", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep",
    "rg", "find", "sort", "uniq", "cut", "tr", "mkdir", "touch", "rm", "rmdir", "cp", "mv", "sed",
    "basename", "dirname", "realpath", "true", "false", "test", "[", "tee", "sleep", "tree",
    "stat", "du", "diff", "chmod", "nl", "rev", "seq", "yes", "comm", "paste", "xargs", ":",
    "readlink", "md5sum", "sha256sum", "base64", "date", "export", "set", "unset", "exit",
}
# flags that make an otherwise-GPU builtin need a real process
GPU_UNSUPPORTED_FLAGS = {
    "find": {"-exec", "-execdir", "-ok", "-delete", "-fprint", "-newer"},
    "sed": {"-f", "--file"},
    "xargs": set(),
}
NET_CMDS = {"curl", "wget", "ssh", "scp", "sftp", "rsync", "nc", "ncat", "netcat", "telnet", "ftp",
            "nslookup", "dig", "host", "ping", "traceroute", "nmap", "gh", "glab", "hf",
            "huggingface-cli", "xet", "apt", "apt-get", "yum", "dnf", "brew", "Invoke-WebRequest",
            "Invoke-RestMethod", "iwr", "irm", "socat", "aria2c"}
NET_SUBCMDS = {
    "git": {"clone", "fetch", "pull", "push", "ls-remote", "submodule", "remote"},
    "pip": {"install", "download"}, "pip3": {"install", "download"}, "uv": {"pip", "add", "sync", "run"},
    "npm": {"install", "i", "ci", "add", "publish", "update", "view", "info"},
    "yarn": {"install", "add", ""}, "pnpm": {"install", "add", "i"}, "npx": None,
    "cargo": {"install", "fetch", "update", "publish"}, "go": {"get", "install"},
    "docker": {"pull", "push", "login"}, "conda": {"install", "create"}, "mamba": {"install", "create"},
    "gradle": None, "./gradlew": None, "mvn": None,
}
DEVICE_CMDS = {"adb", "fastboot", "wsl", "wsl.exe", "powershell.exe", "pwsh", "cmd", "cmd.exe",
               "systemctl", "service", "launchctl", "crontab", "mount", "umount", "nsenter",
               "reboot", "shutdown", "halt", "mkfs", "fdisk", "dd", "insmod", "modprobe", "sysctl",
               "iptables", "chroot", "nvidia-smi", "open", "xdg-open", "osascript"}
PRIV_CMDS = {"sudo", "su", "doas", "pkexec"}
WRAPPERS = {"timeout", "nohup", "time", "nice", "env", "stdbuf", "command", "builtin", "exec"}
# PowerShell cmdlets with a GPU-builtin equivalent
PS_MAP = {"get-childitem": "ls", "gci": "ls", "dir": "ls", "get-content": "cat", "gc": "cat",
          "type": "cat", "set-location": "cd", "sl": "cd", "new-item": "mkdir", "remove-item": "rm",
          "ri": "rm", "del": "rm", "copy-item": "cp", "move-item": "mv", "select-string": "grep",
          "sls": "grep", "test-path": "test", "write-output": "echo", "write-host": "echo",
          "select-object": "head", "measure-object": "wc", "get-location": "pwd",
          "out-file": "tee", "set-content": "tee", "add-content": "tee", "sort-object": "sort",
          "get-item": "stat", "resolve-path": "realpath", "start-sleep": "sleep", "where-object": "grep",
          "foreach-object": "xargs", "format-table": "cat", "out-string": "cat", "split-path": "dirname",
          "join-path": "echo", "out-null": "true"}
NET_CODE = re.compile(r"urllib|requests\.|httpx|http\.client|socket\.|urlopen|fetch\(|aiohttp|"
                      r"huggingface_hub|hf_hub_download|snapshot_download|HfApi|wget|https?://")
RANK = {"GPU": 0, "JAIL": 1, "NET": 2, "DEVICE": 3, "DENY": 4}


def _norm(p, win=False):
    """Canonical comparable form: forward slashes, drive lowercased, and on a
    Windows host the msys spelling /d/x -> d:/x."""
    import posixpath
    p = p.replace("\\", "/")
    m = re.match(r"^/([A-Za-z])/(.*)$", p) if win else None
    if m:
        p = m.group(1) + ":/" + m.group(2)
    if re.match(r"^[A-Za-z]:", p):
        p = p[0].lower() + p[1:]
        return p[:2] + posixpath.normpath(p[2:] or "/")
    return posixpath.normpath(p)


def resolve(p, cwd):
    """Absolute normalized path of p seen from cwd ('..' resolved lexically)."""
    import posixpath
    win = bool(re.match(r"^[A-Za-z]:", cwd or ""))
    q = p.replace("\\", "/")
    if not (q.startswith("/") or re.match(r"^[A-Za-z]:", q)):
        q = (cwd.replace("\\", "/").rstrip("/") or "/") + "/" + q
    return _norm(q, win)


def within(path, root):
    root = _norm(root, bool(re.match(r"^[A-Za-z]:", root or ""))).rstrip("/") if root else ""
    return bool(root) and (path == root or path.startswith(root + "/"))


def _path_ok(p, cwd):
    """A path the GPU workspace can serve: inside cwd (after resolving '..'),
    /tmp, or /dev/null.  Home (~, $HOME) and other variables are never inside."""
    if not p or p == "-" or p.startswith("-"):
        return True
    if p.startswith("~") or "$" in p:
        return False
    r = resolve(p, cwd or "/workspace")
    return r == "/dev/null" or within(r, "/tmp") or within(r, cwd or "/workspace")


def classify_simple(c, cwd, shell="bash"):
    reasons = []
    argv = [w.text for w in c["argv"]]
    if c.get("header"):
        return "JAIL", ["compound statement"], []
    while argv and argv[0] in WRAPPERS:
        if argv[0] == "timeout" and len(argv) > 2:
            argv = argv[2:]
        elif argv[0] == "env":
            argv = argv[1:]
            while argv and "=" in argv[0]:
                argv = argv[1:]
        else:
            argv = argv[1:]
    if not argv:
        return "GPU", reasons, argv   # pure assignment / redirection
    h = argv[0]
    if shell == "ps":
        h = PS_MAP.get(h.lower(), h)
    base = h.rsplit("/", 1)[-1]
    if base in PRIV_CMDS:
        return "DEVICE", ["privileged: " + base], argv
    if base in DEVICE_CMDS or h.startswith("$adb"):
        return "DEVICE", ["host device/system: " + base], argv
    if base in NET_CMDS:
        return "NET", ["network: " + base], argv
    if base in NET_SUBCMDS:
        subs = NET_SUBCMDS[base]
        sub = next((a for a in argv[1:] if not a.startswith("-")), "")
        if subs is None or sub in subs:
            return "NET", ["network: %s %s" % (base, sub)], argv
    for (fd, op, tgt) in c["redirs"]:
        if isinstance(tgt, Word) and tgt.text.startswith("/dev/tcp"):
            return "NET", ["/dev/tcp redirect"], argv
    if base.startswith("python") or base in ("node", "ruby", "perl", "bash", "sh", "zsh", "deno", "bun"):
        code = " ".join(argv) + " " + " ".join(t[2] if isinstance(t[2], str) else "" for t in c["redirs"])
        if NET_CODE.search(code):
            return "NET", ["interpreter with network code"], argv
        return "JAIL", ["interpreter: " + base], argv
    if base not in GPU_BUILTINS:
        return "JAIL", ["process: " + base], argv
    # a GPU builtin: check features the GPU shell does not implement
    if any(w.subst for w in c["argv"]):
        return "JAIL", ["command substitution"], argv
    if c["compound"] or c.get("script_compound"):
        return "JAIL", ["compound statement"], argv
    bad = GPU_UNSUPPORTED_FLAGS.get(base, set()) & set(argv)
    if bad:
        return "JAIL", ["%s %s" % (base, sorted(bad)[0])], argv
    if base == "xargs":
        tgt = next((a for a in argv[1:] if not a.startswith("-")), "echo")
        if tgt not in GPU_BUILTINS:
            return "JAIL", ["xargs " + tgt], argv
    for a in argv[1:]:
        pathlike = ("/" in a or "\\" in a or a.startswith("~") or a.startswith("$") or a.startswith(".."))
        if pathlike and not _path_ok(a, cwd):
            return "JAIL", ["path outside workspace: " + a[:40]], argv
    for (fd, op, tgt) in c["redirs"]:
        if isinstance(tgt, Word) and op not in (">&", "<&") and not _path_ok(tgt.text, cwd):
            return "JAIL", ["redirect outside workspace"], argv
    return "GPU", reasons, argv


def classify(cmd, cwd="", shell="bash"):
    cmds = parse(cmd or "")
    place, reasons, argvs = "GPU", [], []
    for c in cmds:
        p, r, argv = classify_simple(c, cwd, shell)
        argvs.append(argv)
        if RANK[p] > RANK[place]:
            place, reasons = p, r
        elif RANK[p] == RANK[place]:
            reasons += r
    return {"place": place, "reasons": reasons[:4], "cmds": argvs}


if __name__ == "__main__":
    import sys
    for line in sys.argv[1:]:
        print(classify(line, "/w"))
