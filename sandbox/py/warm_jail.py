"""Warm host jails: one long-lived bubblewrap jail per agent, reused for that agent's calls.

The cold jail (jail.Jail.run) starts bwrap for every call, copies the whole workspace in, starts a Python interpreter
inside to hash every file, and copies the changes out: ~40 ms for an empty workspace and ~135 ms for 2,000 files on a
B300 host, most of it not the command. A warm jail keeps the same isolation per agent (its own user, pid, net, ipc,
uts and cgroup namespaces, the same read-only /usr, fake /etc files, seccomp filter and rlimits as the cold jail) and
adds a cgroup per jail (memory, tasks) where the user's systemd delegates one. A small server inside the jail:
  - applies only what changed in the workspace since its last call (the files the GPU wrote or deleted);
  - runs the command with the call's CPU, file-size and wall-clock limits;
  - kills every process the command left behind (it is the jail's child reaper) and empties /tmp and /dev/shm;
  - returns the files the command changed and the ones it deleted (content hashes; a file whose inode, size, mtime and
    ctime are all unchanged is not read: ctime cannot be set by an unprivileged process).
It is not dumpable, so a command cannot open its pipes or memory through /proc, and it never reads anything the
command can forge as an instruction: requests come only from the host on its stdin.

What persists between the calls of one agent is what a real machine keeps: file modes, modification times, symlinks
and empty directories the agent made. The files themselves always follow the GPU workspace (a file the GPU changed
or deleted is updated or deleted in the jail before the next command, and a directory those deletions empty goes). A jail serves one (task, agent): a new task, even
on the same agent slot, gets a fresh jail. Jails are closed when idle or when the pool is full (least recently used).
"""
import json
import os
import select
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import time

import jail as _jail

SERVER = r'''
import os, sys, json, struct, hashlib, subprocess, signal, resource, shutil, stat, threading, time
try:
    import ctypes
    _libc = ctypes.CDLL(None, use_errno=True)
    _libc.prctl(4, 0, 0, 0, 0)          # PR_SET_DUMPABLE 0: commands cannot open /proc/<server>/fd, mem, environ
    _libc.prctl(36, 1, 0, 0, 0)         # PR_SET_CHILD_SUBREAPER: orphans of a command come back here
except Exception:
    pass
W = "/workspace"
IN, OUT = os.fdopen(0, "rb", buffering=0), os.fdopen(1, "wb", buffering=0)
_null = os.open("/dev/null", os.O_RDWR)
os.dup2(_null, 2)
known = {}      # path -> (digest, ino, size, mtime_ns, ctime_ns): the regular files the host knows the jail has
CAP = 16 << 20  # bytes of stdout / stderr kept per call


def rd(n):
    b = bytearray()
    while len(b) < n:
        c = IN.read(n - len(b))
        if not c:
            os._exit(0)
        b += c
    return bytes(b)


def send(hdr, blobs=()):
    h = json.dumps(hdr).encode()
    body = b"".join(blobs)
    OUT.write(struct.pack("<IQ", len(h), len(body)) + h)
    mv = memoryview(body)
    while mv:
        n = OUT.write(mv)
        mv = mv[n:]


def rm(p):
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(p, ignore_errors=True)
    else:
        os.unlink(p)


def real_dir(rel):
    """Every component of rel a real directory (a link or file in the way is removed first)."""
    cur = W
    for x in rel.split("/"):
        cur = cur + "/" + x
        try:
            if stat.S_ISDIR(os.lstat(cur).st_mode):
                continue
            os.unlink(cur)
        except FileNotFoundError:
            pass
        os.mkdir(cur, 0o755)


def stamp(rel, h):
    st = os.lstat(W + "/" + rel)
    known[rel] = (h, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def put(rel, data):
    if "/" in rel:
        real_dir(rel.rsplit("/", 1)[0])
    p = W + "/" + rel
    try:
        if not stat.S_ISREG(os.lstat(p).st_mode):
            rm(p)
    except FileNotFoundError:
        pass
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    stamp(rel, hashlib.sha256(data).digest())


def scan():
    """Regular files (path -> stat), other entries (path -> None: listed, never read) and directories; no link
    is followed."""
    files, dirs, stack = {}, [], [""]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(W + "/" + d if d else W)
        except OSError:
            continue
        with it:
            for e in it:
                rel = d + "/" + e.name if d else e.name
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    dirs.append(rel)
                    stack.append(rel)
                else:
                    files[rel] = st if stat.S_ISREG(st.st_mode) else None
    return files, dirs


def reader(f, out):
    n = 0
    while True:
        b = f.read(1 << 16)
        if not b:
            break
        if n < CAP:
            out.append(b[:CAP - n])
        n += len(b)


def clean():
    """Kill whatever the command left running, reap it, and empty /tmp and /dev/shm."""
    try:
        os.kill(-1, signal.SIGKILL)       # every process this one may signal, except itself and the jail's init
    except OSError:
        pass
    t_end = time.time() + 2
    while time.time() < t_end:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            time.sleep(0.001)
    for d in ("/tmp", "/dev/shm"):
        try:
            for x in os.listdir(d):
                rm(d + "/" + x)
        except OSError:
            pass


def run(req, blob):
    o = 0
    stdin = blob[o:o + req["stdin"]]
    o += req["stdin"]
    try:
        for rel in req["del"]:
            rm(W + "/" + rel)
            known.pop(rel, None)
            d = rel.rsplit("/", 1)[0] if "/" in rel else ""
            while d:                      # directories the deletions emptied go too (as git does); empty
                try:                      # directories the agent made itself stay
                    os.rmdir(W + "/" + d)
                except OSError:
                    break
                d = d.rsplit("/", 1)[0] if "/" in d else ""
        for rel in req["dirs"]:
            real_dir(rel)
        for rel, n in req["put"]:
            put(rel, blob[o:o + n])
            o += n
    except OSError as ex:
        return send({"error": "could not update the workspace in the host jail (%s)" % ex.strerror})
    lim = req["lim"]
    if not os.access(req["shell"], os.X_OK):      # (cannot happen with a read-only root; never reuse a broken jail)
        return send({"error": "the host jail lost its shell %s" % req["shell"]})

    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (lim["cpu_s"], lim["cpu_s"]))
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim["fsize"], lim["fsize"]))
    t0 = time.time()
    try:
        p = subprocess.Popen([req["shell"], "-c", req["cmd"]], cwd=W, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, preexec_fn=limits, start_new_session=True, close_fds=True)
    except (OSError, subprocess.SubprocessError) as ex:   # e.g. the jail's task limit: an answer, not a dead server
        clean()
        return send({"exit": 126, "killed": False, "wall": 0.0, "out": 0, "err": 0, "changed": [], "gone": [],
                     "deleted": [], "dirs": [], "note": "could not start the command (%s)" % ex})
    out, err = [], []
    ts = [threading.Thread(target=reader, args=(p.stdout, out)), threading.Thread(target=reader, args=(p.stderr, err))]
    for t in ts:
        t.start()

    def feed():
        try:
            p.stdin.write(stdin)
        except OSError:
            pass
        try:
            p.stdin.close()
        except OSError:
            pass
    tw = threading.Thread(target=feed)
    tw.start()
    killed = False
    try:
        p.wait(timeout=lim["wall_s"])
    except subprocess.TimeoutExpired:
        killed = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.wait()                          # (before clean(), whose waitpid(-1) would take its status)
    clean()                               # what it left behind; ends the writers of the output pipes too
    for t in ts + [tw]:
        t.join(2)
    wall = time.time() - t0
    files, dirs = scan()
    changed, blobs = [], []
    for rel, st in files.items():
        if st is None:
            continue
        k = known.get(rel)
        if k and k[1:] == (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns):
            continue
        try:
            fd = os.open(W + "/" + rel, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                data = f.read()
        except OSError:
            continue
        h = hashlib.sha256(data).digest()
        if k is None or k[0] != h:
            changed.append([rel, len(data)])
            blobs.append(data)
        known[rel] = (h, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    gone = [rel for rel in known if rel not in files or files[rel] is None]   # no longer a regular file
    for rel in gone:
        del known[rel]
    o_b, e_b = b"".join(out), b"".join(err)
    # deleted: gone entirely (a file replaced by a link is listed, as in the cold jail, but no longer known)
    send({"exit": p.returncode, "killed": killed, "wall": wall, "out": len(o_b), "err": len(e_b), "changed": changed,
          "gone": gone, "deleted": [rel for rel in gone if rel not in files], "dirs": sorted(dirs)}, [o_b, e_b] + blobs)


while True:
    hl, bl = struct.unpack("<IQ", rd(12))
    req = json.loads(rd(hl))
    blob = rd(bl)
    if req.get("op") == "run":
        try:
            run(req, blob)
        except Exception as ex:           # whatever the workspace holds: answer, and let the host start a fresh jail
            send({"error": "the host jail failed (%s)" % type(ex).__name__})
'''


def _scope_ok():
    return _jail.scope_ok()


def _scope_env():
    return _jail.scope_env()


class JailDied(Exception):
    pass


class WarmJail:
    """One agent's warm jail. run() has the result format of jail.Jail.run()."""

    def __init__(self, base, key):
        self.base, self.key = base, key
        self.lim = base.lim
        self.mirror = {}                  # path -> bytes: the regular files the jail has (as the server's `known`)
        self.lock = threading.Lock()
        self.t_used = time.monotonic()
        self.calls = 0
        self.stage = tempfile.mkdtemp(prefix="warm-", dir=base._tmp)
        with open(os.path.join(self.stage, "server.py"), "w") as f:
            f.write(SERVER)
        L = self.lim
        fd = os.open(os.path.join(base._tmp, "bpf"), os.O_RDONLY)
        try:
            ws = ["--size", str(_jail.size_bytes(L["disk"])), "--perms", "0755", "--tmpfs", "/workspace",
                  "--ro-bind", self.stage, "/run/.jail"]
            self.cgroup = _scope_ok()
            nproc = [] if self.cgroup else ["--nproc=%d" % (base._uid_tasks() + L["nproc"])]   # (no cgroup: tests)
            inner = ["env", "-i", "prlimit"] + nproc + ["--as=%d" % L["as_bytes"],
                     "--nofile=%d" % L["nofile"], "--core=0"] + base.bwrap(fd, ws) + base.seal() + [
                     "--", "/usr/bin/python3", "-I", "-S", "/run/.jail/server.py"]
            # a cgroup of its own (systemd-run scope): memory (its tmpfs pages too) and tasks capped for the whole
            # jail. The tasks cap replaces the cold jail's RLIMIT_NPROC, which is uid-wide: "the uid's tasks now + the
            # jail's allowance" leaves the jail too little room when the user's other programs start threads later
            # (on a busy host the count moves by ~200 a second), and a jail lives for many calls.
            argv = (_jail.scope_argv(L) if self.cgroup else []) + _jail.cpu_argv(L) + inner
            self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      pass_fds=(fd,), start_new_session=True, env=_scope_env() if self.cgroup else {},
                                      bufsize=0)
            os.set_blocking(self.p.stdin.fileno(), False)   # (writes wait in select, with the deadline)
        finally:
            os.close(fd)

    # The pipes are read and written with deadlines (select): a command can stop the server (SIGSTOP: same uid), and
    # a blocking read or write would then hold this call, and a jail worker thread, forever. Past the deadline (the
    # command's wall-clock limit + GRACE_S) the jail is killed (SIGKILL ends a stopped process too).
    GRACE_S = 10.0

    def _rd(self, n, deadline):
        b = bytearray()
        fd = self.p.stdout.fileno()
        while len(b) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise JailDied("timeout")
            c = os.read(fd, min(n - len(b), 1 << 20))
            if not c:
                raise JailDied("eof")
            b += c
        return bytes(b)

    def _wr(self, data, deadline):
        fd = self.p.stdin.fileno()
        mv = memoryview(data)
        while mv:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([], [fd], [], left)[1]:
                raise JailDied("timeout")
            mv = mv[os.write(fd, mv[:1 << 16]):]

    def run(self, cmd, files=None, stdin=b"", shell="/bin/sh", dirs=()):
        files = files or {}
        with self.lock:
            self.t_used = time.monotonic()
            self.calls += 1
            put = [(p, d) for p, d in files.items() if self.mirror.get(p) != d]
            dele = [p for p in self.mirror if p not in files]
            parents = {p.rsplit("/", 1)[0] for p in files if "/" in p} | set(dirs)
            L = self.lim
            req = {"op": "run", "cmd": cmd, "shell": shell, "stdin": len(stdin), "del": dele, "dirs": sorted(parents),
                   "put": [[p, len(d)] for p, d in put],
                   "lim": {"cpu_s": int(L["cpu_s"]), "fsize": int(L["fsize"]), "wall_s": float(L["wall_s"])}}
            h = json.dumps(req).encode()
            body = [stdin] + [d for _, d in put]
            t0 = time.time()
            try:
                deadline = time.monotonic() + float(L["wall_s"]) + self.GRACE_S
                self._wr(struct.pack("<IQ", len(h), sum(len(x) for x in body)) + h, deadline)
                for x in body:
                    self._wr(x, deadline)
                hl, bl = struct.unpack("<IQ", self._rd(12, deadline))
                # bounded: the changes fit the workspace, and the outputs their caps (a subverted server must not
                # make the host allocate without limit)
                if hl > (64 << 20) or bl > _jail.size_bytes(L["disk"]) + (96 << 20):
                    raise JailDied("oversized answer")
                res = json.loads(self._rd(hl, deadline))
                blob = self._rd(bl, deadline)
            except (OSError, ValueError, JailDied) as ex:
                self.close()
                raise JailDied(str(ex))
            if "error" in res:
                self.close()
                return {"exit": 125, "out": "Error: %s.\n" % res["error"], "err": "", "wall": time.time() - t0,
                        "killed": False, "changed": {}, "deleted": [], "dirs": []}
            if "note" in res:                 # the command did not start: say why, before its (empty) output
                msg = ("Error: %s.\n" % res["note"]).encode()
                res["out"], blob = res["out"] + len(msg), msg + blob
            for p, _ in put:
                self.mirror[p] = files[p]
            for p in dele:
                self.mirror.pop(p, None)
            o = 0
            out = blob[o:o + res["out"]].decode("utf-8", "replace")
            o += res["out"]
            err = blob[o:o + res["err"]].decode("utf-8", "replace")
            o += res["err"]
            changed = {}
            for rel, n in res["changed"]:
                name = os.path.normpath(rel)
                data = blob[o:o + n]
                o += n
                if name.startswith("..") or os.path.isabs(name):
                    continue                  # never trust paths coming out of a jail
                changed[name] = data
                self.mirror[name] = data
            for x in res["gone"]:             # the jail no longer has them as regular files
                self.mirror.pop(os.path.normpath(x), None)
            deleted = sorted(os.path.normpath(x) for x in res["deleted"])
            # the cold jail reports only deletions of this call's input files
            deleted = [x for x in deleted if x in files]
            return {"exit": res["exit"], "out": out, "err": err, "wall": time.time() - t0, "killed": res["killed"],
                    "changed": changed, "deleted": deleted, "dirs": [os.path.normpath(x) for x in res["dirs"]]}

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def close(self):
        p, self.p = self.p, None
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            pass
        for s in (p.stdout,):
            try:
                s.close()
            except OSError:
                pass
        shutil.rmtree(self.stage, ignore_errors=True)


class WarmPool:
    """Warm jails by key (task, agent), at most `size`, closed after `idle_s` without a call. run() falls back to the
    cold jail when a warm one cannot start, and reports a jail that died during a call as a failed call (the command is
    not run twice: it may have had effects).

    `spares` blank jails are kept started (never used by anyone), so an agent's first call does not wait for a jail to
    start (~50 ms: the scope, bwrap and the server); a new one starts in the background whenever one is taken."""

    def __init__(self, base, size=32, idle_s=600.0, spares=2, require_cgroup=True):
        """require_cgroup=False (tests only, e.g. the red team in its outer box, where no user systemd runs): warm
        jails without a cgroup, with the cold jail's uid-relative RLIMIT_NPROC."""
        self.base, self.size, self.idle_s, self.n_spares = base, size, idle_s, spares
        self.require_cgroup = require_cgroup
        self.jails = {}
        self.spares = []
        self.lock = threading.Lock()
        self._refill_ev = threading.Event()
        self._closed = False
        if spares > 0 and (_scope_ok() or not require_cgroup):
            threading.Thread(target=self._refill, name="warm-jail-spares", daemon=True).start()
            self._refill_ev.set()

    def _refill(self):
        while not self._closed:
            self._refill_ev.wait()
            self._refill_ev.clear()
            while not self._closed:
                with self.lock:
                    self.spares = [j for j in self.spares if j.alive()]
                    if len(self.spares) >= self.n_spares:
                        break
                try:
                    j = WarmJail(self.base, None)
                except OSError:
                    break
                with self.lock:
                    if self._closed:
                        j.close()
                        return
                    self.spares.append(j)

    def _get(self, key):
        with self.lock:
            now = time.monotonic()
            for k, j in list(self.jails.items()):
                if k != key and (now - j.t_used > self.idle_s or not j.alive()):
                    j.close()
                    del self.jails[k]
            j = self.jails.get(key)
            if j is not None and not j.alive():
                j.close()
                del self.jails[key]
                j = None
            if j is None:
                if len(self.jails) >= self.size:
                    old = min(self.jails, key=lambda k: self.jails[k].t_used)
                    self.jails.pop(old).close()
                while self.spares and j is None:
                    s = self.spares.pop()
                    if s.alive():
                        j, j.key = s, key
                    else:
                        s.close()
                if j is not None:
                    self._refill_ev.set()
                else:
                    j = WarmJail(self.base, key)
                self.jails[key] = j
            return j

    def run(self, key, cmd, files=None, stdin=b"", shell="/bin/sh", dirs=()):
        if self.require_cgroup and not _scope_ok():   # no cgroup of its own: the cold jail (per-call limits)
            return self.base.run(cmd, files=files, stdin=stdin, shell=shell, dirs=dirs)
        try:
            j = self._get(key)
        except OSError:
            return self.base.run(cmd, files=files, stdin=stdin, shell=shell, dirs=dirs)
        try:
            return j.run(cmd, files=files, stdin=stdin, shell=shell, dirs=dirs)
        except JailDied as ex:
            with self.lock:
                if self.jails.get(key) is j:
                    del self.jails[key]
            return {"exit": 125, "out": "Error: the host jail stopped during this command (%s); the next command "
                    "starts a fresh one.\n" % ex, "err": "", "wall": 0.0, "killed": True, "changed": {}, "deleted": [],
                    "dirs": []}

    def end(self, task):
        """Close the jails of a task (its agents' calls are over)."""
        with self.lock:
            for k in [k for k in self.jails if k[0] == task]:
                self.jails.pop(k).close()

    def close(self):
        with self.lock:
            self._closed = True
            self._refill_ev.set()
            for j in list(self.jails.values()) + self.spares:
                j.close()
            self.jails.clear()
            self.spares = []
