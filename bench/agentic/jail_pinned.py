# Pinned copy of sandbox/py/jail.py as of 2026-12-09 00:40 (deny-list seccomp; the version sandbox/README.md documents).
# The benchmark imports this as `jail` (both stacks and the grader) because sandbox/py/jail.py was being reworked
# (allow-list seccomp) during the run. Do not edit; re-pin deliberately.
"""Host jail for the tool calls the GPU cannot run itself (JAIL / NET).

Unprivileged: bubblewrap (user+pid+net+ipc+uts+cgroup namespaces), a seccomp
filter written here as raw classic BPF, rlimits, and a wall-clock kill.

The jail sees:
  /usr (read-only toolchain), /workspace (this agent's workspace copy, rw),
  private /tmp and /dev/shm, a minimal /dev (no GPU nodes), its own /proc.
It never sees /home, /mnt, the host /etc (only a fake passwd/group, ld.so.cache
and, in NET mode, CA certs), the host /dev/shm (gcpu lanes live there), other
processes, or the network.  NET mode adds one thing: a relay on 127.0.0.1:3128
bridged over a bind-mounted UNIX socket to the host egress proxy, which enforces
a domain allow-list; there is still no network namespace access.
"""
import json
import os
import signal
import struct
import subprocess
import tempfile
import threading
import time

# ------------------------------------------------------------------ seccomp
# x86_64 syscall numbers denied with EPERM (kernel attack surface an agent
# never needs: namespace/mount/module/keyring/bpf/perf/ptrace/...)
DENY_SYSCALLS = {
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311,
    "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161,
    "swapon": 167, "swapoff": 168, "reboot": 169, "sethostname": 170,
    "setdomainname": 171, "iopl": 172, "ioperm": 173, "init_module": 175,
    "delete_module": 176, "finit_module": 313, "kexec_load": 246,
    "kexec_file_load": 320, "quotactl": 179, "acct": 163, "add_key": 248,
    "request_key": 249, "keyctl": 250, "unshare": 272, "setns": 308,
    "bpf": 321, "perf_event_open": 298, "userfaultfd": 323,
    "open_by_handle_at": 304, "name_to_handle_at": 303, "lookup_dcookie": 212,
    "fsopen": 430, "fsmount": 432, "fsconfig": 431, "move_mount": 429,
    "open_tree": 428, "mount_setattr": 442, "personality": 135,
    "vhangup": 153, "syslog": 103, "settimeofday": 164, "clock_settime": 227,
    "adjtimex": 159, "clock_adjtime": 305, "io_uring_setup": 425,
    "io_uring_enter": 426, "io_uring_register": 427, "pidfd_getfd": 438,
    "kcmp": 312,
}
CLONE_NS_FLAGS = 0x10000000 | 0x20000000 | 0x40000000 | 0x04000000 | 0x08000000 | 0x00020000 | 0x02000000 | 0x00000080
# NEWUSER|NEWPID|NEWNET|NEWUTS|NEWIPC|NEWNS|NEWCGROUP|NEWTIME

BPF_LD, BPF_W, BPF_ABS, BPF_JMP, BPF_JEQ, BPF_JGE, BPF_JSET, BPF_K, BPF_RET = 0x00, 0x00, 0x20, 0x05, 0x10, 0x30, 0x40, 0x00, 0x06
AUDIT_ARCH_X86_64 = 0xC000003E
RET_ALLOW, RET_KILL = 0x7FFF0000, 0x80000000
RET_EPERM = 0x00050000 | 1


def _ins(code, jt, jf, k):
    return struct.pack("HBBI", code, jt, jf, k)


def seccomp_bpf():
    """Classic BPF: kill on foreign arch or x32, EPERM on DENY_SYSCALLS and on
    clone/clone3 with namespace flags, allow everything else."""
    prog = []
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 4))           # arch
    prog.append(_ins(BPF_JMP | BPF_JEQ | BPF_K, 1, 0, AUDIT_ARCH_X86_64))
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_KILL))
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 0))           # nr
    prog.append(_ins(BPF_JMP | BPF_JGE | BPF_K, 0, 1, 0x40000000)) # x32 ABI
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_KILL))
    # clone(flags=arg0): deny namespace creation; clone3 takes a struct -> deny outright
    prog.append(_ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 3, 56))         # clone
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 16))          # args[0] low 32
    prog.append(_ins(BPF_JMP | BPF_JSET | BPF_K, 0, 1, CLONE_NS_FLAGS))
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_EPERM))
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 0))           # reload nr
    nrs = sorted(set(DENY_SYSCALLS.values()) | {435})              # 435 = clone3 (ENOSYS-safe: libc falls back)
    for i, nr in enumerate(nrs):
        prog.append(_ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, nr))
        prog.append(_ins(BPF_RET | BPF_K, 0, 0, 0x00050000 | (38 if nr == 435 else 1)))  # clone3 -> ENOSYS
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_ALLOW))
    return b"".join(prog)


# ------------------------------------------------------------------ relay
RELAY = r'''
import os, socket, threading, sys
S = sys.argv[1]
def pump(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d: break
            b.sendall(d)
    except OSError: pass
    finally:
        for x in (a, b):
            try: x.shutdown(socket.SHUT_RDWR)
            except OSError: pass
def serve(c):
    u = socket.socket(socket.AF_UNIX); u.connect(S)
    threading.Thread(target=pump, args=(c, u), daemon=True).start(); pump(u, c)
l = socket.socket(); l.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
l.bind(("127.0.0.1", 3128)); l.listen(64)
open("/tmp/.relay_ready", "w").close()
while True:
    c, _ = l.accept(); threading.Thread(target=serve, args=(c,), daemon=True).start()
'''

SYNC = r'''
import hashlib, json, os, sys, tarfile
S = sys.argv[1]
inh = json.load(open(os.path.join(S, "in.json")))
files, dirs, changed = [], [], []
for root, ds, fs in os.walk(".", followlinks=False):
    for d in ds:
        p = os.path.normpath(os.path.join(root, d))
        if os.path.islink(p):
            files.append(p)
        else:
            dirs.append(p)
    for f in fs:
        p = os.path.normpath(os.path.join(root, f))
        files.append(p)
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if inh.get(p) != h:
            changed.append(p)
lists = {"list0": b"\0".join(x.encode("utf-8", "surrogateescape") for x in files),
         "dirs0": b"\0".join(x.encode("utf-8", "surrogateescape") for x in dirs)}
if len(sys.argv) > 2:      # bwrap-only path: one tar stream to an inherited pipe; the lists as /list0 and /dirs0
    import io
    with os.fdopen(int(sys.argv[2]), "wb") as out, tarfile.open(fileobj=out, mode="w|") as tf:
        for p in changed:
            tf.add(p, recursive=False)
        for name, data in lists.items():
            ti = tarfile.TarInfo("/" + name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
else:
    with tarfile.open(os.path.join(S, "out.tar"), "w") as tf:
        for p in changed:
            tf.add(p, recursive=False)
    for name, data in lists.items():
        open(os.path.join(S, name), "wb").write(data)
'''

FAKE_PASSWD = "root:x:0:0::/root:/usr/sbin/nologin\nagent:x:1000:1000:agent:/workspace:/bin/sh\nnobody:x:65534:65534::/nonexistent:/usr/sbin/nologin\n"
FAKE_GROUP = "root:x:0:\nagent:x:1000:\nnogroup:x:65534:\n"


# Where `unshare --user` is blocked, the jail runs on bwrap alone (bwrap has the AppArmor profile): the workspace is a
# tmpfs that bwrap mounts with its size limit (bwrap >= 0.5; it sets no inode limit), the snapshot is unpacked and the
# changes are packed inside the jail, and they come back as one tar stream through a pipe whose end the command itself
# does not inherit. GCPU_JAIL_MODE=outer|bwrap overrides the probe.
_MODE = []


def jail_mode():
    """"outer" (unshare + bwrap, the default) or "bwrap" (bwrap alone). Probed once per process."""
    if not _MODE:
        m = os.environ.get("GCPU_JAIL_MODE", "")
        if m not in ("outer", "bwrap"):
            try:
                ok = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "--", "true"], env={},
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
            m = "outer" if ok else "bwrap"
        _MODE.append(m)
    return _MODE[0]


def size_bytes(q):
    """A tmpfs size= value ("512m", "1g", "16384") in bytes."""
    q = str(q).strip().lower()
    mul = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30}.get(q[-1:], 1)
    return int(q[:-1] if q[-1:] in "kmg" else q) * mul


# the bwrap-only stage, run in the jail as `bash -c FLAT SHELL CMD`; %(fd)d is the result pipe (bash: dash reads
# `12>&-` as the word 12 and `>&-`, which closes stdout)
FLAT = r'''
tar -xf /run/.jail/in.tar -C /workspace 2>/dev/null || { echo "Error: could not copy the workspace into the host jail (it must fit in its size limit)."; exit 125; }
cd /workspace
"$0" -c "$1" %(fd)d>&-
rc=$?
cd /workspace && /usr/bin/python3 -I /run/.jail/sync.py /run/.jail %(fd)d </dev/null >/dev/null 2>&1
exit $rc
'''


class Jail:
    """One agent's host jail.  Stateless between calls: each run() gets a
    snapshot of the agent's workspace (exported from the GPU VFS), runs the
    command on a size-limited tmpfs copy, and returns only the files it
    changed and the ones it deleted, to be applied back to the VFS."""

    def __init__(self, net_sock=None, limits=None):
        self.net_sock = net_sock
        self.lim = dict(nproc=256, as_bytes=8 << 30, cpu_s=120, fsize=1 << 30, nofile=1024, wall_s=120,
                        disk="1g")
        self.lim.update(limits or {})
        self._tmp = tempfile.mkdtemp(prefix="gcpu-jail-")
        for name, body in (("passwd", FAKE_PASSWD), ("group", FAKE_GROUP), ("bpf", None), ("relay.py", RELAY)):
            with open(os.path.join(self._tmp, name), "wb") as f:
                f.write(seccomp_bpf() if body is None else body.encode())
        self.mnt = os.path.join(self._tmp, "ws")
        os.mkdir(self.mnt)

    def argv(self, cmd, seccomp_fd, shell="/bin/sh", flat=None):
        """flat: None, or (stage dir, result fd) for the bwrap-only path."""
        if flat:
            ws = ["--size", str(size_bytes(self.lim["disk"])), "--perms", "0755", "--tmpfs", "/workspace",
                  "--ro-bind", flat[0], "/run/.jail"]
        else:
            ws = ["--bind", self.mnt, "/workspace"]
        a = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
             "--uid", "1000", "--gid", "1000", "--hostname", "agent",
             "--ro-bind", "/usr", "/usr",
             "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
             "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
             "--ro-bind", "/etc/alternatives", "/etc/alternatives",
             "--ro-bind", os.path.join(self._tmp, "passwd"), "/etc/passwd",
             "--ro-bind", os.path.join(self._tmp, "group"), "/etc/group",
             "--proc", "/proc", "--dev", "/dev",
             "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--tmpfs", "/run"] + ws + [
             "--chdir", "/workspace",
             "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
             "--setenv", "HOME", "/workspace", "--setenv", "TMPDIR", "/tmp",
             "--setenv", "LANG", "C.UTF-8", "--setenv", "USER", "agent",
             "--seccomp", str(seccomp_fd)]
        script = cmd
        if self.net_sock:
            a += ["--ro-bind", "/etc/ssl", "/etc/ssl", "--ro-bind", self.net_sock, "/run/egress.sock",
                  "--ro-bind", os.path.join(self._tmp, "relay.py"), "/run/relay.py"]
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
                a += ["--setenv", k, "http://127.0.0.1:3128"]
            script = ("/usr/bin/python3 -I /run/relay.py /run/egress.sock >/dev/null 2>&1 & "
                      "i=0; while [ ! -e /tmp/.relay_ready ] && [ $i -lt 100 ]; do sleep 0.02; i=$((i+1)); done; "
                      + cmd)
        if flat:
            return a + ["--", "/bin/bash", "-c", FLAT % dict(fd=flat[1]), shell, script]   # dash: one-digit fds only
        return a + ["--", shell, "-c", script]

    @staticmethod
    def _uid_tasks():
        """Threads currently owned by our uid: RLIMIT_NPROC counts all of them
        (in every user namespace level), so the jail's allowance is added on top."""
        uid, n = os.getuid(), 0
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                st = open("/proc/%s/status" % pid).read()
            except OSError:
                continue
            u = th = None
            for line in st.splitlines():
                if line.startswith("Uid:"):
                    u = int(line.split()[1])
                elif line.startswith("Threads:"):
                    th = int(line.split()[1])
            if u == uid and th:
                n += th
        return n

    # the outer stage runs as root of a fresh user+mount namespace (= our uid
    # on the host): it mounts the size-limited tmpfs, unpacks the snapshot,
    # runs bwrap under rlimits, then packs the changed files back out
    OUTER = r'''
M=$1; S=$2; Q=$3; shift 3
mount -t tmpfs -o size=$Q,mode=0755 tmpfs "$M" || exit 125
tar -xf "$S/in.tar" -C "$M" 2>/dev/null
"$@"
rc=$?
# changed = new paths or different content (mtimes cannot be trusted: mv/cp -p/touch -d keep or forge them)
cd "$M" && /usr/bin/python3 -I "$S/sync.py" "$S"
exit $rc
'''

    def run(self, cmd, files=None, stdin=b"", shell="/bin/sh", dirs=()):
        """files: {relpath: bytes} workspace snapshot.  Returns exit/out/err/wall/
        killed plus changed {relpath: bytes} and deleted [relpath]."""
        import io
        import tarfile
        L = self.lim
        stage = tempfile.mkdtemp(prefix="stage-", dir=self._tmp)
        files = files or {}
        t_old = time.time() - 3600
        with tarfile.open(os.path.join(stage, "in.tar"), "w") as tf:
            parents = set()
            for path in files:
                parts = path.split("/")[:-1]
                for k in range(1, len(parts) + 1):
                    parents.add("/".join(parts[:k]))
            dirs = sorted(set(dirs) | parents)
            for path in dirs:
                ti = tarfile.TarInfo(path)
                ti.type, ti.mtime, ti.mode = tarfile.DIRTYPE, t_old, 0o755
                tf.addfile(ti)
            for path, data in files.items():
                ti = tarfile.TarInfo(path)
                ti.size, ti.mtime, ti.mode = len(data), t_old, 0o644
                tf.addfile(ti, io.BytesIO(data))
        import hashlib
        json.dump({p: hashlib.sha256(d).hexdigest() for p, d in files.items()}, open(os.path.join(stage, "in.json"), "w"))
        open(os.path.join(stage, "sync.py"), "w").write(SYNC)
        open(os.path.join(stage, "marker"), "w").close()
        os.utime(os.path.join(stage, "marker"), (t_old + 1, t_old + 1))
        fd = os.open(os.path.join(self._tmp, "bpf"), os.O_RDONLY)
        flat = jail_mode() == "bwrap"
        wfd = None
        if flat:
            rfd, wfd = os.pipe()
            os.set_inheritable(wfd, True)
        # env -i: bwrap 0.4 has no --clearenv, so the host environment
        # (tokens, proxies, CUDA vars) is dropped before bwrap starts
        inner = ["env", "-i", "prlimit", "--nproc=%d" % (self._uid_tasks() + L["nproc"]),
                 "--as=%d" % L["as_bytes"], "--cpu=%d" % L["cpu_s"], "--fsize=%d" % L["fsize"],
                 "--nofile=%d" % L["nofile"], "--core=0"] + self.argv(cmd, fd, shell, flat=(stage, wfd) if flat else None)
        outer = inner if flat else ["unshare", "--user", "--map-root-user", "--mount", "--", "/bin/sh", "-c", self.OUTER,
                                    "outer", self.mnt, stage, L["disk"]] + inner
        t0 = time.time()
        p = subprocess.Popen(outer, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             pass_fds=(fd, wfd) if flat else (fd,), start_new_session=True, env={})
        os.close(fd)
        result = []
        if flat:                                # the changes, at most the workspace size limit (+ the lists)
            os.close(wfd)
            cap = size_bytes(L["disk"]) + (64 << 20)

            def _read(fd=rfd):
                buf, n = [], 0
                with os.fdopen(fd, "rb", buffering=0) as f:
                    while True:
                        b = f.read(1 << 20)
                        if not b:
                            break
                        n += len(b)
                        if n <= cap:
                            buf.append(b)
                result.append(b"".join(buf) if n <= cap else b"")
            rth = threading.Thread(target=_read, daemon=True)
            rth.start()
        try:
            out, err = p.communicate(stdin, timeout=L["wall_s"])
            killed = False
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
            killed = True
        changed, deleted = {}, []
        lists = {}
        try:
            if flat:
                rth.join(10)
                tf = tarfile.open(fileobj=io.BytesIO(result[0] if result else b""), mode="r:")
            else:
                tf = tarfile.open(os.path.join(stage, "out.tar"))
                for k in ("list0", "dirs0"):
                    lists[k] = open(os.path.join(stage, k), "rb").read()
            with tf:
                for m in tf.getmembers():
                    if flat and m.name in ("/list0", "/dirs0") and m.isfile():
                        lists[m.name[1:]] = tf.extractfile(m).read()
                        continue
                    name = os.path.normpath(m.name)
                    if name.startswith("..") or os.path.isabs(name) or not m.isfile():
                        continue        # never trust paths coming out of a jail
                    changed[name] = tf.extractfile(m).read()
            after = {os.path.normpath(x) for x in lists["list0"].decode("utf-8", "replace").split("\0") if x}
            deleted = sorted(set(files) - after)
            dirs_after = sorted(os.path.normpath(x) for x in lists["dirs0"].decode("utf-8", "replace").split("\0") if x)
        except (OSError, KeyError, tarfile.TarError):
            dirs_after = []
        subprocess.run(["rm", "-rf", stage])
        return {"exit": p.returncode, "out": out.decode("utf-8", "replace"), "err": err.decode("utf-8", "replace"),
                "wall": time.time() - t0, "killed": killed, "changed": changed, "deleted": deleted,
                "dirs": dirs_after}


if __name__ == "__main__":
    import sys
    j = Jail(limits={"disk": "16m"})
    r = j.run(sys.argv[1] if len(sys.argv) > 1 else "id; pwd; ls; cat a.txt; echo new > b.txt; rm c.txt; df -h .",
              files={"a.txt": b"hello\n", "c.txt": b"bye\n", "src/x.py": b"print(1)\n"})
    print(r["out"], r["err"], r["exit"], "%.3fs" % r["wall"], r["changed"], r["deleted"])
