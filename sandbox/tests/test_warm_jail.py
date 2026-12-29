"""Warm host jails (sandbox/py/warm_jail.py): the same results as the cold jail, and no weaker isolation from reusing a
jail across one agent's calls. No GPU. Skips (exit 0) where the host jail or a per-jail cgroup is unavailable."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "py"), HERE]
import jail  # noqa: E402
import warm_jail  # noqa: E402

RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(ok)
    print("  %-62s %s" % (name, "ok" if ok else "FAIL %s" % str(info)[:300]))


def main():
    if not warm_jail._scope_ok():
        print("SKIP warm jail: no systemd-run --user --scope here (the cold jail is used instead)")
        return 0
    base = jail.Jail(limits={"disk": "32m", "wall_s": 20, "cpu_s": 10, "nproc": 64, "mem": "512M"})
    pool = warm_jail.WarmPool(base)
    sh = "/bin/bash"
    fx = {"a.txt": b"one\n", "src/x.py": b"print(1)\n", "notes.txt": b"b\na\nc\n"}

    def run(cmd, files=None, key=("t", 0), **kw):
        return pool.run(key, "exec 2>&1; " + cmd, files=dict(fx if files is None else files), shell=sh, **kw)

    # the same results as the cold jail, one warm jail for all commands (each starts from the same snapshot)
    cmds = ["ls -R", "sort notes.txt | uniq -c", "echo new > b.txt; rm a.txt; mkdir -p d/e && echo z > d/e/z",
            "cat a.txt; exit 3", "sed -i s/one/two/ a.txt && cat a.txt", "wc -c src/x.py; false", "printf '%s-%d\\n' a 1",
            "find . -type f | sort", "mv a.txt c.txt && ls", "cp src/x.py y.py && cmp src/x.py y.py && echo same"]
    bad = []
    for c in cmds:
        rc = base.run("exec 2>&1; " + c, files=dict(fx), shell=sh)
        rw = run(c)
        if any(rc[k] != rw[k] for k in ("exit", "out", "changed", "deleted")):
            bad.append((c, rc["exit"], rw["exit"], rc["out"][:80], rw["out"][:80]))
    check("same exit, output, changes and deletions as the cold jail (%d cmds)" % len(cmds), not bad, bad)

    # the files follow the GPU workspace between calls
    run("echo two > a.txt")
    r = run("cat a.txt", files={"a.txt": b"three\n"})
    r2 = run("ls", files={"other": b"x"})
    check("a file the GPU changed or deleted is updated in the jail", r["out"] == "three\n" and r2["out"] == "other\n",
          (r["out"], r2["out"]))

    # nothing the command started survives it
    run("sleep 300 & (setsid sleep 301 &) ; nohup sleep 302 >/dev/null 2>&1 & disown; echo started")
    r = run("for p in /proc/[0-9]*; do cat $p/comm 2>/dev/null; done | sort | uniq -c")
    check("background processes are killed after the call", "sleep" not in r["out"], r["out"])
    run("echo s > /tmp/x; echo s > /dev/shm/y; mkdir /tmp/d")
    r = run("ls -A /tmp /dev/shm")
    check("/tmp and /dev/shm are emptied after the call", r["out"].split() == ["/dev/shm:", "/tmp:"], r["out"])

    # the jail's server cannot be read or written through /proc (it is not dumpable)
    r = run("ls /proc/$PPID/fd; cat /proc/$PPID/environ; echo forged > /proc/$PPID/fd/1; echo rc=$?")
    check("the command cannot open the server's fds or environment", "Permission denied" in r["out"] and
          "forged" not in r["out"].split("rc=")[0] and r["exit"] == 0, r["out"])

    # a command that kills the server: that call fails, the next one gets a fresh jail with the workspace
    r = run("kill -9 $PPID; sleep 2")
    r2 = run("cat a.txt")
    check("killing the jail's server fails that call only", r["exit"] == 125 and "stopped" in r["out"] and
          r2["out"] == "one\n" and r2["exit"] == 0, (r["exit"], r["out"], r2["out"]))
    r = run("kill -9 -1; sleep 2")
    r2 = run("echo alive")
    check("kill -9 -1 likewise", r["exit"] == 125 and r2["out"] == "alive\n", (r["exit"], r2["out"]))
    base.lim["wall_s"] = 1
    t = time.time()
    r = run("kill -STOP $PPID; echo stopped", key=("stop", 0))     # a stopped server must not hold the call
    base.lim["wall_s"] = 20
    r2 = run("echo alive", key=("stop", 0))
    check("a server the command stopped: the call ends at its deadline", r["exit"] == 125 and
          time.time() - t < 1 + warm_jail.WarmJail.GRACE_S + 5 and r2["out"] == "alive\n",
          (r["exit"], round(time.time() - t, 1), r2["out"]))

    # limits
    lim0 = dict(base.lim)
    base.lim["wall_s"] = 1
    t = time.time()
    r = run("sleep 5; echo late", key=("lim", 0))
    base.lim.update(lim0)
    r2 = run("echo ok", key=("lim", 0))
    check("wall-clock limit: killed, and the jail keeps working", r["killed"] and "late" not in r["out"] and
          time.time() - t < 4 and r2["out"] == "ok\n", (r["killed"], r["out"], r2["out"]))
    # the bomb in a subshell (bash may give up on it), counted with builtins only (no fork left to the counter)
    r = run("( for i in $(seq 200); do sleep 3 & done ) 2>/dev/null; c=0; for p in /proc/[0-9]*/comm; do "
            "read -r x < $p 2>/dev/null; [ \"$x\" = sleep ] && c=$((c+1)); done; echo $c", key=("lim", 0))
    n = int(r["out"].split()[-1]) if r["out"].split() and r["out"].split()[-1].isdigit() else -1
    r2 = run("echo ok", key=("lim", 0))
    check("tasks capped by the jail's cgroup (fork bomb of 200 in a cap of 64)", 0 < n < 64 and r2["out"] == "ok\n",
          (n, r["exit"], r["killed"], round(r["wall"], 1), r["out"][-200:], r2["out"]))
    r = run("head -c 64M /dev/zero > big; echo rc=$?", key=("lim", 0))
    r2 = run("ls", key=("lim", 0))
    check("workspace size capped (64 MB into 32 MB), then still usable", "rc=1" in r["out"] and
          "big" not in r2["out"], (r["out"][-200:], r2["out"]))
    r = run("/usr/bin/python3 -c 'b = bytearray(1 << 30); print(len(b))'; echo rc=$?", key=("lim", 0))
    r2 = run("echo ok", key=("lim", 0))
    check("memory capped by the jail's cgroup (1 GB in 512 MB)", "1073741824" not in r["out"] and
          r2["out"] == "ok\n", (r["out"][-200:], r2["out"]))
    r = run("head -c 40M /dev/zero | tr '\\0' x", key=("lim", 0))
    check("output capped (40 MB printed, 16 MB kept)", len(r["out"]) == 16 << 20, len(r["out"]))

    # links the agent plants do not redirect later writes
    run("rm a.txt; ln -s /etc/passwd a.txt; rm -rf src; ln -s /tmp src")
    r = run("cat a.txt; ls -ld src | cut -c1; cat src/x.py; ls -A /tmp; cat /etc/passwd | head -1")
    check("a link in place of a file or directory is replaced by the GPU's", r["out"].startswith("one\nd\nprint(1)\nroot:"),
          r["out"])   # (and /tmp, where the link pointed, stays empty; /etc/passwd is the jail's own, read-only)

    # isolation between tasks: a new task (even on the same agent slot) never sees another's jail
    run("echo leak > leak.txt; chmod 600 a.txt; mkdir keep", key=("taskA", 0))
    r = run("ls -A; stat -c %a a.txt", key=("taskB", 0))
    check("another task gets a fresh jail", r["out"].split() == ["a.txt", "notes.txt", "src", "644"], r["out"])

    # the jail's cgroup has the limits (seen from the host)
    j = pool.jails[("taskB", 0)]
    try:
        cg = open("/proc/%d/cgroup" % j.p.pid).read().strip().split("::", 1)[1]
        mem = open("/sys/fs/cgroup%s/memory.max" % cg).read().strip()
        pids = open("/sys/fs/cgroup%s/pids.max" % cg).read().strip()
    except OSError as ex:
        cg, mem, pids = "?", str(ex), "?"
    check("its cgroup: memory.max and pids.max set", mem == str(512 << 20) and pids == "64", (cg, mem, pids))

    # speed
    t = time.time()
    for _ in range(50):
        run("true", key=("speed", 0))
    warm = (time.time() - t) / 50 * 1e3
    t = time.time()
    for _ in range(5):
        base.run("true", files=dict(fx), shell=sh)
    cold = (time.time() - t) / 5 * 1e3
    check("a warm call is faster than a cold one (%.1f ms vs %.1f ms)" % (warm, cold), warm * 3 < cold, (warm, cold))
    pool.close()
    print("warm jail: %d/%d" % (sum(RESULTS), len(RESULTS)))
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
