#!/usr/bin/env python3
"""Host jail (py/jail.py, only with --allow-host-jail): the workspace tmpfs limits (bytes and inodes), a snapshot
that does not fit, and cleanup of the stage directory, the seccomp fd and the jail's processes on every path.
Needs bwrap and unprivileged user namespaces."""
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "py"))
import jail  # noqa: E402

LIM = {"disk": "4m", "inodes": 64, "wall_s": 20, "cpu_s": 10}


def stages(j):
    return sorted(x for x in os.listdir(j._tmp) if x.startswith("stage-"))


def nfds():
    return len(os.listdir("/proc/self/fd"))


def case_basic(j):
    r = j.run("cat a.txt; echo new > b.txt; rm c.txt; mkdir -p d/e",
              files={"a.txt": b"hello\n", "c.txt": b"bye\n", "src/x.py": b"print(1)\n"})
    return (r["exit"] == 0 and r["out"] == "hello\n" and r["changed"] == {"b.txt": b"new\n"}
            and r["deleted"] == ["c.txt"] and "d/e" in r["dirs"] and "src" in r["dirs"])


def case_too_big(j):
    # more bytes than the tmpfs holds: the call must not run on a truncated copy (its files would come back as changes)
    r = j.run("echo ran", files={"a.txt": b"a\n", "big.bin": b"x" * (5 << 20), "z.txt": b"z\n"})
    return r["exit"] == 125 and "could not copy the workspace" in r["out"] and r["changed"] == {} and r["deleted"] == []


def case_too_many(j):
    # more files than the tmpfs has inodes
    r = j.run("echo ran", files={"f%03d" % i: b"%d\n" % i for i in range(100)})
    return r["exit"] == 125 and "could not copy the workspace" in r["out"] and r["changed"] == {} and r["deleted"] == []


def case_inode_cap(j):
    if jail.jail_mode() == "bwrap":
        return None                      # bwrap's tmpfs has no inode limit (jail.py): the snapshot check is all there is
    # the command itself cannot create more files than the cap
    r = j.run("i=0; while [ $i -lt 500 ]; do touch f$i 2>/dev/null || break; i=$((i+1)); done; echo made=$i")
    made = int(r["out"].strip().split("=")[1]) if r["out"].startswith("made=") else -1
    return 0 < made < 64 and len(r["changed"]) == made


def case_timeout(j):
    jt = jail.Jail(limits=dict(LIM, wall_s=2))
    try:
        r = jt.run("echo start; sleep 30")
        return r["killed"] and r["out"].startswith("start") and not stages(jt)
    finally:
        shutil.rmtree(jt._tmp, ignore_errors=True)


def case_bad_snapshot(j):
    # building the snapshot raises (file data is not bytes)
    try:
        j.run("true", files={"a.txt": "not bytes"})
    except TypeError:
        return True
    return False


def case_popen_fails(j):
    real = subprocess.Popen

    def boom(*a, **k):
        raise OSError(11, "Resource temporarily unavailable")
    jail.subprocess.Popen = boom
    try:
        j.run("true", files={"a.txt": b"a\n"})
    except OSError:
        return True
    finally:
        jail.subprocess.Popen = real
    return False


def case_wait_fails(j):
    # an exception while the jail runs: its processes are killed, not left behind
    real, seen = subprocess.Popen.communicate, []

    def boom(self, *a, **k):
        seen.append(self)
        raise RuntimeError("interrupted")
    jail.subprocess.Popen.communicate = boom
    try:
        j.run("sleep 31.25", files={"a.txt": b"a\n"})
    except RuntimeError:
        pass
    finally:
        jail.subprocess.Popen.communicate = real
    time.sleep(0.5)
    left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "[s]leep 31[.]25"], capture_output=True).stdout
    return len(seen) == 1 and seen[0].returncode is not None and seen[0].stdout.closed and not left


CASES = [("basic run: changed, deleted, dirs", case_basic, False),
         ("snapshot over the byte limit: exit 125, nothing applied", case_too_big, False),
         ("snapshot over the inode limit: exit 125, nothing applied", case_too_many, False),
         ("command stopped at the inode cap", case_inode_cap, False),
         ("wall-clock kill", case_timeout, False),
         ("snapshot build raises: cleaned up", case_bad_snapshot, True),
         ("jail start raises: cleaned up", case_popen_fails, True),
         ("wait raises: jail killed, cleaned up", case_wait_fails, True)]


def main():
    j = jail.Jail(limits=LIM)
    bad = 0
    try:
        for name, fn, cleanup in CASES:
            fd0 = nfds()
            ok = fn(j)
            if ok is None:
                print("  %-60s %s" % (name, "n/a (%s mode)" % jail.jail_mode()))
                continue
            ok = ok and not stages(j) and (not cleanup or nfds() == fd0)
            print("  %-60s %s" % (name, "ok" if ok else "FAIL"))
            bad += not ok
    finally:
        shutil.rmtree(j._tmp, ignore_errors=True)
    print("jail: %d/%d" % (len(CASES) - bad, len(CASES)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
