"""Benign compatibility of the jail's seccomp allow-list: run every recorded bash call the placement sends to
the JAIL (sessions.placed.jsonl, project dir mapped onto /workspace) under the denylist twice and under the
allow-list once, and compare exit status, output and workspace changes. A command whose two denylist runs
differ is nondeterministic (timestamps, timing, temp names) and counted separately.
usage: python3 tests/seccomp_compat.py [--shard K/N] [--limit N] --out FILE.jsonl
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
import jail  # noqa: E402

FIXTURE = {"README.md": b"# project\nsome text\n", "src/app.py": b"print('hi')\n", "package.json": b'{"name": "x", "version": "1.0.0"}\n'}
SECCOMP_MARKS = re.compile(r"Operation not permitted|Bad system call|Function not implemented|Address family not supported|EPERM|ENOSYS")


def key(r):
    return (r["exit"], r["out"], sorted((p, d) for p, d in r["changed"].items()), sorted(r["deleted"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=os.path.join(HERE, "..", "..", "traces", "norm", "sessions.placed.jsonl"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cmds = []
    for line in open(a.traces):
        s = json.loads(line)
        cwd = (s.get("cwd") or "").rstrip("/")
        for c in s["calls"]:
            if c["tool"] == "bash" and c.get("place") == "JAIL" and isinstance(c["args"].get("command"), str):
                cmd = c["args"]["command"]
                cmds.append(cmd.replace(cwd, "/workspace") if cwd.startswith("/") else cmd)
    if a.limit:
        cmds = cmds[:a.limit]
    k, n = map(int, a.shard.split("/"))
    lim = {"disk": "256m", "wall_s": 30, "cpu_s": 30}
    jd, ja = jail.Jail(limits=lim, seccomp="deny"), jail.Jail(limits=lim, seccomp="allow")
    with open(a.out, "w") as f:
        for i in range(k, len(cmds), n):
            cmd = "exec 2>&1; cd /workspace; " + cmds[i]
            d1 = jd.run(cmd, files=FIXTURE, shell="/bin/bash")
            al = ja.run(cmd, files=FIXTURE, shell="/bin/bash")
            d2 = jd.run(cmd, files=FIXTURE, shell="/bin/bash")
            same = key(d1) == key(al)
            flaky = key(d1) != key(d2)
            if not same and not flaky:
                verdict = "DIFF"
            elif same:
                verdict = "SAME"
            else:
                verdict = "SAME~" if key(al) == key(d2) else "FLAKY"
            row = {"i": i, "verdict": verdict, "cmd": cmds[i][:300], "exit_deny": d1["exit"], "exit_allow": al["exit"],
                   "killed": [d1["killed"], al["killed"]]}
            if verdict in ("DIFF", "FLAKY"):
                row["seccomp_marks_allow"] = sorted(set(SECCOMP_MARKS.findall(al["out"])) - set(SECCOMP_MARKS.findall(d1["out"])))
                row["out_deny"] = d1["out"][-600:]
                row["out_allow"] = al["out"][-600:]
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
