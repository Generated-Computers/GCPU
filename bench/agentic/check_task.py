"""Check one or more tasks without writing anything (safe to run concurrently; validate_tasks.py rewrites
tasks/VALIDATION.json). For each task: the original repo must FAIL test.sh and repo + solution must PASS, in the
same jail the harnesses grade with. With --overlay DIR, grade repo + the files under DIR instead (a near-miss
solution: it should FAIL); DIR/.deleted lists repo paths to remove.

usage: python3 bench/agentic/check_task.py 41,42_name,...           validate
       python3 bench/agentic/check_task.py 41 --overlay /path/nearmiss   grade a near-miss (expect FAIL)
"""
import argparse
import sys

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only")
    ap.add_argument("--overlay", default=None)
    ap.add_argument("-v", action="store_true", help="print grader output also when the result is as expected")
    a = ap.parse_args()
    names = common.task_names(a.only)
    if not names:
        sys.exit("no task matches %r" % a.only)
    bad = 0
    for name in names:
        t = common.load_task(name)
        if a.overlay:
            ov = common._read_tree(a.overlay)
            ws = dict(t["repo"])
            for p in [x.strip() for x in ov.pop(".deleted", b"").decode().splitlines() if x.strip()]:
                ws.pop(p, None)
            ws.update(ov)
            g = common.grade(t, ws)
            ok = not g["passed"]
            bad += not ok
            print("%-40s %s  near-miss exit=%s" % (name, "OK (fails as it should)" if ok else "BAD (near-miss PASSES)",
                                                  g["exit"]), flush=True)
            if not ok or a.v:
                print(g["out"][-2000:])
            continue
        g0 = common.grade(t, t["repo"])
        g1 = common.grade(t, common.solved_workspace(t))
        ok = (not g0["passed"]) and g1["passed"]
        bad += not ok
        print("%-40s %s  original exit=%s (%.1fs)  solution exit=%s (%.1fs)" % (
            name, "OK " if ok else "BAD", g0["exit"], g0["wall"], g1["exit"], g1["wall"]), flush=True)
        if not ok or a.v:
            print("  --- original:\n" + g0["out"][-1500:] + "\n  --- solution:\n" + g1["out"][-1500:])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
