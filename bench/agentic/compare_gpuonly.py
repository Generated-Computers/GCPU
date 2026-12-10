"""GPU-only runs vs the jail runs of the 100-task benchmark: pass rate, placements, python3 on the GPU.
usage: python3 compare_gpuonly.py RUN.json [RUN2.json ...]   (jail baselines: results/g100_r*.json)"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def load(p):
    d = json.load(open(p))
    return d["summary"], d["tasks"]


def row(name, s, t, names):
    pl = {k: sum(t[n]["placements"][k] for n in names if n in t) for k in ("GPU", "JAIL", "NET", "HOSTFS", "DEVICE", "INVALID")}
    tot = sum(pl.values())
    passed = sum(t[n]["passed"] for n in names if n in t)
    ag = s.get("agentd", {})
    py = ""
    if ag.get("py_calls"):
        py = "%d python3 calls, %.1f M instr/call, %.1f s/call" % (ag["py_calls"], ag["py_instr"] / ag["py_calls"] / 1e6,
                                                                  ag["py_ns"] / ag["py_calls"] / 1e9)
    print("%-22s %3d/%d passed  calls %5d  GPU %5.1f%%  jail %5.1f%%  denied %d  wall %5.0f s  %s" % (
        name, passed, len(names), tot, 100 * pl["GPU"] / max(tot, 1), 100 * pl["JAIL"] / max(tot, 1),
        sum(t[n].get("denied", 0) for n in names if n in t), s.get("run_wall_s", 0), py))


def main():
    runs = [load(p) + (os.path.basename(p)[:-5],) for p in sys.argv[1:]]
    names = sorted(set().union(*[set(t) for _, t, _ in runs]))
    for p in sorted(glob.glob(os.path.join(R, "g100_r[0-9].json"))):
        s, t = load(p)
        row(os.path.basename(p)[:-5] + " (jail)", s, t, names)
    for s, t, n in runs:
        row(n, s, t, names)


if __name__ == "__main__":
    main()


def nongpu_table(tag):
    """Every non-GPU call of a run (results/TAG_events.jsonl), by program / reason."""
    import collections
    import re
    c = collections.Counter()
    ex = {}
    for line in open(os.path.join(R, tag + "_events.jsonl")):
        e = json.loads(line)
        if e.get("kind") != "RESULT" or e.get("place") == "GPU":
            continue
        p = e.get("payload", "")
        m = re.search(r"not available on this GPU system: ([^.\n]*)", p)
        key = "%s: %s" % (e.get("place"), m.group(1).strip()[:60] if m else p.split("\n")[0][:60])
        c[key] += 1
        ex.setdefault(key, (e.get("task"), e.get("turn")))
    for k, n in c.most_common():
        print("%5d  %-70s e.g. task %s turn %s" % ((n, k) + ex[k]))
