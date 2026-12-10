"""Combine the per-GPU agentd e2e results (results/<tag>.json) into one report."""
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(pattern):
    files = sorted(glob.glob(os.path.join(HERE, "..", "results", pattern)))
    tot = collections.Counter()
    place = collections.Counter()
    tool_place = collections.Counter()
    rows = []
    frozen_cpu, jail_cpu, walls = 0.0, 0.0, []
    for f in files:
        d = json.load(open(f))
        s = d["summary"]
        frozen_cpu += s.get("boot_cpu_s_while_frozen") or 0
        jail_cpu += s.get("jail_worker_cpu_s") or 0
        walls.append(s["wall_s"])
        tot["engines"] += 1
        for tid, r in d["tasks"].items():
            tot["tasks"] += 1
            st = r.get("stats") or {}
            tot["done"] += bool(st)
            for k in ("turns", "calls", "gpu", "jail", "net", "denied", "invalid"):
                tot[k] += st.get(k, 0)
            for c in r["calls"]:
                place[c["place"]] += 1
                tot["sub_calls"] += bool(c.get("sub"))
            rows.append((tid, os.path.basename(f), r["prompt"][:70], st.get("turns"), st.get("calls"), st.get("gpu"),
                         st.get("jail"), st.get("denied"), r.get("wall_s"), (r.get("final") or "")[-120:].replace("\n", " ")))
    n = sum(place.values())
    print("engines %d, tasks %d (finished %d), wall per engine max %.0f s" % (tot["engines"], tot["tasks"], tot["done"],
                                                                              max(walls) if walls else 0))
    print("turns %d, tool calls %d (subagent calls %d)" % (tot["turns"], n, tot["sub_calls"]))
    print("placement of executed calls:", {k: "%d (%.0f%%)" % (v, 100 * v / max(n, 1)) for k, v in place.most_common()})
    print("denied/declined by policy: %d" % tot["denied"])
    print("host CPU of the frozen boot processes (engine + agentd): %.3f s; jail workers: %.1f s" % (frozen_cpu, jail_cpu))
    print()
    print("%-5s %-12s %-70s %5s %5s %4s %4s %4s %6s" % ("task", "engine", "prompt", "turns", "calls", "gpu", "jail", "deny", "wall"))
    for r in sorted(rows):
        print("%-5s %-12s %-70s %5s %5s %4s %4s %4s %6s" % (r[0], r[1].replace(".json", ""), r[2], r[3], r[4], r[5], r[6], r[7], r[8]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "e2e_g*.json")
