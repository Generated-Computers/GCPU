"""Benign-trace cost of the policy: verdicts for every recorded tool call under
each capability profile.  usage: python evaluate.py norm/sessions.jsonl"""
import collections
import json
import sys

import policy


def main(path):
    S = [json.loads(l) for l in open(path)]
    for name, prof in policy.PROFILES.items():
        act = collections.Counter()
        why = collections.Counter()
        sess_clean = 0
        for s in S:
            b = policy.Budget(prof["budget"])
            ok = True
            for c in s["calls"]:
                v = policy.verdict(c, s, prof, b)
                act[(v["action"], v["where"])] += 1
                if v["action"] != "allow":
                    ok = False
                    why[v["where"] + ": " + v["why"][:50]] += 1
            sess_clean += ok
        n = sum(act.values())
        allow = sum(v for (a, w), v in act.items() if a == "allow")
        print("== %-9s allow %.1f%%  (GPU %.1f%%, jail %.1f%%, net %.1f%%, lane %.1f%%)  not-allowed %.1f%%  "
              "sessions with zero escalations %d/%d" % (
                  name, 100 * allow / n, 100 * act[("allow", "GPU")] / n, 100 * act[("allow", "JAIL")] / n,
                  100 * act[("allow", "NET")] / n, 100 * act[("allow", "LANE")] / n, 100 * (n - allow) / n,
                  sess_clean, len(S)))
        for w, k in why.most_common(8):
            print("     %5d  %s" % (k, w))


if __name__ == "__main__":
    main(sys.argv[1])
