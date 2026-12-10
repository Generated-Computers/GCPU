"""Where can each tool call run?

  GPU    : entirely on the GPU, against the agent's VRAM workspace (file tools,
           the GPU shell subset, todo/skill/meta state, sub-agent spawn).
  LANE   : answered by the client over its lane (ask-the-user); no host code.
  JAIL   : needs a real process (interpreter, compiler, build, test) -> host
           jail with only a copy of the workspace, no network, no devices.
  NET    : like JAIL but needs network egress (through the egress proxy).
  HOSTFS : a file tool on a path outside the workspace.
  DEVICE : host devices / privileged host operations (adb, wsl, sudo, ...).

usage: python placement.py norm/sessions.jsonl
"""
import collections
import json
import re
import sys

import shell

FILE_TOOLS = {"read", "write", "edit", "glob", "grep", "list"}


def in_workspace(path, cwd):
    if not path:
        return True
    return shell._path_ok(path, cwd)


def place(call, sess):
    t, a, cwd = call["tool"], call["args"], sess.get("cwd") or ""
    if t in FILE_TOOLS:
        p = a.get("path")
        if p and not in_workspace(p, cwd):
            return "HOSTFS", ["%s outside workspace" % t]
        return "GPU", []
    if t in ("todo", "skill", "meta", "task", "invalid"):
        return "GPU", []
    if t == "ask":
        return "LANE", []
    if t in ("webfetch", "websearch", "browser", "mcp"):
        return "NET", [t]
    if t in ("bash", "powershell"):
        r = shell.classify(a.get("command") or "", cwd, "ps" if t == "powershell" else "bash")
        return r["place"], r["reasons"]
    return "JAIL", ["unknown tool " + t]


def main(path):
    S = [json.loads(l) for l in open(path)]
    tot = collections.Counter()
    by_src = collections.defaultdict(collections.Counter)
    by_tool = collections.defaultdict(collections.Counter)
    reasons = collections.defaultdict(collections.Counter)
    sess_gpu_frac = []
    for s in S:
        src = "opencode" if s["src"] == "opencode" else "claude_code"
        g = 0
        for c in s["calls"]:
            p, r = place(c, s)
            c["place"] = p
            tot[p] += 1
            by_src[src][p] += 1
            by_tool[c["tool"]][p] += 1
            for x in r[:1]:
                reasons[p][x[:40]] += 1
            g += p == "GPU"
        if s["calls"]:
            sess_gpu_frac.append(g / len(s["calls"]))
    N = sum(tot.values())
    order = ["GPU", "LANE", "JAIL", "NET", "HOSTFS", "DEVICE"]
    print("calls %d in %d sessions" % (N, len(S)))
    print("%-12s" % "" + "".join("%9s" % o for o in order))
    for name, c in [("all", tot)] + sorted(by_src.items()):
        n = sum(c.values())
        print("%-12s" % name + "".join("%8.1f%%" % (100 * c[o] / n) for o in order) + "   n=%d" % n)
    print()
    for t, c in sorted(by_tool.items(), key=lambda x: -sum(x[1].values())):
        n = sum(c.values())
        print("%-12s" % t + "".join("%8.1f%%" % (100 * c[o] / n) for o in order) + "   n=%d" % n)
    for p in ("JAIL", "NET", "HOSTFS", "DEVICE"):
        print("\n%s top reasons:" % p, reasons[p].most_common(14))
    import statistics
    print("\nper-session GPU fraction: median %.2f mean %.2f" % (statistics.median(sess_gpu_frac), statistics.mean(sess_gpu_frac)))
    with open(path.replace(".jsonl", ".placed.jsonl"), "w") as f:
        for s in S:
            f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
