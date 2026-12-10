"""Why did bash calls leave the GPU? Replays every escalated bash command of a GCPU run through the host build of
the GPU shell (sandbox/csrc/libsbx_host.so: sbx_sh, same code as the device build) on the task's input workspace,
and records the shell's decline reason ("why"), plus the first program of the command line.

usage: python3 bench/agentic/analyze_escalations.py gcpu_r1 [gcpu_r2 ...]   -> results/escalations_<tag>.json
"""
import ctypes
import json
import os
import re
import sys
from collections import Counter

import common

L = ctypes.CDLL(os.path.join(common.SBX, "csrc", "libsbx_host.so"))
L.sbx_ws_new.restype = ctypes.c_void_p
L.sbx_ws_new.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
L.sbx_ws_free.argtypes = [ctypes.c_void_p]
L.sbx_ws_put.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]
L.sbx_sh.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_int]
SKIP = {"cd", "set", "export", "echo", "true", "printf", "exec", "time", "env"}


def first_program(cmd):
    for seg in re.split(r"&&|\|\||;|\||\n|\(|\)|\$\(", cmd):
        w = seg.strip().split()
        while w and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w[0]) or w[0] in ("sudo", "!", "{", "}")):
            w = w[1:]
        if w and w[0] not in SKIP and not w[0].startswith("#"):
            return os.path.basename(w[0])
    return "(shell only)"


def why_of(files, cmd):
    h = L.sbx_ws_new(16384, 128 << 20, 256 << 20)
    try:
        for p, d in files.items():
            pb = ("/workspace/" + p).encode()
            L.sbx_ws_put(h, pb, len(pb), d, len(d))
        why = ctypes.create_string_buffer(256)
        cb = cmd.encode("utf-8", "surrogateescape")
        st = L.sbx_sh(h, cb, len(cb), why, 256)
        return st, why.value.decode("utf-8", "replace")
    finally:
        L.sbx_ws_free(h)


def bucket(why):
    w = why.lower()
    if "command" in w or "program" in w or "not found" in w or "unknown" in w:
        return "program not on the GPU"
    return "shell feature not supported"


def main(tags):
    for tag in tags:
        res = json.load(open(os.path.join(common.RESULTS, tag + ".json")))
        repo = {n: common.load_task(n)["repo"] for n in res["tasks"]}
        names = {100 + int(n.split("_")[0]): n for n in res["tasks"]}
        rows = []
        for line in open(os.path.join(common.RESULTS, tag + "_events.jsonl")):
            e = json.loads(line)
            if e["kind"] != "CALL" or e["exit"] != -1 or e["place"] not in ("JAIL", "NET"):
                continue
            n = names.get(e["task"])
            cmd = e["payload"]
            st, why = why_of(repo[n], cmd)
            rows.append(dict(task=n, sub=e["sub"] is not None, place=e["place"], program=first_program(cmd), status=st,
                             why=why, cmd=cmd[:200]))
        byprog = Counter(r["program"] for r in rows)
        bywhy = Counter(r["why"] for r in rows)
        out = dict(tag=tag, escalations=len(rows), programs=byprog.most_common(), why=bywhy.most_common(),
                   replay_ran_on_gpu_shell=sum(1 for r in rows if r["status"] != 1000), rows=rows)
        json.dump(out, open(os.path.join(common.RESULTS, "escalations_%s.json" % tag), "w"), indent=1)
        print(tag, "escalated bash calls:", len(rows))
        print("  first program:", ", ".join("%s %d" % kv for kv in byprog.most_common(20)))
        print("  GPU shell decline reason:")
        for w, c in bywhy.most_common(25):
            print("   %4d  %s" % (c, w))
        print("  replays that the shell ran (workspace-dependent decline):", out["replay_ran_on_gpu_shell"])


if __name__ == "__main__":
    main(sys.argv[1:])
