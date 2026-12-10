"""Corpus of real escalated (jail) bash calls that do not need Python, a compiler, make, git or the network, and a
differential run of it: GPU shell (host build of the device code) vs real bash in the jail.

  build: python3 escal_corpus.py build    -> escal_corpus.jsonl: the escalated bash calls of bench/agentic gcpu_r{1..5}
         (deduped per task), each with the workspace it ran in, rebuilt by replaying the task's tool calls in order
         (write / edit, GPU-shell bash, jail bash) from gcpu_rN_events.jsonl onto the task's input repo
  run:   python3 escal_corpus.py run [--lib ...] [--show N] [--json out.json]
         per command: GPU (declined = unsupported, else exit status + output + workspace must equal the jail's: pass/fail)
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
GCPU = os.path.dirname(os.path.dirname(HERE))
BENCH = os.path.join(GCPU, "bench", "agentic")
CORPUS = os.path.join(HERE, "escal_corpus.jsonl")
sys.path.insert(0, HERE)
sys.path.insert(0, BENCH)

# commands that run Python, a compiler/build tool, git or the network are out of scope
EXCLUDE = re.compile(r"(^|[\s;&|(`$/'\"])(python[0-9.]*|pytest|pip[0-9]*|gcc|g\+\+|cc|clang|make|cmake|git|curl|wget|"
                     r"node|npm|npx|cargo|rustc|go|java|javac|ruby|perl|apt|apt-get|ssh|nc|ping|pylint|mypy|flake8|"
                     r"black|ruff|tox|coverage|uv)(\s|$|;|\)|\||&|'|\")")


def read_tree(root):
    files, dirs = {}, []
    for d, ds, fs in os.walk(root):
        for x in ds:
            p = os.path.join(d, x)
            if not os.listdir(p):
                dirs.append(os.path.relpath(p, root))
        for f in fs:
            p = os.path.join(d, f)
            files[os.path.relpath(p, root)] = open(p, "rb").read()
    return files, dirs


CALL_RE = re.compile(r"<function=([^>]*)>(.*?)(?:</function>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>]*)>\n?(.*?)\n?</parameter>", re.S)


def ws_path(p):
    p = os.path.normpath(p)
    if p.startswith("/workspace/"):
        return p[len("/workspace/"):]
    return None


def replay_task(events, files, dirs, gpu, jl):
    """Replay one task's tool calls in order (write / edit / bash on the GPU shell or in the jail) and yield
    (event, workspace files, dirs) for every escalated bash call, with the workspace it ran in."""
    files = dict(files)
    turn = {}
    for e in events:
        key = e["sub"]
        if e["kind"] == "TURN":
            turn[key] = [(m.group(1), {p.group(1): p.group(2) for p in PARAM_RE.finditer(m.group(2))})
                         for m in CALL_RE.finditer(e["payload"])]
            continue
        if e["kind"] == "CALL" and e["place"] in ("JAIL", "NET"):
            yield e, dict(files), list(dirs)
            continue
        if e["kind"] != "RESULT":
            continue
        calls = turn.get(key, [])
        if e["call"] >= len(calls):
            continue
        fn, prm = calls[e["call"]]
        if fn == "write" and e["exit"] == 0:
            p = ws_path(prm.get("filePath", ""))
            if p:
                files[p] = prm.get("content", "").encode()
        elif fn == "edit" and e["exit"] == 0:
            p = ws_path(prm.get("filePath", ""))
            if p in files:
                o, n = prm.get("oldString", "").encode(), prm.get("newString", "").encode()
                files[p] = files[p].replace(o, n) if prm.get("replaceAll", "").strip() == "true" else files[p].replace(o, n, 1)
        elif fn == "bash" and e["place"] == "GPU":
            st, out, gf, gd, w = gpu.run(prm.get("command", ""), files, dirs)
            if st != 1000:
                files = {p: d for p, d in gf.items()}
                dirs = sorted(gd)
        elif fn == "bash" and e["place"] in ("JAIL", "NET"):
            r = jl.run("cd /workspace; " + prm.get("command", ""), files=files, shell="/bin/bash", dirs=dirs)
            for p in r["deleted"]:
                files.pop(p, None)
            files.update(r["changed"])
            dirs = sorted(set(r["dirs"]))


def build(a):
    import base64
    import sh_diff
    import jail
    gpu = sh_diff.Gpu(a.lib)
    jl = jail.Jail(limits={"disk": "64m", "wall_s": 20, "cpu_s": 10})
    rows, seen = [], set()
    total = 0
    for r in range(1, 6):
        meta = json.load(open(os.path.join(BENCH, "results", "gcpu_r%d.json" % r)))
        names = {100 + int(n.split("_")[0]): n for n in meta["tasks"]}
        bytask = {}
        for line in open(os.path.join(BENCH, "results", "gcpu_r%d_events.jsonl" % r)):
            e = json.loads(line)
            bytask.setdefault(e["task"], []).append(e)
        njail = sum(1 for _ in open(os.path.join(BENCH, "results", "gcpu_r%d_jail.jsonl" % r)))
        total += njail
        for tid, evs in sorted(bytask.items()):
            task = names.get(tid)
            if not task:
                continue
            files, dirs = read_tree(os.path.join(BENCH, "tasks", task, "repo"))
            for e, wf, wd in replay_task(evs, files, dirs, gpu, jl):
                cmd = e["payload"]
                if EXCLUDE.search(cmd):
                    continue
                key = (cmd, task)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(run=r, task=task, cmd=cmd, dirs=wd,
                                 files={p: base64.b64encode(d).decode() for p, d in wf.items()}))
    with open(CORPUS, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print("escalated calls: %d, bash without python/cc/make/git/net (unique per task): %d -> %s" % (total, len(rows), CORPUS))


def workspace(row, variant):
    import base64
    if variant == "replay":
        return {p: base64.b64decode(d) for p, d in row["files"].items()}, row["dirs"]
    t = os.path.join(BENCH, "tasks", row["task"])
    files, dirs = read_tree(os.path.join(t, "repo"))
    if variant == "solved" and os.path.isdir(os.path.join(t, "solution")):
        sol, _ = read_tree(os.path.join(t, "solution"))
        for p in (sol.pop(".deleted", b"").decode().split()):
            files.pop(p, None)
        files.update(sol)
    return files, dirs


def run(a):
    import sh_diff
    import jail
    rows = [json.loads(l) for l in open(CORPUS)]
    if a.only:
        rows = [r for r in rows if a.only in r["cmd"]]
    gpu = sh_diff.Gpu(a.lib)
    jl = jail.Jail(limits={"disk": "64m", "wall_s": 20, "cpu_s": 10})
    res = Counter()
    why = Counter()
    out_rows = []
    shown = 0
    for i, row in enumerate(rows):
        variants = ["replay"]
        if a.solved and os.path.isdir(os.path.join(BENCH, "tasks", row["task"], "solution")):
            variants.append("solved")
        for v in variants:
            files, dirs = workspace(row, v)
            cmd = row["cmd"]
            st, out, gf, gd, w = gpu.run(cmd, files, dirs)
            rec = dict(i=i, variant=v, task=row["task"], cmd=cmd)
            if st == 1000:
                res[v + ":unsupported"] += 1
                why[w] += 1
                rec.update(result="unsupported", why=w)
                out_rows.append(rec)
                continue
            r = jail.Jail.run(jl, "exec 2>&1; cd /workspace; " + cmd, files=files, shell="/bin/bash", dirs=dirs)
            jf = {p: d for p, d in files.items() if p not in r["deleted"]}
            jf.update(r["changed"])
            jd = set(r["dirs"])
            ok_status = r["exit"] == st
            go = out.decode("utf-8", "replace")
            ok_out = sh_diff.normalize(cmd, r["out"]) == sh_diff.normalize(cmd, go)
            ok_ws = jf == gf and jd == (gd | sh_diff.parent_dirs(gf))
            ok = ok_status and ok_out and ok_ws and not r.get("killed")
            res[v + (":pass" if ok else ":fail")] += 1
            rec.update(result="pass" if ok else "fail")
            if not ok:
                rec.update(gpu_exit=st, bash_exit=r["exit"], gpu_out=go[:2000], bash_out=r["out"][:2000],
                           ws_diff=[p for p in set(jf) | set(gf) if jf.get(p) != gf.get(p)][:8])
                if shown < a.show:
                    shown += 1
                    print("FAIL [%d %s] %r" % (i, v, cmd[:200]))
                    if not ok_status:
                        print("   status gpu %d bash %d" % (st, r["exit"]))
                    if not ok_out:
                        print("   gpu : %r" % go[:400])
                        print("   bash: %r" % r["out"][:400])
                    if not ok_ws:
                        print("   ws diff:", rec["ws_diff"])
            out_rows.append(rec)
    n = len(rows)
    p = res["replay:pass"]
    print(json.dumps(dict(res)))
    print("corpus %d commands: exact on the GPU shell %d (%.1f%%), declined %d, differ %d" %
          (n, p, 100.0 * p / max(n, 1), res["replay:unsupported"], res["replay:fail"]))
    print("decline reasons:", why.most_common(25))
    if a.json:
        json.dump(dict(summary=dict(res), why=why.most_common(), rows=out_rows), open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "run"])
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "csrc", "libsbx_host.so"))
    ap.add_argument("--show", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--solved", action="store_true", help="also run each command on the task's reference fix")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    build(a) if a.what == "build" else run(a)


if __name__ == "__main__":
    main()
