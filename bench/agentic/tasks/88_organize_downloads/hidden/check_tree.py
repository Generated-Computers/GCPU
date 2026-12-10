"""check the organized tree (exact file set + contents under the managed folders) and organize-log.csv"""
import csv, hashlib, io, json, os, sys

exp = json.load(open("__grade__/expected_tree.json"))
roots = sorted({p.split("/")[0] for p in exp})
bad = []
got = {}
for r in roots:
    for d, _, fs in os.walk(r):
        for f in fs:
            p = os.path.join(d, f)
            got[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
for p in sorted(exp):
    if p not in got:
        bad.append("missing: %s" % p)
    elif got[p] != exp[p]:
        bad.append("wrong content: %s" % p)
for p in sorted(got):
    if p not in exp:
        bad.append("unexpected file: %s" % p)
if hashlib.sha256(open("README.md", "rb").read()).hexdigest() != open("__grade__/readme.sha256").read().strip():
    bad.append("README.md was changed")
if not os.path.isfile("organize-log.csv"):
    bad.append("organize-log.csv missing")
else:
    txt = open("organize-log.csv", "rb").read().decode("utf-8", "replace").lstrip("﻿")
    lines = txt.splitlines()
    if lines and lines[0].startswith("#TYPE"):
        lines = lines[1:]
    rows = [r for r in csv.reader(io.StringIO("\n".join(lines))) if r]
    want = list(csv.reader(open("__grade__/expected_log.csv")))
    if rows != want:
        bad.append("organize-log.csv rows differ")
        for i in range(max(len(rows), len(want))):
            g = rows[i] if i < len(rows) else None
            e = want[i] if i < len(want) else None
            if g != e:
                bad.append("  row %d: got %r, expected %r" % (i + 1, g, e))
if bad:
    print("FAIL: " + "\n  ".join(bad[:25]))
    sys.exit(1)
