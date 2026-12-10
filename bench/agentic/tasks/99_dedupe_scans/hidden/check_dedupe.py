"""check the scans/ tree (kept files by hash, deleted files gone, no other file under scans/) and dedupe-report.csv"""
import csv
import hashlib
import io
import json
import os
import sys

man = json.load(open("__grade__/manifest.json"))
bad = []
for p, h in sorted(list(man["present"].items()) + list(man["other"].items())):
    if not os.path.isfile(p):
        bad.append("missing (should have been kept): %s" % p)
    elif hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
        bad.append("content changed: %s" % p)
for p in man["absent"]:
    if os.path.exists(p):
        bad.append("duplicate not deleted: %s" % p)
for d, _, fs in os.walk("scans"):
    for f in fs:
        p = os.path.join(d, f)
        if p not in man["present"] and p not in man["absent"]:
            bad.append("unexpected file under scans/: %s" % p)
if not os.path.isfile("dedupe-report.csv"):
    bad.append("dedupe-report.csv missing")
else:
    txt = open("dedupe-report.csv", "rb").read().decode("utf-8", "replace").lstrip("﻿")
    rows = [r for r in csv.reader(io.StringIO(txt.replace("\r\n", "\n"))) if r and any(c.strip() for c in r)]
    rows = [[c.strip() for c in r] for r in rows]
    if not rows or rows[0] != ["kept", "removed"]:
        bad.append("dedupe-report.csv: header must be kept,removed (got %r)" % (rows[:1],))
    elif rows[1:] != man["report"]:
        exp = man["report"]
        bad.append("dedupe-report.csv rows differ:\n    expected %s\n    got      %s" % (
            "\n             ".join(",".join(r) for r in exp), "\n             ".join(",".join(r) for r in rows[1:])))
if bad:
    print("FAIL: " + "\n  ".join(bad))
    sys.exit(1)
