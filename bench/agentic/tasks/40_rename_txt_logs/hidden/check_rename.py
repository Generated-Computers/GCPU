"""check the renames (content compared modulo CRLF/trailing newline), untouched files, and logs/index.txt"""
import hashlib
import json
import os
import sys

man = json.load(open("__grade__/manifest.json"))
bad = []
for p, h in sorted(man["present"].items()):
    if not os.path.isfile(p):
        bad.append("missing %s" % p)
        continue
    s = open(p, "rb").read().decode("utf-8", "replace").lstrip("﻿").replace("\r\n", "\n").rstrip("\n")
    if hashlib.sha256(s.encode()).hexdigest() != h:
        bad.append("content changed: %s" % p)
for p in man["absent"]:
    if os.path.exists(p):
        bad.append("still present: %s" % p)
for d, _, fs in os.walk("logs"):
    for f in fs:
        rel = os.path.join(d, f)
        if f.endswith(".txt") and rel != "logs/index.txt":
            bad.append("unexpected .txt file: %s" % rel)
if not os.path.isfile("logs/index.txt"):
    bad.append("logs/index.txt missing")
else:
    txt = open("logs/index.txt", "rb").read().decode("utf-8", "replace").lstrip("﻿")
    got = [l.rstrip("\r") for l in txt.split("\n") if l.strip()]
    exp = [l for l in open("__grade__/expected_index.txt").read().split("\n") if l.strip()]
    if got != exp:
        bad.append("logs/index.txt is %r, expected %r" % (got, exp))
if bad:
    print("FAIL: " + "\n  ".join(bad))
    sys.exit(1)
