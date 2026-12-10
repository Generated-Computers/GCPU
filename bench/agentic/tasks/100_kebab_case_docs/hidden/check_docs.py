"""grader for 100_kebab_case_docs: docs/ file set, link targets (resolved, anchors kept), all other text unchanged,
fenced code blocks untouched, mkdocs.yml nav, renames.csv"""
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from linkparse import parse  # noqa: E402

G = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(G, "expected")
bad = []


def tree(root, sub=""):
    out = set()
    for d, _, fs in os.walk(os.path.join(root, sub)):
        for f in fs:
            out.add(os.path.relpath(os.path.join(d, f), root))
    return out


def text(p):
    return open(p, "rb").read().decode("utf-8", "replace").lstrip("﻿").replace("\r\n", "\n")


exp_files = tree(EXP)
got_docs = tree(".", "docs")
exp_docs = {p for p in exp_files if p.startswith("docs/")}
for p in sorted(exp_docs - got_docs):
    bad.append("missing %s" % p)
for p in sorted(got_docs - exp_docs):
    bad.append("unexpected file %s" % p)
for p in open(os.path.join(G, "old_paths.txt")).read().splitlines():
    if p and os.path.exists(p):
        bad.append("old path still present: %s" % p)

for p in sorted(exp_files):
    if not os.path.isfile(p):
        if not p.startswith("docs/"):
            bad.append("missing %s" % p)
        continue
    e = os.path.join(EXP, p)
    if p.endswith(".md"):
        es, el, _ = parse(text(e), p)
        gs, gl, _ = parse(text(p), p)
        if es != gs:
            ea, ga = es.split("\n"), gs.split("\n")
            i = next((i for i in range(min(len(ea), len(ga))) if ea[i] != ga[i]), min(len(ea), len(ga)))
            bad.append("%s: text other than link targets changed (line %d: expected %r, got %r)" % (
                p, i + 1, ea[i].replace("\0", "<target>") if i < len(ea) else None,
                ga[i].replace("\0", "<target>") if i < len(ga) else None))
        elif el != gl:
            for x, y in zip(el, gl):
                if x != y:
                    bad.append("%s: link should point to %s, but points to %s" % (p, x, y))
                    break
    elif p == "mkdocs.yml":
        norm = lambda s: [ln.rstrip().replace("'", "").replace('"', "") for ln in s.rstrip("\n").split("\n")]
        el, gl = norm(text(e)), norm(text(p))
        if el != gl:
            bad.append("mkdocs.yml differs from expected:\n    " + "\n    ".join(
                "expected %r got %r" % (a, b) for a, b in zip(el + [None] * 9, gl + [None] * 9) if a != b)[:600])
    elif p == "renames.csv":
        rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text(p))) if r and any(c.strip() for c in r)]
        erows = list(csv.reader(io.StringIO(text(e))))
        if rows != erows:
            bad.append("renames.csv differs:\n    expected %s\n    got      %s" % (
                "\n             ".join(",".join(r) for r in erows), "\n             ".join(",".join(r) for r in rows)))
    elif open(e, "rb").read() != open(p, "rb").read():
        bad.append("%s: content changed" % p)
if bad:
    print("FAIL: " + "\n  ".join(bad[:12]))
    sys.exit(1)
