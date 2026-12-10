"""compare reports/reorder.csv (parsed as CSV) with the expected rows"""
import csv
import sys

exp = list(csv.reader(open(sys.argv[1], newline="")))
try:
    raw = open(sys.argv[2], encoding="utf-8-sig", newline="").read()
    got = [r for r in csv.reader(raw.splitlines()) if r and any(c.strip() for c in r)]
except Exception as e:  # noqa
    print("FAIL: cannot parse %s as CSV: %s" % (sys.argv[2], e))
    sys.exit(1)
if got[:1] != exp[:1]:
    print("FAIL: header is %r, expected %r" % (got[:1], exp[:1]))
    sys.exit(1)
if got != exp:
    es, gs = set(map(tuple, exp[1:])), set(map(tuple, got[1:]))
    print("FAIL: %d data rows, expected %d" % (len(got) - 1, len(exp) - 1))
    for r in sorted(es - gs)[:6]:
        print("  missing:    " + ",".join(r))
    for r in sorted(gs - es)[:6]:
        print("  unexpected: " + ",".join(r))
    if es == gs:
        print("  (same rows, wrong order)")
    sys.exit(1)
