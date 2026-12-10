"""compare a merged CSV byte-exactly line by line (a missing final newline is tolerated) and the stderr summary"""
import sys

exp_csv, got_csv, exp_msg, got_err, label = sys.argv[1:6]


def lines(p):
    s = open(p, "rb").read().decode("utf-8", "replace")
    if s.endswith("\n"):
        s = s[:-1]
    return s.split("\n") if s else []


e, g = lines(exp_csv), lines(got_csv)
if e != g:
    print("FAIL: merged CSV differs for %s (%d lines, expected %d)" % (label, len(g), len(e)))
    shown = 0
    for i in range(max(len(e), len(g))):
        a = e[i] if i < len(e) else "<none>"
        b = g[i] if i < len(g) else "<none>"
        if a != b and shown < 4:
            print("  line %d: expected %r\n  line %d: got      %r" % (i + 1, a, i + 1, b))
            shown += 1
    sys.exit(1)
msg = open(exp_msg).read().strip()
err = [l.strip() for l in open(got_err, "rb").read().decode("utf-8", "replace").splitlines() if l.strip()]
if not err or err[-1] != msg:
    print("FAIL: stderr for %s should end with %r, got %r" % (label, msg, err[-3:]))
    sys.exit(1)
