"""compare two text files line by line (tolerates a missing/extra trailing newline, CRLF and trailing blanks)"""
import sys


def norm(p):
    s = open(p, encoding="utf-8", errors="replace").read().replace("\r\n", "\n")
    return [l.rstrip() for l in s.rstrip("\n").split("\n")]


e, a = norm(sys.argv[1]), norm(sys.argv[2])
if e != a:
    print("FAIL: output mismatch for %s" % sys.argv[3] if len(sys.argv) > 3 else "FAIL: output mismatch")
    print("--- expected\n" + "\n".join(e) + "\n--- got\n" + "\n".join(a))
    sys.exit(1)
