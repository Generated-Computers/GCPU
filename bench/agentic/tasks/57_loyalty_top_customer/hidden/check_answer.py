import sys

try:
    lines = [l.strip() for l in open("ANSWER.txt", encoding="utf-8", errors="replace").read().strip().splitlines()]
except OSError:
    print("FAIL: ANSWER.txt missing")
    sys.exit(1)
want = [["top:", "C010", "2917"], ["gold:", "5"]]
got = [l.split() for l in lines if l]
if got != want:
    print("FAIL: ANSWER.txt is %r" % "\n".join(lines)[:300])
    sys.exit(1)
