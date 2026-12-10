import sys

txt = open("ANSWER.txt", encoding="utf-8", errors="replace").read().strip()
toks = txt.split()
want_seed, want_wait = 4, 5.1881
try:
    ok = len(toks) == 2 and int(toks[0]) == want_seed and abs(float(toks[1]) - want_wait) < 5e-5
except ValueError:
    ok = False
if not ok:
    print("FAIL: ANSWER.txt is %r" % txt[:200])
    sys.exit(1)
