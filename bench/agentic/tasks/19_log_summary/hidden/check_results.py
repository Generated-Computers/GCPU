"""usage: check_results.py EXPECTED FILE... ; each FILE must equal EXPECTED up to trailing whitespace/blank lines."""
import sys


def norm(text):
    return "\n".join(line.rstrip() for line in text.strip("\n").splitlines()).strip()


want = norm(open(sys.argv[1]).read())
ok = True
for path in sys.argv[2:]:
    got = norm(open(path).read())
    if got != want:
        ok = False
        print("MISMATCH in %s:\n--- got\n%s\n--- expected\n%s" % (path, got, want))
sys.exit(0 if ok else 1)
