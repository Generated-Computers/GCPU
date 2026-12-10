#!/bin/bash
# hidden grader: false_rejects.txt must list exactly the rows validator.py rejects but SPEC.md accepts; inputs unchanged
cd /workspace
G=/workspace/__grade__
[ -f false_rejects.txt ] || { echo "FAIL: false_rejects.txt missing"; exit 1; }
cmp -s validator.py $G/validator.orig.py || { echo "FAIL: validator.py was modified"; exit 1; }
cmp -s SPEC.md $G/SPEC.orig.md || { echo "FAIL: SPEC.md was modified"; exit 1; }
cmp -s data/signups.csv $G/signups.orig.csv || { echo "FAIL: data/signups.csv was modified"; exit 1; }
python3 - <<'PY' || exit 1
import sys
exp = [l.strip() for l in open("__grade__/expected.txt") if l.strip()]
got = [l.strip() for l in open("false_rejects.txt", encoding="utf-8-sig", errors="replace") if l.strip()]
if got != exp:
    miss = sorted(set(exp) - set(got), key=int)
    extra = sorted(set(got) - set(exp))
    print("FAIL: false_rejects.txt has %d ids, expected %d; missing %s, extra %s%s" % (
        len(got), len(exp), miss, extra, "" if miss or extra else " (wrong order or duplicates)"))
    sys.exit(1)
PY
echo PASS
