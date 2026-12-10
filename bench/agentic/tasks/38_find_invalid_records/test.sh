#!/bin/bash
# hidden grader: bad_ids.txt must list exactly the ids validate() rejects, numerically sorted; inputs unchanged
cd /workspace
G=/workspace/__grade__
[ -f bad_ids.txt ] || { echo "FAIL: bad_ids.txt missing"; exit 1; }
cmp -s validate.py $G/validate.orig.py || { echo "FAIL: validate.py was modified"; exit 1; }
cmp -s data/records.jsonl $G/records.orig.jsonl || { echo "FAIL: data/records.jsonl was modified"; exit 1; }
python3 - <<'PY' || exit 1
import sys
exp = [l.strip() for l in open("__grade__/expected_bad_ids.txt") if l.strip()]
got = [l.strip() for l in open("bad_ids.txt", encoding="utf-8", errors="replace") if l.strip()]
if got != exp:
    miss = sorted(set(exp) - set(got), key=int)
    extra = sorted(set(got) - set(exp))
    print("FAIL: bad_ids.txt differs (%d lines, expected %d); missing %s extra %s%s" % (
        len(got), len(exp), miss[:10], extra[:10], "" if miss or extra else " (order)"))
    sys.exit(1)
PY
echo PASS
