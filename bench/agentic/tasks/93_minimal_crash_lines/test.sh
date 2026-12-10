#!/bin/bash
# hidden grader: answer.json must name exactly the unique smallest crashing line set and the exception line; inputs unchanged
cd /workspace
G=/workspace/__grade__
[ -f answer.json ] || { echo "FAIL: answer.json missing"; exit 1; }
cmp -s render.py $G/render.orig.py || { echo "FAIL: render.py was modified"; exit 1; }
cmp -s templates/report.tpl $G/report.orig.tpl || { echo "FAIL: templates/report.tpl was modified"; exit 1; }
cmp -s data.json $G/data.orig.json || { echo "FAIL: data.json was modified"; exit 1; }
python3 - <<'PY' || exit 1
import json, sys
exp = json.load(open("__grade__/expected.json"))
try:
    got = json.load(open("answer.json", encoding="utf-8-sig"))
except Exception as e:
    print("FAIL: answer.json is not valid JSON: %s" % e)
    sys.exit(1)
if not isinstance(got, dict):
    print("FAIL: answer.json must be an object")
    sys.exit(1)
bad = []
lines = got.get("lines")
if not isinstance(lines, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in lines):
    bad.append("lines must be a list of integers, got %r" % (lines,))
elif lines != exp["lines"]:
    if sorted(set(lines)) == exp["lines"]:
        bad.append("lines not in ascending order / duplicated: %r" % (lines,))
    else:
        bad.append("lines is %r (%d lines)" % (lines, len(lines)))
err = got.get("error")
if not isinstance(err, str) or err.strip() != exp["error"]:
    bad.append("error is %r" % (err,))
if bad:
    print("FAIL: " + "; ".join(bad))
    sys.exit(1)
PY
echo PASS
