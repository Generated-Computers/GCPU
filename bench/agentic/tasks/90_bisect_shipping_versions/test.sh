#!/bin/bash
# hidden grader: answer.json must name exactly the affected releases (release order); versions/ unchanged
cd /workspace
G=/workspace/__grade__
[ -f answer.json ] || { echo "FAIL: answer.json missing"; exit 1; }
sha256sum --quiet -c $G/versions.sha256 >/dev/null 2>&1 || { echo "FAIL: files under versions/ were modified"; exit 1; }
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
norm = lambda v: v.strip().lstrip("vV") if isinstance(v, str) else v
fb = norm(got.get("first_bad"))
bv = got.get("bad_versions")
bv = [norm(x) for x in bv] if isinstance(bv, list) else bv
bad = []
if fb != exp["first_bad"]:
    bad.append("first_bad is %r" % (got.get("first_bad"),))
if bv != exp["bad_versions"]:
    if isinstance(bv, list) and sorted(map(str, bv)) == sorted(exp["bad_versions"]):
        bad.append("bad_versions are not in release order: %r" % (bv,))
    else:
        bad.append("bad_versions is %r" % (bv,))
if bad:
    print("FAIL: " + "; ".join(bad))
    sys.exit(1)
PY
echo PASS
