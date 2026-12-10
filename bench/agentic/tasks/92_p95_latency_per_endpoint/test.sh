#!/bin/bash
# hidden grader: latency.json must have exactly the expected endpoints with exact counts and nearest-rank p95 values
cd /workspace
G=/workspace/__grade__
[ -f latency.json ] || { echo "FAIL: latency.json missing"; exit 1; }
for f in api-1.log api-2.log api-3.log; do
  cmp -s logs/$f $G/orig/$f || { echo "FAIL: logs/$f was modified"; exit 1; }
done
python3 - <<'PY' || exit 1
import json, sys
exp = json.load(open("__grade__/expected.json"))
try:
    got = json.load(open("latency.json", encoding="utf-8-sig"))
except Exception as e:
    print("FAIL: latency.json is not valid JSON: %s" % e)
    sys.exit(1)
if not isinstance(got, dict):
    print("FAIL: latency.json must be an object")
    sys.exit(1)
got = {k.strip() if isinstance(k, str) else k: v for k, v in got.items()}
bad = []
miss = sorted(set(exp) - set(got))
extra = sorted(set(got) - set(exp))
if miss:
    bad.append("missing endpoints %s" % miss)
if extra:
    bad.append("unexpected endpoints %s" % extra)
def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None
for k in sorted(set(exp) & set(got)):
    g = got[k]
    if not isinstance(g, dict):
        bad.append("%s: value is not an object" % k)
        continue
    for f in ("count", "p95_ms"):
        if num(g.get(f)) is None or num(g.get(f)) != exp[k][f]:
            bad.append("%s: %s is %r, expected %r" % (k, f, g.get(f), exp[k][f]))
if bad:
    print("FAIL: " + "\n  ".join(bad))
    sys.exit(1)
PY
echo PASS
