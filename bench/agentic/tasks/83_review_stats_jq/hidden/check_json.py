"""compare a JSON stats array with the expected one (exact keys, values and order)"""
import json
import sys

exp = json.load(open(sys.argv[1]))
label = sys.argv[3]
try:
    got = json.load(open(sys.argv[2], encoding="utf-8"))
except Exception as e:  # noqa
    print("FAIL: %s is not valid JSON: %s" % (label, e))
    sys.exit(1)
if got == exp:
    sys.exit(0)
print("FAIL: %s differs from the expected stats" % label)
if not isinstance(got, list):
    print("  expected a JSON array, got %s" % type(got).__name__)
    sys.exit(1)
ge = {(g.get("reviewer") if isinstance(g, dict) else repr(g)): g for g in got}
for e in exp:
    g = ge.get(e["reviewer"])
    if g is None:
        print("  missing reviewer %r" % e["reviewer"])
    elif g != e:
        print("  %s: expected %s\n  %s  got      %s" % (e["reviewer"], json.dumps(e, sort_keys=True), " " * len(e["reviewer"]),
                                                    json.dumps(g, sort_keys=True)))
extra = set(ge) - {e["reviewer"] for e in exp}
if extra:
    print("  unexpected reviewers: %s" % sorted(map(str, extra)))
if not extra and all(ge.get(e["reviewer"]) == e for e in exp):
    print("  same entries, wrong order: %s" % [g.get("reviewer") for g in got if isinstance(g, dict)])
sys.exit(1)
