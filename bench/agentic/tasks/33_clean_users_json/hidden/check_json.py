"""compare a produced JSON file with the expected one (parsed, so formatting and key order do not matter)"""
import json
import sys

exp = json.load(open(sys.argv[1]))
try:
    got = json.load(open(sys.argv[2], encoding="utf-8"))
except Exception as e:  # noqa
    print("FAIL: %s is not valid JSON (%s): %s" % (sys.argv[3], e, open(sys.argv[2], errors="replace").read()[:300]))
    sys.exit(1)
if got != exp:
    print("FAIL: %s differs from the expected result" % sys.argv[3])
    if not isinstance(got, list):
        print("  not a JSON array")
    else:
        print("  expected %d records, got %d" % (len(exp), len(got)))
        for i, (e, g) in enumerate(zip(exp, got)):
            if e != g:
                print("  first difference at index %d:\n   expected %s\n   got      %s" % (i, json.dumps(e), json.dumps(g)))
                break
    sys.exit(1)
