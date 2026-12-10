"""compare data/products.jsonl with the expected records (parsed, types checked strictly: 1 is not true)"""
import json
import sys


def canon(v):
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    if isinstance(v, list):
        return ("list", [canon(x) for x in v])
    if isinstance(v, dict):
        return ("obj", sorted((k, canon(x)) for k, x in v.items()))
    return (type(v).__name__, v)


exp = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
got = []
for i, l in enumerate(open(sys.argv[2], encoding="utf-8")):
    if not l.strip():
        continue
    try:
        got.append(json.loads(l))
    except ValueError as e:
        print("FAIL: line %d is not a JSON object: %r (%s)" % (i + 1, l[:200], e))
        sys.exit(1)
if len(got) != len(exp):
    print("FAIL: expected %d records, got %d" % (len(exp), len(got)))
    sys.exit(1)
for i, (e, g) in enumerate(zip(exp, got)):
    if canon(e) != canon(g):
        print("FAIL: record %d differs\n  expected %s\n  got      %s" % (i + 1, json.dumps(e), json.dumps(g)))
        sys.exit(1)
for r in got:
    if not isinstance(r["stock"], int) or isinstance(r["stock"], bool):
        print("FAIL: stock must be an integer: %r" % r)
        sys.exit(1)
