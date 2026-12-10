"""compare settings.json with the expected document: values (type-strict) and key order"""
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
        return ("obj", [(k, canon(x)) for k, x in v.items()])   # ordered: key order matters
    return (type(v).__name__, v)


def diff(e, g, path="$"):
    if isinstance(e, dict) and isinstance(g, dict):
        if list(e) != list(g):
            return "%s: keys %s, expected %s" % (path, list(g), list(e))
        for k in e:
            d = diff(e[k], g[k], path + "." + k)
            if d:
                return d
        return None
    if isinstance(e, list) and isinstance(g, list) and len(e) == len(g):
        for i, (x, y) in enumerate(zip(e, g)):
            d = diff(x, y, "%s[%d]" % (path, i))
            if d:
                return d
        return None
    if canon(e) != canon(g):
        return "%s: got %s, expected %s" % (path, json.dumps(g), json.dumps(e))
    return None


exp = json.load(open(sys.argv[1]))
try:
    got = json.load(open(sys.argv[2], encoding="utf-8-sig"))
except Exception as ex:  # noqa
    print("FAIL: settings.json is not valid JSON: %s" % ex)
    sys.exit(1)
d = diff(exp, got)
if d:
    print("FAIL: settings.json " + d)
    sys.exit(1)
