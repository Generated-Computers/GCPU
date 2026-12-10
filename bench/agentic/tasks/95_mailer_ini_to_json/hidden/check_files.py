"""config.json and the test fixture converted with the right types, no INI left, docs show the JSON config."""
import json
import os
import re
import sys

bad = []


def same(e, g):
    if isinstance(e, bool) or isinstance(g, bool):
        return type(e) is type(g) and e == g
    if isinstance(e, float):
        return isinstance(g, (int, float)) and g == e
    if isinstance(e, int):
        return type(g) is int and g == e
    if isinstance(e, dict):
        return isinstance(g, dict) and set(e) == set(g) and all(same(e[k], g[k]) for k in e)
    if isinstance(e, list):
        return isinstance(g, list) and len(e) == len(g) and all(same(a, b) for a, b in zip(e, g))
    return type(e) is type(g) and e == g


def diff(e, g, path=""):
    if isinstance(e, dict) and isinstance(g, dict):
        out = ["%s.%s missing" % (path, k) for k in e if k not in g] + \
              ["%s.%s unexpected" % (path, k) for k in g if k not in e]
        for k in e:
            if k in g:
                out += diff(e[k], g[k], "%s.%s" % (path, k))
        return out
    return [] if same(e, g) else ["%s: expected %r, got %r" % (path or "value", e, g)]


def check_json_file(path, expected_path):
    exp = json.load(open(expected_path, encoding="utf-8"))
    if not os.path.isfile(path):
        bad.append("%s missing" % path)
        return
    try:
        got = json.load(open(path, encoding="utf-8"))
    except ValueError as e:
        bad.append("%s is not valid JSON: %s" % (path, e))
        return
    for d in diff(exp, got)[:8]:
        bad.append("%s: %s" % (path, d))


check_json_file("config.json", "__grade__/expected_config.json")
check_json_file("tests/fixtures/test_settings.json", "__grade__/expected_fixture.json")

for d, dirs, files in os.walk("."):
    dirs[:] = [x for x in dirs if x not in ("__grade__", ".git")]
    for f in files:
        if f.lower().endswith(".ini"):
            bad.append("INI file still present: %s" % os.path.join(d, f)[2:])
        if d.startswith("./mailer") and f.endswith(".py"):
            if "configparser" in open(os.path.join(d, f), encoding="utf-8", errors="replace").read():
                bad.append("%s still uses configparser" % os.path.join(d, f)[2:])

doc = open("docs/configuration.md", encoding="utf-8").read()
if "```ini" in doc:
    bad.append("docs/configuration.md still has an INI example")
if "config.json" not in doc:
    bad.append("docs/configuration.md does not mention config.json")
blocks = re.findall(r"```json[ \t]*\n(.*?)```", doc, re.S)
exp = json.load(open("__grade__/expected_config.json"))
ok = False
for b in blocks:
    try:
        ok = ok or same(exp, json.loads(b))
    except ValueError:
        pass
if not ok:
    bad.append("docs/configuration.md has no ```json block with the full config.json")
if "config.json" not in open("README.md", encoding="utf-8").read():
    bad.append("README.md does not mention config.json")

if bad:
    print("FAIL: " + "\n  ".join(bad))
    sys.exit(1)
