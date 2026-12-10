#!/bin/bash
# hidden grader: build.ini must be byte-identical to the expected fix; the other repo files must be unchanged
cd /workspace
G=/workspace/__grade__
[ -f build.ini ] || { echo "FAIL: build.ini missing"; exit 1; }
python3 - <<'PY' || exit 1
import hashlib, json, sys
bad = []
for p, h in sorted(json.load(open("__grade__/manifest.json")).items()):
    try:
        if hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
            bad.append("%s was changed" % p)
    except OSError:
        bad.append("%s is missing (files must not be renamed or moved)" % p)
got = open("build.ini", "rb").read()
exp = open("__grade__/expected_build.ini", "rb").read()
if got != exp:
    if got.count(b"\r\n") != exp.count(b"\r\n") or got.count(b"\n") != exp.count(b"\n"):
        bad.append("build.ini line endings changed (must stay CRLF everywhere)")
    gl = got.replace(b"\r\n", b"\n").split(b"\n")
    el = exp.replace(b"\r\n", b"\n").split(b"\n")
    for i, (g, e) in enumerate(zip(gl, el)):
        if g != e:
            bad.append("build.ini line %d is %r, expected %r" % (i + 1, g.decode("utf-8", "replace"), e.decode()))
    if len(gl) != len(el):
        bad.append("build.ini has %d lines, expected %d" % (len(gl), len(el)))
    if len(bad) == 0:
        bad.append("build.ini differs from the expected bytes (BOM or encoding?)")
if bad:
    print("FAIL: " + "\n  ".join(bad[:15]))
    sys.exit(1)
PY
bash ci/check_paths.sh > /tmp/ci.out 2>&1 || { echo "FAIL: ci/check_paths.sh still fails"; cat /tmp/ci.out; exit 1; }
echo PASS
