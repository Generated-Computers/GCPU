#!/bin/bash
# hidden grader: every original file must have exactly the expected bytes (sha256)
cd /workspace
python3 - <<'PY' || exit 1
import hashlib, json, sys
exp = json.load(open("__grade__/expected_sha256.json"))
bad = []
for p, h in sorted(exp.items()):
    try:
        b = open(p, "rb").read()
    except OSError:
        bad.append("%s is missing" % p)
        continue
    if hashlib.sha256(b).hexdigest() != h:
        what = []
        if b"\x00" in b:
            what.append("binary file was modified")
        else:
            crlf = b.count(b"\r\n")
            lf = b.count(b"\n") - crlf
            what.append("%d CRLF / %d LF line endings" % (crlf, lf))
            if b.startswith(b"\xef\xbb\xbf"):
                what.append("has a BOM")
            what.append("ends with newline" if b.endswith(b"\n") else "no final newline")
        bad.append("%s has wrong bytes (%s)" % (p, ", ".join(what)))
if bad:
    print("FAIL: " + "\n  ".join(bad))
    sys.exit(1)
PY
echo PASS
