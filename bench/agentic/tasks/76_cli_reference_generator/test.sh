#!/bin/bash
# hidden grader: scripts/gen_cli_ref.py regenerates README's CLI reference from argparse (exact format), --check works
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
test -f scripts/gen_cli_ref.py || fail "scripts/gen_cli_ref.py missing"
for f in $(cd __grade__/orig && find devtool -name '*.py'); do
    cmp -s "$f" "__grade__/orig/$f" || fail "$f was modified"
done
out=$(python3 -m unittest discover -s tests -q 2>&1) || { echo "$out" | tail -20; fail "visible tests fail"; }
diff -u __grade__/README.expected.md README.md > /tmp/readme.diff || { head -60 /tmp/readme.diff; fail "README.md does not contain the expected regenerated reference"; }
out=$(python3 scripts/gen_cli_ref.py --check 2>&1); rc=$?
[ $rc -eq 0 ] || fail "--check exits $rc on an up-to-date README: $out"

# change some argparse definitions in a copy of the workspace; the generator must follow them
rm -rf /tmp/w && mkdir /tmp/w && cp -a . /tmp/w/ && rm -rf /tmp/w/__grade__
find /tmp/w -name __pycache__ -prune -exec rm -rf {} +
python3 __grade__/modify.py /tmp/w || exit 1
cd /tmp/w
out=$(python3 scripts/gen_cli_ref.py --check 2>&1); rc=$?
[ $rc -eq 1 ] || fail "--check exits $rc (want 1) after options changed"
echo "$out" | grep -qF "README.md CLI reference is out of date" || fail "--check does not print the out-of-date message: $out"
cmp -s README.md /workspace/__grade__/README.expected.md || fail "--check modified README.md"
out=$(python3 scripts/gen_cli_ref.py 2>&1) || fail "regenerating failed: $out"
diff -u /workspace/__grade__/README.modified.md README.md > /tmp/readme2.diff || { head -60 /tmp/readme2.diff; fail "regenerated README.md does not follow the changed options"; }
out=$(python3 scripts/gen_cli_ref.py --check 2>&1) || fail "--check fails right after regenerating: $out"
echo ok
