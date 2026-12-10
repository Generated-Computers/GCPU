#!/bin/bash
# hidden grader: textkit/formatting.py split into a package (tables/numbers/durations/_text) with a compatible
# textkit.formatting, python -m demo kept, package modules importing from the submodules, docs updated
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
test ! -e textkit/formatting.py || fail "textkit/formatting.py still exists"
for f in __init__ _text tables numbers durations; do
    test -f textkit/formatting/$f.py || fail "textkit/formatting/$f.py missing"
done
bad=$(grep -nE '^\s*(from\s+(textkit\.formatting|\.formatting)\s+import|import\s+textkit\.formatting\s*(as\s+\w+\s*)?$|from\s+(textkit|\.)\s+import\s+.*\bformatting\b)' textkit/*.py \
      | grep -vE ':\s*from\s+(textkit\.formatting|\.formatting)\s+import\s+\(?\s*(tables|numbers|durations|_text)(\s+as\s+\w+)?(\s*,\s*(tables|numbers|durations|_text)(\s+as\s+\w+)?)*\s*\)?\s*$' || true)
[ -z "$bad" ] || fail "these modules still import from textkit.formatting itself instead of its submodules: $bad"
for m in tables numbers durations; do
    grep -qE "formatting(\.|/)$m" docs/formatting.md || fail "docs/formatting.md does not say what lives in textkit.formatting.$m"
done
python3 -m unittest discover -s tests -q || fail "the repo's tests fail"
python3 -m unittest discover -s __grade__ -q || fail "hidden tests fail"
echo ok
