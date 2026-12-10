#!/bin/bash
# hidden grader: callback-dict exporters converted to an Exporter class hierarchy with auto-registration, output unchanged
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
bad=$(grep -rnI --exclude-dir=__grade__ --exclude-dir=__pycache__ -e 'register_exporter' -e 'EXPORTERS' . || true)
[ -z "$bad" ] || fail "register_exporter / EXPORTERS still referenced: $bad"
python3 -m unittest discover -s tests -q 2>&1 | tail -n 20 | tee /tmp/visible.log
grep -q '^OK' /tmp/visible.log || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -n 40 | tee /tmp/hidden.log
grep -q '^OK' /tmp/hidden.log || fail "hidden tests fail"
echo ok
