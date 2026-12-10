#!/bin/bash
# hidden grader: parse_duration returns timedelta, format_duration takes timedelta, every caller keeps its behaviour
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
python3 -c "import jobctl" || fail "jobctl does not import"
python3 -m unittest discover -s tests -q 2>&1 | tail -n 20 | tee /tmp/visible.log
grep -q '^OK' /tmp/visible.log || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -n 40 | tee /tmp/hidden.log
grep -q '^OK' /tmp/hidden.log || fail "hidden tests fail"
echo ok
