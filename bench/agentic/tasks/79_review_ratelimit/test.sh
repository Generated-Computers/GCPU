#!/bin/bash
# hidden grader: the five review comments (monotonic/injectable clock, argument validation, rate units with errors
# naming the input, no mutable default / caller list untouched, logging instead of print); visible tests pass
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
python3 -m unittest discover -s tests -q 2>&1 | tail -15; [ "${PIPESTATUS[0]}" = 0 ] || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -40; [ "${PIPESTATUS[0]}" = 0 ] || fail "hidden tests fail"
echo ok
