#!/bin/bash
# hidden grader: the six review comments (Decimal money end to end, non-mutating apply_discount, SQL parameters,
# OrderNotFound + CLI message on stderr, invoice file closed, shared format_money); visible tests pass
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
test -f orderdesk/errors.py || fail "orderdesk/errors.py missing"
test -f orderdesk/money.py || fail "orderdesk/money.py missing"
python3 -m unittest discover -s tests -q 2>&1 | tail -15; [ "${PIPESTATUS[0]}" = 0 ] || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -40; [ "${PIPESTATUS[0]}" = 0 ] || fail "hidden tests fail"
echo ok
