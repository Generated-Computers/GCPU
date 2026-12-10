#!/bin/bash
# hidden grader: migrations upgrade v1/v2 snapshots without data loss, are idempotent and atomic, FKs on afterwards
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
for f in fixtures/shop_v1.sql fixtures/shop_v2.sql; do
    [ -f "$f" ] || fail "$f is missing"
done
python3 -m unittest discover -s tests -q 2>&1 | tail -n 20 | tee /tmp/visible.log
grep -q '^OK' /tmp/visible.log || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -n 40 | tee /tmp/hidden.log
grep -q '^OK' /tmp/hidden.log || fail "hidden tests fail"
echo ok
