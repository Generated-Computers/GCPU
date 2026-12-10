#!/bin/bash
# hidden grader: monthly_report / region_totals list every customer/region, count last-day orders, skip cancelled
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
out=$(python3 -m unittest discover -s tests -q 2>&1) || { echo "$out" | tail -30; fail "visible tests fail"; }
out=$(python3 -m unittest discover -s __grade__ -q 2>&1) || { echo "$out" | tail -40; fail "hidden report tests fail"; }
echo ok
