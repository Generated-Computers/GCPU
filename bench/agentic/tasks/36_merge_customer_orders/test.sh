#!/bin/bash
# hidden grader: compare the merged report (parsed as CSV) with the expected rows
cd /workspace
G=/workspace/__grade__
[ -f reports/customer_totals.csv ] || { echo "FAIL: reports/customer_totals.csv missing"; exit 1; }
python3 $G/check_csv.py $G/expected.csv reports/customer_totals.csv || exit 1
echo PASS
