#!/bin/bash
# hidden grader: compare the reorder report (parsed as CSV) with the expected rows
cd /workspace
G=/workspace/__grade__
[ -f reports/reorder.csv ] || { echo "FAIL: reports/reorder.csv missing"; exit 1; }
python3 $G/check_csv.py $G/expected.csv reports/reorder.csv || exit 1
echo PASS
