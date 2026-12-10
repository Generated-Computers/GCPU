#!/bin/bash
# hidden grader: compare the hourly ERROR report with the expected one
cd /workspace
G=/workspace/__grade__
[ -f reports/errors_per_hour.tsv ] || { echo "FAIL: reports/errors_per_hour.tsv missing"; exit 1; }
python3 $G/cmp.py $G/expected.tsv reports/errors_per_hour.tsv "reports/errors_per_hour.tsv" || exit 1
echo PASS
