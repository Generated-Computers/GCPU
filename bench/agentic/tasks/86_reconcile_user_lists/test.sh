#!/bin/bash
# hidden grader: run scripts/reconcile.sh on the visible exports, then on another pair whose paths contain spaces
cd /workspace
G=/workspace/__grade__
[ -f scripts/reconcile.sh ] || { echo "FAIL: scripts/reconcile.sh missing"; exit 1; }
bash scripts/reconcile.sh exports/hr.csv exports/app_users.txt > /tmp/out1 2>/tmp/err1 || { echo "FAIL: non-zero exit on exports/"; cat /tmp/err1; exit 1; }
python3 $G/cmp.py $G/expected_visible.txt /tmp/out1 "exports/hr.csv + exports/app_users.txt" || exit 1
mkdir -p "/tmp/march exports"
cp $G/hr2.csv "/tmp/march exports/hr export.csv"
cp $G/app2.txt "/tmp/march exports/app users.txt"
bash scripts/reconcile.sh "/tmp/march exports/hr export.csv" "/tmp/march exports/app users.txt" > /tmp/out2 2>/tmp/err2 || { echo "FAIL: non-zero exit on another pair of exports"; cat /tmp/err2; exit 1; }
python3 $G/cmp.py $G/expected_hidden.txt /tmp/out2 "another pair of exports" || exit 1
echo PASS
