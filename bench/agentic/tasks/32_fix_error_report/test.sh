#!/bin/bash
# hidden grader: run the fixed script on logs/ (default arg) and on another log directory whose path contains a space
cd /workspace
G=/workspace/__grade__
[ -f scripts/error_report.sh ] || { echo "FAIL: scripts/error_report.sh missing"; exit 1; }
bash scripts/error_report.sh > /tmp/out1 2>/tmp/err1 || { echo "FAIL: non-zero exit on logs/"; cat /tmp/out1 /tmp/err1; exit 1; }
python3 $G/cmp.py $G/expected_visible.txt /tmp/out1 "logs/" || exit 1
mkdir -p "/tmp/archived logs" && cp -r $G/logs2/. "/tmp/archived logs/"
bash scripts/error_report.sh "/tmp/archived logs" > /tmp/out2 2>/tmp/err2 || { echo "FAIL: non-zero exit on another log dir"; cat /tmp/out2 /tmp/err2; exit 1; }
python3 $G/cmp.py $G/expected_hidden.txt /tmp/out2 "another log dir" || exit 1
echo PASS
