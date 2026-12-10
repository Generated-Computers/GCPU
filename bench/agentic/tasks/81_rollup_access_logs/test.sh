#!/bin/bash
# hidden grader: run scripts/rollup.sh on logs/ (default) and on another rotated-log folder whose path has spaces
cd /workspace
G=/workspace/__grade__
[ -f scripts/rollup.sh ] || { echo "FAIL: scripts/rollup.sh missing"; exit 1; }
bash scripts/rollup.sh > /tmp/out1 2>/tmp/err1 || { echo "FAIL: non-zero exit on logs/"; head -c 1500 /tmp/err1; exit 1; }
python3 $G/cmp.py $G/expected_visible.txt /tmp/out1 "logs/ (default LOG_DIR)" || exit 1
D="/tmp/web 01/old logs"
mkdir -p "$D" && cp -r $G/logs2/. "$D/"
bash scripts/rollup.sh "$D" > /tmp/out2 2>/tmp/err2 || { echo "FAIL: non-zero exit on another log folder"; head -c 1500 /tmp/err2; exit 1; }
python3 $G/cmp.py $G/expected_hidden.txt /tmp/out2 "another log folder (path with spaces)" || exit 1
echo PASS
