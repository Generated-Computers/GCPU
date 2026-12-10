#!/bin/bash
# hidden grader: run scripts/summarize.sh on the visible data, then on a different dataset swapped into data/
cd /workspace
G=/workspace/__grade__
[ -f scripts/summarize.sh ] || { echo "FAIL: scripts/summarize.sh missing"; exit 1; }
bash scripts/summarize.sh > /tmp/out1 2>/tmp/err1 || { echo "FAIL: non-zero exit on the visible data"; cat /tmp/err1; exit 1; }
python3 $G/cmp.py $G/expected_visible.txt /tmp/out1 "visible data" || exit 1
mv data $G/data.orig && cp -r $G/data2 data
bash scripts/summarize.sh > /tmp/out2 2>/tmp/err2
rc=$?
rm -rf data && mv $G/data.orig data
[ $rc -eq 0 ] || { echo "FAIL: non-zero exit on another dataset"; cat /tmp/err2; exit 1; }
python3 $G/cmp.py $G/expected_hidden.txt /tmp/out2 "another dataset" || exit 1
echo PASS
