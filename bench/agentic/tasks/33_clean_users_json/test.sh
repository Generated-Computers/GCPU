#!/bin/bash
# hidden grader: data/clean.json must match; scripts/clean.sh must also clean a different export
cd /workspace
G=/workspace/__grade__
[ -f data/clean.json ] || { echo "FAIL: data/clean.json missing"; exit 1; }
python3 $G/check_json.py $G/expected_visible.json data/clean.json data/clean.json || exit 1
[ -f scripts/clean.sh ] || { echo "FAIL: scripts/clean.sh missing"; exit 1; }
bash scripts/clean.sh < $G/raw2.json > /tmp/clean2.json 2>/tmp/err2 || { echo "FAIL: clean.sh exited non-zero"; cat /tmp/err2; exit 1; }
python3 $G/check_json.py $G/expected_hidden.json /tmp/clean2.json "clean.sh output for another export" || exit 1
echo PASS
