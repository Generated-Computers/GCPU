#!/bin/bash
# hidden grader: run the fixed collect.sh on data/incoming and on another export tree (paths with spaces, & and ')
cd /workspace
G=/workspace/__grade__
[ -f scripts/collect.sh ] || { echo "FAIL: scripts/collect.sh missing"; exit 1; }
bash scripts/collect.sh data/incoming /tmp/merged1.csv > /tmp/so1 2> /tmp/se1
rc=$?
[ $rc -eq 0 ] || { echo "FAIL: exit status $rc on data/incoming"; head -c 1500 /tmp/se1; exit 1; }
[ -f /tmp/merged1.csv ] || { echo "FAIL: OUT_FILE not written"; exit 1; }
python3 $G/check_out.py $G/expected_visible.csv /tmp/merged1.csv $G/expected_visible_msg.txt /tmp/se1 "data/incoming" || exit 1
SRC="/tmp/pos drop/store's exports & more"
mkdir -p "$SRC" "/tmp/out dir" && cp -r $G/src2/. "$SRC/"
bash scripts/collect.sh "$SRC" "/tmp/out dir/all sales.csv" > /tmp/so2 2> /tmp/se2
rc=$?
[ $rc -eq 0 ] || { echo "FAIL: exit status $rc on another export tree"; head -c 1500 /tmp/se2; exit 1; }
[ -f "/tmp/out dir/all sales.csv" ] || { echo "FAIL: OUT_FILE with a space in its path not written"; exit 1; }
python3 $G/check_out.py $G/expected_hidden.csv "/tmp/out dir/all sales.csv" $G/expected_hidden_msg.txt /tmp/se2 "another export tree" || exit 1
echo PASS
