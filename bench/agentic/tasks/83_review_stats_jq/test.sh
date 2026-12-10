#!/bin/bash
# hidden grader: reports/review_stats.json must match; scripts/review_stats.sh must also handle another export
cd /workspace
G=/workspace/__grade__
[ -f reports/review_stats.json ] || { echo "FAIL: reports/review_stats.json missing"; exit 1; }
python3 $G/check_json.py $G/expected_visible.json reports/review_stats.json "reports/review_stats.json" || exit 1
[ -f scripts/review_stats.sh ] || { echo "FAIL: scripts/review_stats.sh missing"; exit 1; }
bash scripts/review_stats.sh < data/prs.json > /tmp/s1.json 2>/tmp/e1 || { echo "FAIL: review_stats.sh exited non-zero on data/prs.json"; head -c 1500 /tmp/e1; exit 1; }
python3 $G/check_json.py $G/expected_visible.json /tmp/s1.json "review_stats.sh output for data/prs.json" || exit 1
bash scripts/review_stats.sh < $G/prs2.json > /tmp/s2.json 2>/tmp/e2 || { echo "FAIL: review_stats.sh exited non-zero on another export"; head -c 1500 /tmp/e2; exit 1; }
python3 $G/check_json.py $G/expected_hidden.json /tmp/s2.json "review_stats.sh output for another export" || exit 1
echo PASS
