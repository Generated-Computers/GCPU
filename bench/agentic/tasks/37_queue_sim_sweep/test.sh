#!/bin/bash
# hidden grader: the worst seed (1..20) of peak with 5 agents is 4 with mean_wait=5.1881; inputs must be unchanged
cd /workspace
G=/workspace/__grade__
[ -f ANSWER.txt ] || { echo "FAIL: ANSWER.txt missing"; exit 1; }
cmp -s sim.py $G/sim.orig.py || { echo "FAIL: sim.py was modified"; exit 1; }
python3 - <<'PY' || exit 1
import json, sys
if json.load(open("conf.json")) != json.load(open("__grade__/conf.orig.json")):
    print("FAIL: conf.json was modified"); sys.exit(1)
PY
python3 $G/check_answer.py || exit 1
echo PASS
