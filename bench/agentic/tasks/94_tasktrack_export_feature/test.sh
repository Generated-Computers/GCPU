#!/bin/bash
# hidden grader: export behaviour (subprocess + in-process), original tests, visible suite, CONTRIBUTING checklist
cd /workspace
G=/workspace/__grade__
python3 -m unittest discover -s $G -p 'test_hidden*.py' -q 2>&1 | tail -30
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAIL: hidden export tests"; exit 1; }
python3 -m unittest discover -s $G/orig_tests -q >/tmp/orig.txt 2>&1 || { tail -30 /tmp/orig.txt; echo "FAIL: original tests"; exit 1; }
python3 -m unittest discover -s tests -q >/tmp/vis.txt 2>&1 || { tail -30 /tmp/vis.txt; echo "FAIL: visible test suite"; exit 1; }
python3 $G/check_structure.py || exit 1
echo PASS
