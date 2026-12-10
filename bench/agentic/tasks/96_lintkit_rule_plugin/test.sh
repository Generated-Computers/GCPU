#!/bin/bash
# hidden grader: LK006 behaviour (API + CLI), pristine convention checks, visible suite, TestLK006 present
cd /workspace
G=/workspace/__grade__
python3 -m unittest discover -s $G -p 'test_hidden*.py' -q >/tmp/h.txt 2>&1 || { tail -40 /tmp/h.txt; echo "FAIL: hidden LK006/convention tests"; exit 1; }
python3 -m unittest discover -s tests -q >/tmp/v.txt 2>&1 || { tail -30 /tmp/v.txt; echo "FAIL: visible test suite"; exit 1; }
python3 $G/check_rule_tests.py || exit 1
echo PASS
