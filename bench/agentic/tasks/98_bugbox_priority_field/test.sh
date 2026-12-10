#!/bin/bash
# hidden grader: CLI behaviour of the priority field on a database with old records, visible suite, README docs
cd /workspace
G=/workspace/__grade__
python3 -m unittest discover -s $G -p 'test_hidden*.py' -q > /tmp/hid.out 2>&1 || { tail -40 /tmp/hid.out; echo "FAIL: hidden priority tests"; exit 1; }
python3 -m unittest discover -s tests -q > /tmp/vis.out 2>&1 || { tail -30 /tmp/vis.out; echo "FAIL: visible test suite"; exit 1; }
python3 $G/check_readme.py || exit 1
echo PASS
