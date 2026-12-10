#!/bin/bash
# hidden grader: converted files/docs, every module honours a JSON settings file (+defaults), visible suite
cd /workspace
G=/workspace/__grade__
python3 $G/check_files.py || exit 1
python3 -m unittest discover -s $G -p 'test_hidden*.py' -q >/tmp/h.txt 2>&1 || { tail -40 /tmp/h.txt; echo "FAIL: hidden migration tests"; exit 1; }
python3 -m unittest discover -s tests -q >/tmp/v.txt 2>&1 || { tail -30 /tmp/v.txt; echo "FAIL: visible test suite"; exit 1; }
n=$(grep -o '^Ran [0-9]*' /tmp/v.txt | grep -o '[0-9]*')
[ "${n:-0}" -ge 20 ] || { echo "FAIL: only ${n:-0} visible tests left (the suite has 27)"; exit 1; }
echo PASS
