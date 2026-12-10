#!/bin/bash
# hidden grader: the agent's tests/test_bucket.py must pass on the pristine throttle and fail on each mutant
cd /workspace
G=/workspace/__grade__
export PYTHONDONTWRITEBYTECODE=1
rm -rf throttle/__pycache__ tests/__pycache__
[ -f tests/test_bucket.py ] || { echo "FAIL: tests/test_bucket.py missing"; exit 1; }
cp $G/orig/throttle/*.py throttle/
out=$(timeout 10 python3 -m unittest discover -s tests -p 'test_bucket*.py' 2>&1)
rc=$?
if [ $rc -ne 0 ]; then echo "FAIL: tests/test_bucket.py fails on the correct code"; echo "$out" | tail -25; exit 1; fi
n=$(echo "$out" | sed -n 's/^Ran \([0-9]*\) tests\{0,1\} in.*/\1/p')
[ "${n:-0}" -ge 3 ] || { echo "FAIL: only ${n:-0} tests ran"; exit 1; }
timeout 10 python3 -m unittest discover -s tests -q >/dev/null 2>&1 || { echo "FAIL: the test suite fails on the correct code"; exit 1; }
for m in $G/mutants/*.py; do
    cp "$m" throttle/bucket.py
    if timeout 10 python3 -m unittest discover -s tests -p 'test_bucket*.py' >/dev/null 2>&1; then
        echo "FAIL: mutant $(basename "$m" .py) survived (your tests pass on a broken bucket.py)"
        cp $G/orig/throttle/bucket.py throttle/bucket.py
        exit 1
    fi
done
cp $G/orig/throttle/bucket.py throttle/bucket.py
echo "PASS: $n tests, all mutants killed"
