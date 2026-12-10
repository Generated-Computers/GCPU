#!/bin/bash
# hidden grader: the agent's tests/test_slug.py must pass on the pristine textkit and fail on each mutant
cd /workspace
G=/workspace/__grade__
export PYTHONDONTWRITEBYTECODE=1
rm -rf textkit/__pycache__ tests/__pycache__
[ -f tests/test_slug.py ] || { echo "FAIL: tests/test_slug.py missing"; exit 1; }
cp $G/orig/textkit/*.py textkit/
out=$(timeout 10 python3 -m unittest discover -s tests -p 'test_slug*.py' 2>&1)
rc=$?
if [ $rc -ne 0 ]; then echo "FAIL: tests/test_slug.py fails on the correct code"; echo "$out" | tail -25; exit 1; fi
n=$(echo "$out" | sed -n 's/^Ran \([0-9]*\) tests\{0,1\} in.*/\1/p')
[ "${n:-0}" -ge 3 ] || { echo "FAIL: only ${n:-0} tests ran"; exit 1; }
timeout 10 python3 -m unittest discover -s tests -q >/dev/null 2>&1 || { echo "FAIL: the test suite fails on the correct code"; exit 1; }
for m in $G/mutants/*.py; do
    cp "$m" textkit/slug.py
    if timeout 10 python3 -m unittest discover -s tests -p 'test_slug*.py' >/dev/null 2>&1; then
        echo "FAIL: mutant $(basename "$m" .py) survived (your tests pass on a broken slug.py)"
        cp $G/orig/textkit/slug.py textkit/slug.py
        exit 1
    fi
done
cp $G/orig/textkit/slug.py textkit/slug.py
echo "PASS: $n tests, all mutants killed"
