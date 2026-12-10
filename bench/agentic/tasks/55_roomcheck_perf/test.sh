#!/bin/bash
# hidden grader: visible tests; same behaviour as the original on random small inputs;
# 100000 generated bookings must be checked within 10 s (reference: ~0.4 s, original: minutes) with identical output
cd /workspace
G=/workspace/__grade__
python3 -m unittest discover -s tests -q || { echo "FAIL: visible tests"; exit 1; }
python3 -m unittest discover -s $G -q || { echo "FAIL: hidden equivalence tests"; exit 1; }
python3 $G/gen_bookings.py 100000 --seed 11 --rooms 12 > $G/big.csv || { echo "FAIL: generator"; exit 1; }
t0=$(date +%s%N)
timeout 10 python3 -m roomcheck $G/big.csv > $G/big.out
rc=$?
t1=$(date +%s%N)
echo "big input: exit $rc in $(( (t1 - t0) / 1000000 )) ms"
[ $rc -ne 124 ] || { echo "FAIL: roomcheck on 100000 bookings did not finish within 10 s"; exit 1; }
[ $rc -eq 2 ] || { echo "FAIL: exit code $rc on the big input (expected 2)"; exit 1; }
got=$(sha256sum < $G/big.out | cut -d' ' -f1)
[ "$got" = "$(cat $G/expected_big.sha256)" ] || { echo "FAIL: report for the big input differs from the original"; exit 1; }
echo PASS
