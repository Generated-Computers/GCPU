#!/bin/bash
# hidden grader: fastats ctypes bindings: mean() fixed, quantile() exposed, histogram() implemented in C (fs_histogram)
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
make clean >/dev/null 2>&1
rm -f fastats/libfstats.so
make >/tmp/make.log 2>&1 || { cat /tmp/make.log; fail "make failed"; }
test -f fastats/libfstats.so || fail "make did not build fastats/libfstats.so"
grep -q 'fs_histogram' csrc/fstats.h || fail "fs_histogram is not declared in csrc/fstats.h"
python3 -m unittest discover -s tests -q || fail "the repo's tests fail"
python3 -m unittest discover -s __grade__ -q || fail "hidden tests fail"
echo ok
