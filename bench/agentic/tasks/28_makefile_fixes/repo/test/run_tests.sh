#!/bin/sh
# usage: sh test/run_tests.sh PATH/TO/wordfreq
bin=${1:-build/wordfreq}
fail=0
for input in test/cases/*.in; do
    name=${input%.in}
    if ! "$bin" -n 3 < "$input" | diff -u "$name.out" - ; then
        echo "FAIL: $name"
        fail=1
    fi
done
if [ $fail -ne 0 ]; then
    exit 1
fi
echo "all tests passed"
