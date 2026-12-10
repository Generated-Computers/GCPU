#!/bin/sh
# usage: sh tests/run_tests.sh path/to/fieldcut
# Each tests/cases/NAME.args holds the command-line arguments; NAME.in is fed on stdin and the output
# must match NAME.out exactly.
bin=${1:-build/fieldcut}
dir=$(dirname "$0")/cases
fail=0
for args in "$dir"/*.args; do
    name=${args%.args}
    # shellcheck disable=SC2046
    if ! "$bin" $(cat "$args") < "$name.in" | cmp -s - "$name.out"; then
        echo "FAIL: $(basename "$name")"
        fail=1
    fi
done
if [ $fail -ne 0 ]; then
    exit 1
fi
echo "run_tests: all tests passed"
