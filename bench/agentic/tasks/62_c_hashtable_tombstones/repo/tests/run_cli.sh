#!/bin/sh
# usage: sh tests/run_cli.sh path/to/wcount
# Runs wcount on every tests/data/NAME.txt that has a NAME.expected and compares the output.
bin=${1:-build/wcount}
dir=$(dirname "$0")/data
fail=0
for exp in "$dir"/*.expected; do
    name=${exp%.expected}
    if ! "$bin" -n 0 "$name.txt" | cmp -s - "$exp"; then
        echo "FAIL: $(basename "$name")"
        fail=1
    fi
done
[ $fail -eq 0 ] && echo "run_cli: all tests passed"
exit $fail
