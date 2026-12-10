#!/bin/sh
# usage: sh tests/run_tests.sh path/to/wrapln
# For every tests/cases/NAME.in: NAME.args (optional, one argument per line) are passed to wrapln,
# NAME.in is fed on stdin and the output must match NAME.out exactly.
bin=${1:-build/wrapln}
dir=$(dirname "$0")/cases
fail=0
for input in "$dir"/*.in; do
    name=${input%.in}
    set --
    if [ -f "$name.args" ]; then
        while IFS= read -r a; do set -- "$@" "$a"; done < "$name.args"
    fi
    if ! "$bin" "$@" < "$input" | cmp -s - "$name.out"; then
        echo "FAIL: $(basename "$name")"
        fail=1
    fi
done
[ $fail -eq 0 ] && echo "run_tests: all tests passed"
exit $fail
