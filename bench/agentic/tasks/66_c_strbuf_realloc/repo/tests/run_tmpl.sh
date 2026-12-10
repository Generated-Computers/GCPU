#!/bin/sh
# usage: sh tests/run_tmpl.sh path/to/tmpl
# Each tests/cases/NAME.tmpl is expanded with the -D options listed in NAME.args (one per line) and compared
# with NAME.out.
tmpl=$1
dir=$(dirname "$0")/cases
fails=0
for t in "$dir"/*.tmpl; do
    name=${t%.tmpl}
    set --
    while IFS= read -r line; do
        [ -n "$line" ] && set -- "$@" -D "$line"
    done < "$name.args"
    if ! "$tmpl" "$@" "$t" > /tmp/tmpl_test.out 2>/tmp/tmpl_test.err; then
        echo "FAIL $(basename "$name"): exit status $? ($(cat /tmp/tmpl_test.err))"
        fails=$((fails + 1))
    elif ! cmp -s /tmp/tmpl_test.out "$name.out"; then
        echo "FAIL $(basename "$name"): output differs"
        fails=$((fails + 1))
    fi
done
if [ "$fails" -ne 0 ]; then
    echo "$fails tmpl test(s) failed"
    exit 1
fi
echo "tmpl: all tests passed"
