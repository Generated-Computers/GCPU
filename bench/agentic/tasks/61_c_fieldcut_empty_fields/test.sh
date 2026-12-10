#!/bin/bash
# hidden grader: split_fields keeps empty fields and respects max, read_line handles long lines; CLI end to end
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }

rm -rf build
make >/tmp/make.log 2>&1 || { cat /tmp/make.log; fail "make failed"; }
test -x build/fieldcut || fail "make did not build build/fieldcut"
make test >/tmp/test.log 2>&1 || { cat /tmp/test.log; fail "make test failed"; }

gcc -Wall -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -Iinclude \
    __grade__/test_split_hidden.c src/split.c -o /tmp/test_split_hidden 2>/tmp/cc.log \
    || { cat /tmp/cc.log; fail "hidden split test does not compile against src/split.c"; }
/tmp/test_split_hidden || fail "hidden split_fields tests failed"

B=build/fieldcut
[ "$(printf 'a,,c\n' | $B -d, -f3)" = "c" ] || fail "'a,,c' -f3 should print c"
[ "$(printf ',x,y\n' | $B -d, -f1,2)" = ",x" ] || fail "leading empty field is not field 1"
[ "$(printf 'a,b,\n' | $B -d, -f3,2)" = ",b" ] || fail "trailing empty field is not kept"
[ "$(printf 'a,b\n' | $B -d, -f2,5)" = "b," ] || fail "missing field should print as empty"
out=$(printf 'a:b\nc:d' | $B -d: -f2 | od -c | tr -s ' ')
[ "$(printf 'a:b\nc:d' | $B -d: -f2)" = "$(printf 'b\nd')" ] || fail "last line without newline: got $out"

mkdir -p /tmp/cli
python3 __grade__/gen_cli.py /tmp/cli || fail "generator failed"
for c in long wide nonl; do
    d=$(sed -n 1p /tmp/cli/$c.args); f=$(sed -n 2p /tmp/cli/$c.args)
    timeout 10 $B -d "$d" -f "$f" < /tmp/cli/$c.in > /tmp/cli/$c.got 2>/tmp/cli/$c.err \
        || fail "fieldcut exited with an error on case $c: $(head -c 300 /tmp/cli/$c.err)"
    cmp -s /tmp/cli/$c.got /tmp/cli/$c.out || fail "wrong output for case $c (long lines / many fields / empty fields): $(diff /tmp/cli/$c.out /tmp/cli/$c.got | head -5 | cut -c1-120)"
    timeout 10 $B -d "$d" -f "$f" /tmp/cli/$c.in > /tmp/cli/$c.got2 || fail "fieldcut FILE failed on case $c"
    cmp -s /tmp/cli/$c.got2 /tmp/cli/$c.out || fail "wrong output for case $c when reading from a file"
done
echo ok
