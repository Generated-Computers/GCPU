#!/bin/bash
# hidden grader: wrapln -w WIDTH (10..200, strict validation with exact stderr message, exit 2), docs updated
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }

rm -rf build
make >/tmp/make.log 2>&1 || { cat /tmp/make.log; fail "make failed"; }
test -x build/wrapln || fail "make did not build build/wrapln"
make test >/tmp/test.log 2>&1 || { cat /tmp/test.log; fail "make test failed"; }
B=build/wrapln
T=__grade__/text.txt
REF="python3 __grade__/ref_wrap.py"

$B < $T > /tmp/o.txt 2>/tmp/e.txt || fail "wrapln without -w failed"
$REF 72 '' < $T | cmp -s - /tmp/o.txt || fail "default width (72) output changed"
for w in 10 11 20 37 72 79 199 200; do
    $B -w $w < $T > /tmp/o.txt 2>/tmp/e.txt || fail "wrapln -w $w failed: $(cat /tmp/e.txt)"
    $REF $w '' < $T | cmp -s - /tmp/o.txt || fail "wrong output for -w $w: $(diff <($REF $w '' < $T) /tmp/o.txt | head -4)"
done
$B -w25 $T > /tmp/o.txt || fail "wrapln -w25 FILE failed"
$REF 25 '' < $T | cmp -s - /tmp/o.txt || fail "wrong output for -w25 FILE"
$B -p '> ' -w 30 < $T > /tmp/o.txt || fail "wrapln -p '> ' -w 30 failed"
$REF 30 '> ' < $T | cmp -s - /tmp/o.txt || fail "wrong output for -p '> ' -w 30 (prefix counts towards the width)"
$B -w 44 -p '# ' $T $T > /tmp/o.txt || fail "wrapln -w 44 -p '# ' FILE FILE failed"
cat $T | $REF 44 '# ' > /tmp/one.txt; cat /tmp/one.txt /tmp/one.txt | cmp -s - /tmp/o.txt || fail "wrong output for two files with -w 44"

for v in 5 9 0 201 1000 abc 20x '' -30 3.5 'x20'; do
    $B -w "$v" < $T > /tmp/o.txt 2>/tmp/e.txt
    rc=$?
    [ $rc -eq 2 ] || fail "-w '$v' should exit 2, got $rc"
    [ ! -s /tmp/o.txt ] || fail "-w '$v' wrote to stdout: $(head -c 100 /tmp/o.txt)"
    [ "$(cat /tmp/e.txt)" = "wrapln: invalid width '$v'" ] || fail "-w '$v': stderr is '$(head -c 200 /tmp/e.txt)', want \"wrapln: invalid width '$v'\""
done

$B -h > /tmp/h.txt 2>&1 || fail "wrapln -h failed"
grep -qE -- '(^|[^A-Za-z])-w([^A-Za-z]|$)' /tmp/h.txt || fail "-h usage text does not mention -w"
grep -qE -- '(^|[^A-Za-z])-w([^A-Za-z]|$)' README.md || fail "README.md does not document -w"
echo ok
