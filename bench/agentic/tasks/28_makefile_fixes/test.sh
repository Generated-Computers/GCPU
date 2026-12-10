#!/bin/bash
# hidden grader: Makefile fixes (phony test, header deps, clean, PREFIX/DESTDIR install), sources untouched
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
for f in main.c count.c wordfreq.h; do
    cmp -s "src/$f" "__grade__/orig/$f" || fail "src/$f was modified"
done
cmp -s test/run_tests.sh __grade__/orig/run_tests.sh || fail "test/run_tests.sh was modified"

make clean >/dev/null 2>&1
rm -rf build
make >/dev/null || fail "make failed"
test -x build/wordfreq || fail "make did not build build/wordfreq"
[ "$(printf 'b a b\n' | build/wordfreq -n 1)" = "2 b" ] || fail "build/wordfreq gives wrong output"

out=$(make test 2>&1) || fail "make test failed: $out"
echo "$out" | grep -q "all tests passed" || fail "make test did not run the tests: $out"
# a new test case makes the test/ directory newer than the binary: make test must still run the tests
sleep 1
touch test test/cases
out=$(make test 2>&1) || fail "make test failed: $out"
echo "$out" | grep -q "all tests passed" || fail "make test did not run the tests when test/ is newer than the binary: $out"
rm -rf build
out=$(make test 2>&1) || fail "make test from a clean tree failed: $out"
echo "$out" | grep -q "all tests passed" || fail "make test from a clean tree did not run the tests: $out"

sleep 1
touch src/wordfreq.h
plan=$(make -n 2>&1)
echo "$plan" | grep -q 'main\.c' || fail "main.c is not recompiled after src/wordfreq.h changes: $plan"
echo "$plan" | grep -q 'count\.c' || fail "count.c is not recompiled after src/wordfreq.h changes: $plan"
make >/dev/null || fail "rebuild failed"
[ -z "$(make -n 2>&1 | grep -E '\.c\b')" ] || fail "make keeps recompiling an up-to-date tree"

make install DESTDIR=/tmp/stage PREFIX=/opt/wf >/dev/null || fail "make install DESTDIR=/tmp/stage PREFIX=/opt/wf failed"
b=/tmp/stage/opt/wf/bin/wordfreq; m=/tmp/stage/opt/wf/share/man/man1/wordfreq.1
test -f $b || fail "$b not installed"
test -f $m || fail "$m not installed"
[ "$(stat -c %a $b)" = 755 ] || fail "$b has mode $(stat -c %a $b), want 755"
[ "$(stat -c %a $m)" = 644 ] || fail "$m has mode $(stat -c %a $m), want 644"
cmp -s $m docs/wordfreq.1 || fail "installed man page differs from docs/wordfreq.1"
[ "$(printf 'x y x\n' | $b -n 1)" = "2 x" ] || fail "installed binary does not work"
make install DESTDIR=/tmp/stage2 >/dev/null || fail "make install DESTDIR=/tmp/stage2 failed"
test -f /tmp/stage2/usr/local/bin/wordfreq || fail "PREFIX does not default to /usr/local"
test -f /tmp/stage2/usr/local/share/man/man1/wordfreq.1 || fail "man page not installed under default PREFIX"

make clean >/dev/null || fail "make clean failed"
[ ! -e build ] || fail "make clean left build/ behind: $(ls -R build)"
echo "ok"
