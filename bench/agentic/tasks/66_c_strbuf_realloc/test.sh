#!/bin/bash
# hidden grader: strbuf growth/NUL/va_list bugs fixed, tmpl no longer keeps a stale pointer into a strbuf
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
make clean >/dev/null 2>&1
rm -rf build
make >/tmp/make.log 2>&1 || { cat /tmp/make.log; fail "make failed"; }
test -x build/tmpl || fail "make did not build build/tmpl"
out=$(make test 2>&1) || fail "make test fails: $(echo "$out" | tail -5)"
gcc -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -g -O1 -fsanitize=undefined -fno-sanitize-recover=all -Iinclude \
    __grade__/test_hidden.c src/strbuf.c src/tmpl.c -o /tmp/test_hidden 2>/tmp/cc.log \
    || { cat /tmp/cc.log; fail "hidden test program does not compile against include/strbuf.h, include/tmpl.h"; }
MALLOC_CHECK_=3 MALLOC_PERTURB_=165 timeout 20 /tmp/test_hidden || fail "hidden strbuf/tmpl unit tests fail"
python3 __grade__/cli_check.py build/tmpl || fail "tmpl gives wrong output"
echo ok
