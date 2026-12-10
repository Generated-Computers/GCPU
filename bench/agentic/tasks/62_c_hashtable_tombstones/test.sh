#!/bin/bash
# hidden grader: hash table copies keys, rehashes with the new mask, uses tombstones; wcount output exact
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }

rm -rf build
make >/tmp/make.log 2>&1 || { cat /tmp/make.log; fail "make failed"; }
test -x build/wcount || fail "make did not build build/wcount"
make test >/tmp/test.log 2>&1 || { cat /tmp/test.log; fail "make test failed"; }

gcc -Wall -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -Iinclude \
    __grade__/test_ht_hidden.c src/ht.c -o /tmp/test_ht_hidden 2>/tmp/cc.log \
    || { cat /tmp/cc.log; fail "hidden hash table test does not compile against src/ht.c (public API changed?)"; }
MALLOC_PERTURB_=165 MALLOC_CHECK_=3 timeout 30 /tmp/test_ht_hidden || fail "hidden hash table tests failed"

python3 __grade__/gen_text.py /tmp/big.txt /tmp/top25.expected /tmp/all.expected || fail "generator failed"
MALLOC_PERTURB_=165 timeout 20 build/wcount -n 25 /tmp/big.txt > /tmp/top25.got || fail "wcount -n 25 failed"
cmp -s /tmp/top25.got /tmp/top25.expected || fail "wrong wcount -n 25 output on a large input: $(diff /tmp/top25.expected /tmp/top25.got | head -6)"
MALLOC_PERTURB_=165 timeout 20 build/wcount -n 0 < /tmp/big.txt > /tmp/all.got || fail "wcount -n 0 failed"
cmp -s /tmp/all.got /tmp/all.expected || fail "wrong wcount -n 0 output on a large input from stdin: $(diff /tmp/all.expected /tmp/all.got | head -6)"
echo ok
