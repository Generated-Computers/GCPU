#!/bin/bash
# hidden grader: rb_ -> ringbuf_ rename (functions, type, macros, files), no leftovers, builds and tests pass
set -e
cd /workspace
for f in include/rb.h src/rb.c; do
    if [ -e "$f" ]; then echo "$f still exists"; exit 1; fi
done
test -f include/ringbuf.h || { echo "include/ringbuf.h missing"; exit 1; }
test -f src/ringbuf.c || { echo "src/ringbuf.c missing"; exit 1; }
bad=$(grep -rnIE --exclude-dir=__grade__ --exclude-dir=build '\brb_[A-Za-z0-9_]*|\bRB_[A-Z0-9_]*|\brb\.[cho]\b' . || true)
if [ -n "$bad" ]; then echo "old rb_/RB_/rb.[ch] names remain:"; echo "$bad"; exit 1; fi
grep -q 'ringbuf_push' README.md || { echo "README.md does not document the new names"; exit 1; }
make clean >/dev/null 2>&1 || true
make
test -x build/demo || { echo "make did not build build/demo"; exit 1; }
./build/demo
make test
gcc -std=c99 -Wall -Iinclude __grade__/hidden_test.c src/ringbuf.c -o /tmp/hidden_test
/tmp/hidden_test
