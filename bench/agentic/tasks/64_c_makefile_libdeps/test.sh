#!/bin/bash
# hidden grader: geom Makefile - header deps (only the right objects), relink on lib change, no-op when up to date,
# every target works from a clean tree (also with -j); sources untouched
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
for f in include/geom/vec.h include/geom/poly.h include/geom/util.h src/lib/vec.c src/lib/poly.c src/lib/area.c \
         src/lib/util.c src/app/main.c tests/test_geom.c; do
    cmp -s "$f" "__grade__/orig/$(basename $f)" || fail "$f was modified (only the Makefile should change)"
done
rm -rf /tmp/w && cp -a /workspace /tmp/w && cd /tmp/w || fail "copy failed"
rm -rf build

SQ='0,0
4,0
4,3
0,3'
# every target works from a clean tree
make build/geomcalc >/tmp/l 2>&1 || { tail -5 /tmp/l; fail "'make build/geomcalc' from a clean tree failed"; }
[ "$(echo "$SQ" | build/geomcalc | sed -n 3p)" = "area 12.000" ] || fail "build/geomcalc gives wrong output"
rm -rf build
make test >/tmp/l 2>&1 || { tail -5 /tmp/l; fail "'make test' from a clean tree failed"; }
grep -q "all tests passed" /tmp/l || fail "'make test' did not run the tests"
for i in 1 2 3; do
    rm -rf build
    make -j16 all test >/tmp/l 2>&1 || { tail -5 /tmp/l; fail "'make -j16 all test' from a clean tree failed"; }
done
rm -rf build
make >/tmp/l 2>&1 || { tail -5 /tmp/l; fail "'make' from a clean tree failed"; }
for t in build/libgeom.a build/geomcalc; do test -f $t || fail "make did not create $t"; done
ls build/obj/*.o >/dev/null 2>&1 || fail "object files are not in build/obj/"
make build/test_geom >/dev/null 2>&1 || fail "make build/test_geom failed"
test -x build/test_geom || fail "build/test_geom missing"
out=$(make -n all build/test_geom 2>&1 | grep -v '^make')
[ -z "$out" ] || fail "right after a full build, 'make' is not a no-op; 'make -n' would run: $(echo "$out" | head -3)"

# normalize timestamps: sources old, build products newer
SRC="include src tests"
settime() {
    find $SRC Makefile -type f -exec touch -d '2020-01-01 00:00:00' {} +
    find build -exec touch -d '2022-01-01 00:00:00' {} +
}
plan() { make -n all build/test_geom 2>&1; }
settime
out=$(plan | grep -v '^make')
[ -z "$out" ] || fail "an up-to-date tree is not a no-op; 'make -n' would run: $(echo "$out" | head -3)"

touch -d '2024-01-01 00:00:00' include/geom/vec.h
p=$(plan)
for c in src/lib/vec.c src/lib/poly.c src/lib/area.c src/app/main.c tests/test_geom.c; do
    echo "$p" | grep -q "$c" || fail "$c is not recompiled after include/geom/vec.h changes (it includes it directly or via poly.h)"
done
echo "$p" | grep -q 'src/lib/util.c' && fail "src/lib/util.c does not include vec.h but would be recompiled when vec.h changes"
make all build/test_geom >/tmp/l 2>&1 || { tail -5 /tmp/l; fail "rebuild after touching vec.h failed"; }

settime
touch -d '2024-01-01 00:00:00' include/geom/util.h
p=$(plan)
for c in src/lib/util.c src/app/main.c tests/test_geom.c; do
    echo "$p" | grep -q "$c" || fail "$c is not recompiled after include/geom/util.h changes"
done
for c in src/lib/vec.c src/lib/poly.c src/lib/area.c; do
    echo "$p" | grep -q "$c" && fail "$c would be recompiled after include/geom/util.h changes but does not include it"
done
make all build/test_geom >/tmp/l 2>&1 || fail "rebuild after touching util.h failed"

# a change in the library must reach the binaries
settime
sed -i 's|return fabs(signed_area(p));|return fabs(signed_area(p)) + 1000;|' src/lib/area.c
touch -d '2024-01-01 00:00:00' src/lib/area.c
make >/tmp/l 2>&1 || { tail -5 /tmp/l; fail "make after changing src/lib/area.c failed"; }
[ "$(echo "$SQ" | build/geomcalc | sed -n 3p)" = "area 1012.000" ] || fail "build/geomcalc was not relinked after src/lib/area.c changed (still old code)"
make build/test_geom >/dev/null 2>&1
build/test_geom >/dev/null 2>&1 && fail "build/test_geom was not relinked after src/lib/area.c changed"
settime
out=$(plan | grep -v '^make')
[ -z "$out" ] || fail "tree not up to date after a rebuild; 'make -n' would run: $(echo "$out" | head -3)"

make clean >/dev/null 2>&1 || fail "make clean failed"
[ ! -e build ] || fail "make clean left build/ behind"
echo ok
