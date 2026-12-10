#!/bin/sh
# python3 for GCPU (rvvm Linux mode / agentd pyvm): how $PYRV was built. Steps are idempotent-ish; run them one
# by one when changing something. Needs zig 0.13 (its clang) and network access for the source tarballs.
#   PYRV=/opt/gcpu-data/pyrv vm/guests/python/build.sh [step...]
# steps: sources musl host cpython sqlite root snapshot profile jit
set -e
PYRV=${PYRV:-/opt/gcpu-data/pyrv}
ZIG=${ZIG:-/opt/gcpu-data/tools/zig-linux-x86_64-0.13.0/zig}
VM=$(cd "$(dirname "$0")/../.." && pwd)
RVVM=$VM/build/rvvm
S=$PYRV/scripts SR=$PYRV/sysroot
PYV=3.12.16 MUSLV=1.2.5 SQLV=3550000
steps=${*:-"sources musl host cpython sqlite root snapshot"}
mkdir -p $PYRV/src $PYRV/build $PYRV/scripts $PYRV/agentd $PYRV/prof $PYRV/jit

wrappers() {   # cross tools: compile as riscv32-linux-musl (hosted), link as freestanding against our musl
  cat > $S/rvcc <<EOF
#!/bin/sh
exec $ZIG cc -target riscv32-freestanding-none -mcpu=generic_rv32+m+a "\$@"
EOF
  printf '#!/bin/sh\nexec %s ar "$@"\n' $ZIG > $S/rvar
  printf '#!/bin/sh\nexec %s ranlib "$@"\n' $ZIG > $S/rvranlib
  cat > $S/rvmusl-cc <<EOF
#!/bin/sh
Z=$ZIG
SR=$SR
link=1
for a in "\$@"; do case "\$a" in -c|-E|-S|-M|-MM) link=0;; esac; done
if [ \$link = 1 ]; then
  exec \$Z cc -target riscv32-freestanding-none -mcpu=generic_rv32+m+a -nostdinc -isystem \$SR/include -D__linux__ -Dlinux -D__unix__ -Dunix -D__gnu_linux__ \\
    -static -nostdlib -L\$SR/lib \$SR/lib/crt1.o \$SR/lib/crti.o "\$@" \$SR/lib/libc.a \$SR/lib/crtn.o
else
  exec \$Z cc -target riscv32-linux-musl -mcpu=generic_rv32+m+a -nostdinc -isystem \$SR/include "\$@"
fi
EOF
  chmod +x $S/rvcc $S/rvar $S/rvranlib $S/rvmusl-cc
  cat > $S/config.site-rv32 <<'EOF'
ac_cv_buggy_getaddrinfo=no
ac_cv_file__dev_ptmx=no
ac_cv_file__dev_ptc=no
ac_cv_func_dlopen=no
ac_cv_lib_dl_dlopen=no
py_cv_module_zlib=n/a
py_cv_module__lzma=n/a
py_cv_module__bz2=n/a
py_cv_module__ctypes=n/a
py_cv_module_readline=n/a
py_cv_module_nis=n/a
py_cv_module__uuid=n/a
py_cv_module__curses=n/a
py_cv_module__curses_panel=n/a
py_cv_module__dbm=n/a
py_cv_module__gdbm=n/a
py_cv_module__tkinter=n/a
py_cv_module__ssl=n/a
py_cv_module__hashlib=n/a
EOF
}

for step in $steps; do case $step in
sources)
  cd $PYRV/src
  [ -f Python-$PYV.tar.xz ] || curl -sSfO https://www.python.org/ftp/python/$PYV/Python-$PYV.tar.xz
  [ -f musl-$MUSLV.tar.gz ] || curl -sSfO https://musl.libc.org/releases/musl-$MUSLV.tar.gz
  [ -d Python-$PYV ] || tar xf Python-$PYV.tar.xz
  [ -d musl-$MUSLV ] || tar xf musl-$MUSLV.tar.gz
  mkdir -p sqlite && cd sqlite && { [ -f sqlite-amalgamation-$SQLV.zip ] || curl -sSfO https://www.sqlite.org/2026/sqlite-amalgamation-$SQLV.zip; }
  python3 -c "import zipfile; zipfile.ZipFile('sqlite-amalgamation-$SQLV.zip').extractall('.')" ;;
musl)
  wrappers
  mkdir -p $PYRV/build/musl && cd $PYRV/build/musl
  CC=$S/rvcc AR=$S/rvar RANLIB=$S/rvranlib CFLAGS=-O2 $PYRV/src/musl-$MUSLV/configure --target=riscv32 --prefix=$SR --disable-shared
  make -j48 && make install ;;
host)   # the build python of the cross build (same version)
  mkdir -p $PYRV/build/host && cd $PYRV/build/host
  $PYRV/src/Python-$PYV/configure --prefix=$PYRV/build/host-inst && make -j32 && make install ;;
sqlite)
  cd $PYRV/src/sqlite/sqlite-amalgamation-$SQLV
  $S/rvmusl-cc -O2 -c -DSQLITE_THREADSAFE=0 -DSQLITE_OMIT_LOAD_EXTENSION -DSQLITE_DEFAULT_MMAP_SIZE=0 -DSQLITE_OMIT_WAL -o sqlite3.o sqlite3.c
  $S/rvar rcs $SR/lib/libsqlite3.a sqlite3.o && cp sqlite3.h sqlite3ext.h $SR/include/ ;;
cpython)
  mkdir -p $PYRV/build/rv32 && cd $PYRV/build/rv32
  LIBSQLITE3_CFLAGS="-I$SR/include" LIBSQLITE3_LIBS="-L$SR/lib -lsqlite3" PKG_CONFIG=false CONFIG_SITE=$S/config.site-rv32 \
  MODULE_BUILDTYPE=static CC=$S/rvmusl-cc AR=$S/rvar RANLIB=$S/rvranlib CFLAGS="-O2 -g0" \
    $PYRV/src/Python-$PYV/configure --host=riscv32-unknown-linux-musl --build=x86_64-pc-linux-gnu \
    --with-build-python=$PYRV/build/host-inst/bin/python3.12 --prefix=/usr --disable-shared --disable-ipv6 \
    --without-ensurepip --disable-test-modules
  make -j48 && make install DESTDIR=$PYRV/root ;;
root)   # guest /usr: the stdlib with its .pyc, minus tests/GUI/ensurepip, plus the zygote
  mkdir -p $PYRV/fsroot/usr/bin
  rsync -a --exclude idlelib --exclude tkinter --exclude turtledemo --exclude ensurepip --exclude lib2to3 \
    --exclude 'config-3.12*' --exclude '*.opt-1.pyc' --exclude '*.opt-2.pyc' --exclude 'site-packages/*' \
    $PYRV/root/usr/lib/python3.12 $PYRV/fsroot/usr/lib/
  mkdir -p $PYRV/fsroot/usr/lib/python3.12/lib-dynload && touch $PYRV/fsroot/usr/bin/python3
  cp $VM/guests/python/_gcpu_zygote.py $PYRV/fsroot/usr/lib/python3.12/ ;;
snapshot)   # start CPython, import the preload set, park on /dev/gcpu-request: python.snap (code + RAM + /usr image)
  $RVVM run --tier cpu --ram 64M --stack 8M --mount /usr=$PYRV/fsroot/usr --env LANG=C.UTF-8 --env HOME=/workspace \
    --env PATH=/usr/bin:/bin --snapshot $PYRV/agentd/python.snap $PYRV/build/rv32/python -- \
    /usr/bin/python3 -I /usr/lib/python3.12/_gcpu_zygote.py ;;
profile)    # per-call profile over the agentic benchmark repos (and the differential test vs native 3.12)
  python3 $VM/tests/py_diff.py --jobs 40 --profile $PYRV/prof/calls_ut.prof --out $PYRV/py_diff.json ;;
jit)        # AOT JIT of the hot code for agentd's pyvm kernel (NVRTC; minutes)
  RVVM_JIT_CACHE=$PYRV/jit/cache $RVVM jitc $PYRV/agentd/python.snap --pyvm --jit-profile $PYRV/prof/calls_ut.prof \
    --jit-cover ${COVER:-0.85} --cubin-out $PYRV/agentd/pyvm.cubin ;;
esac; done
