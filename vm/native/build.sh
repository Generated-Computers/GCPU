#!/bin/sh
# GCPU native python3: CPython 3.12 compiled to NVIDIA GPU code (nvptx64, sm_80), with musl 1.2.5 ported to
# nvptx64 as its libc and rvvm's Linux layer (vm/src/linux.h) as its kernel (device runtime gcpu_rt.cpp).
# Everything is built under $NPY (RAID); nothing is installed system-wide.
#
#   vm/native/build.sh toolchain   clang/LLVM 23 from conda-forge into $NPY/llvm (micromamba, new env)
#   vm/native/build.sh musl        musl-nvptx64: arch port (vm/native/musl) -> $NPY/sysroot (headers, libc.a, bc/libc.bc)
#   vm/native/build.sh cpython     configure + compile CPython to bitcode (ncc.py) -> $NPY/out/py.bc (+ npy_glue)
#   vm/native/build.sh sqlite      add SQLite and the _sqlite3 module -> $NPY/out/py_sql.bc
#   vm/native/build.sh usr         /usr tree: the rv32 stdlib (hard links) + _gcpu_zygote_n.py + _sysconfigdata
#   vm/native/build.sh pass        the memory protection: LLVM plugin sandbox_pass.cpp -> $NPY/bin/gcpu_sandbox.so
#   vm/native/build.sh rt          device runtime -> $NPY/obj/gcpu_rt.bc
#   vm/native/build.sh cubin [PROG.bc OUT]   link + O2 + sandbox_pass + ir_finish + llc + ptxas (default: python)
#   vm/native/build.sh harness     host test harness -> $NPY/bin/npy_run
# The python3 that GCPU ships: cpython, sqlite, pass, rt, then  build.sh cubin $NPY/out/py_sql.bc $NPY/out/python_sql ,
# and vm/native/package.py.
# Knobs (environment): MICROMAMBA (default ~/bin/micromamba), MAKE_JOBS (make -j of musl and cpython, default 48),
# NJOBS (parallel llc + ptxas in cubin, default 16), CUDA (default /usr/local/cuda-12.8).
# Other GPUs: ARCH=sm_100 (B200, and B300: same SASS) or sm_90 ...; PTX_ATTR follows ARCH. Set ARCH from the toolchain step
# on (it is baked into ncc), and use a CUDA that knows the GPU (sm_100: 12.8 or newer).
# Toolchain notes: llvm-link's --only-needed applies to every input but the first (link the program first, then
# libc); musl's libc.a has duplicate member names (merge obj/ instead); libm calls must stay calls (-fmath-errno: NVPTX cannot lower llvm.pow & co.).
set -e
NPY=${NPY:-/opt/gcpu-data/npy}
PYRV=${PYRV:-/opt/gcpu-data/pyrv}
ARCH=${ARCH:-sm_80}
# the lowest PTX ISA version that llc accepts for $ARCH (older ones are refused: +ptx78 cannot target sm_100)
case $ARCH in
*f|sm_103*|sm_121*) PTX_DEF=+ptx88 ;;
sm_10[01]*) PTX_DEF=+ptx86 ;;   # Blackwell B200/GB200; sm_100 SASS also runs on B300 (compute capability 10.3)
sm_12*) PTX_DEF=+ptx87 ;;
sm_90a) PTX_DEF=+ptx80 ;;
*) PTX_DEF=+ptx78 ;;            # sm_80 .. sm_90
esac
PTX_ATTR=${PTX_ATTR:-$PTX_DEF}
MAKE_JOBS=${MAKE_JOBS:-48}
L=$NPY/llvm/bin
CUDA=${CUDA:-/usr/local/cuda-12.8}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $NPY/obj $NPY/bin $NPY/out $NPY/src $NPY/build
case $1 in
toolchain)
  MAMBA=${MICROMAMBA:-~/bin/micromamba}
  MAMBA_ROOT_PREFIX=$NPY/mamba $MAMBA create -y -p $NPY/llvm -c conda-forge 'clang>=20' llvm-tools lld
  # headers of the same LLVM, for sandbox_pass.cpp
  MAMBA_ROOT_PREFIX=$NPY/mamba $MAMBA create -y -p $NPY/llvmdev -c conda-forge "llvmdev=$($L/opt --version | sed -n 's/.*LLVM version //p')"
  cp $HERE/ncc.py $NPY/bin/ncc.py && chmod +x $NPY/bin/ncc.py
  printf '#!/bin/sh\nexec %s/clang --target=nvptx64-nvidia-cuda -march=%s -nogpulib -emit-llvm "$@"\n' $L $ARCH > $NPY/bin/ncc
  chmod +x $NPY/bin/ncc ;;
musl)
  M=$NPY/src/musl-1.2.5
  if [ ! -d $M ]; then
    tar xzf $PYRV/src/musl-1.2.5.tar.gz -C $NPY/src
    cp -r $HERE/musl/arch $HERE/musl/src $M/
    (cd $NPY/src && patch -p0 < $HERE/musl/musl-nvptx64.patch)
    # VLAs (not supported on nvptx) in code python3 does not need: DNS, exec*, lsearch
    (cd $M/src && rm -f network/if_nameindex.c search/lsearch.c process/execl.c process/execle.c process/execvp.c \
       process/execlp.c network/recvmmsg.c network/res_msend.c)
  fi
  mkdir -p $NPY/build/musl && cd $NPY/build/musl
  cat > config.mak <<EOF
AR = $L/llvm-ar
RANLIB = $L/llvm-ranlib
ARCH = nvptx64
srcdir = $M
prefix = $NPY/sysroot
exec_prefix = \$(prefix)
bindir = \$(exec_prefix)/bin
libdir = \$(prefix)/lib
includedir = \$(prefix)/include
syslibdir = /lib
CC = $NPY/bin/ncc
CFLAGS = -O2
CFLAGS_AUTO = -fno-unwind-tables -fno-asynchronous-unwind-tables -w -Werror=implicit-function-declaration -Werror=implicit-int -Werror=int-conversion -Werror=incompatible-pointer-types -Qunused-arguments
CFLAGS_C99FSE = -std=c99 -nostdinc -ffreestanding -fexcess-precision=standard -frounding-math -fno-strict-aliasing
CFLAGS_NOSSP = -fno-stack-protector
ADD_CFI = no
MALLOC_DIR = mallocng
SHARED_LIBS =
EOF
  cp $M/Makefile . && sed -i "s|^srcdir = .*||" Makefile
  make -j$MAKE_JOBS lib/libc.a && make install-headers install-libs prefix=$NPY/sysroot
  mkdir -p $NPY/sysroot/bc
  # merge the objects (not the archive: duplicate member names such as free.o would be lost)
  $L/llvm-link -o $NPY/sysroot/bc/libc.bc $(find obj/src -name '*.o' | sort) ;;
cpython)
  P=$NPY/src/Python-3.12.16
  if [ ! -d $P ]; then
    tar xf $PYRV/src/Python-3.12.16.tar.xz -C $NPY/src && (cd $NPY/src && patch -p0 < $HERE/cpython/cpython-nvptx64.patch) && python3 -I $HERE/cpython/table_static_strings.py $P &&
      sed -i 's/if (p->level++ == MAXSTACK) {/if (p->level++ == MAXSTACK || _gcpu_stack_low_compiler()) {/' $P/Parser/parser.c
  fi
  mkdir -p $NPY/build/cpython && cd $NPY/build/cpython
  [ -f Makefile ] || CONFIG_SITE=$HERE/cpython/config.site-nvptx PKG_CONFIG=false MODULE_BUILDTYPE=static CC=$NPY/bin/ncc.py \
    AR=$L/llvm-ar RANLIB=$L/llvm-ranlib CFLAGS="-O2 -g0" $P/configure --host=riscv64-unknown-linux-musl \
    --build=x86_64-pc-linux-gnu --with-build-python=$PYRV/build/host-inst/bin/python3.12 --prefix=/usr --disable-shared \
    --disable-ipv6 --without-ensurepip --disable-test-modules --without-computed-gotos
  make -j$MAKE_JOBS libpython3.12.a
  $NPY/bin/ncc.py -O2 -I. -I$P/Include -I$P/Include/internal -c -o npy_glue.bc $HERE/npy_glue.c
  $L/llvm-link -o $NPY/out/cpy.bc $(find . -name '*.o' -not -path './Programs/*' | sort)
  $L/llvm-link -o $NPY/out/py.bc npy_glue.bc $NPY/out/cpy.bc ;;
sqlite)
  P=$NPY/src/Python-3.12.16 B=$NPY/build/sqlite_mod Q=${SQLITE:-$PYRV/src/sqlite/sqlite-amalgamation-3550000}
  mkdir -p $B && cd $NPY/build/cpython
  # SQLITE_MAX_EXPR_DEPTH: SQLite's own error ("Expression tree is too large") before the GPU thread's stack is used up
  SQ="-I$Q -DSQLITE_THREADSAFE=0 -DSQLITE_OMIT_LOAD_EXTENSION -DSQLITE_OMIT_WAL"
  $NPY/bin/ncc.py -O2 -w $SQ -DSQLITE_MAX_EXPR_DEPTH=${SQLITE_DEPTH:-500} -c -o $B/sqlite3.bc $Q/sqlite3.c
  for f in blob connection cursor microprotocols module prepare_protocol row statement util; do
    $NPY/bin/ncc.py -O2 -w -fno-strict-overflow -DNDEBUG -std=c11 -fvisibility=hidden $SQ -I. -I$P/Include -I$P/Include/internal \
      -DPy_BUILD_CORE_MODULE=1 -c -o $B/$f.bc $P/Modules/_sqlite/$f.c
  done
  # the built-in module table, with _sqlite3
  sed -e 's/^extern PyObject\* PyInit__struct(void);/extern PyObject* PyInit__sqlite3(void);\n&/' -e 's/^ *{"_struct", PyInit__struct},/    {"_sqlite3", PyInit__sqlite3},\n&/' \
    Modules/config.c > $B/config.c
  grep -q '"_sqlite3", PyInit__sqlite3' $B/config.c
  $NPY/bin/ncc.py -O2 -w -I. -I$P/Include -I$P/Include/internal -DPy_BUILD_CORE -c -o $B/config.bc $B/config.c
  $L/llvm-link -o $NPY/out/cpy_sql.bc $(find . -name '*.o' -not -path './Programs/*' -not -path './Modules/config.o' | sort) $B/*.bc
  $L/llvm-link -o $NPY/out/py_sql.bc npy_glue.bc $NPY/out/cpy_sql.bc ;;
usr)
  [ -d $NPY/fsroot/usr ] || { mkdir -p $NPY/fsroot && cp -al $PYRV/fsroot/usr $NPY/fsroot/; }
  (cd $NPY/build/cpython && make pybuilddir.txt >/dev/null 2>&1 || true)
  cp $NPY/build/cpython/build/lib.linux-riscv64-3.12/_sysconfigdata__linux_.py $NPY/fsroot/usr/lib/python3.12/
  rm -f $NPY/fsroot/usr/lib/python3.12/_gcpu_zygote_n.py
  python3 -I $HERE/mk_zygote.py $HERE/../guests/python/_gcpu_zygote.py $NPY/fsroot/usr/lib/python3.12/_gcpu_zygote_n.py ;;
pass)
  g++ -O2 -fPIC -shared -fno-rtti -Wall -Wno-unused-parameter $($NPY/llvmdev/bin/llvm-config --cxxflags) -I$HERE \
    -o $NPY/bin/gcpu_sandbox.so.tmp $HERE/sandbox_pass.cpp && mv -f $NPY/bin/gcpu_sandbox.so.tmp $NPY/bin/gcpu_sandbox.so ;;
rt)
  $L/clang -x c++ --target=nvptx64-nvidia-cuda -march=$ARCH -nogpulib -ffreestanding -fno-exceptions -fno-rtti -std=c++17 \
    -O2 -emit-llvm -c -o $NPY/obj/gcpu_rt.0.bc $HERE/gcpu_rt.cpp
  $L/opt -load-pass-plugin=$NPY/bin/gcpu_sandbox.so -passes=gcpu-mark -o $NPY/obj/gcpu_rt.bc $NPY/obj/gcpu_rt.0.bc ;;
cubin)
  PROG=${2:-$NPY/out/py.bc} OUT=${3:-$NPY/out/python}
  if [ -z "$SKIP_OPT" ]; then   # SKIP_OPT=1: reuse $OUT.o2.bc
  $L/llvm-link -o $OUT.prog.bc $PROG $NPY/obj/gcpu_rt.bc
  $L/llvm-link -o $OUT.linked.bc $OUT.prog.bc --only-needed $NPY/sysroot/bc/libc.bc
  API=
  for s in entry serve probe_sp dispatch ctl fault win_hi stack_over stack_end stack_soft stack_top usp image rel image_bytes rel_n data_end; do
    API="$API -internalize-public-api-list=gcpu_$s"
  done
  for s in memcpy memmove memset memcmp memchr strlen strcmp strncmp; do
    API="$API -internalize-public-api-list=__gcpu_$s"
  done
  $L/opt $API -expand-variadics-override=lowering -passes="internalize,globaldce,${OPTPIPE:-default<O2>},expand-variadics" \
    -o $OUT.o2.bc $OUT.linked.bc
  fi
  # the sandbox comes last: nothing may optimize its checks away
  $L/opt -load-pass-plugin=$NPY/bin/gcpu_sandbox.so -gcpu-map=$OUT.functions $SANDBOX_OPT -passes=gcpu-sandbox,globaldce \
    -o $OUT.opt.bc $OUT.o2.bc
  $L/llvm-dis -o $OUT.opt.ll $OUT.opt.bc
  # parallel code generation: split into $NSPLIT modules (llvm-split), llc + ptxas -c each, nvlink (a monolithic
  # ptxas of the 276 MB PTX takes far longer). --rename-dots: split externalizes privates such as .str.5
  SD=$OUT.split; NSPLIT=${NSPLIT:-48}
  mkdir -p $SD && find $SD -maxdepth 1 -name 'part*' -delete
  python3 -I $HERE/ir_finish.py $OUT.opt.ll $SD/nc.ll
  rm -f $OUT.opt.ll
  $L/llvm-as -o $SD/nc.bc $SD/nc.ll && rm -f $SD/nc.ll
  $L/llvm-split -j $NSPLIT -o $SD/part $SD/nc.bc
  ulimit -s unlimited
  # shared machine: every ptxas / nvlink is capped (MEMCAP_KB, default 64 GiB of virtual memory)
  MEMCAP_KB=${MEMCAP_KB:-67108864}
  ls $SD | grep -E '^part[0-9]+$' | xargs -P ${NJOBS:-16} -I{} sh -c \
    "ulimit -v $MEMCAP_KB; $L/llc -O2 -mtriple=nvptx64-nvidia-cuda -mcpu=$ARCH -mattr=$PTX_ATTR -o $SD/{}.ptx $SD/{} && \
     $CUDA/bin/ptxas -c -arch=$ARCH ${PTXAS_OPT:--O3} --disable-optimizer-constants -o $SD/{}.o $SD/{}.ptx || echo FAILED {}" | grep FAILED && exit 1
  (ulimit -v $MEMCAP_KB; timeout ${NVLINK_TIMEOUT:-7200} $CUDA/bin/nvlink -arch=$ARCH --suppress-stack-size-warning -o $OUT.cubin.tmp $SD/part*.o) && mv -f $OUT.cubin.tmp $OUT.cubin
  ls -la $OUT.cubin ;;
harness)
  $CUDA/bin/nvcc -O2 -std=c++17 -I$HERE/../src -o $NPY/bin/npy_run $HERE/npy_run.cpp $HERE/../src/fs.cpp -lcuda ;;
*) echo "usage: $0 toolchain|musl|cpython|usr|rt|cubin|harness" >&2; exit 2 ;;
esac
