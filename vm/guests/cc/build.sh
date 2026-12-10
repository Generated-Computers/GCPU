#!/bin/sh
# The C toolchain of GCPU (cc / gcc / make on the GPU, sandbox/csrc/cvm.h): how $CCR was built. Every program here
# runs on the GPU in rvvm's RV64 mode (vm/src/rv64.h + lx64.h); the host only builds the image once.
#   CCR=/opt/gcpu-data/cc vm/guests/cc/build.sh [step...]
# steps: sources musl tcc-host tcc tools image
#   sources   TinyCC (mob, pinned commit; git checks the content hashes) + the musl 1.2.5 tarball of the CPython build
#   musl      musl for riscv64 lp64d without RVC (-mcmodel=medany -mno-relax: tcc's linker takes PC-relative relocations)
#   tcc-host  a host cross tcc (x86_64 -> riscv64): only to build libtcc1.a for the guest
#   tcc       tcc for riscv64 (static, musl), patched (tcc-gcpu.patch: hashed archive symbol lookup, 3.9 -> 2.2 M
#             instructions per link); config: static only, /usr/include, /usr/lib, /usr/lib/tcc
#   image     /usr (musl headers + crt + libc.a, tcc's include/ and libtcc1.a, /usr/bin/tcc) -> $CCR/usr64.rvfs
#   tools     rv64run (host test runner), cvm_test / cc_gpu_test (GPU tests), make_host_test
set -e
CCR=${CCR:-/opt/gcpu-data/cc}
ZIG=${ZIG:-/opt/gcpu-data/tools/zig-linux-x86_64-0.13.0/zig}
MUSL_SRC=${MUSL_SRC:-/opt/gcpu-data/pyrv/src/musl-1.2.5}
NVCC=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
TCC_COMMIT=79ba990875c3c316f8cd06672896063e38f40887
HERE=$(cd "$(dirname "$0")" && pwd)
GCPU=$(cd "$HERE/../../.." && pwd)
S=$CCR/scripts SR=$CCR/sysroot64
steps=${*:-"sources musl tcc-host tcc tools image"}
mkdir -p $CCR/src $CCR/build $S $CCR/bin $CCR/zigcache

wrappers() {
  for t in cc ar ranlib; do
    case $t in
      cc) cmd="cc -target riscv64-freestanding-none -mcpu=generic_rv64+m+a+f+d -mabi=lp64d";;
      *) cmd=$t;;
    esac
    printf '#!/bin/sh\nexport ZIG_GLOBAL_CACHE_DIR=%s ZIG_LOCAL_CACHE_DIR=%s\nexec %s %s "$@"\n' $CCR/zigcache $CCR/zigcache $ZIG "$cmd" > $S/rv64$t
    chmod +x $S/rv64$t
  done
}

for step in $steps; do case $step in
sources)
  mkdir -p $CCR/src/tinycc-dl && cd $CCR/src/tinycc-dl
  [ -d tinycc ] || git clone -q https://repo.or.cz/tinycc.git
  cd tinycc && git checkout -q $TCC_COMMIT && git fsck --no-dangling
  rm -rf $CCR/src/tinycc-gcpu && cp -r $CCR/src/tinycc-dl/tinycc $CCR/src/tinycc-gcpu && rm -rf $CCR/src/tinycc-gcpu/.git
  cd $CCR/src/tinycc-gcpu && patch -p1 < $HERE/tcc-gcpu.patch ;;
musl)
  wrappers
  rm -rf $CCR/build/musl64 $SR && mkdir -p $CCR/build/musl64 && cd $CCR/build/musl64
  CC=$S/rv64cc AR=$S/rv64ar RANLIB=$S/rv64ranlib CFLAGS="-O2 -mno-relax -mcmodel=medany -g0" $MUSL_SRC/configure --target=riscv64 --prefix=$SR --disable-shared
  make -j32 AR=$S/rv64ar RANLIB=$S/rv64ranlib && make install AR=$S/rv64ar RANLIB=$S/rv64ranlib ;;
tcc-host)
  mkdir -p $CCR/build/tcc-host && cd $CCR/build/tcc-host
  $CCR/src/tinycc-gcpu/configure --prefix=$CCR/build/tcc-host-inst && make -j16 tcc cross-riscv64 ;;
tcc)
  mkdir -p $CCR/build/tcc-rv64 && cd $CCR/build/tcc-rv64
  cat > config.h <<'EOF'
#define TCC_VERSION "0.9.28rc"
#define CC_NAME CC_clang
#define TCC_TARGET_RISCV64 1
#define CONFIG_TRIPLET "riscv64-linux-musl"
#define CONFIG_TCC_STATIC 1
#define CONFIG_TCCDIR "/usr/lib/tcc"
#define CONFIG_TCC_SYSINCLUDEPATHS "{B}/include:/usr/include"
#define CONFIG_TCC_LIBPATHS "{B}:/usr/lib"
#define CONFIG_TCC_CRTPREFIX "/usr/lib"
#define CONFIG_TCC_ELFINTERP "/lib/ld-musl-riscv64.so.1"
#define CONFIG_TCC_BCHECK 0
#define CONFIG_TCC_BACKTRACE 0
#define CONFIG_TCC_SEMLOCK 0
#define CONFIG_TCC_PREDEFS 1
#define TCC_MUSL 1
EOF
  cp $CCR/build/tcc-host/tccdefs_.h .
  echo 'void __clear_cache(void *a, void *b) { (void)a; (void)b; }' > stub.c   # tcc -run is not used
  $S/rv64cc -O2 -mno-relax -g0 -s -nostdinc -isystem $SR/include -D__linux__ -static -nostdlib -DONE_SOURCE=1 -I. -I$CCR/src/tinycc-gcpu \
    -o tcc.elf $CCR/src/tinycc-gcpu/tcc.c stub.c $SR/lib/crt1.o $SR/lib/crti.o $SR/lib/libc.a $SR/lib/crtn.o ;;
image)
  R=$CCR/root64
  rm -rf $R && mkdir -p $R/usr/lib/tcc $R/usr/bin
  cp -r $SR/include $R/usr/include
  # tcc's preprocessor evaluates '\xff' as 255: decide CHAR_MIN/MAX by __CHAR_UNSIGNED__ (tcc defines it for -funsigned-char)
  sed -i "s|^#if '\\\\xff' > 0|#if defined(__CHAR_UNSIGNED__)|" $R/usr/include/limits.h
  cp $SR/lib/crt1.o $SR/lib/crti.o $SR/lib/crtn.o $SR/lib/libc.a $SR/lib/libm.a $SR/lib/libpthread.a $SR/lib/librt.a $SR/lib/libdl.a $R/usr/lib/
  cp -r $CCR/src/tinycc-gcpu/include $R/usr/lib/tcc/include
  cp $CCR/build/tcc-host/riscv64-libtcc1.a $R/usr/lib/tcc/libtcc1.a
  cp $CCR/build/tcc-rv64/tcc.elf $R/usr/bin/tcc
  $CCR/bin/rv64run --mount /usr=$R/usr --mkfs $CCR/usr64.rvfs ;;
tools)
  cd $GCPU/vm/src && g++ -O2 -std=c++17 -I. -o $CCR/bin/rv64run rv64run.cpp fs.cpp vm.cpp
  cd $GCPU/sandbox/csrc
  g++ -O1 -std=c++17 -o $CCR/bin/make_host_test make_host_test.cpp
  FL="-O2 -std=c++17 -arch=sm_80 -diag-suppress 1650,20011,20014,177,550"
  $NVCC $FL -o $CCR/bin/cvm_test cvm_test.cu cvm.cu ../../vm/src/fs.cpp ../../vm/src/vm.cpp -lcuda
  $NVCC $FL -o $CCR/bin/cc_gpu_test cc_gpu_test.cu cvm.cu ../../vm/src/fs.cpp ../../vm/src/vm.cpp -lcuda ;;
*) echo "unknown step $step"; exit 2 ;;
esac; done
