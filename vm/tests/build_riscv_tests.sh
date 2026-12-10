#!/bin/sh
# Build the official riscv-tests (rv32ui, rv32um, rv32ua) against rvvm's minimal environment.
set -e
cd "$(dirname "$0")"
ZIG=${ZIG:-/opt/gcpu-data/tools/zig-linux-x86_64-0.13.0/zig}
RT=${RISCV_TESTS:-/opt/gcpu-data/tools/dl/riscv-tests}
mkdir -p build
n=0
for suite in rv32ui rv32um rv32ua; do
  for f in $RT/isa/$suite/*.S; do
    t=$(basename $f .S)
    $ZIG cc -target riscv32-freestanding-none -mcpu=generic_rv32+m+a -nostdlib -ffreestanding \
        -Ienv -I$RT/isa/macros/scalar -T ../guests/link.ld -o build/$suite-$t.elf $f
    n=$((n+1))
  done
done
echo "built $n tests"
