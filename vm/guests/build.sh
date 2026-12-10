#!/bin/sh
# Build the guest programs (RV32IM, no compressed instructions) with zig's clang, plus native
# host builds of the C benchmarks for result checking.
set -e
cd "$(dirname "$0")"
ZIG=${ZIG:-/opt/gcpu-data/tools/zig-linux-x86_64-0.13.0/zig}
mkdir -p build
CFLAGS="-target riscv32-freestanding-none -mcpu=generic_rv32+m -O2 -nostdlib -ffreestanding -fno-builtin -g0 -T link.ld"
for f in loop.S; do $ZIG cc $CFLAGS -o build/${f%.S}.elf $f; done
for f in sieve qsort crc32 collatz strhash matmul; do
    $ZIG cc $CFLAGS -o build/$f.elf crt0.S $f.c
    gcc -O2 -DRVVM_HOST -Dmain=guest_main -c -o build/$f.host.o $f.c
    gcc -O2 -o build/$f.host host_main.c build/$f.host.o
done
ls -la build/*.elf
