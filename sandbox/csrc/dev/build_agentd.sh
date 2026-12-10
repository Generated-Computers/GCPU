#!/bin/sh
# agentd + pyvm as separate objects (agentd.cu takes ~30 min in ptxas; pyvm.cu ~20 s), linked into OUT (temp + rename).
# usage: dev/build_agentd.sh OUT [agentd]   (pass "agentd" to recompile agentd.cu too)
set -e
cd "$(dirname "$0")/.."
NV=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
FL="-O2 -std=c++17 -arch=sm_80 -Xcompiler -fPIC -diag-suppress 1650,20011,20014,177,550"
OUT=$1
mkdir -p dev/obj
if [ "$2" = agentd ] || [ ! -f dev/obj/agentd.o ]; then $NV $FL -c -o dev/obj/agentd.o.tmp agentd.cu && mv -f dev/obj/agentd.o.tmp dev/obj/agentd.o; fi
$NV $FL -c -o dev/obj/pyvm.o.tmp pyvm.cu && mv -f dev/obj/pyvm.o.tmp dev/obj/pyvm.o
$NV $FL -c -o dev/obj/cvm.o.tmp cvm.cu && mv -f dev/obj/cvm.o.tmp dev/obj/cvm.o      # the C toolchain (cvm.h; optional: weak)
$NV -arch=sm_80 -shared -o "$OUT.tmp" dev/obj/agentd.o dev/obj/pyvm.o dev/obj/cvm.o -lcuda && mv -f "$OUT.tmp" "$OUT"
echo "built $OUT"
