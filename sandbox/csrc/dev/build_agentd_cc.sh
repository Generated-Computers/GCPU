#!/bin/sh
# agentd + pyvm + cvm (the C toolchain) as separate objects in dev/obj_cc/ (its own directory: other dev builds use
# dev/obj/), linked into OUT (temp + rename). agentd.cu takes ~30 min in ptxas; pyvm.cu ~20 s; cvm.cu ~25 s.
# usage: dev/build_agentd_cc.sh OUT [agentd]   (pass "agentd" to recompile agentd.cu too)
set -e
cd "$(dirname "$0")/.."
NV=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
FL="-O2 -std=c++17 -arch=sm_80 -Xcompiler -fPIC -diag-suppress 1650,20011,20014,177,550"
OUT=$1
O=dev/obj_cc
mkdir -p $O
if [ "$2" = agentd ] || [ ! -f $O/agentd.o ]; then $NV $FL -Xptxas -v -c -o $O/agentd.o.tmp agentd.cu 2> $O/agentd.ptxas.log && mv -f $O/agentd.o.tmp $O/agentd.o; fi
$NV $FL -c -o $O/pyvm.o.tmp pyvm.cu && mv -f $O/pyvm.o.tmp $O/pyvm.o
$NV $FL -c -o $O/cvm.o.tmp cvm.cu && mv -f $O/cvm.o.tmp $O/cvm.o
$NV -arch=sm_80 -shared -o "$OUT.tmp" $O/agentd.o $O/pyvm.o $O/cvm.o -lcuda && mv -f "$OUT.tmp" "$OUT"
echo "built $OUT"
