#!/bin/sh
# python agent's integration build: agentd + pyvm (+ cvm if present) from the current tree, own object dir
# (dev/obj_py), linked into OUT (temp + rename). usage: dev/build_agentd_py.sh OUT [agentd]
set -e
cd "${SBX_CSRC:-$(dirname "$0")/..}"
NV=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
FL="-O2 -std=c++17 -arch=sm_80 -Xcompiler -fPIC -diag-suppress 1650,20011,20014,177,550 ${NVFLAGS_EXTRA:-}"
OUT=$1
O=dev/obj_py
mkdir -p $O
if [ "$2" = agentd ] || [ ! -f $O/agentd.o ]; then $NV $FL -c -o $O/agentd.o.tmp agentd.cu && mv -f $O/agentd.o.tmp $O/agentd.o; fi
$NV $FL -c -o $O/pyvm.o.tmp pyvm.cu && mv -f $O/pyvm.o.tmp $O/pyvm.o
OBJS="$O/agentd.o $O/pyvm.o"
if [ -f cvm.cu ]; then $NV $FL -c -o $O/cvm.o.tmp cvm.cu && mv -f $O/cvm.o.tmp $O/cvm.o; OBJS="$OBJS $O/cvm.o"; fi
$NV -arch=sm_80 -shared -o "$OUT.tmp" $OBJS -lcuda && mv -f "$OUT.tmp" "$OUT"
echo "built $OUT"
