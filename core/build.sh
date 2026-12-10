#!/bin/sh
# Build libgcpu_core.so (static cudart, so it is independent of the CUDA runtime the library loaded), the RDMA
# server gcpu-rdma and the RDMA client library libgcpu_rdma.so (libibverbs only). Each output is written to a
# temporary file and renamed, so processes that have the old file loaded keep running.
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-/usr/local/cuda-12.8/bin/nvcc}
ARCH=${ARCH:-sm_80}
CC=${CC:-gcc}
O=gcpu_core
$NVCC -O3 -std=c++17 -arch=$ARCH -Xcompiler -fPIC -shared -lineinfo -o $O/.libgcpu_core.so.tmp csrc/engine.cu
$CC -O2 -Wall -Wextra -Wno-unused-parameter -Icsrc -o $O/.gcpu-rdma.tmp csrc/rdma_server.c -libverbs
$CC -O2 -Wall -Wextra -Wno-unused-parameter -Icsrc -fPIC -shared -o $O/.libgcpu_rdma.so.tmp csrc/rdma_client.c -libverbs
mv -f $O/.libgcpu_core.so.tmp $O/libgcpu_core.so
mv -f $O/.gcpu-rdma.tmp $O/gcpu-rdma
mv -f $O/.libgcpu_rdma.so.tmp $O/libgcpu_rdma.so
