#!/bin/sh
# Build libgcpu_core.so (static cudart, so it is independent of the CUDA runtime the library loaded), the RDMA
# server gcpu-rdma and the RDMA client library libgcpu_rdma.so (libibverbs only). Each output is written to a
# temporary file and renamed, so processes that have the old file loaded keep running.
#
# The RDMA tools need the libibverbs headers (libibverbs-dev / rdma-core-devel). Without them the engine is still
# built and the RDMA tools are skipped with a warning: local clients use shared memory and do not need them.
# RDMA=1 makes missing headers an error, RDMA=0 never builds the RDMA tools.
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
ARCH=${ARCH:-sm_80}
CC=${CC:-gcc}
RDMA=${RDMA:-auto}
O=gcpu_core
$NVCC -O3 -std=c++17 -arch=$ARCH -Xcompiler -fPIC -shared -lineinfo -o $O/.libgcpu_core.so.tmp csrc/engine.cu
mv -f $O/.libgcpu_core.so.tmp $O/libgcpu_core.so
if [ "$RDMA" = auto ]; then
  if printf '#include <infiniband/verbs.h>\n' | $CC -E -x c - >/dev/null 2>&1; then RDMA=1; else
    RDMA=0
    echo "core/build.sh: infiniband/verbs.h not found (install libibverbs-dev): skipping gcpu-rdma and libgcpu_rdma.so" >&2
  fi
fi
if [ "$RDMA" = 1 ]; then
  $CC -O2 -Wall -Wextra -Wno-unused-parameter -Icsrc -o $O/.gcpu-rdma.tmp csrc/rdma_server.c -libverbs
  $CC -O2 -Wall -Wextra -Wno-unused-parameter -Icsrc -fPIC -shared -o $O/.libgcpu_rdma.so.tmp csrc/rdma_client.c -libverbs
  mv -f $O/.gcpu-rdma.tmp $O/gcpu-rdma
  mv -f $O/.libgcpu_rdma.so.tmp $O/libgcpu_rdma.so
fi
