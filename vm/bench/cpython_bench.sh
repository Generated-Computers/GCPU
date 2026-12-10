#!/bin/sh
# CPython 3.12 on rvvm (Linux mode): startup and a real unittest run per tier.
# Usage: bench/cpython_bench.sh TIER [extra rvvm options...]   (TIER = cpu | gpu | jit)
# Build products live on the RAID (see the CPython section of README.md):
#   $PY   rv32 static CPython (riscv32-musl, soft-float)   $ROOT  guest /usr (stdlib + pycs)
#   $REPO the benchmark repo (copy of bench/agentic/tasks/01_stats_median/repo)
set -e
D=${PYRV:-/opt/gcpu-data/pyrv}
PY=$D/build/rv32/python; ROOT=$D/fsroot/usr; REPO=$D/work/stats_repo
RVVM=$(dirname "$0")/../build/rvvm
export RVVM_JIT_CACHE=${RVVM_JIT_CACHE:-$D/jit/cache}
TIER=$1; shift
M="--ram 256M --mount /usr=$ROOT --mount /workspace=$REPO --cwd /workspace"
echo "== startup: python3 -c 'print(1+1)'"
$RVVM run --tier $TIER $M --print "$@" $PY -- /usr/bin/python3 -c "print(1+1)" | tail -3
echo "== python3 -m unittest discover -s tests"
$RVVM run --tier $TIER $M --print "$@" $PY -- /usr/bin/python3 -m unittest discover -s tests 2>&1 | tail -6
