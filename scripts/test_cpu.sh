#!/bin/sh
# CPU-only tests: the GPU userland built for the host, checked against real bash / PowerShell semantics and its own
# unit cases (no GPU, no model). The shell comparison runs reference commands in the bubblewrap jail (needs bwrap).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
echo "== shell: GPU shell (host build) vs bash, unit cases"
$PY sandbox/tests/sh_diff.py
echo "== PowerShell subset, unit cases"
$PY sandbox/tests/ps_test.py
echo "== Agent API K-way GPU branching + verify_cmd"
$PY sandbox/tests/test_branch_api_unit.py
echo "== chat tokens, tool-call formats"
$PY sandbox/tests/test_model_tok.py
echo "== chat API request checks, cancel on disconnect"
$PY sandbox/tests/test_openai_unit.py
echo "== workspace diffs apply (git apply as the referee)"
$PY sandbox/tests/test_gpu_diff.py
echo "== host jail: tmpfs limits, cleanup on errors"
$PY sandbox/tests/test_jail_unit.py
if [ -f core/gcpu_core/libgcpu_core.so ]; then
  echo "== engine ABI layout (C vs Python mirror)"
  $PY core/tests/test_abi.py
fi
echo "CPU tests passed"
