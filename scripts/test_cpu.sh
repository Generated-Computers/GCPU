#!/bin/sh
# CPU-only tests: the GPU userland built for the host, checked against real bash / PowerShell semantics and its own
# unit cases (no GPU, no model). The shell comparison runs reference commands in the bubblewrap jail (needs bwrap).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
# Where the jail cannot run a command at all (no bwrap, or no user namespaces even for bwrap), the bash comparison
# would report each of its ~570 cases as a mismatch. Say why instead, run everything else, and still fail at the end.
# (Where only `unshare --user` is blocked, as on Ubuntu 23.10+, the jail runs on bwrap alone: sandbox/py/jail.py.)
JAIL=1
if ! err=$(cd sandbox/py && $PY -c 'import jail; r = jail.Jail(limits={"disk": "16m"}).run("echo ok"); assert r["out"] == "ok\n", r; print(jail.jail_mode())' 2>&1); then
  JAIL=0
  echo "!! host jail unavailable: $err" | tail -3
  echo "!! skipping the two jail tests (shell vs bash, jail unit). See docs/SECURITY_DEPLOYMENT.md, item 4."
else
  echo "== host jail: $err mode"
fi
if [ $JAIL = 1 ]; then
  echo "== shell: GPU shell (host build) vs bash, unit cases"
  $PY sandbox/tests/sh_diff.py
fi
echo "== PowerShell subset, unit cases"
$PY sandbox/tests/ps_test.py
echo "== Agent API K-way GPU branching + verify_cmd"
$PY sandbox/tests/test_branch_api_unit.py
echo "== chat tokens, tool-call formats"
$PY sandbox/tests/test_model_tok.py
echo "== gcpu command: model downloads, settings, lookup"
$PY sandbox/tests/test_gcpu_models.py
echo "== vllm32 adapter: one KV cache group for full + sliding-window attention"
$PY core/tests/test_one_kv_group.py
echo "== chat API request checks, cancel on disconnect"
$PY sandbox/tests/test_openai_unit.py
echo "== console: samples only while someone looks at it"
$PY sandbox/tests/test_console_sampler.py
echo "== router over several servers: sticky conversations, load, failover, agent tasks"
$PY sandbox/tests/test_router.py
echo "== workspace diffs apply (git apply as the referee)"
$PY sandbox/tests/test_gpu_diff.py
if [ $JAIL = 1 ]; then
  echo "== host jail: tmpfs limits, cleanup on errors"
  $PY sandbox/tests/test_jail_unit.py
  echo "== warm host jails: same results as the cold jail, isolation kept across calls"
  $PY sandbox/tests/test_warm_jail.py
fi
echo "== lane ownership: a dead client's lane is freed, live and unlocked lanes are not"
$PY core/tests/test_lanes.py
if [ -f core/gcpu_core/libgcpu_core.so ]; then
  echo "== engine ABI layout (C vs Python mirror)"
  $PY core/tests/test_abi.py
fi
if [ $JAIL = 0 ]; then
  echo "CPU tests passed, except the two jail tests, which could not run on this host"
  exit 1
fi
echo "CPU tests passed"
