#!/usr/bin/env bash
# Run a bench/agentic GCPU shard with per-GPU user-mode CUDA MPS + native nvptx64 Python (npyvm-mps)
# + bundled pure-Python/pytest /usr overlay + Qwen4-35B-A3B FP8.
# Usage: run_mps_shard.sh <gpu_id> <script.py> [args...]
set -euo pipefail
GPU="$1"; shift
SCRIPT="$1"; shift

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-python3}"
MPS_DIR="/tmp/gcpu-mps-gpu${GPU}-$$"
mkdir -p "${MPS_DIR}/pipe" "${MPS_DIR}/log"

cleanup() {
    echo quit | CUDA_MPS_PIPE_DIRECTORY="${MPS_DIR}/pipe" nvidia-cuda-mps-control >/dev/null 2>&1 || true
    rm -rf "${MPS_DIR}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES="${GPU}" \
CUDA_MPS_PIPE_DIRECTORY="${MPS_DIR}/pipe" \
CUDA_MPS_LOG_DIRECTORY="${MPS_DIR}/log" \
nvidia-cuda-mps-control -d

export CUDA_MPS_PIPE_DIRECTORY="${MPS_DIR}/pipe"
export CUDA_MPS_LOG_DIRECTORY="${MPS_DIR}/log"
export GCPU_MODEL="/opt/models/qwen4-35b-a3b-fp8-view"
export GCPU_AGENTD_LIB="${ROOT}/sandbox/csrc/libsbx_agentd_npy.so"
export AGENTD_NPY_MPS="1"
export AGENTD_NPY_MPS_PCT="4"
export AGENTD_PYTHON_NATIVE="/opt/gcpu-data/npy/out/python_sql.cubin"
export AGENTD_NPY_USR="/opt/gcpu-data/npy/fsroot_pkgs/usr"
export AGENTD_PY_SLOTS="4"
export AGENTD_WORKERS="4"
export AGENTD_CC_FS="/opt/gcpu-data/cc/usr64.rvfs"
export PYTHONPATH="${ROOT}/core:${PYTHONPATH:-}"

# Inside an MPS daemon launched with CUDA_VISIBLE_DEVICES=${GPU}, the daemon exposes that
# physical GPU as logical device 0, so the client passes --gpu 0.
exec "${PY}" "${ROOT}/bench/agentic/${SCRIPT}" --gpu 0 "$@"
