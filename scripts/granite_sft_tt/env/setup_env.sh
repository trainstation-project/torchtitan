#!/bin/bash
# Build the trainer's Python environment: a clean venv with the torch nightly the runs used
# (torch 2.16.0.dev20261109+rocm10.0) and every other package at the version in requirements.lock.txt.
#
#   setup_env.sh [venv dir]        default: $SFT_ROOT/venvs/tt216 (what env.sh expects as TT_VENV)
#
# The image ships its own ROCm SDK. A venv that sees it makes pip skip the nightly's ROCm wheels, and the
# nightly then runs on the image's libraries (RCCL "invalid device function", hipBLASLt errors). So: no system
# site packages and none of the image's ROCm variables. torchtitan itself is not installed: env.sh puts the
# checkout on PYTHONPATH. Never touches the system Python.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VENV=${1:-${TT_VENV:-${SFT_ROOT:?set SFT_ROOT or pass a venv dir}/venvs/tt216}}
INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/nightly/rocm10.0}
unset LD_LIBRARY_PATH ROCM_PATH HIP_PATH HIP_DEVICE_LIB_PATH HIP_CLANG_PATH PYTHONPATH VIRTUAL_ENV
"${PYTHON312:-/usr/bin/python3.12}" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
# The nightly index first, alone, so torch and the ROCm wheels cannot be replaced by PyPI builds.
grep -i -E "^(torch|torchao|triton-rocm|rocm|rocm-sdk[a-z0-9-]*)==" "$HERE/requirements.lock.txt" > "$VENV/torch-pins.txt"
"$VENV/bin/python" -m pip install --pre -r "$VENV/torch-pins.txt" --index-url "$INDEX"
"$VENV/bin/python" -m pip install -c "$VENV/torch-pins.txt" -r "$HERE/requirements.lock.txt"
"$VENV/bin/python" -m pip freeze | grep -v "^-e " | LC_ALL=C sort > "$VENV/freeze.txt"
if diff <(LC_ALL=C sort "$HERE/requirements.lock.txt") "$VENV/freeze.txt" > "$VENV/freeze.diff"; then
  echo "environment matches requirements.lock.txt: $VENV"
else
  echo "environment differs from requirements.lock.txt (see $VENV/freeze.diff):"; cat "$VENV/freeze.diff"; exit 1
fi
