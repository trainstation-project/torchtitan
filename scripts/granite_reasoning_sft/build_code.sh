#!/usr/bin/env bash
# Build data_code_<name>_aligned_v2 for the adapters of prepare_more_code.py (data already downloaded):
#   collect -> verify in the eval sandbox -> finalize -> leak gate.
#   ./build_code.sh <name> [<name> ...]
set -uo pipefail
. "$(dirname "$0")/env.sh"
S=$SFT_CODE; W=$SFT_WORK; P=$SFT_PYTHON
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= PYTHONPATH=$REPO
for name in "$@"; do
  echo "=== $name collect $(date -u +%T)"
  ($P "$S/prepare_more_code.py" collect "$name" | tail -1) || { echo "FAILED collect $name"; continue; }
  echo "=== $name verify $(date -u +%T)"
  (cd "$SFT_EVAL_DIR" && HF_HUB_OFFLINE=1 "$SFT_EVAL_PYTHON" "$S/verify_more_code.py" "$name" | tail -1) || { echo "FAILED verify $name"; continue; }
  echo "=== $name finalize $(date -u +%T)"
  ($P "$S/prepare_more_code.py" finalize "$name" | tail -1) || { echo "FAILED finalize $name"; continue; }
  $P -I "$S/analysis/leak_scan.py" --drop "$W/ext/process_entry" "$W/data_code_${name}_aligned_v2" | grep "=====\|dropped\|ROWS"
  echo "=== $name build done $(date -u +%T)"
done
