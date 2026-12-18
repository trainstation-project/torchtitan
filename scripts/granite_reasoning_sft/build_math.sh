#!/usr/bin/env bash
# Build data_math_<name>_aligned_v2 for the adapters of prepare_more_math.py (data already downloaded):
#   raw selection -> align (answer ends in one \boxed{}) -> clean (prompt = eval prompt) -> leak gate
#   -> all-row check against the eval's prompt builder and grader.
#   MAX_PER_PROBLEM=8 ./build_math.sh <name> [<name> ...]
set -uo pipefail
. "$(dirname "$0")/env.sh"
S=$SFT_CODE; W=$SFT_WORK; P=$SFT_PYTHON
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= PYTHONPATH=$REPO
for name in "$@"; do
  echo "=== $name raw $(date -u +%T)"
  if [[ -z ${SKIP_RAW:-} ]]; then
    ($P "$S/prepare_more_math.py" "$name" | tail -1) || { echo "FAILED raw $name"; continue; }
  fi
  ($P "$S/align_math.py" "$W/data_raw/math_$name" "$W/data_math_${name}_aligned" | tail -1) || { echo "FAILED align $name"; continue; }
  ($P "$S/clean_math.py" "$W/data_math_${name}_aligned" "$W/data_math_${name}_aligned_v2" | tail -1) || { echo "FAILED clean $name"; continue; }
  $P -I "$S/analysis/leak_scan.py" --drop "$W/ext/process_entry" "$W/data_math_${name}_aligned_v2" | grep "=====\|dropped\|ROWS"
  (cd "$SFT_EVAL_DIR" && "$SFT_EVAL_PYTHON" "$S/analysis/check_math_eval.py" "$W/data_math_${name}_aligned_v2" | tail -25)
  echo "=== $name build done $(date -u +%T)"
done
