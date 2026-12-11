#!/usr/bin/env bash
# Train (or resume) one Granite 4.1 3B base SFT run.
#
#   RUN_NAME=<name> run_sft.sh [extra torchtitan args...]
#
# Rerunning the same command resumes from the newest checkpoint in
# $SFT_WORK/runs/<name>/checkpoint and continues the same wandb run.
# Runs in the background; log: $SFT_WORK/logs/<name>.log
# wandb is used if WANDB_API_KEY is set or the file WANDB_KEY_FILE (default ~/.wandb_key)
# exists; NO_WANDB=1 turns it off.
set -euo pipefail
. "$(dirname "$0")/env.sh"
RUN_NAME=${RUN_NAME:?set RUN_NAME}
GPUS=${GPUS:-0,1,2,3,4,5,6}
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
export SFT_NUM_GPUS=$NPROC
RUN_DIR=$SFT_WORK/runs/$RUN_NAME
LOG=$SFT_LOGS/$RUN_NAME.log
mkdir -p "$RUN_DIR" "$(dirname "$LOG")"

cd "$REPO"
export PYTHONPATH=$REPO:$SFT_CODE
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Without this the per-step lines reach the shared-disk log only when the run ends.
export PYTHONUNBUFFERED=1
WANDB_ARGS=()
KEY_FILE=${WANDB_KEY_FILE:-$HOME/.wandb_key}
if [[ ( -n ${WANDB_API_KEY:-} || -s $KEY_FILE ) && -z ${NO_WANDB:-} ]]; then
  WANDB_API_KEY=${WANDB_API_KEY:-$(cat "$KEY_FILE")}; export WANDB_API_KEY
  export WANDB_PROJECT=${WANDB_PROJECT:-granite-math-sft}
  export WANDB_RUN_ID=$RUN_NAME WANDB_RUN_NAME=$RUN_NAME WANDB_RUN_GROUP=$RUN_NAME
  export WANDB_RUN_JOB_TYPE=train WANDB_RESUME=allow
  export WANDB_DISABLE_GIT=true WANDB_DISABLE_CODE=true WANDB_SILENT=true
  WANDB_ARGS=(--metrics.enable-wandb)
else
  export WANDB_MODE=disabled
  echo "wandb disabled (no WANDB_API_KEY, no $KEY_FILE, or NO_WANDB set)"
fi

echo "=== $(date -u +%FT%TZ) launch: $* ===" >>"$LOG"
CUDA_VISIBLE_DEVICES=$GPUS nohup "$SFT_PYTHON" -m torch.distributed.run \
  --nproc_per_node="$NPROC" --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
  --local-ranks-filter 0 --role rank --tee 3 \
  "$SFT_CODE/tt_train.py" --module granite_sft --config granite41_3b_math_v4 \
  --compile.enable --dump-folder "$RUN_DIR" "${WANDB_ARGS[@]}" "$@" >>"$LOG" 2>&1 &
echo $! >"$RUN_DIR/train.pid"
echo "train pid $(cat "$RUN_DIR/train.pid"), log: $LOG"
