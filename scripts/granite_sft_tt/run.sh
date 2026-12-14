#!/bin/bash
# One TorchTitan training segment on this node (8x MI355X by default), in the foreground.
#   run.sh <run name> <config of module granite_tt, or module:config> [torchtitan args...]
# Resumes from the newest checkpoint in $SFT_ROOT/runs/<run name>/checkpoint when there is one.
# Env: GPUS (default 0..7), FAST=1 (default) for PR #36's fast path (HipKittens attention, Inductor tuning),
# WANDB=1 to log to W&B: WANDB_API_KEY from the environment, or from the file SFT_KEYS_FILE (sourced, never printed).
# Log: $SFT_ROOT/logs/<run name>.log (rank 0) and .d/ (every rank).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/env.sh"
RUN=$1; CONFIG=$2; shift 2
MODULE=granite_tt; [[ $CONFIG == *:* ]] && { MODULE=${CONFIG%%:*}; CONFIG=${CONFIG#*:}; }
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
NGPU=$(echo "$GPUS" | tr "," "\n" | wc -l)
export ROCR_VISIBLE_DEVICES=$GPUS
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
if [[ ${FAST:-1} == 1 ]]; then
  export TT_HIPKITTENS_ATTN=1 TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1
fi
WANDB_ARGS=()
if [[ ${WANDB:-0} == 1 && -n ${SFT_KEYS_FILE:-} && -f ${SFT_KEYS_FILE:-} ]]; then set -a; . "$SFT_KEYS_FILE"; set +a; fi
if [[ ${WANDB:-0} == 1 && -n ${WANDB_API_KEY:-} ]]; then
  export WANDB_PROJECT=${WANDB_PROJECT:-sft-repro-tt} WANDB_RUN_ID=$RUN WANDB_RUN_NAME=$RUN WANDB_RESUME=allow
  export WANDB_DISABLE_GIT=true WANDB_DISABLE_CODE=true WANDB_SILENT=true WANDB_DIR=$SFT_SCRATCH
  WANDB_ARGS=(--metrics.enable_wandb)
else
  export WANDB_MODE=disabled
fi
RUN_DIR=$SFT_ROOT/runs/$RUN; LOG=$SFT_ROOT/logs/$RUN.log
mkdir -p "$RUN_DIR" "$SFT_ROOT/logs"
echo $$ > "$RUN_DIR/run.pid"   # stop.sh ends this process and the trainer under it
cd "$TT_REPO"
{ echo "=== $(date -u +%FT%TZ) launch: gpus $GPUS module $MODULE config $CONFIG args: $*"; env | grep -E "^(TT_|SFT_|HIPKITTENS|TORCHINDUCTOR_COORD|PYTORCH_)" | sort; git -C "$TT_REPO" log --oneline -1 2> /dev/null || echo "(not a git checkout)"; } >> "$LOG"
PORT=$((29700 + ${GPUS%%,*}))
python -m torch.distributed.run \
    --nnodes=1 --nproc_per_node="$NGPU" --rdzv-id "tt-$RUN" --rdzv_backend c10d --rdzv_endpoint="127.0.0.1:$PORT" \
    --local_addr 127.0.0.1 --log-dir "${LOG%.log}.d" --local-ranks-filter 0 --role rank --tee 3 \
    "$HERE/tt_train.py" --module "$MODULE" --config "$CONFIG" --dump-folder "$RUN_DIR" "${WANDB_ARGS[@]}" "$@" >> "$LOG" 2>&1
RC=$?
echo "exit $RC" >> "$LOG"
exit $RC
