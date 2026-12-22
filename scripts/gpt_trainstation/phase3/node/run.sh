#!/bin/bash
# One Phase 3 training segment on this node (8x MI355X), in the foreground.
#   run.sh <run name> <data folder> [torchtitan args...]
# Starts from $CKPT (default: the Phase 1 final checkpoint) and resumes from the newest checkpoint of
# $P3/runs/<run name> when there is one. WANDB=1 logs to W&B (key read from the keys file, never printed).
# Log: $P3/logs/<run name>.log
set -u
. /mnt/shared/charlie/phase3/env.sh
RUN=$1; DATA=$2; shift 2
export CKPT=${CKPT:-$CKPT_PHASE1} DATA
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
WANDB_ARGS=()
if [[ ${WANDB:-0} == 1 && -f /mnt/shared/charlie/.keys.env ]]; then
  set -a; . /mnt/shared/charlie/.keys.env; set +a
  export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_TEAM=trainstation-team WANDB_PROJECT=${WANDB_PROJECT:-phase3-prep}
  export WANDB_RUN_ID=$RUN WANDB_RUN_NAME=$RUN WANDB_RESUME=allow
  export WANDB_DISABLE_GIT=true WANDB_DISABLE_CODE=true WANDB_SILENT=true WANDB_DIR=/mnt/nvme/charlie-p3
  WANDB_ARGS=(--metrics.enable_wandb)
else
  export WANDB_MODE=disabled
fi
RUN_DIR=$P3/runs/$RUN; LOG=$P3/logs/$RUN.log
mkdir -p "$RUN_DIR" "$P3/logs"
echo $$ > "$RUN_DIR/run.pid"
{ echo "=== $(date -u +%FT%TZ) launch: ckpt $CKPT data $DATA args: $*"; git -C "$TT" log --oneline -1; } >> "$LOG"
bash "$TT/scripts/gpt_trainstation/phase3/midtrain_phase3.sh" --dump_folder "$RUN_DIR" "${WANDB_ARGS[@]}" "$@" >> "$LOG" 2>&1
RC=$?
echo "exit $RC" >> "$LOG"
exit $RC
