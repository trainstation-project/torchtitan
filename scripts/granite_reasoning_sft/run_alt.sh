#!/usr/bin/env bash
# Train on all 8 GPUs and pause every EVAL_EVERY steps for a full-context AIME
# validation on the same 8 GPUs.
#
#   RUN_NAME=<name> TOTAL_STEPS=<n> EVAL_EVERY=<n> [EVAL_STEP0=1] \
#     SFT_SEQ_LEN=131072 SFT_ROWS_PER_RANK=1 SFT_VAL_STEPS=8 \
#     nohup ./run_alt.sh >> <name>.alt.log 2>&1 &
#
# Each training segment runs run_sft.sh with SFT_STOP_AT_STEP, which ends the
# loop after the checkpoint of that step without changing the LR schedule. The
# validation (eval_ckpt.sh: 131072 context, no output cap, both benchmarks at
# once) then uses the freed GPUs. EVAL_BENCHMARKS (aime25,aime26) are run at
# every validation, FINAL_BENCHMARKS (aime25,aime26,lcb_v6) at the last step. For smoke tests: TRAIN_ARGS (extra trainer
# flags), EVAL_MAX_TOKENS, LIMIT, NUM_SAMPLES, NO_WANDB. All state is on disk, so rerunning the same
# command after a crash or preemption continues where it stopped.
set -uo pipefail
RUN_NAME=${RUN_NAME:?set RUN_NAME}; TOTAL=${TOTAL_STEPS:?set TOTAL_STEPS}; EVERY=${EVAL_EVERY:?set EVAL_EVERY}
. "$(dirname "$0")/env.sh"
SFT=$SFT_CODE
RUN_DIR=$SFT_WORK/runs/$RUN_NAME
# The trainer only writes checkpoints every 100 steps and at the last step, and
# a segment that ends without a checkpoint is lost.
(( EVERY % 100 == 0 )) || { echo "EVAL_EVERY=$EVERY must be a multiple of the checkpoint interval (100)"; exit 1; }
GPUS_ALL=0,1,2,3,4,5,6,7
export SFT_STEPS=$TOTAL
mkdir -p "$RUN_DIR"

latest() {  # newest fully written checkpoint step, 0 if none
  local d s=0 n
  for d in "$RUN_DIR"/checkpoint/step-*/; do
    [[ -f $d/.metadata ]] || continue
    n=${d%/}; n=${n##*step-}
    (( n > s )) && s=$n
  done
  echo "$s"
}
running() {  # PID 1 here never reaps orphans, so a finished trainer stays as a zombie
  [[ -d /proc/$1 && $(cut -d' ' -f3 "/proc/$1/stat" 2>/dev/null) != Z ]]
}
gpus_free() {  # true once every GPU has less than 8 GiB in use
  "$SFT_PYTHON" - <<'PY'
import sys, torch
used = [(t - f) / 2**30 for f, t in (torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count()))]
sys.exit(0 if max(used) < 8 else 1)
PY
}
wait_gpus() {
  local i
  for i in $(seq 30); do gpus_free && return 0; sleep 10; done
  echo "GPUs still in use after 5 minutes; not starting"; return 1
}
evaluate() {
  local s=$1 keep= benches=${EVAL_BENCHMARKS:-aime25,aime26} b missing=0
  (( s >= TOTAL )) && { keep=1; benches=${FINAL_BENCHMARKS:-aime25,aime26,lcb_v6}; }
  for b in ${benches//,/ }; do
    grep -qs "\"$b/pass@1\"" "$RUN_DIR/eval/step-$s/wandb_metrics.json" || missing=1
  done
  (( missing )) || return 0
  echo "=== $(date -u +%FT%TZ) validating step $s ==="
  wait_gpus || return 1
  GPU=$GPUS_ALL DP=8 MAX_TOKENS=${EVAL_MAX_TOKENS-} MAX_MODEL_LEN=131072 CONCURRENCY=${EVAL_CONCURRENCY:-150} \
    PARALLEL_BENCH=1 KEEP_HF=$keep BENCHMARKS=$benches "$SFT/eval_ckpt.sh" "$RUN_DIR" "$s"
}

# EVAL_MERGE_TAIL=1: a last segment shorter than half of EVAL_EVERY is trained together with the
# segment before it, so the multiple of EVAL_EVERY just before TOTAL_STEPS is not validated
# (EVAL_EVERY=300 TOTAL_STEPS=1300 validates 300, 600, 900 and 1300).
tail_merged() { [[ -n ${EVAL_MERGE_TAIL:-} ]] && (( $1 < TOTAL && TOTAL - $1 < EVERY / 2 )); }

fails=0
bail() { fails=$((fails + 1)); echo "failure $fails: $1"; (( fails >= 3 )) && { echo "=== giving up; needs a look ==="; exit 1; }; sleep 120; }

while true; do
  s=$(latest)
  if (( s == 0 )) && [[ -n ${EVAL_STEP0:-} ]]; then evaluate 0 || { bail "validation of step 0"; continue; }; fi
  if (( s > 0 && (s % EVERY == 0 || s >= TOTAL) )) && ! tail_merged "$s"; then
    evaluate "$s" || { bail "validation of step $s"; continue; }
  fi
  (( s >= TOTAL )) && break
  next=$(( (s / EVERY + 1) * EVERY )); (( next > TOTAL )) && next=$TOTAL
  tail_merged "$next" && next=$TOTAL
  echo "=== $(date -u +%FT%TZ) training $s -> $next ==="
  wait_gpus || { bail "GPUs busy before training"; continue; }
  # shellcheck disable=SC2086  # TRAIN_ARGS is a list of extra torchtitan flags
  SFT_STOP_AT_STEP=$next GPUS=$GPUS_ALL RUN_NAME=$RUN_NAME "$SFT/run_sft.sh" ${TRAIN_ARGS:-} || { bail "launch"; continue; }
  pid=$(cat "$RUN_DIR/train.pid")
  while running "$pid"; do sleep 20; done
  new=$(latest)
  if (( new > s )); then fails=0; else bail "no new checkpoint after training from step $s"; fi
done
echo "=== $(date -u +%FT%TZ) all done: $TOTAL steps trained and validated ==="
