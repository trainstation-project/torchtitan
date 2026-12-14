#!/bin/bash
# Math or code SFT end to end on one 8-GPU node: train to TOTAL steps, pausing every EVERY steps to export the
# checkpoint and evaluate it on the same GPUs (the protocol of scripts/granite_reasoning_sft/run_alt.sh).
#
#   DOMAIN=math|code RUN=<name> [TOTAL=4800] [EVERY=1600] nohup drive_reasoning.sh >> <log> 2>&1 &
#
# All state is on disk: rerun the same command after a crash or a node preemption and it continues from the
# newest checkpoint. Start it from a plain shell of the image (its own vLLM serves the evals); the trainer
# gets its environment from run.sh. NO_EVAL=1 trains and exports only. TRAIN_ARGS: extra trainer flags.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
REPO=$(cd "$HERE/../.." && pwd); W=$SFT_ROOT/work
RUN=${RUN:?set RUN}; DOMAIN=${DOMAIN:?math or code}; TOTAL=${TOTAL:-4800}; EVERY=${EVERY:-1600}
case $DOMAIN in
  math) export SFT_DATA_DIR=${SFT_DATA_DIR:-$W/data_math_speciale_k4_v1}; BENCHMARKS=${BENCHMARKS:-aime25,aime26} ;;
  code) export SFT_DATA_DIR=${SFT_DATA_DIR:-$W/data_code_pool4_aligned_v2}; BENCHMARKS=${BENCHMARKS:-lcb_v6} ;;
  *) echo "DOMAIN must be math or code"; exit 1 ;;
esac
export SFT_ASSETS=${SFT_ASSETS:-$W/assets/granite-4.1-3b-base} SFT_STEPS=$TOTAL
RUN_DIR=$SFT_ROOT/runs/$RUN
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
export_step() {
  local s=$1 out=$RUN_DIR/hf/step-$1
  [[ -f $out/config.json ]] && return 0
  rm -rf "$out.tmp"
  (. "$HERE/env.sh" && ROCR_VISIBLE_DEVICES= python "$HERE/export_native.py" "$RUN_DIR/checkpoint/step-$s" "$out.tmp" "$SFT_ASSETS") \
    && mv "$out.tmp" "$out"
}
evaluated() {
  local b
  for b in ${BENCHMARKS//,/ }; do grep -qs "\"$b/pass@1\"" "$RUN_DIR/eval/step-$1/wandb_metrics.json" || return 1; done
}
evaluate() {  # the reference setting of eval_ckpt.sh: 131072 context, no output cap, T 1.0, top-p 0.95, 5 samples
  [[ -n ${NO_EVAL:-} ]] && return 0
  evaluated "$1" && return 0
  echo "=== $(date -u +%FT%TZ) evaluating step $1 on $BENCHMARKS ==="
  # Datasets (cached under HF_HOME) and the LiveCodeBench sandbox, which is on the pod's own disk.
  (cd "$REPO/post_train_eval/reasoning" && HF_HOME=$W/hf .venv/bin/python -m eval prepare --benchmarks "$BENCHMARKS") || return 1
  SFT_WORK=$W SFT_EVAL_DIR=$REPO/post_train_eval/reasoning HF_HOME=$W/hf WANDB_KEY_FILE=/nonexistent \
    GPU=0,1,2,3,4,5,6,7 DP=8 CONCURRENCY=${EVAL_CONCURRENCY:-150} PARALLEL_BENCH=1 KEEP_HF=1 BENCHMARKS=$BENCHMARKS \
    bash "$REPO/scripts/granite_reasoning_sft/eval_ckpt.sh" "$RUN_DIR" "$1"
}

fails=0
bail() { fails=$((fails + 1)); echo "failure $fails: $1"; (( fails >= 5 )) && { echo "=== giving up; needs a look ==="; exit 1; }; sleep 60; }
while true; do
  s=$(latest)
  if (( s > 0 && (s % EVERY == 0 || s >= TOTAL) )); then
    export_step "$s" || { bail "export of step $s"; continue; }
    evaluate "$s" || { bail "eval of step $s"; continue; }
  fi
  (( s >= TOTAL )) && break
  next=$(( (s / EVERY + 1) * EVERY )); (( next > TOTAL )) && next=$TOTAL
  echo "=== $(date -u +%FT%TZ) training $s -> $next ==="
  # shellcheck disable=SC2086
  SFT_STOP_AT_STEP=$next bash "$HERE/run.sh" "$RUN" granite_3b_reasoning_sft ${TRAIN_ARGS:-}
  new=$(latest)
  if (( new > s )); then fails=0; else bail "no new checkpoint after training from step $s"; fi
done
echo "=== $(date -u +%FT%TZ) all done: $RUN, $TOTAL steps ==="
