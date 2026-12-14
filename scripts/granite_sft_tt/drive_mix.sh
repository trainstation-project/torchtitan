#!/bin/bash
# Three-domain SFT (math + code + instruction following, Granite 4.2 chat format) end to end on one 8-GPU node:
# train config granite_3b_mix_sft, export the checkpoint every EVERY steps and at the end, and evaluate the
# steps in EVAL_STEPS on the same GPUs: AIME 2025/2026 and LiveCodeBench v6 (post_train_eval/reasoning,
# reference setting), then IFEval and IFBench (post_train_eval/instruction_following).
#
#   RUN=<name> [EVERY=3600] [EVAL_STEPS="3600 <last>"] nohup drive_mix.sh >> <log> 2>&1 &
#
# All state is on disk: rerun the same command after a crash or a node preemption and it continues from the
# newest checkpoint. Start it from a plain shell of the image (its own vLLM serves the evals).
# NO_EVAL=1 trains and exports only. TRAIN_ARGS: extra trainer flags. TOTAL: steps (default: the config's).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
REPO=$(cd "$HERE/../.." && pwd); W=$SFT_ROOT/work
RUN=${RUN:?set RUN}; EVERY=${EVERY:-3600}
export SFT_ASSETS=${SFT_ASSETS:-$W/models/granite-4.1-3b-base-chatml} SFT_MIX_DIR=${SFT_MIX_DIR:-$W/data42}
export SFT_IF_TRAIN=${SFT_IF_TRAIN:-$W/data/if-sft-v2/pretokenized/data.parquet}
export SFT_IF_HOLDOUT=${SFT_IF_HOLDOUT:-$W/data/if-sft-v2/pretokenized/holdout_control.parquet}
[[ -n ${TOTAL:-} ]] && export SFT_STEPS=$TOTAL
TOTAL=$( (. "$HERE/env.sh" && ROCR_VISIBLE_DEVICES= python -c "from granite_tt import config_registry as C; print(C.granite_3b_mix_sft().training.steps)") 2> /dev/null | tail -1)
[[ $TOTAL =~ ^[0-9]+$ ]] || { echo "could not read the step count of granite_3b_mix_sft"; exit 1; }
export SFT_STEPS=$TOTAL
EVAL_STEPS=${EVAL_STEPS:-"$EVERY $TOTAL"}
BENCHMARKS=${BENCHMARKS:-aime25,aime26,lcb_v6}
RUN_DIR=$SFT_ROOT/runs/$RUN
mkdir -p "$RUN_DIR"
echo "=== $(date -u +%FT%TZ) $RUN: $TOTAL steps, export every $EVERY, evals at: $EVAL_STEPS ==="

latest() {  # newest fully written checkpoint step, 0 if none
  local d s=0 n
  for d in "$RUN_DIR"/checkpoint/step-*/; do
    [[ -f $d/.metadata ]] || continue
    n=${d%/}; n=${n##*step-}
    (( n > s )) && s=$n
  done
  echo "$s"
}
export_step() {  # the starting folder's tokenizer and Granite 4.2 chat template go with the weights
  local s=$1 out=$RUN_DIR/hf/step-$1
  [[ -f $out/config.json ]] && return 0
  rm -rf "$out.tmp"
  (. "$HERE/env.sh" && ROCR_VISIBLE_DEVICES= python "$HERE/export_native.py" "$RUN_DIR/checkpoint/step-$s" "$out.tmp" "$SFT_ASSETS" --template keep) \
    && python3 -I "$REPO/scripts/skyrl/finalize_export.py" "$out.tmp" "$SFT_ASSETS" && mv "$out.tmp" "$out"
}
evaluate() {
  local s=$1 b missing=0
  [[ -n ${NO_EVAL:-} || " $EVAL_STEPS " != *" $s "* ]] && return 0
  for b in ${BENCHMARKS//,/ }; do grep -qs "\"$b/pass@1\"" "$RUN_DIR/eval/step-$s/wandb_metrics.json" || missing=1; done
  if (( missing )); then
    echo "=== $(date -u +%FT%TZ) evaluating step $s on $BENCHMARKS ==="
    (cd "$REPO/post_train_eval/reasoning" && HF_HOME=$W/hf .venv/bin/python -m eval prepare --benchmarks "$BENCHMARKS") || return 1
    SFT_WORK=$W SFT_EVAL_DIR=$REPO/post_train_eval/reasoning HF_HOME=$W/hf WANDB_KEY_FILE=/nonexistent \
      GPU=0,1,2,3,4,5,6,7 DP=8 CONCURRENCY=${EVAL_CONCURRENCY:-150} PARALLEL_BENCH=1 KEEP_HF=1 BENCHMARKS=$BENCHMARKS \
      bash "$REPO/scripts/granite_reasoning_sft/eval_ckpt.sh" "$RUN_DIR" "$s" || return 1
  fi
  echo "=== $(date -u +%FT%TZ) evaluating step $s on IFEval and IFBench ==="
  bash "$HERE/eval_if.sh" "$RUN_DIR/eval-if" "$RUN-step-$s:$RUN_DIR/hf/step-$s"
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
  SFT_STOP_AT_STEP=$next bash "$HERE/run.sh" "$RUN" granite_3b_mix_sft ${TRAIN_ARGS:-}
  new=$(latest)
  if (( new > s )); then fails=0; else bail "no new checkpoint after training from step $s"; fi
done
echo "=== $(date -u +%FT%TZ) all done: $RUN, $TOTAL steps ==="
