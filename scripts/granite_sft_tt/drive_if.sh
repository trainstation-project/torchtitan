#!/bin/bash
# Instruction-following SFT end to end on one 8-GPU node: the three seeds of the recipe one after the other
# (2 epochs each), an HF export of each, their uniform weight average, then IFEval and IFBench of the average
# and of every seed (the protocol of post_train_eval/instruction_following).
#
#   [SEEDS="401 402 403"] [NAME=if] nohup drive_if.sh >> <log> 2>&1 &
#
# All state is on disk: rerun the same command after a crash or a node preemption and it continues from the
# newest checkpoint. Start it from a plain shell of the image (its own vLLM serves the evals).
# NO_EVAL=1 trains, exports and averages only. TRAIN_ARGS: extra trainer flags.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SFT_ROOT=${SFT_ROOT:?set SFT_ROOT: a directory on persistent storage for runs, logs and data}
REPO=$(cd "$HERE/../.." && pwd); W=$SFT_ROOT/work
NAME=${NAME:-if}; SEEDS=${SEEDS:-401 402 403}; TOTAL=${TOTAL:-19384}
export SFT_ASSETS=${SFT_ASSETS:-$W/models/granite-4.1-3b-base-chatml} SFT_STEPS=$TOTAL
export SFT_IF_TRAIN=${SFT_IF_TRAIN:-$W/data/if-sft-v2/pretokenized/data.parquet}
export SFT_IF_HOLDOUT=${SFT_IF_HOLDOUT:-$W/data/if-sft-v2/pretokenized/holdout_control.parquet}
IFE=$REPO/post_train_eval/instruction_following
# Stock attention: the documents are short (831 tokens on average), so the attention kernel is not the cost.
export FAST=${FAST:-0}

latest() {  # newest fully written checkpoint step of run dir $1, 0 if none
  local d s=0 n
  for d in "$1"/checkpoint/step-*/; do
    [[ -f $d/.metadata ]] || continue
    n=${d%/}; n=${n##*step-}
    (( n > s )) && s=$n
  done
  echo "$s"
}
tt() { (. "$HERE/env.sh" && ROCR_VISIBLE_DEVICES= "$@"); }

fails=0
bail() { fails=$((fails + 1)); echo "failure $fails: $1"; (( fails >= 5 )) && { echo "=== giving up; needs a look ==="; exit 1; }; sleep 60; }

EXPORTS=()
for seed in $SEEDS; do
  RUN=$NAME-s$seed; RUN_DIR=$SFT_ROOT/runs/$RUN; HF=$RUN_DIR/hf/final
  EXPORTS+=("$HF")
  while [[ ! -f $HF/config.json ]]; do
    s=$(latest "$RUN_DIR")
    if (( s >= TOTAL )); then
      rm -rf "$HF.tmp"
      tt python "$HERE/export_native.py" "$RUN_DIR/checkpoint/step-$s" "$HF.tmp" "$SFT_ASSETS" --template keep \
        && python3 -I "$REPO/scripts/skyrl/finalize_export.py" "$HF.tmp" "$SFT_ASSETS" && mv "$HF.tmp" "$HF" \
        || { bail "export of $RUN"; continue; }
      break
    fi
    echo "=== $(date -u +%FT%TZ) training $RUN from step $s ==="
    # shellcheck disable=SC2086
    SFT_SEED=$seed bash "$HERE/run.sh" "$RUN" granite_3b_if_sft ${TRAIN_ARGS:-}
    new=$(latest "$RUN_DIR")
    if (( new > s )); then fails=0; else bail "no new checkpoint after training $RUN from step $s"; fi
  done
done

SOUP=$SFT_ROOT/runs/$NAME-soup/hf/final
if (( ${#EXPORTS[@]} > 1 )) && [[ ! -f $SOUP/MERGE.json ]]; then
  rm -rf "$SOUP.tmp"
  tt python -I "$REPO/scripts/skyrl/soup.py" "$SOUP.tmp" "${EXPORTS[@]}" && mv "$SOUP.tmp" "$SOUP" || { echo "weight average failed"; exit 1; }
fi
[[ -n ${NO_EVAL:-} ]] && { echo "=== $(date -u +%FT%TZ) trained and exported: ${EXPORTS[*]} ==="; exit 0; }

# One model per GPU, two benchmarks each: the average first, then the seeds.
MODELS=(); (( ${#EXPORTS[@]} > 1 )) && MODELS+=("$NAME-soup:$SOUP")
for seed in $SEEDS; do MODELS+=("$NAME-s$seed:$SFT_ROOT/runs/$NAME-s$seed/hf/final"); done
OUT=$SFT_ROOT/runs/$NAME-eval
bash "$HERE/eval_if.sh" "$OUT" "${MODELS[@]}"; rc=$?
echo "=== $(date -u +%FT%TZ) all done (eval rc $rc) ==="
exit $rc
