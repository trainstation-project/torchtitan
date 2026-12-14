#!/usr/bin/env bash
# Validate one training checkpoint on AIME 2025 and AIME 2026 (5 runs each; other
# benchmarks of the eval harness, e.g. lcb_v6, through BENCHMARKS) and log to wandb. Resumable: every stage skips what is already on disk.
#
#   eval_ckpt.sh <run_dir> <step>
#
# <run_dir>/checkpoint/step-N  torchtitan checkpoint (may be purged after export);
#                              step 0 without a checkpoint means the base model
# <run_dir>/hf/step-N          exported HF weights (bf16), deleted after the eval
#                              unless KEEP_HF=1 or it is listed in KEEP_STEPS
# <run_dir>/eval/step-N        samples, scores, summaries, wandb_metrics.json
#
# Env: BENCHMARKS (aime25,aime26), GPU (default 7; a comma list with DP=<count> spreads one engine per GPU),
#      PORT (8107), MAX_TOKENS (empty = all context left after the prompt),
#      MAX_MODEL_LEN (131072), CONCURRENCY (80), NUM_SAMPLES (5),
#      PARALLEL_BENCH (set: run the two benchmarks concurrently, CONCURRENCY each),
#      TAG (suffix for a second eval of the same step, e.g. _full: results go to
#      eval/step-N_full and wandb metrics to aime25_full/*), LIMIT (smoke tests),
#      WANDB_PROJECT, WANDB_TEAM, TEMPERATURE (1.0), TOP_P (0.95).
#      SEED (sample i uses SEED+i, default 0; needs a TAG: a repeat eval with new samples, e.g. TAG=_seed5 SEED=5).
# The defaults are the reference ("final-eval") setting: 131072 context, no output cap,
# temperature 1.0, top_p 0.95, 5 samples. Any other setting is refused unless it has a TAG,
# so an untagged eval/step-N directory always holds reference numbers.
set -euo pipefail
RUN_DIR=${1:?run dir}; STEP=${2:?step}
RUN_NAME=$(basename "$RUN_DIR")
GPU=${GPU:-7}; DP=${DP:-1}; PORT=${PORT:-8107}; TAG=${TAG:-}
# A run with the file <run_dir>/EVAL_ELSEWHERE is evaluated by an eval node (EVAL_WORKER=1), not by its driver.
if [[ -z ${EVAL_WORKER:-} && -z $TAG && -f $RUN_DIR/EVAL_ELSEWHERE ]]; then
  echo "step $STEP of $RUN_NAME is evaluated elsewhere ($RUN_DIR/EVAL_ELSEWHERE)"; exit 0
fi
MAX_TOKENS=${MAX_TOKENS-}; CONCURRENCY=${CONCURRENCY:-80}; NUM_SAMPLES=${NUM_SAMPLES:-5}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
TEMPERATURE=${TEMPERATURE:-1.0}; TOP_P=${TOP_P:-0.95}
if [[ -z $TAG && ( $TEMPERATURE != 1.0 || $TOP_P != 0.95 || -n $MAX_TOKENS || $MAX_MODEL_LEN != 131072 \
      || $NUM_SAMPLES != 5 || -n ${LIMIT:-} || -n ${SEED:-} ) ]]; then
  echo "refusing a non-reference eval without a TAG: temperature $TEMPERATURE, top_p $TOP_P," \
       "max_tokens '$MAX_TOKENS', context $MAX_MODEL_LEN, samples $NUM_SAMPLES, limit '${LIMIT:-}'"
  exit 1
fi
. "$(dirname "$0")/env.sh"
SFT=$SFT_CODE
EVAL=$SFT_EVAL_DIR
HF_DIR=$RUN_DIR/hf/step-$STEP
OUT=$RUN_DIR/eval
NAME=$RUN_NAME-step-$STEP$TAG
export LOG_DIR=$SFT_LOGS/eval
mkdir -p "$LOG_DIR" "$OUT"

BENCHMARKS=${BENCHMARKS:-aime25,aime26}
done_all=1
for b in ${BENCHMARKS//,/ }; do
  grep -qs "\"$b$TAG/pass@1\"" "$OUT/step-$STEP$TAG/wandb_metrics.json" || done_all=0
done
if (( done_all )) && [[ -z ${FORCE:-} ]]; then
  echo "step $STEP already evaluated on $BENCHMARKS"; exit 0
fi
if [[ ! -f $HF_DIR/config.json ]]; then
  rm -rf "$HF_DIR.tmp"
  if [[ $STEP == 0 && ! -d $RUN_DIR/checkpoint/step-0 ]]; then
    # Step 0 is the untouched base model: link its files, add the serving template.
    mkdir -p "$HF_DIR.tmp"
    cp -a "$SFT_WORK"/assets/granite-4.1-3b-base/. "$HF_DIR.tmp"/
    rm -f "$HF_DIR.tmp/chat_template.jinja"
    (cd "$SFT" && "$SFT_PYTHON" -c "import sys, export_hf; open(sys.argv[1], 'w').write(export_hf.SERVING_TEMPLATE)" "$HF_DIR.tmp/chat_template.jinja")
  else
    "$SFT_PYTHON" "$SFT/export_hf.py" "$RUN_DIR/checkpoint/step-$STEP" "$HF_DIR.tmp"
  fi
  mv "$HF_DIR.tmp" "$HF_DIR"
fi

# Prompt (~1K tokens) plus the output cap must fit in the served context.
CUDA_VISIBLE_DEVICES=$GPU NAME=$NAME TP=1 DP=$DP PORT=$PORT \
  MAX_MODEL_LEN=$MAX_MODEL_LEN REASONING_PARSER=deepseek_r1 \
  "$EVAL/scripts/serve_vllm.sh" "$HF_DIR"
trap 'PORT=$PORT "$EVAL/scripts/serve_vllm.sh" stop || true' EXIT

cd "$EVAL"
run_bench() {
  "$SFT_EVAL_PYTHON" -m eval run --benchmarks "$1" --model "$NAME" \
    --base-url "http://127.0.0.1:$PORT/v1" --run-name "step-$STEP$TAG" --output-root "$OUT" \
    --num-samples "$NUM_SAMPLES" --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"} --concurrency "$CONCURRENCY" ${LIMIT:+--limit "$LIMIT"} ${SEED:+--seed "$SEED"}
}
if [[ -n ${PARALLEL_BENCH:-} ]]; then
  # Long generations are bound by per-stream speed, so run the benchmarks at once.
  pids=()
  for b in ${BENCHMARKS//,/ }; do run_bench "$b" & pids+=($!); done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  (( rc == 0 )) || { echo "a benchmark client failed"; exit 1; }
else
  run_bench "$BENCHMARKS"
fi

"$SFT_PYTHON" "$SFT/log_eval_wandb.py" "$OUT/step-$STEP$TAG" "$STEP" "$RUN_NAME" "$TAG"
if [[ -z ${KEEP_HF:-} && " ${KEEP_STEPS:-} " != *" $STEP "* ]]; then rm -rf "$HF_DIR"; fi
