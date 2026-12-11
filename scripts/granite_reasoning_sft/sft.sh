#!/usr/bin/env bash
# Reproduce the best SFT run of one domain: full fine-tune of ibm-granite/granite-4.1-3b-base for
# 3 passes over the domain's set, with the reference eval at the end of every pass.
#
#   ./setup.sh                                  # once
#   nohup ./sft.sh math > math.log 2>&1 &       # AIME 2025 / 2026:  62.7 / 62.7 after pass 3
#   nohup ./sft.sh code > code.log 2>&1 &       # LiveCodeBench v6:  33.7, 37.1 after passes 1, 2
#
# Rerunning the same command resumes from the newest checkpoint (safe on preemptible nodes).
#
# Data: train-*.parquet + heldout.parquet in DATA_DIR. If DATA_DIR is empty it is downloaded from
# DATA_REPO (Hugging Face dataset; export HF_TOKEN if the repo is private). ./prepare_data.sh builds
# the same set from the public sources (DATA.md).
#
# Needs 8 GPUs with about 100 GB each (measured on 8x MI355X: 15 s per step, about 20 h of training
# plus 1 h per eval). Results: $SFT_WORK/runs/$RUN_NAME/eval/step-*/<benchmark>/summary.json
set -euo pipefail
. "$(dirname "$0")/env.sh"
DOMAIN=${1:?usage: sft.sh math|code}

case $DOMAIN in
  math) DATA_DIR=${DATA_DIR:-$SFT_WORK/data_math_speciale_k4_v1};   BENCH=aime25,aime26
        DATA_REPO=${DATA_REPO:-shuo-yuan/granite-sft-math-speciale-k4}
        export RUN_NAME=${RUN_NAME:-granite41-3b-math-speciale-k4-4800-32k} ;;
  code) DATA_DIR=${DATA_DIR:-$SFT_WORK/data_code_pool4_aligned_v2}; BENCH=lcb_v6
        DATA_REPO=${DATA_REPO:-shuo-yuan/granite-sft-code-pool4}
        export RUN_NAME=${RUN_NAME:-granite41-3b-code-pool4-4800-32k} ;;
  *) echo "usage: sft.sh math|code"; exit 1 ;;
esac

if [[ ! -f $DATA_DIR/train-00000.parquet ]]; then
  "$SFT_PYTHON" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2])' "$DATA_REPO" "$DATA_DIR"
fi
[[ -f $DATA_DIR/train-00000.parquet ]] || { echo "no data in $DATA_DIR"; exit 1; }
[[ -f $SFT_WORK/assets/granite-4.1-3b-base/config.json ]] || { echo "run ./setup.sh first"; exit 1; }

# Hyperparameters (the same for both domains).
export SFT_DATA_DIR=$DATA_DIR SFT_HELDOUT=$DATA_DIR/heldout.parquet
export SFT_LR=${SFT_LR:-1e-5}                 # peak; 60 warmup steps, cosine to 0.1x at TOTAL_STEPS
export SFT_SEQ_LEN=${SFT_SEQ_LEN:-32768}      # tokens per packed row
export SFT_ROWS_PER_RANK=${SFT_ROWS_PER_RANK:-4}   # x 8 GPUs = 32 rows = 1,048,576 tokens per step
export TOTAL_STEPS=${TOTAL_STEPS:-4800}       # 5.03B tokens = 3 passes (1.68B math, 1.64B code per pass)
export EVAL_EVERY=${EVAL_EVERY:-1600}         # evaluate at the end of every pass
export KEEP_STEPS=${KEEP_STEPS:-"1600 3200"} SFT_VAL_STEPS=${SFT_VAL_STEPS:-4}
export EVAL_BENCHMARKS=${EVAL_BENCHMARKS:-$BENCH} FINAL_BENCHMARKS=${FINAL_BENCHMARKS:-$BENCH}
# Fixed in granite_sft/config_registry.py (config granite41_3b_math_v4, used for both domains):
# AdamW betas 0.9 / 0.95, weight decay 0.01, grad clip 1.0, loss on the assistant turn only,
# checkpoint every 100 steps.
# Eval (eval_ckpt.sh): vLLM, 131,072 context, no max_tokens, temperature 1.0, top-p 0.95, 5 samples
# per problem, a truncated answer counts as wrong.

exec "$SFT_CODE/run_alt.sh"
