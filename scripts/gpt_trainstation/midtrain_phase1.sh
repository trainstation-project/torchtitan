#!/usr/bin/env bash
# Phase 1 midtraining (32K context) of the 1T-token 3.5B checkpoint on a dolmino/longmino blend,
# with document masking, cost-balanced micro-batches and HipKittens attention on MI355X.
#
# Usage (from anywhere):
#   CKPT=<download>/checkpoint/step-136000 \
#   HIPKITTENS_LIB=<Primus-Turbo build>/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so \
#     scripts/gpt_trainstation/midtrain_phase1.sh [extra trainer args]
#
# Environment:
#   CKPT             (required) DCP step folder of the starting checkpoint (absolute path)
#   HIPKITTENS_LIB   (required) Primus-Turbo extension with the HipKittens attention ops
#   BLEND            blend file of "<weight> <prefix>" lines
#                    (default scripts/gpt_trainstation/blends/phase1-32k-d80-l20.txt)
#   DATA_ROOT        local copy of the data-v1-1 bucket: msc://data-v1-1/... prefixes are read
#                    from $DATA_ROOT/... instead (unset reads msc:// through multi-storage-client)
#   DATA_CACHE_PATH  sample index cache (default ./outputs/megatron-cache/<blend name>)
#   BALANCE_WINDOW   global micro-batches per cost-balancing window (default 32; 0 disables)
#   NGPU, LOG_RANK   forwarded to run_train.sh (defaults 8 and 0)
#   CONFIG           config_registry function (default gpt_trainstation_4b_midtrain_32k;
#                    gpt_trainstation_4b_midtrain_32k_resume continues the pretraining run's optimizer and LR)
#   TUNABLEOP_RESULTS  a TunableOp results file from scripts/gpt_trainstation/tunableop/ for the run's
#                    micro-batch size (see the README there); unset uses the default GEMM kernels
#
# The full phase is 29,802 steps of 4M tokens (125B tokens): --training.steps 29802.
# To save checkpoints add --checkpoint.no-load-only (and --checkpoint.interval N); the config
# loads the model only and saves nothing by default.

set -euo pipefail

: "${CKPT:?CKPT is required: the starting DCP step folder}"
: "${HIPKITTENS_LIB:?HIPKITTENS_LIB is required: Primus-Turbo _C*.so with HipKittens attention}"

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

BLEND="${BLEND:-scripts/gpt_trainstation/blends/phase1-32k-d80-l20.txt}"
NAME="$(basename "${BLEND}" .txt)"
PREFIXES="$(awk '{print $2}' "${BLEND}")"
if [[ -n "${DATA_ROOT:-}" ]]; then
    PREFIXES="$(sed "s#^msc://data-v1-1#${DATA_ROOT}#" <<< "${PREFIXES}")"
fi
DATA_PATHS="$(paste -sd, <<< "${PREFIXES}")"
read -r -a WEIGHTS <<< "$(awk '{print $1}' "${BLEND}" | paste -sd' ')"

TOKENIZER_REPO="trainstation-project/deepseek-v4-d1-tokenizer-digit-split"
if [[ ! -f "assets/hf/${TOKENIZER_REPO#*/}/tokenizer.json" ]]; then
    python scripts/download_hf_assets.py --repo_id "${TOKENIZER_REPO}" --assets tokenizer
fi

# MegatronDataLoader compiles C++ helpers on first use, which needs ninja on PATH.
if ! command -v ninja >/dev/null; then
    NINJA_BIN_DIR="$(python -c 'import ninja; print(ninja.BIN_DIR)')"
    export PATH="${NINJA_BIN_DIR}:${PATH}"
fi

export TT_HIPKITTENS_ATTN=1 HIPKITTENS_LIB
if [[ -n "${TUNABLEOP_RESULTS:-}" ]]; then
    # One read-only copy per local GPU, private to this run (TunableOp reads results<device>.csv).
    TUNE_DIR="$(mktemp -d)"
    for ((i = 0; i < ${NGPU:-8}; i++)); do cp "${TUNABLEOP_RESULTS}" "${TUNE_DIR}/results${i}.csv"; done
    export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
    export PYTORCH_TUNABLEOP_FILENAME="${TUNE_DIR}/results%d.csv"
fi
MODULE=gpt_trainstation CONFIG="${CONFIG:-gpt_trainstation_4b_midtrain_32k}" exec ./run_train.sh \
    --checkpoint.initial_load_path "${CKPT}" \
    --dataloader.data_paths "${DATA_PATHS}" \
    --dataloader.data_weights "${WEIGHTS[@]}" \
    --dataloader.document_masking \
    --dataloader.balance_window "${BALANCE_WINDOW:-32}" \
    --dataloader.data_cache_path "${DATA_CACHE_PATH:-./outputs/megatron-cache/${NAME}}" \
    "$@"
