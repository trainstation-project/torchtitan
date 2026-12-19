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
#   CONFIG           config_registry function (default gpt_trainstation_4b_midtrain_32k_resume: continues the
#                    pretraining run's optimizer and LR; gpt_trainstation_4b_midtrain_32k restarts them). With a
#                    *_resume config the first launch (no checkpoint in <dump_folder>/checkpoint yet) adds
#                    --checkpoint.exclude_from_loading dataloader,lr_scheduler,train_state; relaunches load
#                    the run's own checkpoint in full
#   TUNABLEOP_RESULTS  TunableOp results file (default: the file in scripts/gpt_trainstation/tunableop/ for
#                    the run's micro-batch size, 1x32K with --training.num_tokens_per_microbatch_per_dp_rank
#                    32768, else 4x32K; none uses the default GEMM kernels)
#
# The full phase is 125B tokens: gpt_trainstation_4b_midtrain_32k_resume runs 17,030 steps of 7,340,032 tokens
# (its default); gpt_trainstation_4b_midtrain_32k needs --training.steps 29802 (4M tokens per step).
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
TUNABLEOP_RESULTS="${TUNABLEOP_RESULTS-auto}"
if [[ "${TUNABLEOP_RESULTS}" == auto ]]; then
    if [[ " $* " =~ num_tokens_per_microbatch_per_dp_rank[=\ ]32768[\ ] ]]; then
        TUNABLEOP_RESULTS=scripts/gpt_trainstation/tunableop/results_mi355x_1x32k.csv
    else
        TUNABLEOP_RESULTS=scripts/gpt_trainstation/tunableop/results_mi355x_4x32k.csv
    fi
fi
if [[ -n "${TUNABLEOP_RESULTS}" && "${TUNABLEOP_RESULTS}" != none ]]; then
    # One read-only copy per local GPU, private to this run (TunableOp reads results<device>.csv).
    TUNE_DIR="$(mktemp -d)"
    for ((i = 0; i < ${NGPU:-8}; i++)); do cp "${TUNABLEOP_RESULTS}" "${TUNE_DIR}/results${i}.csv"; done
    export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
    export PYTORCH_TUNABLEOP_FILENAME="${TUNE_DIR}/results%d.csv"
fi
CONFIG="${CONFIG:-gpt_trainstation_4b_midtrain_32k_resume}"
FIRST_LAUNCH_ARGS=()
if [[ "${CONFIG}" == *_resume ]]; then
    # The pretraining run's data loader, LR schedule and step must not load into this run, but a
    # relaunch must restore this run's own: exclude them only while it has no checkpoint yet.
    DUMP=./outputs
    prev=
    for a in "$@"; do
        case "${prev}" in --dump_folder | --dump-folder) DUMP="${a}" ;; esac
        case "${a}" in --dump_folder=* | --dump-folder=*) DUMP="${a#*=}" ;; esac
        prev="${a}"
    done
    if ! compgen -G "${DUMP}/checkpoint/step-*/.metadata" >/dev/null; then
        FIRST_LAUNCH_ARGS=(--checkpoint.exclude_from_loading dataloader,lr_scheduler,train_state)
    fi
fi
MODULE=gpt_trainstation CONFIG="${CONFIG}" exec ./run_train.sh \
    --checkpoint.initial_load_path "${CKPT}" \
    --dataloader.data_paths "${DATA_PATHS}" \
    --dataloader.data_weights "${WEIGHTS[@]}" \
    --dataloader.document_masking \
    --dataloader.balance_window "${BALANCE_WINDOW:-32}" \
    --dataloader.data_cache_path "${DATA_CACHE_PATH:-./outputs/megatron-cache/${NAME}}" \
    "${FIRST_LAUNCH_ARGS[@]}" \
    "$@"
