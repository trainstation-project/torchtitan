#!/usr/bin/env bash
# Phase 1 midtraining (32K context) of the 2T-token 3.5B checkpoint on a dolmino/longmino blend,
# with document masking, cost-balanced micro-batches and HipKittens attention on MI355X.
#
# Usage (from anywhere):
#   CKPT=<download of trainstation-project/3p5b-6t-pretrain-2.0T>/checkpoint/step-272000 \
#   HIPKITTENS_LIB=<Primus-Turbo build>/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so \
#     scripts/gpt_trainstation/midtrain_phase1.sh [extra trainer args]
#
# Phase 2 (128K context) continues from Phase 1's final checkpoint with the same script:
#   CKPT=<Phase 1 dump folder>/checkpoint/step-17030 CONFIG=gpt_trainstation_4b_midtrain_128k_resume \
#   BLEND=scripts/gpt_trainstation/blends/phase2-128k-d60-l40.txt HIPKITTENS_LIB=... \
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
#   NGPU, LOG_RANK   GPUs per node and the local rank that logs (defaults 8 and 0)
#   NNODES           nodes (default 1, through run_train.sh); more than 1 runs torchrun on every node with
#                    NODE_RANK, MASTER_ADDR and MASTER_PORT (default 29500)
#   CONFIG           config_registry function (default gpt_trainstation_4b_midtrain_32k_resume continues the
#                    pretraining run's optimizer and LR; gpt_trainstation_4b_midtrain_32k restarts them)
#   TUNABLEOP_RESULTS  TunableOp GEMM results (default tunableop/results_mi355x_<micro-batch>.csv for this
#                    model on MI355X, valid for the versions in its Validator lines; none turns TunableOp off;
#                    to retune, train a few steps with PYTORCH_TUNABLEOP_TUNING=1; Phase 2's 1x128K
#                    micro-batch uses the 4x32k results: the same 131,072-token GEMMs)
#
# The full phase is 125B tokens: gpt_trainstation_4b_midtrain_32k_resume runs 17,030 steps of 7,340,032 tokens
# (its default); gpt_trainstation_4b_midtrain_32k needs --training.steps 29802 (4M tokens per step).
# Phase 2 is 50B tokens: gpt_trainstation_4b_midtrain_128k_resume runs 6,812 steps of 7,340,032 tokens, which
# needs a data-parallel degree dividing 56 (8 GPUs: 7 micro-batches each).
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

# MegatronDataLoader compiles C++ helpers on first use, which needs ninja on PATH.
if ! command -v ninja >/dev/null; then
    NINJA_BIN_DIR="$(python -c 'import ninja; print(ninja.BIN_DIR)')"
    export PATH="${NINJA_BIN_DIR}:${PATH}"
fi

export TT_HIPKITTENS_ATTN=1 HIPKITTENS_LIB
if [[ -z "${TUNABLEOP_RESULTS:-}" ]]; then
    MICRO_BATCH=4x32k
    [[ " $* " =~ num_tokens_per_microbatch_per_dp_rank[=\ ]32768[\ ] ]] && MICRO_BATCH=1x32k
    TUNABLEOP_RESULTS="scripts/gpt_trainstation/tunableop/results_mi355x_${MICRO_BATCH}.csv"
fi
if [[ "${TUNABLEOP_RESULTS}" != none ]]; then
    TUNE_DIR="$(mktemp -d)"  # a private copy per local GPU: TunableOp reads results<device>.csv
    for ((i = 0; i < ${NGPU:-8}; i++)); do cp "${TUNABLEOP_RESULTS}" "${TUNE_DIR}/results${i}.csv"; done
    export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME="${TUNE_DIR}/results%d.csv"
fi
CONFIG="${CONFIG:-gpt_trainstation_4b_midtrain_32k_resume}"
FIRST_LAUNCH_ARGS=()
if [[ "${CONFIG}" == *_resume ]]; then
    # The pretraining run's data loader, LR schedule and step must not load into this run, but a relaunch
    # restores this run's own: they are excluded only while <dump_folder>/checkpoint is empty.
    DUMP=./outputs PREV=
    for a in "$@"; do
        [[ "${PREV}" == --dump[_-]folder ]] && DUMP="${a}"
        [[ "${a}" == --dump[_-]folder=* ]] && DUMP="${a#*=}"
        PREV="${a}"
    done
    compgen -G "${DUMP}/checkpoint/step-*/.metadata" >/dev/null ||
        FIRST_LAUNCH_ARGS=(--checkpoint.exclude_from_loading dataloader,lr_scheduler,train_state)
fi
LAUNCH=(./run_train.sh)
if [[ "${NNODES:-1}" != 1 ]]; then
    export PYTORCH_ALLOC_CONF=expandable_segments:True
    LAUNCH=(torchrun --nnodes "${NNODES}" --nproc_per_node "${NGPU:-8}" --node_rank "${NODE_RANK:?NODE_RANK is required}"
        --master_addr "${MASTER_ADDR:?MASTER_ADDR is required}" --master_port "${MASTER_PORT:-29500}"
        --local-ranks-filter "${LOG_RANK:-0}" --role rank --tee 3
        -m torchtitan.train --module gpt_trainstation --config "${CONFIG}")
fi
MODULE=gpt_trainstation CONFIG="${CONFIG}" exec "${LAUNCH[@]}" \
    --checkpoint.initial_load_path "${CKPT}" \
    --dataloader.data_paths "${DATA_PATHS}" \
    --dataloader.data_weights "${WEIGHTS[@]}" \
    --dataloader.document_masking \
    --dataloader.balance_window "${BALANCE_WINDOW:-32}" \
    --dataloader.data_cache_path "${DATA_CACHE_PATH:-./outputs/megatron-cache/${NAME}}" \
    "${FIRST_LAUNCH_ARGS[@]}" \
    "$@"
