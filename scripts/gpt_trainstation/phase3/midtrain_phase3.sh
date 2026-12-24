#!/usr/bin/env bash
# Phase 3 midtraining (128K context) of the 3.5B model on chat-format traces (single-turn reasoning, agentic),
# from the final checkpoint of an earlier phase, with HipKittens attention on MI355X, on one node or several.
#
# Usage (from anywhere; on several nodes, on every node from a checkout on storage they share):
#   CKPT=<Phase 1 or Phase 2 dump folder>/checkpoint/step-N \
#   DATA=<make_mix.py output: train/*.parquet and eval/*.parquet> \
#   HIPKITTENS_LIB=<Primus-Turbo build>/primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so \
#   [NNODES=4 NGPU=7 NODE_RANK=<0..3> MASTER_ADDR=<node 0's address>] \
#     scripts/gpt_trainstation/phase3/midtrain_phase3.sh --dump_folder <run folder> \
#     --training.steps <steps of the mix> [extra trainer args]
#
# One 128K row per GPU and micro-batch, 56 rows per step: 1 node of 8 GPUs (the default) runs 7 micro-batches per
# step, 4 nodes of 7 GPUs run 2. Several nodes use HSDP with one replica per node of an NGPU-way shard (shard
# groups stay inside a node: across nodes only GPUs of the same local rank share an RDMA rail); their networking
# (RCCL, GLOO_SOCKET_IFNAME, LD_LIBRARY_PATH) is set up by the caller. Full checkpoints every 50 steps, latest 3
# kept plus every 700th step (the config's purge_exempt), written asynchronously; trainer args given on the
# command line override these.
#
# Environment:
#   CKPT, DATA, HIPKITTENS_LIB   (required) see above; absolute paths
#   CONFIG             config_registry function (default gpt_trainstation_4b_midtrain_phase3_sft)
#   NGPU, LOG_RANK     GPUs per node and the local rank that logs (defaults 8 and 0)
#   NNODES             nodes (default 1, through run_train.sh); more than 1 runs torchrun on every node with
#                      NODE_RANK, MASTER_ADDR and MASTER_PORT (default 29500)
#   WINDOW_STEPS       --dataloader.window_steps: micro-batches balanced together. Unset: the loader's default, the
#                      micro-batches of one optimizer step, 56 rows / (NNODES x NGPU / CP) GPUs = 7 on one node of
#                      8, 2 on 4 nodes of 7, so cost sorting only balances the GPUs inside a step
#   TUNABLEOP_RESULTS  TunableOp GEMM results (default tunableop/results_mi355x_4x32k.csv: a 128K micro-batch has
#                      the same 131,072-token GEMMs; none turns TunableOp off)
#
# Set --training.steps to the mix's steps (make_mix.py prints them: 2 passes = 2 x tokens per pass / 7,340,032).
# A relaunch with the same --dump_folder resumes from its latest checkpoint, the data loader included (it goes
# on from the stream position saved after the checkpointed step, on any GPU count).
set -euo pipefail

: "${CKPT:?CKPT is required: the starting DCP step folder}"
: "${DATA:?DATA is required: a make_mix.py output folder}"
: "${HIPKITTENS_LIB:?HIPKITTENS_LIB is required: Primus-Turbo _C*.so with HipKittens attention}"

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export TT_HIPKITTENS_ATTN=1 HIPKITTENS_LIB
TUNABLEOP_RESULTS="${TUNABLEOP_RESULTS:-scripts/gpt_trainstation/tunableop/results_mi355x_4x32k.csv}"
if [[ "${TUNABLEOP_RESULTS}" != none ]]; then
    TUNE_DIR="$(mktemp -d)"  # a private copy per local GPU: TunableOp reads results<device>.csv
    for ((i = 0; i < ${NGPU:-8}; i++)); do cp "${TUNABLEOP_RESULTS}" "${TUNE_DIR}/results${i}.csv"; done
    export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME="${TUNE_DIR}/results%d.csv"
fi
CONFIG="${CONFIG:-gpt_trainstation_4b_midtrain_phase3_sft}"
# The earlier phase's data loader, LR schedule and step must not load into this run, but a relaunch restores this
# run's own: they are excluded only while <dump_folder>/checkpoint is empty.
DUMP=./outputs PREV=
for a in "$@"; do
    [[ "${PREV}" == --dump[_-]folder ]] && DUMP="${a}"
    [[ "${a}" == --dump[_-]folder=* ]] && DUMP="${a#*=}"
    PREV="${a}"
done
FIRST_LAUNCH_ARGS=()
compgen -G "${DUMP}/checkpoint/step-*/.metadata" >/dev/null ||
    FIRST_LAUNCH_ARGS=(--checkpoint.exclude_from_loading dataloader,lr_scheduler,train_state)
GPUS=$(( ${NNODES:-1} * ${NGPU:-8} ))
(( 56 % GPUS == 0 )) || { echo "56 rows per step do not divide over ${GPUS} GPUs" >&2; exit 1; }
WINDOW_ARGS=()
if [[ -n "${WINDOW_STEPS:-}" ]]; then WINDOW_ARGS=(--dataloader.window_steps "${WINDOW_STEPS}"); fi
LAUNCH=(./run_train.sh)
NODES_ARGS=()
if [[ "${NNODES:-1}" != 1 ]]; then
    export PYTORCH_ALLOC_CONF=expandable_segments:True
    LAUNCH=(torchrun --nnodes "${NNODES}" --nproc_per_node "${NGPU:-8}" --node_rank "${NODE_RANK:?NODE_RANK is required}"
        --master_addr "${MASTER_ADDR:?MASTER_ADDR is required}" --master_port "${MASTER_PORT:-29500}"
        --local-ranks-filter "${LOG_RANK:-0}" --role rank --tee 3
        -m torchtitan.train --module gpt_trainstation --config "${CONFIG}")
    NODES_ARGS=(--parallelism.data_parallel_replicate_degree "${NNODES}"
        --parallelism.data_parallel_shard_degree "${NGPU:-8}"
        --comm.init_timeout_seconds 1800)
fi
MODULE=gpt_trainstation CONFIG="${CONFIG}" exec "${LAUNCH[@]}" \
    --checkpoint.initial_load_path "${CKPT}" \
    --dataloader.dataset_path "${DATA}" \
    --checkpoint.no-load-only \
    --checkpoint.interval 50 \
    --checkpoint.keep-latest-k 3 \
    --checkpoint.async-mode async \
    --checkpoint.no-last-save-model-only \
    "${NODES_ARGS[@]}" \
    "${WINDOW_ARGS[@]}" \
    "${FIRST_LAUNCH_ARGS[@]}" \
    "$@"
