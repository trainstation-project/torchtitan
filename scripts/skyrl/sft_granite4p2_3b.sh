#!/usr/bin/env bash
# Supervised fine-tuning of IBM Granite 4.2-3b with SkyRL's Megatron backend: full fine-tuning,
# Megatron TP=1 (pure data parallel) on one node, eval loss on a held-out slice.
# Based on SkyRL's examples/train/granite/run_sft_granite4p2_3b_megatron.sh.
#
# Usage (from anywhere):
#   scripts/skyrl/sft_granite4p2_3b.sh [extra SkyRL overrides, e.g. num_steps=20]
#   DATASET=tulu3 scripts/skyrl/sft_granite4p2_3b.sh
#
# DATASET picks the data and how it is batched:
#   alpaca (default)  yahma/alpaca-cleaned (instruction/input/output), loss on the answer, 1k context
#   tulu3             allenai/tulu-3-sft-mixture (chat `messages`), loss on every assistant turn,
#                     4k context, sequences bin-packed into 16k-token micro-batches
# For your own data, copy one of the two blocks below: `train_datasets` takes Hugging Face dataset
# names or local paths, in Alpaca columns or a chat `messages` column (`messages_key`).
#
# AMD (MI300X/MI355X): run inside the SkyRL ROCm image (SKYRL_ROCM_IMAGE below). Its system Python
# has the ROCm stack; the script installs the pinned SkyRL on top of it with --no-deps.
# NVIDIA: needs uv; SkyRL's lock resolves the CUDA stack.
#
# Environment (all optional):
#   DATASET     alpaca (default) or tulu3
#   MODEL_NAME  (default ibm-granite/granite-4.2-3b)
#   NUM_GPUS    (default 8)
#   LOGGER      wandb (default; needs WANDB_API_KEY) or console
#   RUN_NAME    (default sft_granite4p2_3b_<timestamp>)
#   and those of lib.sh: SKYRL_DIR, SKYRL_CACHE_DIR, RUN_ROOT, PLATFORM, GPUS.

set -euo pipefail

# trainstation-project/SkyRL, branch amd-granite: SkyRL PR #2751 (Megatron on AMD GPUs) plus Granite
# support (SkyRL PR #2858). Bump to a SkyRL main commit once both merge.
: "${SKYRL_REPO:=https://github.com/trainstation-project/SkyRL}"
: "${SKYRL_COMMIT:=06b6b3a56322ee9f359a89fbbb0269f2d610ba11}"
# The image PR #2751 was built into, for AMD nodes (informational: the script runs inside it). The
# Granite commit adds no dependency, so the image's packages match this commit's uv.lock.
SKYRL_ROCM_IMAGE=public.ecr.aws/c0j9y8m2/skyrl-test:megatron-rocm-cda222a1
SKYRL_UV_EXTRA=megatron

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
skyrl_setup sft_granite4p2_3b "$@"
echo "rocm_image: ${SKYRL_ROCM_IMAGE}" >> "${RUN_DIR}/launch_info.txt"

: "${DATASET:=alpaca}"
: "${MODEL_NAME:=ibm-granite/granite-4.2-3b}"
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"
echo "dataset: ${DATASET}" >> "${RUN_DIR}/launch_info.txt"

case "${DATASET}" in
alpaca)
    DATA_ARGS=(
        "train_datasets=['yahma/alpaca-cleaned']"
        "train_dataset_splits=['train[:50000]']"
        "eval_datasets=['yahma/alpaca-cleaned']"
        "eval_dataset_splits=['train[-500:]']"
        max_length=1024
        batch_size=64
        micro_train_batch_size_per_gpu=16
    )
    ;;
tulu3)
    DATA_ARGS=(
        "train_datasets=['allenai/tulu-3-sft-mixture']"
        "train_dataset_splits=['train[:50000]']"
        "eval_datasets=['allenai/tulu-3-sft-mixture']"
        "eval_dataset_splits=['train[-500:]']"
        messages_key=messages
        train_on_what=all_assistant_messages
        max_length=4096
        batch_size=64
        micro_train_batch_size_per_gpu=4
        use_sequence_packing=true
        max_tokens_per_microbatch=16384
    )
    ;;
*)
    echo "DATASET must be alpaca or tulu3, got '${DATASET}'" >&2
    exit 1
    ;;
esac

"${SKYRL_PYTHON[@]}" -m skyrl.train.main_sft \
    strategy=megatron \
    model.path="${MODEL_NAME}" \
    "${DATA_ARGS[@]}" \
    num_steps=300 \
    eval_interval=50 \
    eval_before_train=true \
    remove_microbatch_padding=true \
    seed=42 \
    optimizer_config.lr=5e-6 \
    optimizer_config.weight_decay=1e-2 \
    optimizer_config.max_grad_norm=1.0 \
    optimizer_config.num_warmup_steps=10 \
    optimizer_config.scheduler=constant_with_warmup \
    placement.num_nodes=1 \
    placement.num_gpus_per_node="${NUM_GPUS}" \
    megatron_config.tensor_model_parallel_size=1 \
    megatron_config.pipeline_model_parallel_size=1 \
    megatron_config.context_parallel_size=1 \
    logger="${LOGGER}" \
    project_name=skyrl_sft \
    run_name="${RUN_NAME}" \
    ckpt_path="${RUN_DIR}/ckpts" \
    ckpt_interval=0 \
    resume_from="" \
    hf_save_interval=300 \
    export_path="${RUN_DIR}/exports" \
    "$@" 2>&1 | tee "${RUN_DIR}/train.log"
