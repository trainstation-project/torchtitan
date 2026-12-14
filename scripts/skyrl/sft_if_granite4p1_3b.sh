#!/usr/bin/env bash
# Instruction-following SFT of IBM Granite 4.1-3b-base, one seed: full fine-tuning with SkyRL's
# Megatron backend, TP=1 on one node, pretokenized data, WSD learning-rate schedule. Recipe and
# expected scores: README.md; data: sft_if_data.md.
#
# Usage (inside the ROCm image below):
#   MODEL_DIR=<from make_model_dir.sh> SEED=401 scripts/skyrl/sft_if_granite4p1_3b.sh [SkyRL overrides]
#
# Environment:
#   MODEL_DIR  granite-4.1-3b-base with the ChatML tokenizer and template (required)
#   SEED       401, 402 or 403 for the reported runs (required)
#   DATA_DIR   local copy of the HF dataset trainstation-project/if-sft-v2, downloaded on first use
#              with an HF token that can read the trainstation-project org (default <RUN_ROOT>/data/if-sft-v2)
#   NUM_GPUS   (default 8, as in our runs)
#   LOGGER     wandb (default; needs WANDB_API_KEY) or console
#   RUN_NAME   (default sft_if_granite4p1_3b_s<SEED>)
#   and those of lib.sh: SKYRL_CACHE_DIR, RUN_ROOT, PLATFORM, GPUS.

set -euo pipefail

# trainstation-project/SkyRL, branch amd-granite (as sft_granite4p2_3b.sh), plus
# patches/skyrl_9ae53500_wsd.patch: a WSD schedule for SkyRL's Megatron optimizer (warmup, constant,
# then linear decay over the last fraction of steps).
SKYRL_REPO=https://github.com/trainstation-project/SkyRL
SKYRL_COMMIT=9ae5350094d37182987b60b502e0a38d85b9ab1f
SKYRL_ROCM_IMAGE=public.ecr.aws/c0j9y8m2/skyrl-test:megatron-rocm-cda222a1@sha256:f69b8a64c47d0b2602bc84bcf06e5f776b3ab582372d6c3e4390133406d30ac3
SKYRL_UV_EXTRA=megatron
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?set MODEL_DIR to the checkpoint made by scripts/skyrl/make_model_dir.sh}"
: "${SEED:?set SEED, e.g. 401}"
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"

source "${HERE}/lib.sh"

# Patched SkyRL checkout. Stop unless it is exactly SKYRL_COMMIT plus the patch.
SKYRL_DIR="${SKYRL_CACHE_DIR}/${SKYRL_COMMIT}-wsd"
if [[ ! -d "${SKYRL_DIR}/.git" ]]; then
    tmp="${SKYRL_DIR}.tmp.$$"
    git init -q "${tmp}"
    git -C "${tmp}" fetch -q --depth 1 "${SKYRL_REPO}" "${SKYRL_COMMIT}"
    git -C "${tmp}" checkout -q --detach FETCH_HEAD
    git -C "${tmp}" apply "${HERE}/patches/skyrl_9ae53500_wsd.patch"
    mv -T "${tmp}" "${SKYRL_DIR}"
fi
PATCHED=skyrl/backends/skyrl_train/distributed/megatron/optimizer.py
if [[ "$(git -C "${SKYRL_DIR}" rev-parse HEAD)" != "${SKYRL_COMMIT}" ||
    "$(git -C "${SKYRL_DIR}" status --porcelain)" != " M ${PATCHED}" ||
    "$(git -C "${SKYRL_DIR}" hash-object "${PATCHED}")" != 72bc324e97bf566e9c1dc034073b1eb681c04352 ]]; then
    echo "${SKYRL_DIR} is not SkyRL ${SKYRL_COMMIT} plus the WSD patch" >&2
    exit 1
fi

# Data: the exact files our runs trained on, pinned by revision and sha256.
: "${DATA_DIR:=${RUN_ROOT}/data/if-sft-v2}"
TRAIN="${DATA_DIR}/pretokenized/data.parquet"
HOLDOUT="${DATA_DIR}/pretokenized/holdout_control.parquet"
if [[ ! -f "${TRAIN}" || ! -f "${HOLDOUT}" ]]; then
    hf download trainstation-project/if-sft-v2 --repo-type dataset \
        --revision db3d5cc8f6b884a8c36a2622ea78ddf3bfbf7191 --include 'pretokenized/*' --local-dir "${DATA_DIR}"
fi
sha256sum -c - <<EOF
cf644cc89811ad2691f5ff9d4a657f36145598b36beef3d30be1aaf5d065138e  ${TRAIN}
c0f88c9799ca1f412b0236f1cf03887290499954ef7e96975aa67610b2dca8ee  ${HOLDOUT}
EOF

: "${RUN_NAME:=sft_if_granite4p1_3b_s${SEED}}"
if [[ -e "${RUN_ROOT}/sft_if_granite4p1_3b/${RUN_NAME}" ]]; then
    echo "${RUN_ROOT}/sft_if_granite4p1_3b/${RUN_NAME} exists; set another RUN_NAME" >&2
    exit 1
fi
skyrl_setup sft_if_granite4p1_3b "$@"
echo "rocm_image: ${SKYRL_ROCM_IMAGE}" >> "${RUN_DIR}/launch_info.txt"

# 620,288 rows / batch 64 = 9,692 steps per epoch, 2 epochs. Warmup 588 steps; decay over the last 20%.
"${SKYRL_PYTHON[@]}" -m skyrl.train.main_sft \
    strategy=megatron \
    model.path="${MODEL_DIR}" \
    "pretokenized_dataset_paths=['${TRAIN}']" \
    "eval_pretokenized_dataset_paths=['${HOLDOUT}']" \
    "eval_dataset_names=['holdout_control']" \
    max_length=16384 \
    use_sequence_packing=true \
    max_tokens_per_microbatch=16384 \
    remove_microbatch_padding=true \
    batch_size=64 \
    micro_train_batch_size_per_gpu=1 \
    num_steps=19384 \
    eval_interval=1938 \
    eval_before_train=true \
    seed="${SEED}" \
    optimizer_config.lr=1e-5 \
    optimizer_config.weight_decay=1e-2 \
    optimizer_config.max_grad_norm=1.0 \
    optimizer_config.num_warmup_steps=588 \
    optimizer_config.scheduler=wsd:0.2:0.0 \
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
    hf_save_interval=9692 \
    export_path="${RUN_DIR}/exports" \
    "$@" 2>&1 | tee "${RUN_DIR}/train.log"
