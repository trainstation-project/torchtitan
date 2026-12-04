#!/usr/bin/env bash
# GRPO on GSM8K for IBM Granite 4.2-3b with SkyRL's Megatron backend, full fine-tuning, colocated on
# one node. Megatron TP=1 (pure data parallel), one vLLM engine per GPU.
# Based on SkyRL's examples/train/granite/run_gsm8k_granite4p2_3b.sh.
#
# Usage (from anywhere):
#   scripts/skyrl/gsm8k_granite4p2_3b.sh [extra SkyRL overrides, e.g. trainer.max_training_steps=3]
#
# AMD (MI300X/MI355X): run inside the SkyRL ROCm image (SKYRL_ROCM_IMAGE below). Its system Python
# has the ROCm stack; the script installs the pinned SkyRL on top of it with --no-deps.
# NVIDIA: needs uv; SkyRL's lock resolves the CUDA stack.
#
# Environment (all optional):
#   DATA_DIR          GSM8K parquet files, prepared on first use (default <RUN_ROOT>/data/gsm8k)
#   MODEL_NAME        (default ibm-granite/granite-4.2-3b)
#   NUM_GPUS          (default 8)
#   TRAIN_BATCH_SIZE  prompts per step (default 1024)
#   MINI_BATCH_SIZE   prompts per policy update (default 256)
#   LOGGER            wandb (default; needs WANDB_API_KEY) or console
#   RUN_NAME          (default gsm8k_granite4p2_3b_<timestamp>)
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
skyrl_setup gsm8k_granite4p2_3b "$@"
echo "rocm_image: ${SKYRL_ROCM_IMAGE}" >> "${RUN_DIR}/launch_info.txt"

: "${DATA_DIR:=${RUN_ROOT}/data/gsm8k}"
: "${MODEL_NAME:=ibm-granite/granite-4.2-3b}"
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"

if [[ ! -f "${DATA_DIR}/train.parquet" || ! -f "${DATA_DIR}/validation.parquet" ]]; then
    "${SKYRL_PYTHON[@]}" "${SKYRL_DIR}/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "${DATA_DIR}"
fi

# Each policy update has MINI_BATCH_SIZE * N_SAMPLES_PER_PROMPT sequences, which must divide evenly
# over the NUM_GPUS data-parallel ranks.
: "${TRAIN_BATCH_SIZE:=1024}"
: "${MINI_BATCH_SIZE:=256}"
N_SAMPLES_PER_PROMPT=5

# Granite 4.2 thinks before it answers (its chat template opens a <think> block), so responses need
# more room than GSM8K's usual 1024 tokens.
MAX_PROMPT_LENGTH=512
MAX_RESPONSE_LENGTH=2048

"${SKYRL_PYTHON[@]}" -m skyrl.train.entrypoints.main_base \
    data.train_data="['${DATA_DIR}/train.parquet']" \
    data.val_data="['${DATA_DIR}/validation.parquet']" \
    trainer.algorithm.advantage_estimator=grpo \
    trainer.policy.model.path="${MODEL_NAME}" \
    trainer.strategy=megatron \
    trainer.placement.colocate_all=true \
    trainer.placement.policy_num_nodes=1 \
    trainer.placement.policy_num_gpus_per_node="${NUM_GPUS}" \
    trainer.placement.ref_num_gpus_per_node="${NUM_GPUS}" \
    generator.inference_engine.num_engines="${NUM_GPUS}" \
    generator.inference_engine.tensor_parallel_size=1 \
    trainer.policy.megatron_config.tensor_model_parallel_size=1 \
    trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
    trainer.policy.megatron_config.context_parallel_size=1 \
    trainer.ref.megatron_config.tensor_model_parallel_size=1 \
    trainer.ref.megatron_config.pipeline_model_parallel_size=1 \
    trainer.ref.megatron_config.context_parallel_size=1 \
    trainer.epochs=20 \
    trainer.eval_batch_size=1024 \
    trainer.eval_before_train=true \
    trainer.eval_interval=5 \
    trainer.update_epochs_per_batch=1 \
    trainer.train_batch_size="${TRAIN_BATCH_SIZE}" \
    trainer.policy_mini_batch_size="${MINI_BATCH_SIZE}" \
    trainer.micro_forward_batch_size_per_gpu=16 \
    trainer.micro_train_batch_size_per_gpu=16 \
    trainer.ckpt_interval=-1 \
    trainer.hf_save_interval=-1 \
    trainer.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    generator.sampling_params.max_generate_length="${MAX_RESPONSE_LENGTH}" \
    generator.eval_sampling_params.max_generate_length="${MAX_RESPONSE_LENGTH}" \
    trainer.policy.optimizer_config.lr=1.0e-6 \
    trainer.algorithm.use_kl_loss=true \
    generator.inference_engine.backend=vllm \
    generator.inference_engine.run_engines_locally=true \
    generator.inference_engine.weight_sync_backend=nccl \
    generator.inference_engine.gpu_memory_utilization=0.5 \
    generator.batched=true \
    generator.n_samples_per_prompt="${N_SAMPLES_PER_PROMPT}" \
    environment.env_class=gsm8k \
    trainer.logger="${LOGGER}" \
    trainer.project_name=gsm8k \
    trainer.run_name="${RUN_NAME}" \
    trainer.resume_mode=null \
    trainer.log_path="${RUN_DIR}/logs" \
    trainer.ckpt_path="${RUN_DIR}/ckpts" \
    trainer.export_path="${RUN_DIR}/exports" \
    "$@" 2>&1 | tee "${RUN_DIR}/train.log"
