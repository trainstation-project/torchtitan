#!/usr/bin/env bash
# GRPO on GSM8K for Qwen3.5-2B with SkyRL's Megatron backend, colocated on one 8-GPU node.
# Based on SkyRL's examples/train/megatron/run_megatron_qwen3.5.sh.
#
# Usage (from anywhere):
#   scripts/skyrl/gsm8k_qwen3_5_2b.sh [extra SkyRL overrides, e.g. trainer.max_training_steps=3]
#
# AMD (MI300X/MI355X): run inside the SkyRL ROCm image (SKYRL_ROCM_IMAGE below). Its system Python
# has the ROCm stack; the script installs the pinned SkyRL on top of it with --no-deps.
# NVIDIA: needs uv; SkyRL's lock resolves the CUDA stack. On Blackwell also export FLA_TILELANG=0.
# The training flags are the same on both.
#
# Environment (all optional):
#   DATA_DIR    GSM8K parquet files, prepared on first use (default <RUN_ROOT>/data/gsm8k)
#   MODEL_NAME  (default Qwen/Qwen3.5-2B)
#   NUM_GPUS    (default 8)
#   LOGGER      wandb (default; needs WANDB_API_KEY) or console
#   RUN_NAME    (default gsm8k_qwen3_5_2b_<timestamp>)
#   and those of lib.sh: SKYRL_DIR, SKYRL_CACHE_DIR, RUN_ROOT, PLATFORM.

set -euo pipefail

# SkyRL PR #2751 (Megatron on AMD GPUs). Bump to a main commit once it merges.
: "${SKYRL_COMMIT:=cda222a191d71d6c6f83055b80fd6b1ca263cd11}"
# The image built from that commit, for AMD nodes (informational: the script runs inside it).
SKYRL_ROCM_IMAGE=public.ecr.aws/c0j9y8m2/skyrl-test:megatron-rocm-cda222a1
SKYRL_UV_EXTRA=megatron

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
skyrl_setup gsm8k_qwen3_5_2b "$@"
echo "rocm_image: ${SKYRL_ROCM_IMAGE}" >> "${RUN_DIR}/launch_info.txt"

: "${DATA_DIR:=${RUN_ROOT}/data/gsm8k}"
: "${MODEL_NAME:=Qwen/Qwen3.5-2B}"
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"

if [[ ! -f "${DATA_DIR}/train.parquet" || ! -f "${DATA_DIR}/validation.parquet" ]]; then
    "${SKYRL_PYTHON[@]}" "${SKYRL_DIR}/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "${DATA_DIR}"
fi

# Qwen3.5 otherwise goes through Megatron's vision-language bridge, whose own sequence packing
# conflicts with SkyRL's; language_model_only uses the plain GPTModel with Gated DeltaNet packing.
LANGUAGE_MODEL_ONLY=true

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
    trainer.policy.language_model_only="${LANGUAGE_MODEL_ONLY}" \
    trainer.ref.language_model_only="${LANGUAGE_MODEL_ONLY}" \
    generator.inference_engine.language_model_only="${LANGUAGE_MODEL_ONLY}" \
    trainer.epochs=20 \
    trainer.eval_batch_size=1024 \
    trainer.eval_before_train=false \
    trainer.eval_interval=5 \
    trainer.update_epochs_per_batch=1 \
    trainer.train_batch_size=1024 \
    trainer.policy_mini_batch_size=256 \
    trainer.micro_forward_batch_size_per_gpu=4 \
    trainer.micro_train_batch_size_per_gpu=4 \
    trainer.ckpt_interval=-1 \
    trainer.hf_save_interval=-1 \
    trainer.max_prompt_length=512 \
    generator.sampling_params.max_generate_length=1024 \
    trainer.policy.optimizer_config.lr=1.0e-6 \
    trainer.algorithm.use_kl_loss=true \
    generator.inference_engine.backend=vllm \
    generator.inference_engine.run_engines_locally=true \
    generator.inference_engine.weight_sync_backend=nccl \
    generator.inference_engine.gpu_memory_utilization=0.6 \
    generator.batched=true \
    generator.n_samples_per_prompt=5 \
    environment.env_class=gsm8k \
    trainer.logger="${LOGGER}" \
    trainer.project_name=gsm8k \
    trainer.run_name="${RUN_NAME}" \
    trainer.resume_mode=null \
    trainer.log_path="${RUN_DIR}/logs" \
    trainer.ckpt_path="${RUN_DIR}/ckpts" \
    trainer.export_path="${RUN_DIR}/exports" \
    "$@" 2>&1 | tee "${RUN_DIR}/train.log"
