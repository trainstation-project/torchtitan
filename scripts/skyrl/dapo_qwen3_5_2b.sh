#!/usr/bin/env bash
# DAPO on DAPO-Math-17k (eval: AIME 2024) for Qwen3.5-2B with SkyRL's Megatron backend, colocated.
# Based on SkyRL's examples/train/megatron/run_megatron_dapo_qwen3.5_9b.sh, scaled to 2B:
# Megatron TP=1 (pure data parallel), one vLLM engine per GPU, 48 prompts x 8 samples per step.
#
# Usage (from anywhere):
#   scripts/skyrl/dapo_qwen3_5_2b.sh [extra SkyRL overrides]
#   GPUS=0,1,2,3,4,5 scripts/skyrl/dapo_qwen3_5_2b.sh      # 6 GPUs, leaving 6 and 7 free
#
# Checkpoints every 50 steps and resumes from the latest one in RUN_DIR. To survive a node reclaim,
# give the run a fixed RUN_NAME and relaunch with the same one.
#
# AMD: run inside the SkyRL ROCm image (SKYRL_ROCM_IMAGE below). NVIDIA: needs uv; on Blackwell also
# export FLA_TILELANG=0. The SkyRL example uses vLLM's `mp` executor, which SkyRL rejects with Megatron
# on ROCm; this script keeps the default `ray` executor on both.
#
# Environment (all optional):
#   DATA_DIR    DAPO data, prepared on first use (default <RUN_ROOT>/data/dapo)
#   MODEL_NAME  (default Qwen/Qwen3.5-2B)
#   NUM_GPUS    (default 8; set by GPUS)
#   LOGGER      wandb (default; needs WANDB_API_KEY) or console
#   RUN_NAME    (default dapo_qwen3_5_2b_<timestamp>)
#   and those of lib.sh: GPUS, SKYRL_DIR, SKYRL_CACHE_DIR, RUN_ROOT, PLATFORM.

set -euo pipefail

# SkyRL PR #2751 (Megatron on AMD GPUs). Bump to a main commit once it merges.
: "${SKYRL_COMMIT:=cda222a191d71d6c6f83055b80fd6b1ca263cd11}"
# The image built from that commit, for AMD nodes (informational: the script runs inside it).
SKYRL_ROCM_IMAGE=public.ecr.aws/c0j9y8m2/skyrl-test:megatron-rocm-cda222a1
SKYRL_UV_EXTRA=megatron

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
skyrl_setup dapo_qwen3_5_2b "$@"
echo "rocm_image: ${SKYRL_ROCM_IMAGE}" >> "${RUN_DIR}/launch_info.txt"

: "${DATA_DIR:=${RUN_ROOT}/data/dapo}"
: "${MODEL_NAME:=Qwen/Qwen3.5-2B}"
: "${NUM_GPUS:=8}"
: "${LOGGER:=wandb}"

# main_dapo is a module of SkyRL's examples/, not of the installed package.
cd "${SKYRL_DIR}"

TRAIN_FILE="${DATA_DIR}/dapo-math-17k-cleaned.parquet"
TEST_FILE="${DATA_DIR}/aime-2024-cleaned.parquet"
if [[ ! -f "${TRAIN_FILE}" || ! -f "${TEST_FILE}" ]]; then
    mkdir -p "${DATA_DIR}"
    curl -fL -o "${DATA_DIR}/dapo-math-17k.parquet" \
        "https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/main/data/dapo-math-17k.parquet?download=true"
    curl -fL -o "${DATA_DIR}/aime-2024.parquet" \
        "https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/resolve/main/data/aime-2024.parquet?download=true"
    "${SKYRL_PYTHON[@]}" -m examples.train.algorithms.dapo.data_preprocess_dapo_aime --data-dir "${DATA_DIR}"
fi

# Prompts per step and per policy update. Each update has MINI_BATCH_SIZE * N_SAMPLES_PER_PROMPT
# sequences, which must divide evenly over the NUM_GPUS data-parallel ranks (48 * 8 = 384 = 6 * 64).
TRAIN_BATCH_SIZE=48
MINI_BATCH_SIZE=48
N_SAMPLES_PER_PROMPT=8
MAX_PROMPT_LENGTH=$((1024 * 2))
MAX_RESPONSE_LENGTH=$((1024 * 8))
# Soft overlong punishment over the last 4k tokens of the response budget (main_dapo.py).
OVERLONG_BUFFER_LEN=$((1024 * 4))

# Qwen3.5 otherwise goes through Megatron's vision-language bridge, whose own sequence packing
# conflicts with SkyRL's; language_model_only uses the plain GPTModel with Gated DeltaNet packing.
LANGUAGE_MODEL_ONLY=true
# Sample packing is not supported for Gated DeltaNet layers in Megatron yet.
REMOVE_MICROBATCH_PADDING=false
# https://github.com/vllm-project/vllm/issues/36921#issuecomment-4109702738
ENGINE_INIT_KWARGS='{"gdn_prefill_backend": "triton"}'
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800

"${SKYRL_PYTHON[@]}" -m examples.train.algorithms.dapo.main_dapo \
    data.train_data="['${TRAIN_FILE}']" \
    data.val_data="['${TEST_FILE}']" \
    trainer.algorithm.advantage_estimator=grpo \
    trainer.algorithm.policy_loss_type=dual_clip \
    trainer.algorithm.eps_clip_low=0.2 \
    trainer.algorithm.eps_clip_high=0.28 \
    trainer.algorithm.clip_ratio_c=10.0 \
    trainer.algorithm.loss_reduction=token_mean \
    trainer.algorithm.grpo_norm_by_std=true \
    trainer.algorithm.use_kl_loss=false \
    trainer.algorithm.overlong_buffer_len="${OVERLONG_BUFFER_LEN}" \
    trainer.algorithm.overlong_buffer_penalty_factor=1.0 \
    trainer.algorithm.off_policy_correction.tis_ratio_type=token \
    trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0 \
    generator.apply_overlong_filtering=true \
    generator.sampling_params.temperature=1.0 \
    generator.sampling_params.top_p=1.0 \
    generator.sampling_params.max_generate_length="${MAX_RESPONSE_LENGTH}" \
    generator.eval_sampling_params.temperature=1.0 \
    generator.eval_sampling_params.top_p=0.7 \
    generator.eval_sampling_params.max_generate_length="${MAX_RESPONSE_LENGTH}" \
    generator.n_samples_per_prompt="${N_SAMPLES_PER_PROMPT}" \
    generator.eval_n_samples_per_prompt=16 \
    trainer.policy.model.path="${MODEL_NAME}" \
    trainer.strategy=megatron \
    trainer.placement.colocate_all=true \
    trainer.placement.policy_num_nodes=1 \
    trainer.placement.policy_num_gpus_per_node="${NUM_GPUS}" \
    trainer.policy.megatron_config.tensor_model_parallel_size=1 \
    trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
    trainer.policy.megatron_config.context_parallel_size=1 \
    trainer.policy.language_model_only="${LANGUAGE_MODEL_ONLY}" \
    trainer.ref.language_model_only="${LANGUAGE_MODEL_ONLY}" \
    generator.inference_engine.language_model_only="${LANGUAGE_MODEL_ONLY}" \
    trainer.remove_microbatch_padding="${REMOVE_MICROBATCH_PADDING}" \
    generator.inference_engine.num_engines="${NUM_GPUS}" \
    generator.inference_engine.tensor_parallel_size=1 \
    generator.inference_engine.engine_init_kwargs="${ENGINE_INIT_KWARGS}" \
    generator.inference_engine.enforce_eager=true \
    generator.inference_engine.gpu_memory_utilization=0.5 \
    generator.inference_engine.backend=vllm \
    generator.inference_engine.run_engines_locally=true \
    generator.inference_engine.weight_sync_backend=nccl \
    generator.inference_engine.async_engine=true \
    generator.batched=true \
    environment.env_class=aime \
    trainer.epochs=10 \
    trainer.train_batch_size="${TRAIN_BATCH_SIZE}" \
    trainer.policy_mini_batch_size="${MINI_BATCH_SIZE}" \
    trainer.micro_forward_batch_size_per_gpu=4 \
    trainer.micro_train_batch_size_per_gpu=2 \
    trainer.update_epochs_per_batch=1 \
    trainer.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    trainer.policy.optimizer_config.lr=1e-6 \
    trainer.policy.optimizer_config.num_warmup_steps=5 \
    trainer.policy.optimizer_config.weight_decay=0.1 \
    trainer.policy.optimizer_config.max_grad_norm=1.0 \
    trainer.eval_batch_size=1024 \
    trainer.eval_before_train=true \
    trainer.eval_interval=10 \
    trainer.ckpt_interval=50 \
    trainer.max_ckpts_to_keep=3 \
    trainer.hf_save_interval=-1 \
    trainer.resume_mode=latest \
    trainer.logger="${LOGGER}" \
    trainer.project_name=dapo \
    trainer.run_name="${RUN_NAME}" \
    trainer.log_path="${RUN_DIR}/logs" \
    trainer.ckpt_path="${RUN_DIR}/ckpts" \
    trainer.export_path="${RUN_DIR}/exports" \
    "$@" 2>&1 | tee -a "${RUN_DIR}/train.log"
