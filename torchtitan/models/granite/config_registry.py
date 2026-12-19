# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.pretokenized import BalancedPackedSFTDataLoader
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import (
    LRSchedulersContainer,
    OptimizersContainer,
    ParamGroupConfig,
)
from torchtitan.config import TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC, RegionAC
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from . import model_registry


def _sft_adamw(*, lr: float, weight_decay: float) -> OptimizersContainer.Config:
    """Plain AdamW with SkyRL's defaults (betas 0.9/0.999); norms get no weight
    decay, as in Megatron."""
    kwargs = {"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8}
    return OptimizersContainer.Config(
        param_groups=[
            ParamGroupConfig(
                pattern=r"(?:norm\.weight|\.bias)$",
                optimizer_name="AdamW",
                optimizer_kwargs={**kwargs, "weight_decay": 0.0},
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={**kwargs, "weight_decay": weight_decay},
            ),
        ],
    )


# Placeholder: set --dataloader.dataset_path to a directory with
# train/*.parquet.
_SFT_DATASET_PATH = "SET_--dataloader.dataset_path"


def granite_3b_sft(seq_len: int | None = None) -> Trainer.Config:
    """Fine-tune granite-4.1-3b from its HF checkpoint on pretokenized SFT data.

    Command-line settings:

    - ``--hf_assets_path``: the HF checkpoint directory (config.json,
      safetensors, tokenizer). The weights load from it in HF format unless
      ``--checkpoint.initial_load_path`` (absolute) names another directory.
      Either way its config.json must match the ``3b`` flavor.
    - ``--dataloader.dataset_path``: a directory with ``train/*.parquet`` rows of
      ``input_ids`` and ``loss_mask`` (see ``components/data/pretokenized.py``).
    - ``--training.max_context_length`` and
      ``--training.num_tokens_per_microbatch_per_dp_rank`` (both 131072 here):
      one packed row per DP rank and micro-batch (``BalancedPackedSFTDataLoader``).
      ``--training.num_tokens_per_train_step`` adds gradient accumulation.

    Nothing is saved by default (``checkpoint.load_only``). Pass
    ``--checkpoint.no-load-only`` (with ``--checkpoint.interval``) to save; the
    final save is model-only HF safetensors in bf16.

    The loss is the summed cross-entropy over every supervised token of the
    step divided by the step's global supervised-token count (all micro-batches
    and DP ranks), the same normalization as SkyRL.
    """
    model_spec = model_registry("3b", seq_len=seq_len)
    context_len = model_spec.max_context_length
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./assets/hf/granite-4.1-3b-base",
        model_spec=model_spec,
        optimizer=_sft_adamw(lr=1e-5, weight_decay=0.01),
        # Constant after a linear warmup.
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=30, decay_ratio=0.0),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=context_len,
            max_context_length=context_len,
            max_norm=1.0,
            steps=1000,
            # Varlen document metadata is dynamic (no max_num_documents).
            disable_cuda_graphs=True,
        ),
        dataloader=BalancedPackedSFTDataLoader.Config(dataset_path=_SFT_DATASET_PATH),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            enable=True,
            load_only=True,
            initial_load_in_hf=True,
            initial_load_model_only=True,
            interval=500,
            last_save_model_only=True,
            last_save_in_hf=True,
            export_dtype="bfloat16",
        ),
        activation_checkpoint=FullAC.Config(),
    )


def granite_3b_sft_bal(seq_len: int | None = None) -> Trainer.Config:
    """``granite_3b_sft`` tuned for 8x MI355X; run with ``TT_HIPKITTENS_ATTN=1`` (see ``common/hipkittens_attn.py``):
    torch.compile, FSDP keeps parameters unsharded between forward and backward, and no recompute in the first
    20 of 40 layers (the others recompute all but attention)."""
    config = granite_3b_sft(seq_len=seq_len)
    config.compile.enable = True
    config.parallelism.fsdp_reshard_after_forward = "never"
    config.activation_checkpoint = RegionAC.Config(
        save_regions=["attention.inner_attention"], num_layers_no_ac=20
    )
    return config
