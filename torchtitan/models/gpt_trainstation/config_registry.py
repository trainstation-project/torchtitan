# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, cast

from torch.distributed.tensor import Shard

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    MegatronDataLoader,
)
from torchtitan.components.data.pretokenized import BalancedPackedSFTDataLoader
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import (
    LRSchedulersContainer,
    OptimizersContainer,
    ParamGroupConfig,
)
from torchtitan.config import Function, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import RegionAC, SelectiveAC
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.hf_datasets.text_datasets import DATASETS
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.common.config_utils import (
    decoder_vocab_size,
    DEFAULT_DEBUG_MODEL_SEQ_LEN,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from . import _DEBUG_MUP, model_registry
from .model import GptTrainstationModel
from .mup import build_mup_dense, mup_adamw_optimizer, MuPTrainingConfig
from .trainer import GptTrainstationMuPTrainer, GptTrainstationTrainer


def gpt_trainstation_debugmodel(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    model_spec = model_registry("debugmodel", seq_len=seq_len)
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_spec,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            shuffle=False,
        ),
        optimizer=mup_adamw_optimizer(model_spec, lr=8e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=8 * model_spec.max_context_length,
            max_context_length=model_spec.max_context_length,
            steps=10,
        ),
        parallelism=ParallelismConfig(
            expert_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=SelectiveAC.Config(),
    )


def gpt_trainstation_debugmodel_varlen(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    config = gpt_trainstation_debugmodel(seq_len=seq_len)
    config.model_spec = model_registry(
        "debugmodel", seq_len=seq_len, attn_backend="varlen"
    )
    assert isinstance(config.dataloader, GrainDataLoader.Config)
    config.dataloader.max_num_documents = 64
    return config


def gpt_trainstation_debugmodel_megatron(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    """The debug model on Megatron ``.bin``/``.idx`` data, as lm-engine pretrains.

    Mirrors lm-engine's ``MegatronDataset`` config (``data_path``, ``split``,
    ``data_cache_path``, ``sequence_length``). The default data is 500 C4
    documents tokenized with the test tokenizer by
    ``scripts/data/megatron_preprocess.py``; see
    ``tests/assets/c4_test_megatron/README.md``.
    """
    config = gpt_trainstation_debugmodel(seq_len=seq_len)
    config.dataloader = MegatronDataLoader.Config(
        data_paths=["./tests/assets/c4_test_megatron/c4_test_text"],
        sequence_length=config.training.max_context_length,
        # num_samples is derived from training.steps * global batch at build.
        split="98,1,1",
        data_cache_path="./outputs/megatron-data-cache",
    )
    return config


# 128 sequences per step (512K tokens at 4096), as lm-engine's 130m recipe.
_GLOBAL_BATCH_SIZE = 1024


def _dense_pretrain(
    model_spec: ModelSpec,
    *,
    config_cls: type[GptTrainstationTrainer.Config]
    | type[GptTrainstationMuPTrainer.Config],
    trainer_fields: dict[str, Any],
    optimizer: OptimizersContainer.Config,
    lr_scheduler: LRSchedulersContainer.Config,
    microbatch_size: int,
    steps: int,
    disable_cuda_graphs: bool = False,
) -> Trainer.Config:
    """Pretrain a dense flavor on Megatron data.

    Launch with ``scripts/gpt_trainstation/pretrain.sh``, which passes the data
    on the command line (``--dataloader.data_paths a,b`` and optionally
    ``--dataloader.data_weights 0.7 0.3``) and downloads the tokenizer.

    ``config_cls`` is the trainer config that rebuilds the model and optimizer
    from its CLI fields (``trainer_fields``): ``GptTrainstationTrainer.Config``
    (``--lr``, ``--initializer_range``, ``--vocab_size``) or
    ``GptTrainstationMuPTrainer.Config`` (``--mup.<field>``, ``--vocab_size``).
    ``model_spec`` and ``optimizer`` must agree with ``trainer_fields``.
    """
    context_len = model_spec.max_context_length
    return config_cls(
        **trainer_fields,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./assets/hf/deepseek-v4-d1-tokenizer-digit-split",
        metrics=MetricsProcessor.Config(log_freq=10),
        model_spec=model_spec,
        dataloader=MegatronDataLoader.Config(
            # Placeholder: set with --dataloader.data_paths (comma-separated
            # Megatron prefixes, tokenized with the tokenizer above).
            data_paths=["SET_--dataloader.data_paths"],
            sequence_length=context_len,
            split="99,1,0",
            data_cache_path="./outputs/megatron-data-cache",
        ),
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=microbatch_size * context_len,
            num_tokens_per_train_step=_GLOBAL_BATCH_SIZE * context_len,
            max_context_length=context_len,
            max_norm=1.0,
            steps=steps,
            disable_cuda_graphs=disable_cuda_graphs,
        ),
        checkpoint=CheckpointManager.Config(
            interval=500,
            last_save_model_only=True,
        ),
    )


def _standard_dense_pretrain(
    flavor: str,
    *,
    seq_len: int | None,
    lr: float,
    initializer_range: float,
    attn_backend: str,
    lr_scheduler: LRSchedulersContainer.Config,
    microbatch_size: int,
    steps: int,
    vocab_size: int | None = None,
    disable_cuda_graphs: bool = False,
) -> GptTrainstationTrainer.Config:
    """Pretrain a dense flavor with standard parametrization (no muP): normal
    init with std ``initializer_range`` and plain AdamW at ``lr``, both
    overridable with ``--lr`` and ``--initializer_range``."""
    model_spec = model_registry(
        flavor,
        seq_len=seq_len,
        initializer_range=initializer_range,
        attn_backend=attn_backend,
        vocab_size=vocab_size,
    )
    return cast(
        GptTrainstationTrainer.Config,
        _dense_pretrain(
            model_spec,
            config_cls=GptTrainstationTrainer.Config,
            trainer_fields={
                "lr": lr,
                "initializer_range": initializer_range,
                "attn_backend": attn_backend,
                "vocab_size": decoder_vocab_size(model_spec),
            },
            optimizer=adamw_optimizer(lr=lr, eps=1e-10),
            lr_scheduler=lr_scheduler,
            microbatch_size=microbatch_size,
            steps=steps,
            disable_cuda_graphs=disable_cuda_graphs,
        ),
    )


def gpt_trainstation_130m(seq_len: int | None = None) -> Trainer.Config:
    """Dense 24-layer, ~130M non-embedding params, lm-engine's muP recipe.

    5000 steps of 512K tokens is about 2.6B tokens (~Chinchilla for 130M).
    Override the muP settings on the CLI with ``--mup.m_width``,
    ``--mup.m_emb``, ``--mup.m_residual``, ``--mup.attention_multiplier`` and
    ``--mup.lr``.
    """
    # Placeholder multipliers, meant to be overridden with --mup.*.
    mup = MuPTrainingConfig(
        m_width=_DEBUG_MUP.m_width,
        m_emb=_DEBUG_MUP.m_emb,
        m_residual=_DEBUG_MUP.m_residual,
        attention_multiplier=None,
        lr=1e-2,
    )
    model_spec, optimizer = build_mup_dense("130m", seq_len=seq_len, mup=mup)
    return _dense_pretrain(
        model_spec,
        config_cls=GptTrainstationMuPTrainer.Config,
        trainer_fields={"mup": mup, "vocab_size": decoder_vocab_size(model_spec)},
        optimizer=optimizer,
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=250,
            decay_ratio=0.1,
            decay_type="linear",
            min_lr_factor=0,
        ),
        microbatch_size=128,
        steps=2500,
    )


def gpt_trainstation_2b(
    seq_len: int | None = None,
) -> GptTrainstationTrainer.Config:
    """Dense 32-layer, ~2.2B non-embedding params, standard parametrization.

    No muP: normal init with std 0.02 and plain AdamW at 3e-4, with linear
    warmup and a WSD-style linear decay over the last 20% of steps. 85000 steps
    of 512K tokens is about 44.6B tokens (~Chinchilla for 2.2B).

    Attention runs FlashAttention 4 through FlexAttention's FLASH backend
    (Hopper or Blackwell; needs the ``flash-attn-4`` package).
    """
    return _standard_dense_pretrain(
        "2b",
        seq_len=seq_len,
        lr=3e-4,
        initializer_range=0.02,
        attn_backend="flex_flash",
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.2,
            decay_type="linear",
            min_lr_factor=0.1,
        ),
        microbatch_size=32,
        steps=85000,
    )


def gpt_trainstation_4b(
    seq_len: int | None = None,
) -> GptTrainstationTrainer.Config:
    """Dense 32-layer, ~3.1B non-embedding params, Qwen3.5-4B's width and depth.

    All layers are full GQA attention (32 query / 8 KV heads of dim 128). No
    muP: normal init with std 0.02 and plain AdamW at 3e-4, with linear warmup
    and a WSD-style linear decay over the last 20% of steps. 120000 steps of
    512K tokens is about 62.9B tokens (~Chinchilla for 3.1B).

    The vocab is sized for the kimi-k3-d1 tokenizer: its 162,731 ids padded to
    a multiple of 128.

    Attention runs FlashAttention 4 through FlexAttention's FLASH backend
    (Hopper or Blackwell; needs the ``flash-attn-4`` package).
    """
    return _standard_dense_pretrain(
        "4b",
        seq_len=seq_len,
        lr=3e-4,
        initializer_range=0.02,
        attn_backend="flex_flash",
        vocab_size=162816,
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.2,
            decay_type="linear",
            min_lr_factor=0.1,
        ),
        microbatch_size=16,
        steps=120000,
    )


def gpt_trainstation_4b_128k(
    seq_len: int | None = 131072,
) -> GptTrainstationTrainer.Config:
    """``gpt_trainstation_4b`` continued at 128K context on 8x MI355X, from a
    DCP checkpoint of the 4b pretraining run (for example
    trainstation-project/3p5b-6t-pretrain-1.0T on Hugging Face). Run with
    ``TT_HIPKITTENS_ATTN=1`` (see ``common/hipkittens_attn.py``).

    Command-line settings:

    - ``--checkpoint.initial_load_path``: the checkpoint's ``step-N`` folder
      (absolute). Only the model loads; the optimizer starts fresh.
    - ``--dataloader.data_paths``: Megatron prefixes tokenized with the
      kimi-k3-d1 tokenizer, packed across documents into 128K samples (one
      causal segment each, as in pretraining).
    - ``--dataloader.document_masking``: attention within documents instead;
      add ``--dataloader.balance_window 32`` so the ranks of each micro-batch
      get samples of similar attention cost.

    One 128K sequence per GPU and micro-batch, 32 sequences (4M tokens) per
    step. torch.compile, FSDP keeps parameters unsharded between forward and
    backward, and attention outputs are kept while the rest of each block is
    recomputed. Nothing is saved by default (``checkpoint.load_only``).
    """
    config = _standard_dense_pretrain(
        "4b_128k",
        seq_len=seq_len,
        lr=3e-4,
        initializer_range=0.02,
        attn_backend="varlen",
        vocab_size=162816,
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=100,
            decay_ratio=0.2,
            decay_type="linear",
            min_lr_factor=0.1,
        ),
        microbatch_size=1,
        steps=2000,
        # Varlen document metadata is dynamic (no max_num_documents).
        disable_cuda_graphs=True,
    )
    config.training.num_tokens_per_train_step = 32 * config.training.max_context_length
    config.compile.enable = True
    config.parallelism.fsdp_reshard_after_forward = "never"
    config.activation_checkpoint = RegionAC.Config(
        save_regions=["attention.inner_attention"]
    )
    config.metrics.log_freq = 1
    config.checkpoint = CheckpointManager.Config(
        enable=True,
        load_only=True,
        initial_load_model_only=True,
        interval=500,
        last_save_model_only=True,
    )
    return config


def gpt_trainstation_4b_sft(
    seq_len: int | None = 131072,
) -> GptTrainstationTrainer.Config:
    """SFT of a ``gpt_trainstation_4b`` checkpoint on chat data, with the 128K
    setup of ``gpt_trainstation_4b_128k`` (``TT_HIPKITTENS_ATTN=1``, compile,
    ``--checkpoint.initial_load_path``).

    ``--dataloader.dataset_path`` is the output folder of
    ``scripts/data/prepare_qwen4_sft.py``: ``train/*.parquet`` rows of
    ``input_ids`` and ``loss_mask``, one conversation each, in Qwen4's chat
    format on the kimi-k3-d1 tokenizer. The loss is on the tokens with
    ``loss_mask`` 1 (what the assistant generates). Conversations are packed
    into one 128K row per GPU and step, with attention and positions inside
    each conversation (``BalancedPackedSFTDataLoader``). With one micro-batch
    per step the loader's default window is 1 step: it balances the GPUs of
    each step and never moves rows between steps.

    AdamW at 1e-5 with cosine decay to 1e-6. The loader repeats the data: set
    ``--training.steps`` to the passes wanted (one pass is the data's tokens /
    (GPUs * 131072) steps). Nothing is saved by default; pass
    ``--checkpoint.no-load-only``.
    """
    config = gpt_trainstation_4b_128k(seq_len)
    config.lr = 1e-5
    config.optimizer = adamw_optimizer(lr=config.lr, eps=1e-10)
    config.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=30, decay_ratio=0.9, decay_type="cosine", min_lr_factor=0.1
    )
    config.dataloader = BalancedPackedSFTDataLoader.Config(
        dataset_path="SET_--dataloader.dataset_path"
    )
    # One micro-batch per GPU and step.
    config.training.num_tokens_per_train_step = -1
    config.training.steps = 1000
    return config


def gpt_trainstation_4b_midtrain_32k(
    seq_len: int | None = 32768,
) -> GptTrainstationTrainer.Config:
    """Phase 1 midtraining of the 4b checkpoint at 32K context: ``gpt_trainstation_4b_128k``'s setup with 32K
    samples, four per GPU and micro-batch, 128 per step (4M tokens). Pass the data mix with
    ``--dataloader.data_paths`` / ``--dataloader.data_weights``."""
    config = gpt_trainstation_4b_128k(seq_len=seq_len)
    config.hf_assets_path = "./tests/assets/tokenizer"
    context_len = config.training.max_context_length
    assert isinstance(config.dataloader, MegatronDataLoader.Config)
    config.dataloader.sequence_length = context_len
    config.training.num_tokens_per_microbatch_per_dp_rank = 4 * context_len
    config.training.num_tokens_per_train_step = 128 * context_len
    # Recomputing every block's forward in the backward costs a quarter of the GEMM time. A block that keeps its
    # activations instead needs ~11.4 GiB at this micro-batch size; 12 of the 32 fit in a MI355X's 288 GiB
    # (Phase 1 run, 8x MI355X: peak reserved 95 -> 232 GiB, step time -4.6%).
    ac = config.activation_checkpoint
    assert isinstance(ac, RegionAC.Config)
    ac.num_layers_no_ac = 12
    return config


def gpt_trainstation_4b_midtrain_32k_resume(
    seq_len: int | None = 32768,
) -> GptTrainstationTrainer.Config:
    """``gpt_trainstation_4b_midtrain_32k`` continuing the pretraining run: loads the model and AdamW state (pass
    ``--checkpoint.exclude_from_loading dataloader,lr_scheduler,train_state`` on the first launch), skips warmup
    and decays the LR linearly from the pretraining run's LR at the checkpoint to half of it, over 17,030 steps at
    the pretraining batch size (224 x 32K = 7,340,032 tokens; 125B tokens in all). The LR is the 2T-token
    checkpoint's (trainstation-project/3p5b-6t-pretrain-2.0T, step 272,000 of peak 3e-4, 10,000 warmup steps,
    cosine to 3e-5 over 860,000 steps); from the 1T-token one (step 136,000) pass ``--lr 2.86e-4``."""
    config = gpt_trainstation_4b_midtrain_32k(seq_len=seq_len)
    config.lr = 2.41e-4  # every param group's lr (GptTrainstationTrainer)
    config.lr_scheduler.warmup_steps = 0
    config.lr_scheduler.decay_ratio = 1.0
    config.lr_scheduler.decay_type = "linear"
    config.lr_scheduler.min_lr_factor = 0.5
    config.training.num_tokens_per_train_step = 224 * config.training.max_context_length
    config.training.steps = 17030
    config.checkpoint.initial_load_model_only = False
    return config


def _is_phase3_eval_step(step: int) -> bool:
    return step % 700 == 0


def gpt_trainstation_4b_midtrain_phase3_sft(
    seq_len: int | None = 131072,
) -> GptTrainstationTrainer.Config:
    """Phase 3 midtraining on reasoning and agentic traces at 128K context, continuing Phase 2 from its final
    checkpoint with ``gpt_trainstation_4b_midtrain_32k_resume``'s setup: the model and AdamW state load (pass
    ``--checkpoint.exclude_from_loading dataloader,lr_scheduler,train_state`` on the first launch) and there is no
    warmup. The data is a ``scripts/gpt_trainstation/phase3/make_mix.py`` folder (``--dataloader.dataset_path``):
    rows tokenized in Qwen4's chat format, the loss on what the assistant generates, packed into one 128K row per
    GPU and micro-batch (``BalancedPackedSFTDataLoader``).

    The batch is the pretraining one (56 x 128K = 7,340,032 tokens: 8 GPUs run 7 micro-batches each, 28 GPUs 2).
    The loader's window defaults to the micro-batches per step, so it balances the GPUs within a step only;
    ``--dataloader.window_steps`` overrides it. The LR decays linearly from where Phase 2 ends (6.025e-5) to a
    tenth of it (6.025e-6), so SFT or RL on top of the final checkpoint can run at a constant LR near the one it
    ended at; ``--lr_scheduler.min_lr_factor 1.0`` keeps it constant instead. The
    loader repeats the data: ``--training.steps`` sets the passes. The default is two passes over the
    data_prep_1223 launch mix ``mix-p3-1223c`` (28.40B tokens a pass: single-turn sets once, agentic traces
    twice), 56.8B tokens. The checkpoint of every 700th step is kept for downstream evaluation (about 11 over the
    run) whatever ``--checkpoint.keep_latest_k`` is; the launch script's 3 covers the rest."""
    config = gpt_trainstation_4b_midtrain_32k_resume(seq_len=seq_len)
    context_len = config.training.max_context_length
    config.lr = 6.025e-5  # every param group's lr (GptTrainstationTrainer)
    config.lr_scheduler.min_lr_factor = 0.1
    config.training.num_tokens_per_microbatch_per_dp_rank = context_len
    config.training.num_tokens_per_train_step = 56 * context_len
    config.training.steps = 7739
    config.dataloader = BalancedPackedSFTDataLoader.Config(
        dataset_path="SET_--dataloader.dataset_path"
    )
    config.checkpoint.purge_exempt = Function.Config(fn=_is_phase3_eval_step)
    return config


def gpt_trainstation_7b(
    seq_len: int | None = None,
) -> GptTrainstationTrainer.Config:
    """Dense 32-layer, ~2.2B non-embedding params, standard parametrization.

    No muP: normal init with std 0.02 and plain AdamW at 3e-4, with linear
    warmup and a WSD-style linear decay over the last 20% of steps. 85000 steps
    of 512K tokens is about 44.6B tokens (~Chinchilla for 2.2B).

    Attention runs FlashAttention 4 through FlexAttention's FLASH backend
    (Hopper or Blackwell; needs the ``flash-attn-4`` package).
    """
    return _standard_dense_pretrain(
        "7b",
        seq_len=seq_len,
        lr=3e-4,
        initializer_range=0.02,
        attn_backend="flex_flash",
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.2,
            decay_type="linear",
            min_lr_factor=0.1,
        ),
        microbatch_size=16,
        steps=85000,
    )


def adamw_optimizer(
    *, lr: float, weight_decay: float = 0.1, eps: float = 1e-8
) -> OptimizersContainer.Config:
    """AdamW without muP: one ``lr``, no weight decay on norms and biases."""
    kwargs = {"lr": lr, "betas": (0.9, 0.95), "eps": eps}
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


def _routed_expert_compute_layout(parallelism: ParallelismConfig) -> ComputeLayout:
    """Compute layout for stacked routed-expert weights.

    Without EP, experts are FSDP-sharded on ``dp_shard`` along the expert
    dimension. With EP, EP splits the expert dimension first and EFSDP
    repartitions each EP-local expert domain.
    """
    if parallelism.expert_parallel_degree == 1:
        return ComputeLayout(
            shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Shard(0)},
        )
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.EFSDP.value: Shard(0),
            MeshAxisName.EP.value: Shard(0),
        },
        shard_order_by_tensor_dim={
            0: (MeshAxisName.EP.value, MeshAxisName.EFSDP.value),
        },
    )


def dist_muon_optimizer(
    model_spec: ModelSpec,
    *,
    lr: float,
    parallelism: ParallelismConfig,
) -> OptimizersContainer.Config:
    """DistMuon on every matrix weight, AdamW on everything else.

    Dense matrices use ``Owned`` (one rank runs Newton-Schulz on the full
    matrix); routed experts use the expert-dimension layout. One bucket per
    layer, with routed experts in their own bucket since their layout differs.

    DistMuon does not support tensor parallel (TP produces ``_StridedShard``
    storage), and every PP stage must own at least one layer.
    """
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError("DistMuon requires tensor_parallel_degree=1.")

    model_config = cast(GptTrainstationModel.Config, model_spec.model)
    owned = ComputeLayout(
        shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Owned()},
    )
    per_expert = _routed_expert_compute_layout(parallelism)

    bucket_configs = []
    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    for layer_id, layer in enumerate(model_config.layers):
        prefix = f"layers.{layer_id}"
        assert isinstance(layer.attention, GQAttention.Config)
        projections = ["qkv_linear.wqkv", "wo"]
        dense_fqns = [f"{prefix}.attention.{p}.weight" for p in projections]

        if layer.feed_forward is not None:
            dense_fqns += [f"{prefix}.feed_forward.{p}.weight" for p in ("w13", "w2")]
        routed_fqns = []
        if layer.moe is not None:
            dense_fqns.append(f"{prefix}.moe.router.gate.weight")
            if layer.moe.shared_experts is not None:
                dense_fqns += [
                    f"{prefix}.moe.shared_experts.{p}.weight" for p in ("w13", "w2")
                ]
            routed_fqns = [
                f"{prefix}.moe.routed_experts.inner_experts.{p}"
                for p in ("w1_EFD", "w2_EDF", "w3_EFD")
            ]

        compute_sharding_by_fqn.update({fqn: owned for fqn in dense_fqns})
        compute_sharding_by_fqn.update({fqn: per_expert for fqn in routed_fqns})
        bucket_configs.append(BucketConfig(name=prefix, patterns=tuple(dense_fqns)))
        if routed_fqns:
            bucket_configs.append(
                BucketConfig(
                    name=f"{prefix}.routed-experts", patterns=tuple(routed_fqns)
                )
            )

    # Muon is designed for matrix parameters; norms, embeddings and the LM head
    # stay on AdamW (Moonlight, Sec. 2.2: https://arxiv.org/abs/2502.16982).
    muon_pattern = (
        "(?:" + "|".join(fqn.replace(".", r"\.") for fqn in compute_sharding_by_fqn)
    ) + ")$"
    return OptimizersContainer.Config(
        implementation="foreach",
        param_groups=[
            ParamGroupConfig(
                pattern=muon_pattern,
                optimizer_name="DistMuon",
                optimizer_kwargs={
                    "lr": lr,
                    "weight_decay": 0.1,
                    "foreach": False,
                    "adjust_lr_fn": "match_rms_adamw",
                },
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={
                    "lr": lr,
                    "betas": (0.9, 0.95),
                    "eps": 1e-8,
                    "weight_decay": 0.1,
                },
            ),
        ],
        optimizer_factory_kwargs_by_name={
            "DistMuon": {
                "bucket_configs": tuple(bucket_configs),
                "compute_sharding_by_fqn": compute_sharding_by_fqn,
            }
        },
    )
