# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SFT recipes of ibm-granite/granite-4.1-3b-base on torchtitan's native Granite model.

Select with ``--module granite_tt --config <name>`` and this file's parent directory on PYTHONPATH
(``run.sh`` does both). The recipes are the team's single-domain runs, moved onto one trainer:

``granite_3b_reasoning_sft``
    Math and code (scripts/granite_reasoning_sft, there on the transformers modeling backend): chat rows,
    loss on the assistant turn, 131,072 tokens per GPU per step from documents of up to 32,768 tokens,
    AdamW betas 0.9/0.95, 60 warmup steps, cosine to 0.1x. The data, the processor and the hyperparameters
    are that folder's; only the model implementation differs (the embedding stays tied to the output head).

``granite_3b_mix_sft``
    The three domains in one run, in the Granite 4.2 chat format (see the function).

``granite_3b_if_sft``
    Instruction following (scripts/skyrl/sft_if_granite4p1_3b.sh, there on SkyRL's Megatron backend):
    pretokenized rows, 64 documents per step for 19,384 steps (2 epochs), AdamW betas 0.9/0.999 without
    weight decay on norms and biases, 588 warmup steps, constant, linear decay to 0 over the last 20%.

Environment (config functions take no CLI arguments):
  SFT_ASSETS          HF folder of the starting checkpoint (config.json, safetensors, tokenizer, chat template)
  SFT_STEPS           total optimizer steps (sets the LR schedule length)
  SFT_FAST            1 (default): torch.compile, FSDP parameters kept unsharded between forward and backward
  SFT_NO_AC_LAYERS    reasoning: leading transformer blocks without activation recompute (16 of 40: 223 GiB of 288)
  SFT_CKPT_INTERVAL   checkpoint interval in steps
  reasoning: SFT_DATA_DIR, SFT_HELDOUT, SFT_SEQ_LEN (32768), SFT_ROWS_PER_RANK (4), SFT_NUM_GPUS (8), SFT_LR (1e-5),
             SFT_VAL_STEPS (4)
  IF:        SFT_IF_TRAIN, SFT_IF_HOLDOUT (parquet files), SFT_SEED (401), SFT_VAL_FREQ (1938)
  mix:       SFT_MIX_DIR (math/ and code/ in the 4.2 format), SFT_IF_TRAIN, SFT_IF_HOLDOUT
"""

import glob
import os

import pyarrow.parquet as pq

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    DatasetMixConfig,
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
    WeightedDataset,
)
from torchtitan.components.data.pretokenized import PretokenizedSFTProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import (
    default_adamw,
    LRSchedulersContainer,
    OptimizersContainer,
    ParamGroupConfig,
)
from torchtitan.components.validate import Validator
from torchtitan.config import TrainingConfig
from torchtitan.distributed.activation_checkpoint import RegionAC
from torchtitan.experiments.transformers_modeling_backend.tokenizer import (
    HFBackendTokenizer,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.granite import model_registry
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from granite_tt.data import DocBatchSFTDataLoader
from granite_tt.validate import DomainValidator


def _env(name: str, default):
    return type(default)(os.environ.get(name, default))


def _assets() -> str:
    path = os.environ.get("SFT_ASSETS", "")
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(f"SFT_ASSETS={path!r} is not an HF model folder")
    return path


def _fast(config: Trainer.Config) -> None:
    """PR #36's settings for 8x MI355X, to be run with TT_HIPKITTENS_ATTN=1."""
    if _env("SFT_FAST", 1):
        config.compile.enable = True
        config.parallelism.fsdp_reshard_after_forward = "never"


def _checkpoint(interval: int) -> CheckpointManager.Config:
    return CheckpointManager.Config(
        enable=True,
        initial_load_in_hf=True,
        initial_load_model_only=True,
        interval=interval,
        keep_latest_k=2,
        last_save_model_only=False,
    )


# ---------------------------------------------------------------- math / code


def _messages(sample):
    return sample["messages"]


def _not_none(sample) -> bool:
    return sample is not None


def _chat_dataset(files, seq_len: int) -> FirstFitPackingConfig:
    from granite_sft.processor import (  # scripts/granite_reasoning_sft
        PromptChatProcessor,
    )

    def fits(sample) -> bool:
        return sample["n_tokens"] <= seq_len

    return FirstFitPackingConfig(
        dataset=SingleDatasetConfig(
            source=HuggingFaceRandomAccessSource.Config(
                path="parquet",
                split="train",
                load_dataset_kwargs={"data_files": files},
            ),
            pre_filters=(fits,),
            processor=PromptChatProcessor.Config(messages_fn=_messages),
            post_filters=(_not_none,),
        ),
    )


def granite_3b_reasoning_sft() -> Trainer.Config:
    seq_len = _env("SFT_SEQ_LEN", 32768)
    tokens_per_rank = _env("SFT_ROWS_PER_RANK", 4) * seq_len
    data_dir = os.environ["SFT_DATA_DIR"]
    train_files = sorted(glob.glob(f"{data_dir}/train-*.parquet"))
    if not train_files:
        raise FileNotFoundError(f"no train-*.parquet in SFT_DATA_DIR={data_dir}")
    model_spec = model_registry("3b", seq_len=seq_len)
    config = Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec)
            ),
        ),
        hf_assets_path=_assets(),
        model_spec=model_spec,
        tokenizer=HFBackendTokenizer.Config(),
        optimizer=default_adamw(lr=_env("SFT_LR", 1e-5), weight_decay=0.01),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=60, decay_type="cosine", min_lr_factor=0.1
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
            num_tokens_per_train_step=tokens_per_rank * _env("SFT_NUM_GPUS", 8),
            max_context_length=seq_len,
            steps=_env("SFT_STEPS", 4800),
            # Varlen document metadata is dynamic (no max_num_documents).
            disable_cuda_graphs=True,
        ),
        dataloader=GrainDataLoader.Config(dataset=_chat_dataset(train_files, seq_len)),
        validator=Validator.Config(
            enable=True,
            freq=100,
            steps=_env("SFT_VAL_STEPS", 4),
            dataloader=GrainDataLoader.Config(
                dataset=_chat_dataset(
                    [os.environ.get("SFT_HELDOUT", f"{data_dir}/heldout.parquet")],
                    seq_len,
                ),
                shuffle=False,
                repeat=False,
            ),
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=_checkpoint(_env("SFT_CKPT_INTERVAL", 200)),
        # Recompute every block but its attention op, except in the first blocks, which keep everything.
        activation_checkpoint=RegionAC.Config(
            save_regions=["attention.inner_attention"],
            num_layers_no_ac=_env("SFT_NO_AC_LAYERS", 16),
        ),
    )
    _fast(config)
    return config


# ------------------------------------------------------- instruction following


def _sft_adamw(*, lr: float, weight_decay: float) -> OptimizersContainer.Config:
    """AdamW with SkyRL's defaults (betas 0.9/0.999); norms and biases get no weight decay, as in Megatron."""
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


def granite_3b_if_sft() -> Trainer.Config:
    seq_len, docs_per_step = 16384, 64
    train, holdout = os.environ["SFT_IF_TRAIN"], os.environ["SFT_IF_HOLDOUT"]
    holdout_rows = pq.ParquetFile(holdout).metadata.num_rows
    model_spec = model_registry("3b", seq_len=seq_len)
    config = Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec)
            ),
        ),
        hf_assets_path=_assets(),
        model_spec=model_spec,
        optimizer=_sft_adamw(lr=1e-5, weight_decay=0.01),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=588, decay_ratio=0.2, decay_type="linear", min_lr_factor=0.0
        ),
        training=TrainingConfig(
            # Nominal: DocBatchSFTDataLoader sizes every batch itself (64 documents are about 53K tokens).
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            max_context_length=seq_len,
            max_norm=1.0,
            steps=_env(
                "SFT_STEPS", 19384
            ),  # 620,288 rows / 64 = 9,692 steps per epoch, 2 epochs
            disable_cuda_graphs=True,
        ),
        dataloader=DocBatchSFTDataLoader.Config(
            dataset_path=train, docs_per_step=docs_per_step, seed=_env("SFT_SEED", 401)
        ),
        # The whole holdout, in order, after step 1 (in effect before training: the first step's LR is
        # 1e-5 / 588) and then ten times per run, as in the SkyRL recipe.
        validator=Validator.Config(
            enable=True,
            freq=_env("SFT_VAL_FREQ", 1938),
            steps=-(-holdout_rows // docs_per_step),
            dataloader=DocBatchSFTDataLoader.Config(
                dataset_path=holdout,
                docs_per_step=docs_per_step,
                shuffle=False,
                repeat=False,
            ),
        ),
        metrics=MetricsProcessor.Config(log_freq=10),
        checkpoint=_checkpoint(_env("SFT_CKPT_INTERVAL", 2000)),
    )
    if _env("SFT_FAST", 1):
        config.parallelism.fsdp_reshard_after_forward = "never"
        # No torch.compile: the batch size changes every step.
    return config


# ------------------------------------------------------------ three domains


def _pretok_dataset(files) -> SingleDatasetConfig:
    return SingleDatasetConfig(
        source=HuggingFaceRandomAccessSource.Config(
            path="parquet",
            split="train",
            load_dataset_kwargs={
                "data_files": files,
                "columns": ["input_ids", "loss_mask"],
            },
        ),
        processor=PretokenizedSFTProcessor.Config(),
        post_filters=(_not_none,),
    )


def _mix_parts() -> dict[str, dict]:
    """Per domain: training files, held-out file, and its share of the run in tokens.

    A domain's share is what its own run trained on: math and code 4,800 steps of 1,048,576 tokens each,
    instruction following two epochs of its 0.515B tokens. SFT_MIX_DIR holds math/ and code/ rendered with
    the Granite 4.2 chat template (build_render42.py, with stats.json); the IF data already is.
    """
    import json

    mix_dir = os.environ["SFT_MIX_DIR"]
    parts = {}
    for name, budget in (("math", 4800 * 1048576), ("code", 4800 * 1048576)):
        with open(f"{mix_dir}/{name}/stats.json") as f:
            total = json.load(f)["train_total"]
        parts[name] = {
            "files": sorted(glob.glob(f"{mix_dir}/{name}/train-*.parquet")),
            "heldout": f"{mix_dir}/{name}/heldout.parquet",
            "tokens": budget,
            "rows": total["rows"],
            "row_tokens": total["tokens"] / total["rows"],
        }
    if_rows, if_tokens = (
        620288,
        515438929 - 620288,
    )  # input positions: one less than the tokens of a row
    parts["if"] = {
        "files": [os.environ["SFT_IF_TRAIN"]],
        "heldout": os.environ["SFT_IF_HOLDOUT"],
        "tokens": 2 * if_tokens,
        "rows": if_rows,
        "row_tokens": if_tokens / if_rows,
    }
    # SFT_MIX_DOMAINS: a subset, e.g. "if" for one domain alone under this recipe; the step count follows.
    keep = [
        d.strip() for d in os.environ.get("SFT_MIX_DOMAINS", "math,code,if").split(",")
    ]
    return {name: part for name, part in parts.items() if name in keep}


def granite_3b_mix_sft() -> Trainer.Config:
    """Math, code and instruction following in one run, all in the Granite 4.2 chat format.

    Batch size, learning rate and schedule of the math/code recipe (1,048,576 tokens per step, lr 1e-5,
    60 warmup steps, cosine to 0.1x, AdamW betas 0.9/0.95). Documents are drawn from the three domains with
    probabilities that give each domain its own run's token budget over the whole run, then packed together.
    """
    seq_len = 32768
    tokens_per_rank = _env("SFT_ROWS_PER_RANK", 4) * seq_len
    num_gpus = _env("SFT_NUM_GPUS", 8)
    parts = _mix_parts()
    total_tokens = sum(p["tokens"] for p in parts.values())
    steps = _env("SFT_STEPS", round(total_tokens / (tokens_per_rank * num_gpus)))
    model_spec = model_registry("3b", seq_len=seq_len)

    def heldout(name: str) -> GrainDataLoader.Config:
        return GrainDataLoader.Config(
            dataset=FirstFitPackingConfig(
                dataset=_pretok_dataset([parts[name]["heldout"]])
            ),
            shuffle=False,
            repeat=False,
        )

    config = Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec)
            ),
        ),
        hf_assets_path=_assets(),
        model_spec=model_spec,
        optimizer=default_adamw(lr=_env("SFT_LR", 1e-5), weight_decay=0.01),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=60, decay_type="cosine", min_lr_factor=0.1
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
            num_tokens_per_train_step=tokens_per_rank * num_gpus,
            max_context_length=seq_len,
            steps=steps,
            disable_cuda_graphs=True,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=FirstFitPackingConfig(
                dataset=DatasetMixConfig(
                    datasets=tuple(
                        # The mix draws documents, so a domain's weight is its token share over its document length.
                        WeightedDataset(
                            dataset=_pretok_dataset(p["files"]),
                            weight=p["tokens"] / p["row_tokens"],
                        )
                        for p in parts.values()
                    )
                ),
            ),
        ),
        validator=DomainValidator.Config(
            enable=True,
            freq=_env("SFT_VAL_FREQ", 200),
            steps=_env("SFT_VAL_STEPS", 4),
            dataloader=heldout(next(iter(parts))),
            domains={name: heldout(name) for name in parts},
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=_checkpoint(_env("SFT_CKPT_INTERVAL", 200)),
        activation_checkpoint=RegionAC.Config(
            save_regions=["attention.inner_attention"],
            num_layers_no_ac=_env("SFT_NO_AC_LAYERS", 16),
        ),
    )
    _fast(config)
    return config
