# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SFT of ibm-granite/granite-4.1-3b-base on the no-tool (cot) half of
nvidia/Nemotron-SFT-Math-v4, through the transformers modeling backend.

Kept outside the torchtitan checkout; select it with
``--module granite_sft --config granite41_3b_math_v4`` and this file's parent
directory on PYTHONPATH. Data comes from ``prepare_data.py`` (cot rows with an
``n_tokens`` column; a 0.5% held-out split in ``heldout.parquet``).

Environment overrides (the config function arguments are not CLI flags):
  SFT_SEQ_LEN        maximum sequence length; longer rows are dropped (32768)
  SFT_ROWS_PER_RANK  full-length rows per GPU per forward (4; 224 GB of 288 GB)
  SFT_ACCUM          gradient accumulation steps (1)
  SFT_NUM_GPUS       training GPUs, set by run_sft.sh from GPUS (7)
  SFT_NUM_SHARDS     number of training shards to read (all 8; fewer for tests)
  SFT_DATA_DIR       directory with the train-*.parquet files (data; data_sel is
                     the subset made by select_data.py)
  SFT_HELDOUT        held-out parquet file (data/heldout.parquet)
  SFT_LR             peak learning rate (1e-5)
  SFT_STEPS          total optimizer steps; sets the cosine schedule length (2000)
  SFT_VAL_STEPS      held-out batches per validation (4)
"""

import glob
import os

import paths  # noqa: E402  (scripts/granite_reasoning_sft is on PYTHONPATH)

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optimizer import default_adamw, LRSchedulersContainer
from torchtitan.components.validate import Validator
from torchtitan.config import TrainingConfig
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.experiments.transformers_modeling_backend import model_registry
from torchtitan.experiments.transformers_modeling_backend.config_registry import (
    TransformersBackendConfig,
)
from torchtitan.experiments.transformers_modeling_backend.tokenizer import (
    HFBackendTokenizer,
)
from torchtitan.observability.metrics import MetricsProcessor

from granite_sft.processor import PromptChatProcessor

ASSETS = paths.ASSETS
DATA = os.path.join(paths.WORK, "data")
NUM_TRAIN_GPUS = int(os.environ.get("SFT_NUM_GPUS", 7))


def _messages(sample):
    return sample["messages"]


def _not_none(sample) -> bool:
    return sample is not None


def _chat_dataset(files, seq_len: int) -> FirstFitPackingConfig:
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


def granite41_3b_math_v4() -> TransformersBackendConfig:
    seq_len = int(os.environ.get("SFT_SEQ_LEN", 32768))
    rows_per_rank = int(os.environ.get("SFT_ROWS_PER_RANK", 4))
    accum = int(os.environ.get("SFT_ACCUM", 1))
    num_shards = int(os.environ.get("SFT_NUM_SHARDS", 8))
    train_dir = os.environ.get("SFT_DATA_DIR", DATA)
    train_files = sorted(glob.glob(f"{train_dir}/train-*.parquet"))[:num_shards]
    tokens_per_microbatch = rows_per_rank * seq_len
    return TransformersBackendConfig(
        loss=CrossEntropyLoss.Config(),
        hf_assets_path=ASSETS,
        hf_model="ibm-granite/granite-4.1-3b-base",
        model_spec=model_registry("sft_full", seq_len=seq_len),
        tokenizer=HFBackendTokenizer.Config(),
        optimizer=default_adamw(
            lr=float(os.environ.get("SFT_LR", 1e-5)), weight_decay=0.01
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=60,
            decay_type="cosine",
            min_lr_factor=0.1,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
            num_tokens_per_train_step=tokens_per_microbatch * NUM_TRAIN_GPUS * accum,
            max_context_length=seq_len,
            steps=int(os.environ.get("SFT_STEPS", 2000)),
        ),
        dataloader=GrainDataLoader.Config(dataset=_chat_dataset(train_files, seq_len)),
        validator=Validator.Config(
            enable=True,
            freq=100,
            steps=int(os.environ.get("SFT_VAL_STEPS", 4)),
            dataloader=GrainDataLoader.Config(
                dataset=_chat_dataset(
                    [os.environ.get("SFT_HELDOUT", f"{DATA}/heldout.parquet")], seq_len
                ),
                shuffle=False,
                repeat=False,
            ),
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            enable=True,
            initial_load_in_hf=True,
            initial_load_model_only=True,
            interval=100,
            keep_latest_k=2,
            last_save_model_only=False,
        ),
        activation_checkpoint=SelectiveAC.Config(),
    )
