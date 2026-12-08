# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass, replace
from typing import Annotated

import tyro

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.trainer import Trainer

from . import model_registry
from .mup import build_mup_dense, MuPTrainingConfig

# Embedding and LM head rows are padded to this multiple.
_VOCAB_PAD_MULTIPLE = 128


def _padded_vocab_size(vocab_size: int) -> int:
    return math.ceil(vocab_size / _VOCAB_PAD_MULTIPLE) * _VOCAB_PAD_MULTIPLE


def _validate_vocab_size(vocab_size: int) -> None:
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}.")


def _set_loss_vocab_size(config: Trainer.Config, vocab_size: int) -> None:
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    assert isinstance(config.loss.loss_fn, CrossEntropyLoss.Config)
    config.loss.loss_fn.global_vocab_size = vocab_size


def _check_tokenizer_fits(trainer: Trainer, vocab_size: int, requested: int) -> None:
    # The tokenizer is built inside Trainer.__init__; ids at or past
    # vocab_size would index past the embedding.
    tokenizer_vocab_size = trainer.tokenizer.get_vocab_size()
    if tokenizer_vocab_size > vocab_size:
        raise ValueError(
            f"vocab_size {vocab_size} (padded from {requested}) is "
            f"smaller than the tokenizer's {tokenizer_vocab_size} ids."
        )


class GptTrainstationTrainer(Trainer):
    """Trainer for a dense standard-parametrization (no muP) flavor whose lr,
    init std and vocab size come from the CLI (``--lr``,
    ``--initializer_range``, ``--vocab_size``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        lr: float
        """AdamW lr of every param group."""

        initializer_range: float
        """Init std of the embedding, LM head and hidden matrices; output
        projections divide it by ``sqrt(2 * n_layers)``."""

        vocab_size: int
        """Embedding and LM head size, padded up to a multiple of 128. Must be
        at least the tokenizer's vocab size."""

        attn_backend: Annotated[str, tyro.conf.Suppress]
        """Attention backend the model is rebuilt with."""

        def __post_init__(self) -> None:
            super(GptTrainstationTrainer.Config, self).__post_init__()
            if self.lr <= 0:
                raise ValueError(f"lr must be positive, got {self.lr}.")
            if self.initializer_range <= 0:
                raise ValueError(
                    f"initializer_range must be positive, got {self.initializer_range}."
                )
            _validate_vocab_size(self.vocab_size)

    def __init__(self, config: Config):
        # The config registry built model_spec, the optimizer and the loss from
        # its own defaults, before the CLI was parsed. Rebuild them from
        # config.initializer_range, config.lr and config.vocab_size here, before
        # Trainer builds anything. Other --optimizer.* overrides are kept.
        vocab_size = _padded_vocab_size(config.vocab_size)
        config.model_spec = model_registry(
            config.model_spec.flavor,
            seq_len=config.model_spec.max_context_length,
            attn_backend=config.attn_backend,
            initializer_range=config.initializer_range,
            vocab_size=vocab_size,
        )
        config.optimizer = replace(
            config.optimizer,
            param_groups=[
                replace(
                    group, optimizer_kwargs={**group.optimizer_kwargs, "lr": config.lr}
                )
                for group in config.optimizer.param_groups
            ],
        )
        _set_loss_vocab_size(config, vocab_size)

        super().__init__(config)

        _check_tokenizer_fits(self, vocab_size, config.vocab_size)


class GptTrainstationMuPTrainer(Trainer):
    """Trainer for a dense muP flavor whose muP settings and vocab size come
    from the CLI (``--mup.*``, ``--vocab_size``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        mup: MuPTrainingConfig
        """muP settings. The model and the optimizer's param groups are rebuilt
        from these, so ``--mup.<field>`` on the CLI takes effect."""

        vocab_size: int
        """Embedding and LM head size, padded up to a multiple of 128. Must be
        at least the tokenizer's vocab size."""

        def __post_init__(self) -> None:
            super(GptTrainstationMuPTrainer.Config, self).__post_init__()
            _validate_vocab_size(self.vocab_size)

    def __init__(self, config: Config):
        # The config registry built model_spec, the optimizer and the loss from
        # its own defaults, before the CLI was parsed. Rebuild them from
        # config.mup and config.vocab_size here, before Trainer builds anything.
        # Only the param groups depend on muP, so other --optimizer.* overrides
        # are kept.
        vocab_size = _padded_vocab_size(config.vocab_size)
        model_spec, optimizer = build_mup_dense(
            config.model_spec.flavor,
            seq_len=config.model_spec.max_context_length,
            mup=config.mup,
            vocab_size=vocab_size,
        )
        config.model_spec = model_spec
        config.optimizer = replace(
            config.optimizer, param_groups=optimizer.param_groups
        )
        _set_loss_vocab_size(config, vocab_size)

        super().__init__(config)

        _check_tokenizer_fits(self, vocab_size, config.vocab_size)
