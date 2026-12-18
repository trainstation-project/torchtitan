# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Annotated, Any

import torch
import torch.distributed as dist
import tyro

from torchtitan.components.data.collators import TrainerBatch
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.utils import quadratic_attention_flops_per_token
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


def causal_attention_pairs(positions_T: torch.Tensor) -> int:
    """Query-key pairs causal attention computes over packed tokens whose
    positions restart at 0 at every document piece (and every row): n (n + 1) / 2
    for a piece of n tokens."""
    ends_T = torch.ones_like(positions_T, dtype=torch.bool)
    ends_T[:-1] = positions_T[1:] == 0
    n = positions_T[ends_T].to(torch.int64) + 1
    return int((n * (n + 1) // 2).sum())


class _DocumentAttentionMetrics:
    """Logs ``mfu(%)`` and ``tflops`` counting causal attention within each
    document piece, from every batch's ``positions``, plus tokens/day and the
    ETA of ``training.steps``. torchtitan's own values count every
    ``max_context_length`` row as one full (non-causal) sequence, which with
    document masking overstates attention several times; they are kept as
    ``mfu_full_attention(%)`` and ``tflops_full_attention``. The console line
    still prints torchtitan's values."""

    def _setup_document_attention_metrics(self: Any) -> None:
        self._attention_pairs = 0
        # Unknown until the first log: train() loads the checkpoint after this.
        self._last_logged_step: int | None = None
        per_pair = 0
        for layer in self.config.model_spec.model.layers:
            attention = layer.attention
            assert isinstance(attention, GQAttention.Config)
            head_dim = attention.head_dim or attention.dim // attention.n_heads
            per_pair += quadratic_attention_flops_per_token(
                num_heads=attention.n_heads,
                qk_head_dim=head_dim,
                v_head_dim=head_dim,
                seq_len=1,
            )
        self._attention_flops_per_pair = per_pair
        # num_flops_per_token holds 6N plus attention over max_context_length keys.
        self._matmul_flops_per_token = (
            self.metrics_processor.num_flops_per_token
            - per_pair * self.config.training.max_context_length
        )
        log = self.metrics_processor.log

        def log_with_document_metrics(*args: Any, **kwargs: Any) -> None:
            # torchtitan's values, computed the way MetricsProcessor.log does.
            seconds = time.perf_counter() - self.metrics_processor.time_last_log
            tps = self.metrics_processor.ntokens_since_last_log / (
                seconds * self.parallel_dims.non_data_parallel_size
            )
            full_flops = self.metrics_processor.num_flops_per_token * tps
            kwargs["extra_metrics"] = {
                "mfu_full_attention(%)": 100
                * full_flops
                / self.metrics_processor.gpu_peak_flops,
                "tflops_full_attention": full_flops / 1e12,
                **(kwargs.get("extra_metrics") or {}),
                **self._document_attention_metrics(),
            }
            log(*args, **kwargs)

        self.metrics_processor.log = log_with_document_metrics

    def train(self: Any) -> None:
        self._setup_document_attention_metrics()
        super().train()  # pyrefly: ignore [missing-attribute]

    def batch_generator(
        self: Any, data_iterable: Iterable[TrainerBatch]
    ) -> Iterator[TrainerBatch]:
        # pyrefly: ignore [missing-attribute]
        batches = super().batch_generator(data_iterable)
        for input_dict in batches:
            positions_T = input_dict.get("positions")
            if positions_T is None:
                # One causal sequence per max_context_length row.
                seq_len = self.config.training.max_context_length
                rows = input_dict["labels"].numel() // seq_len
                self._attention_pairs += rows * seq_len * (seq_len + 1) // 2
            else:
                self._attention_pairs += causal_attention_pairs(positions_T)
            yield input_dict

    def _document_attention_metrics(self: Any) -> dict[str, float]:
        """Called on every rank at each log step, before MetricsProcessor.log
        resets its token count and timer."""
        mp = self.metrics_processor
        seconds = time.perf_counter() - mp.time_last_log
        pairs = torch.tensor(
            float(self._attention_pairs), dtype=torch.float64, device=self.device
        )
        world_size = 1
        if dist.is_initialized():
            dist.all_reduce(pairs)
            world_size = dist.get_world_size()
        non_dp = self.parallel_dims.non_data_parallel_size
        ntokens = mp.ntokens_since_last_log
        matmul_flops = self._matmul_flops_per_token * ntokens / non_dp
        attention_flops = (
            self._attention_flops_per_pair * pairs.item() / world_size / non_dp
        )
        flops_per_device = matmul_flops + attention_flops
        tokens_per_second = ntokens * (world_size // non_dp) / seconds
        steps = (
            1 if self._last_logged_step is None else self.step - self._last_logged_step
        )
        self._attention_pairs = 0
        self._last_logged_step = self.step
        remaining = max(self.config.training.steps - self.step, 0)
        return {
            # Replace torchtitan's mfu(%) and tflops (extra metrics win).
            "mfu(%)": 100 * flops_per_device / seconds / mp.gpu_peak_flops,
            "tflops": flops_per_device / seconds / 1e12,
            "attention_flops(%)": 100 * attention_flops / flops_per_device,
            "tokens_per_day(B)": tokens_per_second * 86400 / 1e9,
            "step_time(s)": seconds / steps,
            "eta(h)": remaining * seconds / steps / 3600,
        }


class GptTrainstationTrainer(_DocumentAttentionMetrics, Trainer):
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


class GptTrainstationMuPTrainer(_DocumentAttentionMetrics, Trainer):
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
