# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, replace

from torchtitan.trainer import Trainer

from . import MuPConfig
from .mup import build_mup_dense


class GptTrainstationTrainer(Trainer):
    """Trainer for a dense muP flavor whose multipliers come from ``--mup.*``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        mup: MuPConfig
        """muP multipliers (``--mup.m_width``, ``--mup.m_emb``,
        ``--mup.m_residual``). The model and the optimizer's param groups are
        rebuilt from these, so CLI overrides take effect."""

    def __init__(self, config: Config):
        # The config registry built model_spec and the optimizer from its own muP
        # defaults, before the CLI was parsed. Rebuild both from config.mup here,
        # before Trainer builds anything. Only the param groups depend on muP, so
        # other --optimizer.* overrides are kept.
        model_spec, optimizer = build_mup_dense(
            config.model_spec.flavor,
            seq_len=config.model_spec.max_context_length,
            mup=config.mup,
        )
        config.model_spec = model_spec
        config.optimizer = replace(
            config.optimizer, param_groups=optimizer.param_groups
        )
        super().__init__(config)
