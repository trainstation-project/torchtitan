# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The model and muP optimizer of a dense muP flavor, built from its multipliers."""

from typing import cast

from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig
from torchtitan.protocols.model_spec import ModelSpec

from . import model_registry, MuPConfig
from .model import GptTrainstationModel

# Per-flavor settings that stay fixed while the muP multipliers are swept.
_MUP_RECIPES = {
    "130m": {
        "initializer_range": 0.1,
        "attention_multiplier": 1 / 64,
        "lr": 1e-2,
        "eps": 1e-10,
    },
}


def build_mup_dense(
    flavor: str, *, seq_len: int | None, mup: MuPConfig
) -> tuple[ModelSpec, OptimizersContainer.Config]:
    """Build a dense flavor's ModelSpec and muP AdamW config.

    ``mup`` sets the multipliers; init std, attention multiplier, lr and eps
    are fixed per flavor. Building both here keeps the model and the
    optimizer's ``lr / m_width`` group in agreement.
    """
    if flavor not in _MUP_RECIPES:
        raise ValueError(
            f"No muP recipe for flavor {flavor!r}; have {sorted(_MUP_RECIPES)}."
        )
    recipe = _MUP_RECIPES[flavor]
    model_spec = model_registry(
        flavor,
        seq_len=seq_len,
        initializer_range=recipe["initializer_range"],
        attention_multiplier=recipe["attention_multiplier"],
        mup_override=mup,
    )
    optimizer = mup_adamw_optimizer(model_spec, lr=recipe["lr"], eps=recipe["eps"])
    return model_spec, optimizer


def mup_adamw_optimizer(
    model_spec: ModelSpec,
    *,
    lr: float,
    weight_decay: float = 0.1,
    eps: float = 1e-8,
) -> OptimizersContainer.Config:
    """AdamW with muP param groups, matching lm-engine's ``param-groups/mup.yml``.

    - Norm weights and biases: ``lr``, no weight decay.
    - Token embedding and LM head: ``lr``.
    - Everything else (hidden matrices): ``lr / m_width``.
    """
    model_config = cast(GptTrainstationModel.Config, model_spec.model)
    if model_config.m_width is None:
        raise ValueError("mup_adamw_optimizer requires a model built with muP.")

    def adamw(group_lr: float, group_weight_decay: float) -> dict:
        return {
            "lr": group_lr,
            "betas": (0.9, 0.95),
            "eps": eps,
            "weight_decay": group_weight_decay,
        }

    return OptimizersContainer.Config(
        param_groups=[
            ParamGroupConfig(
                pattern=r"(?:norm\.weight|\.bias)$",
                optimizer_name="AdamW",
                optimizer_kwargs=adamw(lr, 0.0),
            ),
            ParamGroupConfig(
                pattern=r"(?:^|\.)(?:tok_embeddings|lm_head)\.weight$",
                optimizer_name="AdamW",
                optimizer_kwargs=adamw(lr, weight_decay),
                # Middle pipeline stages hold neither.
                allow_empty=True,
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs=adamw(lr / model_config.m_width, weight_decay),
            ),
        ],
    )
