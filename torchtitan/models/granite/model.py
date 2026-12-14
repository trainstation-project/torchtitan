# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Granite architecture description and its torchtitan model config.

Granite reuses ``GptTrainstationModel`` and ``GptTrainstationTransformerBlock``,
which already carry all four of Granite's scalar factors:

    HF GraniteConfig        torchtitan
    embedding_multiplier -> GptTrainstationModel.Config.m_emb
    residual_multiplier  -> GptTrainstationTransformerBlock.Config.m_residual
    attention_multiplier -> GQAttention.Config.attention_multiplier (the whole
                            softmax scale, replacing 1 / sqrt(head_dim))
    logits_scaling       -> GptTrainstationModel.Config.m_width (the lm_head
                            input is divided by it, which equals dividing the
                            logits because the lm_head has no bias)
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import partial
from typing import Any

import torch.nn as nn

from torchtitan.models.common import CosSinRoPE, Embedding, Linear, RMSNorm
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.models.gpt_trainstation import _normal_init
from torchtitan.models.gpt_trainstation.model import (
    GptTrainstationModel,
    GptTrainstationTransformerBlock,
)

__all__ = ["GraniteArgs", "build_granite_config", "check_hf_config"]


# Granite checkpoints are always loaded for fine-tuning, so the init below only
# matters for runs without a checkpoint (debug runs and tests). It is the
# Qwen3 / Megatron scheme: normal std 0.02, output projections scaled by
# 1 / sqrt(2 * n_layers).
_INIT_STD = 0.02


def _norm(dim: int, eps: float) -> RMSNorm.Config:
    return RMSNorm.Config(
        normalized_shape=dim, eps=eps, param_init={"weight": nn.init.ones_}
    )


def _factor(value: float) -> float | None:
    """A multiplier of exactly 1 is the same as none; skip the extra op."""
    return None if value == 1.0 else float(value)


@dataclass(frozen=True, kw_only=True, slots=True)
class GraniteArgs:
    """Architecture of a dense Granite model, in HF ``GraniteConfig`` terms.

    Only the fields that change the computation are kept. Field names match
    the keys of a Granite ``config.json`` so mismatches read naturally.
    """

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    embedding_multiplier: float
    residual_multiplier: float
    attention_multiplier: float
    logits_scaling: float

    @classmethod
    def from_hf_config(cls, hf_config: Mapping[str, Any]) -> "GraniteArgs":
        """Read a Granite ``config.json`` (legacy ``rope_theta`` or
        transformers 5 ``rope_parameters``).

        Missing keys take ``GraniteConfig``'s defaults. Features the torchtitan
        model does not implement raise ``ValueError``.
        """
        model_type = hf_config.get("model_type", "granite")
        if model_type != "granite":
            raise ValueError(f"Expected model_type 'granite', got {model_type!r}.")
        hidden_act = hf_config.get("hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(f"Granite: hidden_act {hidden_act!r} is not supported.")
        for key in ("attention_bias", "mlp_bias"):
            if hf_config.get(key, False):
                raise ValueError(f"Granite: {key}=True is not supported.")
        if hf_config.get("rope_scaling") is not None:
            raise ValueError("Granite: rope_scaling is not supported.")
        rope_parameters = hf_config.get("rope_parameters") or {}
        rope_type = rope_parameters.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(f"Granite: rope_type {rope_type!r} is not supported.")
        # 10000 is GraniteConfig's (RotaryEmbeddingConfigMixin's) default.
        rope_theta = (
            rope_parameters.get("rope_theta") or hf_config.get("rope_theta") or 10000.0
        )

        hidden_size = hf_config["hidden_size"]
        num_attention_heads = hf_config["num_attention_heads"]
        num_key_value_heads = hf_config.get("num_key_value_heads")
        return cls(
            hidden_size=hidden_size,
            num_hidden_layers=hf_config["num_hidden_layers"],
            num_attention_heads=num_attention_heads,
            num_key_value_heads=(
                num_attention_heads
                if num_key_value_heads is None
                else num_key_value_heads
            ),
            # GraniteAttention: getattr(config, "head_dim", hidden // heads).
            head_dim=hf_config.get("head_dim") or hidden_size // num_attention_heads,
            intermediate_size=hf_config["intermediate_size"],
            vocab_size=hf_config["vocab_size"],
            rms_norm_eps=float(hf_config.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_theta),
            tie_word_embeddings=bool(hf_config.get("tie_word_embeddings", False)),
            embedding_multiplier=float(hf_config.get("embedding_multiplier", 1.0)),
            residual_multiplier=float(hf_config.get("residual_multiplier", 1.0)),
            attention_multiplier=float(hf_config.get("attention_multiplier", 1.0)),
            logits_scaling=float(hf_config.get("logits_scaling", 1.0)),
        )

    @classmethod
    def from_model_config(cls, config: GptTrainstationModel.Config) -> "GraniteArgs":
        """Recover the architecture from a config built by
        :func:`build_granite_config`."""
        layer = config.layers[0]
        attention = layer.attention
        assert isinstance(attention, GQAttention.Config)
        rope = attention.rope
        assert layer.feed_forward is not None and rope is not None
        head_dim = (
            attention.head_dim
            if attention.head_dim is not None
            else attention.dim // attention.n_heads
        )
        attention_multiplier = attention.attention_multiplier
        return cls(
            hidden_size=config.dim,
            num_hidden_layers=len(config.layers),
            num_attention_heads=attention.n_heads,
            num_key_value_heads=(
                attention.n_kv_heads
                if attention.n_kv_heads is not None
                else attention.n_heads
            ),
            head_dim=head_dim,
            intermediate_size=layer.feed_forward.w2.in_features,
            vocab_size=config.vocab_size,
            rms_norm_eps=config.norm.eps,
            rope_theta=float(rope.theta),
            tie_word_embeddings=config.enable_weight_tying,
            embedding_multiplier=config.m_emb if config.m_emb is not None else 1.0,
            residual_multiplier=(
                layer.m_residual if layer.m_residual is not None else 1.0
            ),
            attention_multiplier=(
                attention_multiplier
                if attention_multiplier is not None
                else head_dim**-0.5
            ),
            logits_scaling=config.m_width if config.m_width is not None else 1.0,
        )


def build_granite_config(
    args: GraniteArgs,
    *,
    attn_backend: str,
    seq_len: int,
) -> GptTrainstationModel.Config:
    """Build the torchtitan model config for a Granite architecture.

    The layers are Llama's: GQA without QK norm, rotate-half RoPE (``CosSinRoPE``,
    which matches HF's ``rotate_half``, so checkpoints need no q/k permutation)
    and a SwiGLU MLP without biases.
    """
    dim = args.hidden_size
    head_dim = args.head_dim
    n_layers = args.num_hidden_layers
    linear_init = _normal_init(_INIT_STD)
    out_proj_init = _normal_init(_INIT_STD / math.sqrt(2 * n_layers))
    inner_attention = get_attention_config(attn_backend)
    rope = CosSinRoPE.Config(
        dim=head_dim, max_context_length=seq_len, theta=args.rope_theta
    )

    layers = []
    for _ in range(n_layers):
        feed_forward = make_ffn_config(
            dim=dim,
            hidden_dim=args.intermediate_size,
            w1_param_init=linear_init,
            w2w3_param_init=linear_init,
        )
        feed_forward.w2.param_init = out_proj_init
        layers.append(
            GptTrainstationTransformerBlock.Config(
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=args.num_attention_heads,
                    n_kv_heads=args.num_key_value_heads,
                    head_dim=head_dim,
                    wqkv_param_init=linear_init,
                    wo_param_init=out_proj_init,
                    inner_attention=inner_attention,
                    rope=rope,
                    qk_norm=None,
                    attention_multiplier=args.attention_multiplier,
                ),
                attention_norm=_norm(dim, args.rms_norm_eps),
                ffn_norm=_norm(dim, args.rms_norm_eps),
                feed_forward=feed_forward,
                moe=None,
                m_residual=_factor(args.residual_multiplier),
            )
        )

    return GptTrainstationModel.Config(
        dim=dim,
        vocab_size=args.vocab_size,
        tok_embeddings=Embedding.Config(
            num_embeddings=args.vocab_size,
            embedding_dim=dim,
            # A tied embedding is the lm_head weight, initialized there.
            param_init=(
                {"weight": skip_param_init}
                if args.tie_word_embeddings
                else {"weight": partial(nn.init.normal_, std=_INIT_STD)}
            ),
        ),
        norm=_norm(dim, args.rms_norm_eps),
        lm_head=Linear.Config(
            in_features=dim, out_features=args.vocab_size, param_init=linear_init
        ),
        layers=layers,
        m_emb=_factor(args.embedding_multiplier),
        m_width=_factor(args.logits_scaling),
        enable_weight_tying=args.tie_word_embeddings,
    )


def check_hf_config(
    model_config: GptTrainstationModel.Config, hf_config: Mapping[str, Any]
) -> None:
    """Raise ``ValueError`` if an HF Granite config describes a different model.

    A wrong multiplier, tying or RoPE theta still loads every weight, so
    without this check the mismatch would only show up as a bad loss.
    """
    expected = GraniteArgs.from_model_config(model_config)
    actual = GraniteArgs.from_hf_config(hf_config)
    mismatches = [
        f"{f.name}: model {getattr(expected, f.name)!r}, "
        f"checkpoint {getattr(actual, f.name)!r}"
        for f in fields(GraniteArgs)
        if getattr(expected, f.name) != getattr(actual, f.name)
    ]
    if mismatches:
        raise ValueError(
            "The HF Granite config does not match the torchtitan model; pick "
            "the flavor that matches the checkpoint. Mismatches: "
            + "; ".join(mismatches)
        )
