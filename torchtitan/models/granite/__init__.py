# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""IBM Granite dense decoders (HF ``GraniteForCausalLM``, model_type ``granite``).

Granite is Llama-shaped plus four scalar factors (see ``model.py``). Flavors:

``3b`` matches granite-4.1-3b (and its -base checkpoint): 40 layers, dim 2560,
GQA 40/8 with head_dim 64, MLP 8192, vocab 100352, tied embeddings, RoPE theta
1e7, and the multipliers embedding 12, residual 0.22, attention 1/64 and logits
1/10.
"""

from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.qwen3.parallelize import parallelize_qwen3
from torchtitan.protocols.model_spec import ModelSpec

from .model import build_granite_config, check_hf_config, GraniteArgs
from .state_dict_adapter import GraniteStateDictAdapter

__all__ = [
    "GraniteArgs",
    "GraniteStateDictAdapter",
    "build_granite_config",
    "check_hf_config",
    "granite_configs",
    "model_registry",
]


# Values from ibm-granite/granite-4.1-3b's config.json.
_GRANITE_3B = GraniteArgs(
    hidden_size=2560,
    num_hidden_layers=40,
    num_attention_heads=40,
    num_key_value_heads=8,
    head_dim=64,
    intermediate_size=8192,
    vocab_size=100352,
    rms_norm_eps=1e-5,
    rope_theta=1e7,
    tie_word_embeddings=True,
    embedding_multiplier=12.0,
    residual_multiplier=0.22,
    attention_multiplier=0.015625,
    logits_scaling=10.0,
)

granite_configs: dict[str, tuple[GraniteArgs, int]] = {
    "3b": (_GRANITE_3B, 131072),
}


def model_registry(
    flavor: str,
    *,
    seq_len: int | None = None,
    attn_backend: str = "varlen",
) -> ModelSpec:
    """Build a flavor's ModelSpec."""
    args, max_context_len = granite_configs[flavor]
    context_len = seq_len or max_context_len
    if context_len > max_context_len:
        raise ValueError(
            f"Requested seq_len {context_len} exceeds max context length "
            f"{max_context_len} for flavor {flavor}"
        )
    config = build_granite_config(args, attn_backend=attn_backend, seq_len=context_len)
    return ModelSpec(
        name="granite",
        flavor=flavor,
        model=config,
        max_context_length=context_len,
        # GptTrainstationModel.Config sets per-layer sharding in
        # update_from_config, so Qwen3's generic Decoder parallelize (AC,
        # compile, FSDP) applies unchanged.
        parallelize_fn=parallelize_qwen3,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=None,
        state_dict_adapter=GraniteStateDictAdapter,
    )
