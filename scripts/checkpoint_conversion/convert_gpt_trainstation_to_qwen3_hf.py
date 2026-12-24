# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert a dense gpt_trainstation DCP checkpoint to a transformers Qwen3 folder.

    python scripts/checkpoint_conversion/convert_gpt_trainstation_to_qwen3_hf.py \\
        <DCP step folder> <out folder> [--flavor 4b_128k] [--dtype bfloat16] \\
        [--tokenizer <fast tokenizer folder>]

The dense flavors without muP are Qwen3's dense architecture with other sizes
(GQA with QK norm before rotate-half RoPE on the whole head, SwiGLU, pre-norm
RMSNorm, tied embedding, no biases), so the weights load into
``Qwen3ForCausalLM`` under renamed keys and stock transformers / vLLM serve
them. ``config.json`` is written from the flavor's model config.

Only the model weights are read (a full training checkpoint also holds the
optimizer, LR scheduler, data loader and training state). The fused ``w13`` and QKV projections are saved under their
logical ``w1``/``w3`` and ``wq``/``wk``/``wv`` keys by the model's state-dict
hooks, so there is nothing to split here. ``--tokenizer`` copies a tokenizer
folder (see ``scripts/chat_template/build_kimi_qwen4_fast_tokenizer.py``) next
to the weights and takes the eos/pad ids from it.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader

from torchtitan.models.gpt_trainstation import model_registry

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}

# torchtitan key (layer index as {}) -> Qwen3ForCausalLM key.
_LAYER_KEYS = {
    "attention.qkv_linear.wq.weight": "self_attn.q_proj.weight",
    "attention.qkv_linear.wk.weight": "self_attn.k_proj.weight",
    "attention.qkv_linear.wv.weight": "self_attn.v_proj.weight",
    "attention.wo.weight": "self_attn.o_proj.weight",
    "attention.q_norm.weight": "self_attn.q_norm.weight",
    "attention.k_norm.weight": "self_attn.k_norm.weight",
    "feed_forward.w1.weight": "mlp.gate_proj.weight",
    "feed_forward.w3.weight": "mlp.up_proj.weight",
    "feed_forward.w2.weight": "mlp.down_proj.weight",
    "attention_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
}
_TOP_KEYS = {
    "tok_embeddings.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
}


def qwen3_config(flavor: str) -> dict:
    """``config.json`` of the Qwen3 model equal to dense flavor ``flavor``."""
    spec = model_registry(flavor)
    config = spec.model
    layer = config.layers[0]
    attention = layer.attention
    if config.m_emb is not None or config.m_width is not None:
        raise ValueError(f"Flavor {flavor} uses muP multipliers; Qwen3 has none.")
    if any(l.moe is not None or l.m_residual is not None for l in config.layers):
        raise ValueError(f"Flavor {flavor} is not a dense model without muP.")
    if attention.attention_multiplier is not None or attention.qk_norm is None:
        raise ValueError(f"Flavor {flavor}: attention differs from Qwen3's.")
    if not config.enable_weight_tying:
        raise ValueError(f"Flavor {flavor} does not tie the embedding.")
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": config.vocab_size,
        "hidden_size": config.dim,
        "num_hidden_layers": len(config.layers),
        "num_attention_heads": attention.n_heads,
        "num_key_value_heads": attention.n_kv_heads,
        "head_dim": attention.head_dim,
        "intermediate_size": layer.feed_forward.w2.in_features,
        "hidden_act": "silu",
        "rms_norm_eps": config.norm.eps,
        "rope_theta": attention.rope.theta,
        "max_position_embeddings": spec.max_context_length,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": True,
        "initializer_range": 0.02,
        "use_cache": True,
        "use_sliding_window": False,
        "sliding_window": None,
        "max_window_layers": len(config.layers),
    }


def load_model_weights(
    checkpoint_dir: str | Path, num_layers: int
) -> dict[str, torch.Tensor]:
    """The model's tensors of a DCP folder, keyed as in the model's state dict.

    A training checkpoint stores them next to ``optimizer.*``, ``lr_scheduler.*``,
    ``dataloader.*`` and ``train_state.*`` entries, which are not read."""
    metadata = FileSystemReader(str(checkpoint_dir)).read_metadata()
    entries = metadata.state_dict_metadata
    keys = [f"layers.{i}.{name}" for i in range(num_layers) for name in _LAYER_KEYS]
    keys += [*_TOP_KEYS, "lm_head.weight"]
    missing = [key for key in keys if key not in entries]
    if missing:
        raise ValueError(f"{checkpoint_dir} has no {missing[:3]} ({len(missing)} keys).")
    state_dict = {
        key: torch.empty(entries[key].size, dtype=entries[key].properties.dtype)
        for key in keys
    }
    dcp.load(state_dict, checkpoint_id=str(checkpoint_dir))
    return state_dict


def to_qwen3_state_dict(
    weights: dict[str, torch.Tensor], num_layers: int
) -> dict[str, torch.Tensor]:
    """Rename every tensor; raise on a key Qwen3 has no place for."""
    out = {}
    for key, value in weights.items():
        match = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
        if match and match.group(2) in _LAYER_KEYS:
            out[f"model.layers.{match.group(1)}.{_LAYER_KEYS[match.group(2)]}"] = value
        elif key in _TOP_KEYS:
            out[_TOP_KEYS[key]] = value
        elif key == "lm_head.weight":
            if not torch.equal(value, weights["tok_embeddings.weight"]):
                raise ValueError("lm_head.weight differs from the tied embedding.")
        else:
            raise ValueError(f"No Qwen3 key for {key} {tuple(value.shape)}.")
    expected = num_layers * len(_LAYER_KEYS) + len(_TOP_KEYS)
    if len(out) != expected:
        raise ValueError(f"Converted {len(out)} tensors, expected {expected}.")
    return out


@torch.inference_mode()
def convert(
    checkpoint_dir: str | Path,
    out_dir: str | Path,
    *,
    flavor: str = "4b_128k",
    dtype: str = "bfloat16",
    tokenizer_dir: str | Path | None = None,
    vocab_size: int | None = None,
) -> None:
    out_dir = Path(out_dir)
    config = qwen3_config(flavor)
    weights = load_model_weights(checkpoint_dir, config["num_hidden_layers"])
    embedding = weights["tok_embeddings.weight"]
    config["vocab_size"] = vocab_size or embedding.shape[0]
    if tuple(embedding.shape) != (config["vocab_size"], config["hidden_size"]):
        raise ValueError(f"Embedding is {tuple(embedding.shape)}, not flavor {flavor}.")
    state_dict = to_qwen3_state_dict(weights, config["num_hidden_layers"])
    del weights
    state_dict = {k: v.to(_DTYPES[dtype]).contiguous() for k, v in state_dict.items()}
    config["torch_dtype"] = config["dtype"] = dtype

    generation = {}
    if tokenizer_dir is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        end_of_text = tokenizer.convert_tokens_to_ids("[EOS]")
        config["eos_token_id"] = tokenizer.eos_token_id
        config["pad_token_id"] = tokenizer.pad_token_id
        # [EOS] ended documents in pretraining: stop on it as well.
        generation = {
            "eos_token_id": [tokenizer.eos_token_id, end_of_text],
            "pad_token_id": tokenizer.pad_token_id,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if tokenizer_dir is not None:
        (out_dir / "generation_config.json").write_text(
            json.dumps(generation, indent=2) + "\n"
        )
        for path in Path(tokenizer_dir).iterdir():
            if path.is_file():
                shutil.copyfile(path, out_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint_dir", help="DCP step folder")
    parser.add_argument("out_dir")
    parser.add_argument("--flavor", default="4b_128k")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16")
    parser.add_argument("--tokenizer", default=None, help="fast tokenizer folder")
    parser.add_argument(
        "--vocab-size", type=int, default=None, help="default: the embedding's rows"
    )
    args = parser.parse_args()
    convert(
        args.checkpoint_dir,
        args.out_dir,
        flavor=args.flavor,
        dtype=args.dtype,
        tokenizer_dir=args.tokenizer,
        vocab_size=args.vocab_size,
    )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
