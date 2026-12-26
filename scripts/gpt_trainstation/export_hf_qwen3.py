# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a dense gpt_trainstation DCP checkpoint as a Hugging Face Qwen3 model.

The dense standard-parametrization flavors (no muP, no attention multiplier)
are built from the same blocks as torchtitan's Qwen3 (GQA with QK RMSNorm,
CosSin RoPE, SwiGLU, pre-norm, tied embeddings), so their weights are a
``Qwen3ForCausalLM`` under a key rename. Inference engines that know Qwen3
(SGLang, vLLM) can then serve the checkpoint. ``--verify`` compares logits
with the torchtitan model on random tokens.
"""

import argparse
import json
import os
import shutil

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.models.gpt_trainstation import config_registry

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


def hf_key(key: str) -> str | None:
    """The Qwen3 name of a torchtitan parameter; None for the tied LM head."""
    if key == "tok_embeddings.weight":
        return "model.embed_tokens.weight"
    if key == "norm.weight":
        return "model.norm.weight"
    if key == "lm_head.weight":
        return None
    _, index, rest = key.split(".", 2)
    return f"model.layers.{index}.{_LAYER_KEYS[rest]}"


def hf_config(
    model_config, *, intermediate_size: int, max_context_length: int, eos_id: int
) -> dict:
    attention = model_config.layers[0].attention
    if model_config.m_emb is not None or model_config.m_width is not None:
        raise ValueError("muP flavors are not a Qwen3 model.")
    if any(layer.m_residual is not None for layer in model_config.layers):
        raise ValueError("muP flavors are not a Qwen3 model.")
    if getattr(attention, "attention_multiplier", None) is not None:
        raise ValueError("An attention multiplier is not a Qwen3 feature.")
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": model_config.vocab_size,
        "hidden_size": model_config.dim,
        "num_hidden_layers": len(model_config.layers),
        "num_attention_heads": attention.n_heads,
        "num_key_value_heads": attention.n_kv_heads,
        "head_dim": attention.head_dim,
        "intermediate_size": intermediate_size,
        "hidden_act": "silu",
        "rms_norm_eps": model_config.norm.eps,
        "rope_theta": attention.rope.theta,
        "max_position_embeddings": max_context_length,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "tie_word_embeddings": True,
        "use_cache": True,
        "torch_dtype": "bfloat16",
        "bos_token_id": eos_id,
        "eos_token_id": eos_id,
        "pad_token_id": eos_id,
    }


def load_titan(checkpoint: str, config: str):
    # The weights do not depend on the context length (RoPE has no
    # parameters), so the config's default length is enough to load them.
    # The config must build off NVIDIA GPUs too (FlexAttention's default backend).
    spec = getattr(config_registry, config)().model_spec
    model = spec.model.build()
    wrapper = ModelWrapper(model)
    state_dict = wrapper.state_dict()
    dcp.load(state_dict, checkpoint_id=checkpoint)
    wrapper.load_state_dict(state_dict)
    # ModelWrapper's view names fused parameters (w13) as checkpoints do (w1, w3).
    return spec, model, wrapper.state_dict()


@torch.no_grad()
def verify(model, output_dir: str, *, vocab_size: int, length: int) -> None:
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Same bf16-rounded weights on both sides, computed in fp32.
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16).float()
    model.to(device).eval()
    # torchtitan's packed layout: one flat buffer holding one document.
    tokens = torch.randint(0, vocab_size, (length,), device=device)
    positions = torch.arange(length, device=device)
    masks = model.get_attention_masks(positions=positions)
    ours = model(tokens, positions, masks).float().reshape(length, -1)
    hf = AutoModelForCausalLM.from_pretrained(output_dir, torch_dtype=torch.float32)
    theirs = hf.to(device).eval()(tokens[None]).logits.float()[0]
    diff = (ours - theirs).abs().max().item()
    agree = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    print(f"verify: max |logit diff| {diff:.3e}, logit scale {ours.abs().max():.2f}, "
          f"argmax agreement {agree:.4f} over {tokens.numel()} positions")
    if diff > 5e-2 or agree < 0.999:
        raise SystemExit("Hugging Face export does not match the torchtitan model.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="DCP step folder")
    parser.add_argument("output_dir")
    parser.add_argument("--config", default="gpt_trainstation_4b_flex_kimi")
    parser.add_argument("--tokenizer", required=True, help="tokenizer folder to copy")
    parser.add_argument("--eos_id", type=int, required=True)
    parser.add_argument("--max_context_length", type=int, default=4096)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    spec, model, state_dict = load_titan(args.checkpoint, args.config)
    os.makedirs(args.output_dir, exist_ok=True)
    tensors = {}
    for key, value in state_dict.items():
        name = hf_key(key)
        if name is not None:
            tensors[name] = value.detach().to(torch.bfloat16).contiguous()
    assert torch.equal(state_dict["lm_head.weight"], state_dict["tok_embeddings.weight"])
    save_file(tensors, os.path.join(args.output_dir, "model.safetensors"),
              metadata={"format": "pt"})
    config = hf_config(
        spec.model,
        intermediate_size=state_dict["layers.0.feed_forward.w2.weight"].shape[1],
        max_context_length=args.max_context_length,
        eos_id=args.eos_id,
    )
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(args.output_dir, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": args.eos_id, "do_sample": False}, f, indent=2)
    for name in os.listdir(args.tokenizer):
        path = os.path.join(args.tokenizer, name)
        if os.path.isfile(path) and not name.endswith((".safetensors", ".md")):
            shutil.copy(path, os.path.join(args.output_dir, name))
    print(f"wrote {args.output_dir}: {len(tensors)} tensors")
    if args.verify:
        verify(model, args.output_dir, vocab_size=spec.model.vocab_size, length=512)


if __name__ == "__main__":
    main()
