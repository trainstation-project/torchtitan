# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export the model weights of a torchtitan DCP checkpoint as an HF model folder.

    python export_hf.py <checkpoint/step-N> <out_dir>

The transformers backend un-ties ``lm_head`` from ``embed_tokens`` (FSDP cannot
share one parameter across groups), so after training the two differ. The
backend's own ``to_hf`` drops ``lm_head.weight`` when the base config says
``tie_word_embeddings``; that would silently discard the trained head. This
script keeps both tensors and writes ``tie_word_embeddings: false``.

The exported folder also gets the tokenizer and a chat template for serving.
Training prepends BOS through the tokenizer; chat servers tokenize the rendered
prompt without special tokens, so the serving template emits BOS itself.
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict_from_keys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

ASSETS = paths.ASSETS
MAX_SHARD_BYTES = 4 * 1024**3

SERVING_TEMPLATE = (
    "{{- '<|end_of_text|>' -}}\n"
    "{%- for message in messages -%}\n"
    "<|start_of_role|>{{ message.role }}<|end_of_role|>\n"
    "{%- if message.role == 'assistant' and message.reasoning_content is defined"
    " and message.reasoning_content -%}\n"
    "<think>\n{{ message.reasoning_content }}\n</think>\n"
    "{% endif -%}\n"
    "{{ message.content }}<|end_of_text|>\n"
    "{% endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "<|start_of_role|>assistant<|end_of_role|>\n"
    "{%- endif -%}\n"
)


def main(step_dir: str, out_dir: str) -> None:
    metadata = FileSystemReader(step_dir).read_metadata()
    keys = {k for k in metadata.state_dict_metadata if k.startswith("model.")}
    state = _load_state_dict_from_keys(keys=keys, checkpoint_id=step_dir)
    if set(state) == {"model"}:
        state = state["model"]
    else:
        state = {k.removeprefix("model."): v for k, v in state.items()}
    state = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
    assert "lm_head.weight" in state and "model.embed_tokens.weight" in state

    os.makedirs(out_dir, exist_ok=True)
    shards, current, size = [], {}, 0
    for name in sorted(state):
        nbytes = state[name].numel() * 2
        if current and size + nbytes > MAX_SHARD_BYTES:
            shards.append(current)
            current, size = {}, 0
        current[name] = state[name]
        size += nbytes
    shards.append(current)
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(out_dir, fname), metadata={"format": "pt"})
        weight_map.update({name: fname for name in shard})
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

    with open(os.path.join(ASSETS, "config.json")) as f:
        config = json.load(f)
    config["tie_word_embeddings"] = False
    config["torch_dtype"] = "bfloat16"
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for fname in (
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        shutil.copyfile(os.path.join(ASSETS, fname), os.path.join(out_dir, fname))
    with open(os.path.join(out_dir, "chat_template.jinja"), "w") as f:
        f.write(SERVING_TEMPLATE)
    n_params = sum(v.numel() for v in state.values())
    print(f"exported {len(state)} tensors, {n_params / 1e9:.2f}B params -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
