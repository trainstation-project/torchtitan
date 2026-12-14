# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export the model weights of a torchtitan checkpoint of the native Granite model as an HF model folder.

    python export_native.py <run>/checkpoint/step-N <out_dir> <assets> [--template serving|keep]

``assets`` is the HF folder the run started from (SFT_ASSETS): its config.json and tokenizer files are copied.
The weights are converted to HF names with the model's own state dict adapter and saved in bf16; the
embedding stays tied to the output head, as in the base model.

--template serving (default for the math/code recipes): write the chat template that the reasoning eval
serves with (scripts/granite_reasoning_sft/export_hf.py: training prepends BOS through the tokenizer, a chat
server does not, so the serving template emits it). --template keep: copy the assets' template unchanged
(the IF recipe, whose starting folder already carries the template it is evaluated with).
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict_from_keys

from torchtitan.models.granite import model_registry

MAX_SHARD_BYTES = 4 * 1024**3
COPY = (
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "granite_thinking_parser.py",
)

# Copied from scripts/granite_reasoning_sft/export_hf.py (the template the reasoning eval serves with).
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step_dir")
    p.add_argument("out_dir")
    p.add_argument("assets")
    p.add_argument("--template", choices=("serving", "keep"), default="serving")
    a = p.parse_args()

    # The model's tensors are at the top level of the checkpoint, next to the training state.
    other = ("optimizer", "lr_scheduler", "dataloader", "train_state")
    metadata = FileSystemReader(a.step_dir).read_metadata()
    keys = {k for k in metadata.state_dict_metadata if k.split(".")[0] not in other}
    state = _load_state_dict_from_keys(keys=keys, checkpoint_id=a.step_dir)
    if "lm_head.weight" in state and "tok_embeddings.weight" in state:
        assert torch.equal(
            state["lm_head.weight"], state["tok_embeddings.weight"]
        ), "embedding and head differ"
    spec = model_registry("3b")
    adapter = spec.state_dict_adapter(spec.model, a.assets)
    hf = {k: v.to(torch.bfloat16).contiguous() for k, v in adapter.to_hf(state).items()}
    with open(os.path.join(a.assets, "model.safetensors.index.json")) as f:
        want = set(json.load(f)["weight_map"])
    assert (
        set(hf) == want
    ), f"names differ from the base checkpoint: {sorted(set(hf) ^ want)[:8]}"

    os.makedirs(a.out_dir, exist_ok=True)
    shards, current, size = [], {}, 0
    for name in sorted(hf):
        nbytes = hf[name].numel() * 2
        if current and size + nbytes > MAX_SHARD_BYTES:
            shards.append(current)
            current, size = {}, 0
        current[name] = hf[name]
        size += nbytes
    shards.append(current)
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, os.path.join(a.out_dir, fname), metadata={"format": "pt"})
        weight_map.update({name: fname for name in shard})
    with open(os.path.join(a.out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

    with open(os.path.join(a.assets, "config.json")) as f:
        config = json.load(f)
    config["torch_dtype"] = "bfloat16"
    with open(os.path.join(a.out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    for fname in COPY:
        if os.path.isfile(os.path.join(a.assets, fname)):
            shutil.copyfile(
                os.path.join(a.assets, fname), os.path.join(a.out_dir, fname)
            )
    if a.template == "serving":
        with open(os.path.join(a.out_dir, "chat_template.jinja"), "w") as f:
            f.write(SERVING_TEMPLATE)
    elif os.path.isfile(os.path.join(a.assets, "chat_template.jinja")):
        shutil.copyfile(
            os.path.join(a.assets, "chat_template.jinja"),
            os.path.join(a.out_dir, "chat_template.jinja"),
        )
    print(
        f"exported {len(hf)} tensors, {sum(v.numel() for v in hf.values()) / 1e9:.2f}B params -> {a.out_dir}"
    )


if __name__ == "__main__":
    main()
