"""fp32 model folder from a torchtitan DCP checkpoint (starting policy for RL).

    python export_fp32.py <checkpoint/step-N> <bf16 hf dir of the same step> <out_dir>

Same reading as sft/export_hf.py but the weights stay in fp32: the RL updates (lr 1e-6) are far below the
bf16 resolution, so the trainer keeps fp32 master weights and only the copy served for rollouts is bf16.
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict_from_keys


def main(step_dir, hf_dir, out_dir):
    metadata = FileSystemReader(step_dir).read_metadata()
    keys = {k for k in metadata.state_dict_metadata if k.startswith("model.")}
    state = _load_state_dict_from_keys(keys=keys, checkpoint_id=step_dir)
    state = state["model"] if set(state) == {"model"} else {k.removeprefix("model."): v for k, v in state.items()}
    state = {k: v.to(torch.float32).contiguous() for k, v in state.items()}
    assert "lm_head.weight" in state and "model.embed_tokens.weight" in state
    os.makedirs(out_dir, exist_ok=True)
    save_file(state, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    config = json.load(open(os.path.join(hf_dir, "config.json")))
    config["torch_dtype"] = "float32"
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    for name in ("generation_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copyfile(os.path.join(hf_dir, name), os.path.join(out_dir, name))
    print(f"{len(state)} tensors, {sum(v.numel() for v in state.values()) / 1e9:.3f}B params,",
          "dtypes", {str(v.dtype) for v in state.values()}, "->", out_dir)


if __name__ == "__main__":
    main(*sys.argv[1:4])
