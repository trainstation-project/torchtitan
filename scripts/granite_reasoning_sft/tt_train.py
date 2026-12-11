# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Launch torchtitan.train on the vLLM ROCm image without touching the repo.

Two shims, both removable once fixed at the source:

1. The image's torch build predates the public ``torch.distributed.set_timeout``;
   it only has the private ``distributed_c10d._set_pg_timeout`` with the same
   (timeout, group) signature. torch must not be upgraded on this node.

2. The transformers modeling backend calls ``model.model`` and ``model.lm_head``
   itself and so skips what ``GraniteForCausalLM.forward`` does after the head:
   ``logits = logits / config.logits_scaling`` (10.0 for granite-4.1-3b-base).
   Without it the logits are 10x too large (initial SFT loss 22.9 instead of 0.76).
   Set SFT_NO_LOGITS_SCALING_FIX=1 to reproduce the unpatched behaviour.

3. The backend builds the HF model on the meta device and materializes it with
   ``to_empty()``, which leaves the rotary embedding's non-persistent ``inv_freq``
   buffer at zero. Its ``init_states`` recomputes the buffer through the module
   attribute ``rope_init_fn``, but transformers 5.17 (the image's version; the
   backend README pins 5.9.0) keeps that function in a local variable, so the
   recompute is skipped silently and the model runs with RoPE disabled
   (position 0 logits match the reference exactly, later positions do not;
   initial SFT loss 5.2 instead of 0.76). Not Granite specific.
   Set SFT_NO_ROPE_FIX=1 to reproduce the unpatched behaviour.

4. With more than one data-parallel rank, torchtitan passes ``dp_mesh_dims`` to
   ``fully_shard`` and leaves parameters as plain tensors carrying spmd_types
   annotations. That needs a newer torch nightly; this build's ``fully_shard``
   rejects it ("all parameters must be DTensors on the full SPMD mesh"), for
   native torchtitan models as well. When data-parallel sharding is the only
   active axis the storage mesh is 1D, which is the classic FSDP2 case, so drop
   ``dp_mesh_dims`` there. Any other parallelism is left alone (and will still
   hit the torch error on this image).
"""
import os
import runpy

import torch.distributed as dist
from torch.distributed import distributed_c10d

if not hasattr(dist, "set_timeout"):
    dist.set_timeout = distributed_c10d._set_pg_timeout

if not os.environ.get("SFT_NO_LOGITS_SCALING_FIX"):
    from torchtitan.experiments.transformers_modeling_backend.model import (
        HFTransformerModel,
    )

    _forward = HFTransformerModel.forward

    _dumped = []

    def _dump_first_forward(args, kwargs, output):
        # Debug aid: SFT_DUMP_FIRST_FORWARD=<file> saves the first forward's
        # token ids, positions and the logits of the first 2048 positions, to
        # compare against the reference HF model offline.
        path = os.environ.get("SFT_DUMP_FIRST_FORWARD")
        if not path or _dumped:
            return
        _dumped.append(True)
        import torch

        torch.save(
            {
                "input": args[0].detach().cpu(),
                "positions": None
                if kwargs.get("positions") is None
                else kwargs["positions"].detach().cpu(),
                "logits": output[:2048].detach().float().cpu(),
            },
            path,
        )

    def _dump_model_fingerprint(titan_model):
        # Debug aid: SFT_DUMP_FINGERPRINT=<file> saves per-tensor checksums,
        # the effective HF config and scalar module attributes of the model
        # that actually ran, to diff against a stock from_pretrained model.
        path = os.environ.get("SFT_DUMP_FINGERPRINT")
        if not path or os.path.exists(path):
            return
        import torch

        hf = titan_model.model
        tensors = {}
        for name, t in list(hf.named_parameters()) + list(hf.named_buffers()):
            t = t.detach().float()
            tensors[name] = (tuple(t.shape), t.sum().item(), t.abs().sum().item())
        attrs = {}
        for name, mod in hf.named_modules():
            for key, value in vars(mod).items():
                if isinstance(value, (int, float, bool, str)) and not key.startswith(
                    "_"
                ):
                    attrs[f"{name}.{key}"] = value
        cfg = {
            k: v
            for k, v in vars(hf.config).items()
            if isinstance(v, (int, float, bool, str, type(None), list, dict))
        }
        torch.save({"tensors": tensors, "attrs": attrs, "config": cfg}, path)

    def _forward_with_logits_scaling(self, *args, **kwargs):
        kwargs_seen = dict(kwargs)
        output = _forward(self, *args, **kwargs)
        scaling = getattr(self.model.config, "logits_scaling", None)
        if scaling is not None and not self._skip_lm_head:
            output = output / scaling
        _dump_first_forward(args, kwargs_seen, output)
        _dump_model_fingerprint(self)
        return output

    HFTransformerModel.forward = _forward_with_logits_scaling

if not os.environ.get("SFT_NO_ROPE_FIX"):
    from torchtitan.experiments.transformers_modeling_backend.model import (
        HFTransformerModel as _HFTransformerModel,
    )
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    _init_states = _HFTransformerModel.init_states

    def _init_states_with_rope(self, *args, **kwargs):
        _init_states(self, *args, **kwargs)
        for module in self.model.modules():
            if not hasattr(module, "inv_freq") or hasattr(module, "rope_init_fn"):
                continue
            if module.rope_type == "default":
                rope_init_fn = module.compute_default_rope_parameters
            else:
                rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type]
            device = module.inv_freq.device
            inv_freq, attention_scaling = rope_init_fn(module.config, device)
            inv_freq = inv_freq.to(device=device, dtype=module.inv_freq.dtype)
            module.inv_freq.copy_(inv_freq)
            module.original_inv_freq.copy_(inv_freq)
            module.attention_scaling = attention_scaling

    _HFTransformerModel.init_states = _init_states_with_rope

from torchtitan.experiments.transformers_modeling_backend import (
    parallelize as _hf_parallelize,
)

_resolve_fsdp_mesh = _hf_parallelize.resolve_fsdp_mesh


def _resolve_fsdp_mesh_dp_only(parallel_dims):
    mesh, dp_mesh_dims = _resolve_fsdp_mesh(parallel_dims)
    if dp_mesh_dims is not None and mesh.ndim == 1:
        if mesh.mesh_dim_names != ("dp_shard",):
            raise ValueError(
                f"Expected a 1D dp_shard storage mesh, got {mesh.mesh_dim_names}"
            )
        return mesh, None
    return mesh, dp_mesh_dims


_hf_parallelize.resolve_fsdp_mesh = _resolve_fsdp_mesh_dp_only

# 5. Pause at a step boundary. SFT_STOP_AT_STEP=N ends the training loop once
#    step N is done (checkpoint and held-out validation included) without
#    changing training.steps, so the LR schedule is the same as in an
#    uninterrupted run. The GPUs are then free for a generation-based eval, and
#    relaunching the same command resumes from the step-N checkpoint.
_stop_at = int(os.environ.get("SFT_STOP_AT_STEP", "0") or 0)
if _stop_at > 0:
    from torchtitan.trainer import Trainer

    _orig_should_continue = Trainer.should_continue_training

    def _should_continue(self) -> bool:
        return self.step < _stop_at and _orig_should_continue(self)

    Trainer.should_continue_training = _should_continue

runpy.run_module("torchtitan.train", run_name="__main__")
