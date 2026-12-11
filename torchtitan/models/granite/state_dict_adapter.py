# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HF ``GraniteForCausalLM`` <-> torchtitan state dict conversion.

Granite's parameter names and RoPE (``rotate_half``) are Qwen3's without the q/k norms, so Qwen3's adapter
converts them. Granite adds a check of the checkpoint's ``config.json``: a wrong multiplier, tying or RoPE theta
still loads every weight and would otherwise only show up as a bad loss.
"""

import json
import logging
import os
from typing import cast

from torch.distributed.checkpoint import HuggingFaceStorageReader

from torchtitan.models.gpt_trainstation.model import GptTrainstationModel
from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

from .model import check_hf_config

logger = logging.getLogger(__name__)


class GraniteStateDictAdapter(Qwen3StateDictAdapter):
    def get_hf_storage_reader(
        self, path: str, from_quantized: bool = False
    ) -> HuggingFaceStorageReader:
        """Check the checkpoint's ``config.json`` against the model, then read it."""
        config_path = os.path.join(path, "config.json")
        if os.path.isfile(config_path):
            with open(config_path) as f:
                check_hf_config(
                    cast(GptTrainstationModel.Config, self.model_config), json.load(f)
                )
        else:
            logger.warning(
                f"No config.json in {path}; cannot check that the Granite "
                "multipliers, tying and shapes match the checkpoint."
            )
        return super().get_hf_storage_reader(path, from_quantized)
