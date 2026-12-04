# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kimi K3 tokenizer for pretraining data.

Kimi ships a tiktoken vocabulary and remote code instead of a tokenizer.json, so
torchtitan's HuggingFaceTokenizer can't load it. Pass this class to
``scripts/data/megatron_preprocess.py --tokenizer-class
scripts.data.kimi_tokenizer:KimiTokenizer`` with the torchtitan root on
``PYTHONPATH``.
"""

from torchtitan.components.tokenizer import BaseTokenizer
from transformers import AutoTokenizer


class KimiTokenizer(BaseTokenizer):
    def __init__(self, *, tokenizer_path: str):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True
        )
        self.eos_id = self.tokenizer.convert_tokens_to_ids("[EOS]")

    def encode(self, text: str) -> list[int]:
        # Encodes tag strings in the text (e.g. "[EOS]") as plain text, with
        # tiktoken. Passing any other keyword argument would send the call through
        # the slow transformers path, which turns tags back into special ids.
        return self.tokenizer.encode(text, allow_special_tokens=False)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)

    def get_vocab_size(self) -> int:
        return len(self.tokenizer)
