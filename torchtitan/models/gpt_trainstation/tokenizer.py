# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The kimi-k3-d1 tokenizer the 4b run's data was tokenized with.

Kimi ships a tiktoken vocabulary and remote code instead of a tokenizer.json, so
``HuggingFaceTokenizer`` can't load it. This loads it the way the pretraining
data was tokenized (``scripts/data/kimi_tokenizer.py`` on
``ssankhe/kimi-decon-tokenize``): ``encode(text, allow_special_tokens=False)``,
with no other keyword argument, so tag strings in the text stay plain text.

Pretraining documents have no start-of-document token and end with ``[EOS]``,
so in a packed sequence every document after the first follows an ``[EOS]``.
``encode(add_bos=True)`` therefore prepends ``[EOS]``, the token the model has
seen before each document start. ``bos_id`` stays None, so the eval harness
falls back to ``eos_id`` as the prefix token as well.
"""

from dataclasses import dataclass

from torchtitan.components.tokenizer import BaseTokenizer


class KimiTokenizer(BaseTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config: Config | None = None, *, tokenizer_path: str):
        super().__init__()
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True
        )
        self.bos_id = None
        self.eos_id = self.tokenizer.convert_tokens_to_ids("[EOS]")

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        # Any other keyword argument sends the call through the slow
        # transformers path, which turns tag strings back into special ids.
        ids = self.tokenizer.encode(text, allow_special_tokens=False)
        if add_bos:
            ids = [self.eos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)

    def get_vocab_size(self) -> int:
        return len(self.tokenizer)
