# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Chat sample processor that accepts a system message before the user turn."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from torchtitan.hf_datasets.text_datasets import (
    _require_token_prefix,
    ChatProcessor,
    IGNORE_INDEX,
    TextSequence,
)


class PromptChatProcessor(ChatProcessor):
    """ChatProcessor for [system?, user, assistant] samples.

    The stock processor accepts exactly [user, assistant]. The LiveCodeBench
    prompt used by the eval has a system message, and the code SFT rows are
    rendered with that prompt, so every message before the final assistant
    turn is treated as prompt (labels masked). For [user, assistant] samples
    the result is identical to ChatProcessor.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(ChatProcessor.Config):
        pass

    def __call__(
        self, sample: dict[str, Any], rng: np.random.Generator
    ) -> TextSequence | None:
        del rng
        messages = self._messages_fn(sample)
        roles = [m["role"] for m in messages]
        if roles not in (["user", "assistant"], ["system", "user", "assistant"]):
            raise ValueError(f"Expected [system?, user, assistant], got {roles}")

        full_text = self._tokenizer.apply_chat_template(messages).rstrip("\n")
        full_tokens = self._tokenizer.encode(full_text, add_bos=True, add_eos=False)
        if full_tokens[-1] != self._eos_id:
            full_tokens.append(self._eos_id)
        sequence = self._create_sequence(full_tokens, full_text=full_text)
        if sequence is None:
            return None

        prompt_text = self._tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=True
        )
        prompt_tokens = self._tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
        _require_token_prefix(full_tokens, prompt_tokens)
        sequence.labels[: max(len(prompt_tokens) - 1, 0)] = IGNORE_INDEX
        return sequence
