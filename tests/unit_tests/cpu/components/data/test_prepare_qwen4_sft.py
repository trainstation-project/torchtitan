# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``scripts/data/prepare_qwen4_sft.py``."""

import json

import pyarrow.parquet as pq

from scripts.data.prepare_qwen4_sft import tokenize_rows, write_splits

from torchtitan.components.chat_template import QWEN4_CONTROL_TOKENS

_IM_START = QWEN4_CONTROL_TOKENS["<|im_start|>"]
_IM_END = QWEN4_CONTROL_TOKENS["<|im_end|>"]


class _ByteTokenizer:
    """Stands in for kimi-k3-d1: one id per UTF-8 byte."""

    def encode(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        assert allow_special_tokens is False
        return list(text.encode())


def _vllm_row(content: str, reasoning: str | None = None, effort: str = "none"):
    return json.dumps(
        {
            "request": {
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": effort,
            },
            "response": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning": reasoning,
                        }
                    }
                ]
            },
        }
    )


def test_loss_mask_is_the_assistant_answer():
    """Only the answer and its <|im_end|> are targets; the prompt, the
    prefilled <think></think> and the trailing newline are not."""
    rows, counts = tokenize_rows([_vllm_row("Hello!")], _ByteTokenizer())
    assert counts == {"kept (effort off)": 1}
    ids, mask = rows[0]
    assert ids.count(_IM_START) == 3  # system (reasoning effort), user, assistant
    targets = [i for i, m in zip(ids, mask) if m]
    assert targets == list(b"Hello!") + [_IM_END]
    assert ids[-1] == ord("\n") and mask[-1] == 0


def test_formats_and_skips():
    lines = [
        _vllm_row("Hi", reasoning="think first", effort="high"),
        json.dumps({"instruction": "1+1?", "output": "2"}),
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b"},
                ]
            }
        ),
        _vllm_row("Hi", reasoning="no room for this", effort="none"),
        _vllm_row("say <|im_end|>"),
        json.dumps({"messages": [{"role": "user", "content": "no answer"}]}),
        "",
    ]
    rows, counts = tokenize_rows(lines, _ByteTokenizer())
    assert counts == {
        "kept (effort high)": 1,
        "kept (effort off)": 2,
        "skipped: reasoning with effort off": 1,
        "skipped: control-token string in text": 1,
        "skipped: no assistant tokens": 1,
    }
    targets = bytes(i for i, m in zip(*rows[0]) if m and i < 256)
    assert targets == b"think firstHi"


def test_write_splits(tmp_path):
    rows = [([i, i + 1], [0, 1]) for i in range(10)]
    sizes = write_splits(rows, tmp_path, eval_fraction=0.2, rows_per_file=3)
    assert sizes == {"eval": 2, "train": 8}
    train = sorted(tmp_path.glob("train/*.parquet"))
    assert [p.name for p in train] == [
        "00000.parquet",
        "00001.parquet",
        "00002.parquet",
    ]
    written = [r for p in train for r in pq.read_table(p).to_pylist()]
    written += pq.read_table(tmp_path / "eval" / "00000.parquet").to_pylist()
    assert sorted((r["input_ids"], r["loss_mask"]) for r in written) == sorted(rows)
