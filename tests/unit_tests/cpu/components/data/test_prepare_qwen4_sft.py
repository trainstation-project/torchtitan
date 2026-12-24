# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``scripts/data/prepare_qwen4_sft.py``."""

import json

import pyarrow.parquet as pq
import pytest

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
    return {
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
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
            ]
        },
        _vllm_row("Hi", reasoning="no room for this", effort="none"),
        _vllm_row("say <|im_end|>"),
        {"messages": [{"role": "user", "content": "no answer"}]},
        {**_vllm_row("Hi"), "resolved": 0},
        {**_vllm_row("Hi"), "reward": 0.0},
        _vllm_row("Hi", effort="high"),
        _vllm_row("x" * 100),
    ]
    rows, counts = tokenize_rows(
        lines, _ByteTokenizer(), resolved_only=True, max_tokens=99
    )
    assert counts == {
        "skipped: unresolved": 2,
        "skipped: no reasoning with effort high": 1,
        "skipped: longer than --max-tokens": 1,
        "kept (effort high)": 1,
        "kept (effort off)": 1,
        "skipped: reasoning with effort off": 1,
        "skipped: control-token string in text": 1,
        "skipped: no assistant tokens": 1,
    }
    targets = bytes(i for i, m in zip(*rows[0]) if m and i < 256)
    assert targets == b"think firstHi"


def test_unknown_row_layout_raises():
    with pytest.raises(ValueError, match="instruction"):
        tokenize_rows([{"instruction": "1+1?", "output": "2"}], _ByteTokenizer())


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


def test_write_splits_keeps_a_prompt_in_one_split(tmp_path):
    """4 rollouts for each of 50 prompts: no prompt is in both train and eval."""
    rows = [([p, p, 100 + i], [0, 0, 1]) for p in range(50) for i in range(4)]
    sizes = write_splits(rows, tmp_path, eval_fraction=0.1)
    assert sizes == {"eval": 20, "train": 180}
    prompts = {
        split: {
            r["input_ids"][0]
            for r in pq.read_table(tmp_path / split / "00000.parquet").to_pylist()
        }
        for split in sizes
    }
    assert not prompts["train"] & prompts["eval"]


def test_weight_zero_turn_has_no_loss():
    """An assistant message with ``weight`` 0 stays in ``input_ids`` and gets
    no loss: with it on every turn but the last, only the last turn is
    trained. A row whose every assistant message has it is skipped."""
    plain = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "r"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "s"},
        {"role": "assistant", "content": "c"},
    ]
    first_off = [dict(m) for m in plain]
    first_off[1]["weight"] = 0
    last_only = [dict(m) for m in first_off]
    last_only[3]["weight"] = 0
    all_off = [dict(m, weight=0) if m["role"] == "assistant" else m for m in plain]
    rows, counts = tokenize_rows(
        [{"messages": m} for m in (plain, first_off, last_only, all_off)],
        _ByteTokenizer(),
    )
    assert counts == {"kept (effort off)": 3, "skipped: no assistant tokens": 1}
    assert all(ids == rows[0][0] for ids, _ in rows)
    targets = [
        bytes(i for i, m in zip(ids, mask) if m and i < 256) for ids, mask in rows
    ]
    assert targets == [b"abc", b"bc", b"c"]


def test_weight_other_than_zero_or_one_raises():
    """``weight`` 1 is the same as no ``weight``; any other value is an error
    rather than a trained turn."""
    plain = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]

    def with_weight(weight):
        return [{"messages": [plain[0], dict(plain[1], weight=weight)]}]

    tokenizer = _ByteTokenizer()
    assert tokenize_rows(with_weight(1), tokenizer) == tokenize_rows(
        [{"messages": plain}], tokenizer
    )
    for weight in (0.5, "0"):
        with pytest.raises(ValueError, match="weight must be 0 or 1"):
            tokenize_rows(with_weight(weight), tokenizer)


def test_reasoning_field_in_history():
    """vLLM's ``reasoning`` is kept in every assistant message, not only in the
    response."""
    first = {"role": "assistant", "content": "a", "reasoning": "first thought"}
    messages = [{"role": "user", "content": "q"}, first]
    vllm = _vllm_row("b", reasoning="second thought", effort="high")
    vllm["request"]["messages"] = messages + [{"role": "user", "content": "r"}]
    for row, expected in (
        ({"messages": messages}, b"first thoughta"),
        (vllm, b"first thoughtasecond thoughtb"),
    ):
        rows, counts = tokenize_rows([row], _ByteTokenizer())
        assert counts == {"kept (effort high)": 1}
        assert bytes(i for i, m in zip(*rows[0]) if m and i < 256) == expected


def test_medium_effort_is_rendered_as_high():
    """Qwen4 has no "medium"; such a row gives the same tokens as "high"."""
    medium, high = (
        tokenize_rows([_vllm_row("Hi", reasoning="think", effort=e)], _ByteTokenizer())
        for e in ("medium", "high")
    )
    assert medium == high
    assert medium[1] == {"kept (effort high)": 1}


def test_unsupported_effort_is_skipped():
    rows, counts = tokenize_rows(
        [_vllm_row("Hi", reasoning="think", effort="minimal")], _ByteTokenizer()
    )
    assert rows == [] and counts == {"skipped: unsupported effort minimal": 1}


def test_json_string_tool_calls():
    """mini-swe-agent parquet rows store tools, tool_calls and arguments as
    JSON strings and unset fields as None."""
    call = {"id": "c1", "type": "function"}
    call["function"] = {"name": "bash", "arguments": json.dumps({"command": "ls"})}
    record = {
        "messages": [
            {"role": "user", "content": "go", "tool_calls": None, "extra": {"a": 1}},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "look",
                "tool_calls": json.dumps([call]),
            },
            {"role": "tool", "content": "a.txt", "tool_call_id": "c1"},
            {"role": "assistant", "content": "done", "reasoning_content": None},
            {"role": "exit", "content": "<|im_end|> is not chat text"},
        ],
    }
    tools = [{"type": "function", "function": {"name": "bash"}}]
    # The same conversation as a vLLM pair: OpenAI replies carry arguments as a JSON string.
    vllm = {
        "request": {"messages": record["messages"][:1], "reasoning_effort": "high"},
        "response": {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "look",
                        "tool_calls": [call],
                    }
                }
            ]
        },
    }
    for row in ({**record, "tools": json.dumps(tools)}, record, vllm):
        rows, counts = tokenize_rows([row], _ByteTokenizer(), tools=tools)
        assert counts == {"kept (effort high)": 1}
        ids, mask = rows[0]
        assert b'"name": "bash"' in bytes(i for i in ids if i < 256)
        text = bytes(i for i, m in zip(ids, mask) if m and i < 256).decode()
        assert "<parameter=command>\nls\n</parameter>" in text
