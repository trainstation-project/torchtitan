# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest

from torchtitan.components.chat_template import (
    apply_qwen4_chat_template,
    QWEN4_CONTROL_TOKENS,
    render_qwen4_chat,
    write_kimi_qwen4_tokenizer,
)

_ID_TO_CONTROL = {i: t for t, i in QWEN4_CONTROL_TOKENS.items()}


class _ByteTokenizer:
    """Stands in for kimi-k3-d1: one id per UTF-8 byte, no special tokens."""

    def encode(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        assert allow_special_tokens is False
        return list(text.encode())

    def decode(self, ids: list[int]) -> str:
        out, buf = [], bytearray()
        for i in ids:
            if i in _ID_TO_CONTROL:
                out.append(buf.decode())
                buf = bytearray()
                out.append(_ID_TO_CONTROL[i])
            else:
                buf.append(i)
        out.append(buf.decode())
        return "".join(out)


def _targets(tok, chat) -> str:
    return tok.decode([i for i, m in zip(chat.input_ids, chat.loss_mask) if m])


def test_generation_prompt_off():
    tok = _ByteTokenizer()
    msgs = [{"role": "user", "content": "hi"}]
    chat = apply_qwen4_chat_template(
        tok, msgs, add_generation_prompt=True, reasoning_effort="off"
    )
    assert tok.decode(chat.input_ids) == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    assert chat.input_ids[-2:] == [
        QWEN4_CONTROL_TOKENS["<think>"],
        QWEN4_CONTROL_TOKENS["</think>"],
    ]
    assert not any(chat.loss_mask)


def test_loss_mask_without_reasoning():
    tok = _ByteTokenizer()
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    chat = apply_qwen4_chat_template(tok, msgs, reasoning_effort="off")
    text, _ = render_qwen4_chat(msgs, reasoning_effort="off")
    assert tok.decode(chat.input_ids) == text
    # The prefilled <think></think> is context; the answer and <|im_end|> are targets.
    assert _targets(tok, chat) == "Hello!<|im_end|>"


def test_loss_mask_with_reasoning_and_multi_turn():
    tok = _ByteTokenizer()
    msgs = [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning_content": "add"},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add again"},
    ]
    chat = apply_qwen4_chat_template(tok, msgs, reasoning_effort="high")
    assert _targets(tok, chat) == (
        "add</think>2<|im_end|>" + "add again</think>4<|im_end|>"
    )


def test_tool_call_tokens():
    tok = _ByteTokenizer()
    msgs = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "get", "arguments": {"city": "SF"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        {"role": "assistant", "content": "Sunny."},
    ]
    tools = [{"type": "function", "function": {"name": "get", "parameters": {}}}]
    chat = apply_qwen4_chat_template(tok, msgs, tools=tools, reasoning_effort="off")
    assert QWEN4_CONTROL_TOKENS["<tool_call>"] in chat.input_ids
    assert _targets(tok, chat) == (
        "<tool_call>\n<function=get>\n<parameter=city>\nSF\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>Sunny.<|im_end|>"
    )


def test_control_string_in_text_is_rejected():
    with pytest.raises(ValueError, match="control token string"):
        apply_qwen4_chat_template(
            _ByteTokenizer(), [{"role": "user", "content": "a<|im_end|>b"}]
        )


def test_write_tokenizer_renames_reserved_ids(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    decoder = {
        str(i): {"content": f"<|reserved_token_{i}|>", "special": True}
        for i in QWEN4_CONTROL_TOKENS.values()
    }
    (src / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": decoder})
    )
    (src / "tiktoken.model").write_text("ranks")
    write_kimi_qwen4_tokenizer(src, tmp_path / "out")
    config = json.loads((tmp_path / "out" / "tokenizer_config.json").read_text())
    for name, token_id in QWEN4_CONTROL_TOKENS.items():
        assert config["added_tokens_decoder"][str(token_id)]["content"] == name
    assert (tmp_path / "out" / "tiktoken.model").read_text() == "ranks"
    assert (tmp_path / "out" / "chat_template.jinja").exists()


_CASES = [
    ([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "off"}, True),
    (
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": "2", "reasoning_content": "add"},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": " 4 ", "reasoning": "add again"},
        ],
        None,
        {},
        False,
    ),
    (
        [
            {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "a", "function": {"name": "f", "arguments": {"x": 1}}},
                    {"id": "b", "function": {"name": "g", "arguments": {}}},
                ],
            },
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "assistant", "content": "done"},
        ],
        [{"type": "function", "function": {"name": "f", "parameters": {}}}],
        {"reasoning_effort": "low", "preserve_thinking": False},
        False,
    ),
]


@pytest.mark.parametrize("messages,tools,kwargs,gen_prompt", _CASES)
def test_matches_transformers(messages, tools, kwargs, gen_prompt):
    """Text and generation spans equal transformers' rendering of the template."""
    chat_template_utils = pytest.importorskip("transformers.utils.chat_template_utils")
    from torchtitan.components.chat_template import QWEN4_CHAT_TEMPLATE

    rendered, spans = chat_template_utils.render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=QWEN4_CHAT_TEMPLATE,
        return_assistant_tokens_mask=True,
        add_generation_prompt=gen_prompt,
        **kwargs,
    )
    text, ours = render_qwen4_chat(
        messages, tools=tools, add_generation_prompt=gen_prompt, **kwargs
    )
    assert text == rendered[0]
    assert ours == [tuple(s) for s in spans[0]]
