# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4's chat format on the kimi-k3-d1 tokenizer.

The chat template is ``qwen4.jinja``, a verbatim copy of
``Qwen/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja`` @ ``c93e56b8``
(sha256 ``33d8fe1c...``). Its control tokens do not exist in kimi-k3-d1, so
they are given six of kimi-k3-d1's reserved special ids
(``QWEN4_CONTROL_TOKENS``). ``write_kimi_qwen4_tokenizer`` writes a tokenizer
folder with those names; ``apply_qwen4_chat_template`` turns messages into
``input_ids`` and a ``loss_mask`` for SFT.

Text is rendered with the Jinja template, then split at control-token strings:
a control string becomes its id, every other piece is encoded with
``allow_special_tokens=False``, so message text can never become a control
token. The loss covers the template's ``{% generation %}`` spans: in each
assistant turn, the reasoning, ``</think>``, the answer, tool calls and the
closing ``<|im_end|>``. The prefilled ``<|im_start|>assistant\\n<think>`` (and
``</think>`` when thinking is off and there is no reasoning) is context only.
"""

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2
import jinja2.ext
from jinja2 import nodes

from torchtitan.components.tokenizer import chat_template_environment

__all__ = [
    "QWEN4_CHAT_TEMPLATE",
    "QWEN4_CONTROL_TOKENS",
    "QWEN4_STOP_TOKEN",
    "ChatTokens",
    "apply_qwen4_chat_template",
    "render_qwen4_chat",
    "write_kimi_qwen4_tokenizer",
]

QWEN4_CHAT_TEMPLATE = (Path(__file__).parent / "qwen4.jinja").read_text()

# Control tokens the template writes -> kimi-k3-d1 reserved special ids
# (<|reserved_token_163594|> .. <|reserved_token_163599|>). Pretraining documents
# are encoded with allow_special_tokens=False, so these ids never occur as inputs
# there and their embedding rows are untrained.
QWEN4_CONTROL_TOKENS: dict[str, int] = {
    "<|im_start|>": 162485,
    "<|im_end|>": 162486,
    "<think>": 162487,
    "</think>": 162488,
    "<tool_call>": 162489,
    "</tool_call>": 162490,
}

# Ends an assistant turn: the stop token for generation.
QWEN4_STOP_TOKEN = "<|im_end|>"

_DROP_KIMI_CHAT_TEMPLATE = """

# Added by torchtitan's write_kimi_qwen4_tokenizer: render chat_template.jinja
# (Qwen4's chat format) with transformers' apply_chat_template.
del TikTokenTokenizer.apply_chat_template
"""

_CONTROL_RE = re.compile(
    "(" + "|".join(re.escape(t) for t in QWEN4_CONTROL_TOKENS) + ")"
)


@dataclass(frozen=True)
class ChatTokens:
    """``loss_mask[j] == 1`` means token ``j`` is a training target, predicted
    from the tokens before it (the convention of ``pretokenized.py``)."""

    input_ids: list[int]
    loss_mask: list[int]


def write_kimi_qwen4_tokenizer(src_dir: str | Path, out_dir: str | Path) -> None:
    """Copy the kimi-k3-d1 tokenizer folder ``src_dir`` to ``out_dir``, naming
    the reserved ids of ``QWEN4_CONTROL_TOKENS`` and adding ``qwen4.jinja`` as
    ``chat_template.jinja``. Ids, BPE ranks and every other token are unchanged.

    kimi-k3-d1's ``TikTokenTokenizer`` overrides ``apply_chat_template`` with
    Kimi K3's chat format and ignores ``chat_template.jinja``; the copy drops
    that override, so transformers and vLLM render Qwen4's format, the one
    ``apply_qwen4_chat_template`` trains on.
    """
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in src_dir.iterdir():
        if path.is_file() and path.name != "tokenizer_config.json":
            shutil.copyfile(path, out_dir / path.name)

    config = json.loads((src_dir / "tokenizer_config.json").read_text())
    decoder = config["added_tokens_decoder"]
    names = {entry["content"] for entry in decoder.values()}
    for name, token_id in QWEN4_CONTROL_TOKENS.items():
        if name in names:
            raise ValueError(f"{src_dir} already has a token named {name}.")
        entry = decoder[str(token_id)]
        if not entry["content"].startswith("<|reserved_token_"):
            raise ValueError(
                f"Id {token_id} is {entry['content']} in {src_dir}, not a reserved token."
            )
        entry["content"] = name
    config["additional_special_tokens"] = list(
        config.get("additional_special_tokens", [])
    ) + list(QWEN4_CONTROL_TOKENS)
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    (out_dir / "chat_template.jinja").write_text(QWEN4_CHAT_TEMPLATE)
    with open(out_dir / "tokenization_kimi.py", "a") as f:
        f.write(_DROP_KIMI_CHAT_TEMPLATE)


class _GenerationSpans(jinja2.ext.Extension):
    """``{% generation %}...{% endgeneration %}`` renders its body unchanged and
    records the body's character span in the output, as transformers does for
    ``return_assistant_tokens_mask``. Spans go to the list in
    ``environment.generation_spans``; output length so far is read from
    ``environment.rendered_blocks``, the blocks ``generate()`` has yielded."""

    tags = {"generation"}

    def parse(self, parser: Any) -> nodes.CallBlock:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        # pyrefly does not see jinja2.ext.Extension's attributes.
        method = self.call_method("_record", [])  # pyrefly: ignore[missing-attribute]
        return nodes.CallBlock(method, [], [], body).set_lineno(lineno)

    def _record(self, caller: Any) -> str:
        body = caller()
        env: Any = self.environment  # pyrefly: ignore[missing-attribute]
        start = sum(len(block) for block in env.rendered_blocks)
        env.generation_spans.append((start, start + len(body)))
        return body


_TEMPLATE = chat_template_environment(extensions=[_GenerationSpans]).from_string(
    QWEN4_CHAT_TEMPLATE
)


def _check_no_control_strings(value: Any) -> None:
    if isinstance(value, str):
        match = _CONTROL_RE.search(value)
        if match:
            raise ValueError(
                f"Message text contains the control token string {match.group()!r}; "
                "the rendered text could not be split back into the template's tokens."
            )
    elif isinstance(value, dict):
        for item in value.values():
            _check_no_control_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_no_control_strings(item)


def render_qwen4_chat(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    **template_kwargs: Any,
) -> tuple[str, list[tuple[int, int]]]:
    """Render with ``qwen4.jinja``. Returns the text and the character spans of
    its ``{% generation %}`` blocks. ``template_kwargs`` are the template's
    variables: ``reasoning_effort`` (xhigh, high, low or off),
    ``enable_thinking``, ``preserve_thinking``."""
    _check_no_control_strings(messages)
    _check_no_control_strings(tools)
    env = _TEMPLATE.environment
    env.rendered_blocks, env.generation_spans = [], []
    try:
        for block in _TEMPLATE.generate(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        ):
            env.rendered_blocks.append(block)
        return "".join(env.rendered_blocks), env.generation_spans
    finally:
        env.rendered_blocks, env.generation_spans = [], []


def apply_qwen4_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    **template_kwargs: Any,
) -> ChatTokens:
    """Token ids and loss mask of ``messages`` in Qwen4's chat format.

    ``tokenizer`` is the kimi-k3-d1 ``TikTokenTokenizer`` (loaded with
    ``trust_remote_code=True``), from ``write_kimi_qwen4_tokenizer`` or the
    original folder: the control ids come from ``QWEN4_CONTROL_TOKENS``, and
    only ``tokenizer.encode(text, allow_special_tokens=False)`` is called.
    For a generation prompt, pass ``add_generation_prompt=True`` and messages
    that end before the assistant turn; the mask is then all zeros.
    """
    text, spans = render_qwen4_chat(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        **template_kwargs,
    )
    input_ids: list[int] = []
    loss_mask: list[int] = []
    span_iter = iter(spans)
    span = next(span_iter, None)
    pos = 0
    for piece in _CONTROL_RE.split(text):
        if not piece:
            continue
        start, end = pos, pos + len(piece)
        pos = end
        while span is not None and span[1] <= start:
            span = next(span_iter, None)
        in_loss = span is not None and span[0] <= start < span[1]
        # The template opens and closes every generation block at a control
        # token, so a span never cuts a piece.
        assert span is None or not (start < span[0] < end or start < span[1] < end)
        if piece in QWEN4_CONTROL_TOKENS:
            ids = [QWEN4_CONTROL_TOKENS[piece]]
        else:
            ids = tokenizer.encode(piece, allow_special_tokens=False)
        input_ids.extend(ids)
        loss_mask.extend([int(in_loss)] * len(ids))
    return ChatTokens(input_ids=input_ids, loss_mask=loss_mask)
