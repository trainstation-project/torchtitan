# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenize Qwen4 traces for SFT of gpt_trainstation in Qwen4's chat format.

    python scripts/data/prepare_qwen4_sft.py --tokenizer <kimi-k3-d1 folder> \\
        --out <dir> [--eval-fraction 0.02] [--resolved-only] [--max-tokens N] \\
        [--reasoning-effort high] [--tools tools.json] [--loss-on-last-turn-only] \\
        <jsonl, jsonl.gz or parquet> [...]

Writes ``<dir>/train/*.parquet`` and ``<dir>/eval/*.parquet`` with ``input_ids``
and ``loss_mask`` (int32 and int8 lists of equal length) from
``apply_qwen4_chat_template``: ``loss_mask`` is 1 exactly on what the model
generates in an assistant turn (reasoning, ``</think>``, content, tool calls
and ``<|im_end|>``) and 0 on the prompt.

Each JSONL line or parquet row is one of:

- an OpenAI chat request/response pair, as saved from vLLM:
  ``{"request": {"messages": [...], "tools": [...], "reasoning_effort": ...},
  "response": {"choices": [{"message": {...}}]}}``. The response message is
  the last assistant turn.
- ``{"messages": [...], "tools": [...], "reasoning_effort": ...}``, e.g.
  mini-swe-agent traces; ``tools``, ``tool_calls`` and tool-call
  ``arguments`` may be JSON strings. Only ``system``, ``user``, ``assistant``
  and ``tool`` messages and their chat fields are kept (mini-swe-agent adds an
  ``exit`` message and ``extra`` fields). ``--resolved-only`` skips rows with
  ``resolved == 0`` or a ``reward`` other than 1. ``--tools`` (a JSON file) and
  ``--reasoning-effort`` are used for rows without their own.

In any assistant message, vLLM's ``reasoning`` is read as ``reasoning_content``.

The train/eval split is by prompt (everything before the first assistant
answer): all rollouts of a task, and all requests of one conversation, go to
the same split.

``--loss-on-last-turn-only`` keeps ``loss_mask`` on the last assistant turn of
each row only, for sets that store a multi-turn conversation as one row per
trained turn (rows that share a prefix). The split is not changed by it.

An assistant message with ``weight`` 0 (the OpenAI fine-tuning convention) stays
in the context and gets no loss, e.g. a turn the agent harness rejected. A row
left with no loss is skipped.

``reasoning_effort`` "none" (vLLM) is the template's "off", and "medium", which
Qwen4 does not have, is rendered as "high". Without one, a row
is "off" when no assistant turn has reasoning and "high" otherwise. A row whose
effort and reasoning disagree is skipped:

- "off" with reasoning: the inference prompt prefills ``<think></think>``, so
  the model could never produce that reasoning;
- a thinking effort with no reasoning in any assistant turn.

Rows with an effort the template does not have (e.g. "minimal"), rows whose text
contains a control-token string and rows longer than ``--max-tokens`` are
skipped as well.
"""

import argparse
import collections
import functools
import gzip
import json
import multiprocessing
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from torchtitan.components.chat_template import apply_qwen4_chat_template

_ROLES = ("system", "user", "assistant", "tool")
# Not listed: vLLM's "reasoning", which _load_message moves to "reasoning_content".
_MESSAGE_FIELDS = (
    "role",
    "content",
    "reasoning_content",
    "tool_calls",
    "tool_call_id",
    "weight",
)
# Effort in the data -> effort qwen4.jinja renders. Qwen4 has no "medium" (the
# template raises on it); data that has it is rendered as "high", the default.
_EFFORTS = {
    "none": "off",
    "off": "off",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
}


def _to_conversation(row: dict[str, Any]) -> tuple[list[dict], list | None, str | None]:
    if "request" in row:
        request = row["request"]
        reply = dict(row["response"]["choices"][0]["message"])
        reply["content"] = reply.get("content") or ""
        row = {**request, "messages": list(request["messages"]) + [reply]}
    if "messages" in row:
        return (
            [_load_message(m) for m in row["messages"] if m.get("role") in _ROLES],
            _maybe_json(row.get("tools")),
            row.get("reasoning_effort"),
        )
    raise ValueError(
        f"Expected a row with 'request' or 'messages', got keys {sorted(row)}."
    )


def _maybe_json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _load_message(message: dict) -> dict:
    """Keep the chat fields that are set, move vLLM's ``reasoning`` to
    ``reasoning_content``, and decode ``tool_calls`` and their ``arguments``
    when they are JSON strings (the template reads ``arguments`` as a dict)."""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    message = {k: message[k] for k in _MESSAGE_FIELDS if message.get(k) is not None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if not message.get("tool_calls"):
        message.pop("tool_calls", None)
    else:
        tool_calls = []
        for call in _maybe_json(message["tool_calls"]):
            call = dict(call)
            if isinstance(call.get("function"), dict):
                function = dict(call["function"])
                function["arguments"] = _maybe_json(function.get("arguments"))
                call["function"] = function
            tool_calls.append(call)
        message["tool_calls"] = tool_calls
    return message


def _has_reasoning(messages: list[dict]) -> bool:
    return any(
        m.get("role") == "assistant" and m.get("reasoning_content") for m in messages
    )


def tokenize_rows(
    records: Iterable[dict[str, Any]],
    tokenizer: Any,
    *,
    resolved_only: bool = False,
    max_tokens: int | None = None,
    tools: list | None = None,
    reasoning_effort: str | None = None,
) -> tuple[list[tuple[list[int], list[int]]], collections.Counter]:
    """Tokenize records into ``(input_ids, loss_mask)`` rows, counting kept
    and skipped rows by reason."""
    rows, counts = [], collections.Counter()
    for record in records:
        if resolved_only and (
            record.get("resolved") == 0 or record.get("reward", 1.0) != 1.0
        ):
            counts["skipped: unresolved"] += 1
            continue
        messages, row_tools, effort = _to_conversation(record)
        effort = effort or reasoning_effort
        if effort is None:
            effort = "high" if _has_reasoning(messages) else "off"
        if effort not in _EFFORTS:
            counts[f"skipped: unsupported effort {effort}"] += 1
            continue
        effort = _EFFORTS[effort]
        if effort == "off" and _has_reasoning(messages):
            counts["skipped: reasoning with effort off"] += 1
            continue
        if effort != "off" and not _has_reasoning(messages):
            counts[f"skipped: no reasoning with effort {effort}"] += 1
            continue
        try:
            chat = apply_qwen4_chat_template(
                tokenizer,
                messages,
                tools=row_tools or tools,
                reasoning_effort=effort,
            )
        except ValueError:
            counts["skipped: control-token string in text"] += 1
            continue
        loss_mask = _without_weight_zero_turns(chat.loss_mask, messages)
        if not any(loss_mask):
            counts["skipped: no assistant tokens"] += 1
            continue
        if max_tokens is not None and len(chat.input_ids) > max_tokens:
            counts["skipped: longer than --max-tokens"] += 1
            continue
        rows.append((chat.input_ids, loss_mask))
        counts[f"kept (effort {effort})"] += 1
    return rows, counts


def _without_weight_zero_turns(loss_mask: list[int], messages: list[dict]) -> list[int]:
    """``loss_mask`` without the loss of the assistant messages that have
    ``weight`` 0. Each assistant turn is one run of ones."""
    turns = [m for m in messages if m["role"] == "assistant"]
    if all(m.get("weight") != 0 for m in turns):
        return loss_mask
    starts = [
        i for i, m in enumerate(loss_mask) if m and (i == 0 or not loss_mask[i - 1])
    ]
    if len(starts) != len(turns):
        raise ValueError(
            f"{len(starts)} runs in loss_mask for {len(turns)} assistant turns."
        )
    loss_mask = list(loss_mask)
    for start, turn in zip(starts, turns):
        if turn.get("weight") == 0:
            end = start
            while end < len(loss_mask) and loss_mask[end]:
                loss_mask[end] = 0
                end += 1
    return loss_mask


def _last_turn_only(loss_mask: list[int]) -> list[int]:
    """``loss_mask`` with only its last run of ones kept. Each assistant turn
    is one run of ones, so that run is the last assistant turn."""
    end = len(loss_mask) - loss_mask[::-1].index(1)
    start = end
    while start > 0 and loss_mask[start - 1]:
        start -= 1
    return [0] * start + loss_mask[start:]


def write_splits(
    rows: list[tuple[list[int], list[int]]],
    out_dir: str | Path,
    *,
    eval_fraction: float = 0.02,
    rows_per_file: int = 50_000,
    seed: int = 0,
    loss_on_last_turn_only: bool = False,
) -> dict[str, int]:
    """Shuffle ``rows`` and write ``<out_dir>/{train,eval}/NNNNN.parquet``;
    returns the number of rows per split.

    Rows with the same prompt stay in one split, so eval has no task that was
    trained on. Whole prompts go to eval until it has ``eval_fraction`` of the
    rows.

    ``loss_on_last_turn_only`` writes each row's ``loss_mask`` with the loss on
    its last assistant turn only. The prompt of a row is still everything
    before its first assistant turn, so the rows of one conversation stay in
    one split."""
    by_prompt = collections.defaultdict(list)
    for row in rows:
        input_ids, loss_mask = row
        by_prompt[hash(tuple(input_ids[: loss_mask.index(1)]))].append(row)
    groups = list(by_prompt.values())
    rng = random.Random(seed)
    rng.shuffle(groups)
    num_eval = round(len(rows) * eval_fraction)
    if eval_fraction > 0:
        num_eval = max(num_eval, 1)
    splits = {"eval": [], "train": []}
    for group in groups:
        split = "eval" if len(splits["eval"]) < num_eval else "train"
        splits[split].extend(group)
    for split_rows in splits.values():
        rng.shuffle(split_rows)
        if loss_on_last_turn_only:
            split_rows[:] = [(ids, _last_turn_only(mask)) for ids, mask in split_rows]
    for split, split_rows in splits.items():
        split_dir = Path(out_dir) / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for i in range(0, max(len(split_rows), 1), rows_per_file):
            chunk = split_rows[i : i + rows_per_file]
            table = pa.table(
                {
                    "input_ids": pa.array([r[0] for r in chunk], pa.list_(pa.int32())),
                    "loss_mask": pa.array([r[1] for r in chunk], pa.list_(pa.int8())),
                }
            )
            pq.write_table(table, split_dir / f"{i // rows_per_file:05d}.parquet")
    return {split: len(split_rows) for split, split_rows in splits.items()}


def _read_records(path: str) -> Iterator[dict[str, Any]]:
    if path.endswith(".parquet"):
        yield from pq.read_table(path).to_pylist()
        return
    with gzip.open(path, "rt") if path.endswith(".gz") else open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _tokenize_file(
    args: argparse.Namespace, path: str
) -> tuple[list[tuple[list[int], list[int]]], collections.Counter]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    return tokenize_rows(
        _read_records(path),
        tokenizer,
        resolved_only=args.resolved_only,
        max_tokens=args.max_tokens,
        tools=json.loads(Path(args.tools).read_text()) if args.tools else None,
        reasoning_effort=args.reasoning_effort,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSONL, JSONL.gz or parquet")
    parser.add_argument("--tokenizer", required=True, help="kimi-k3-d1 folder")
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-fraction", type=float, default=0.02)
    parser.add_argument("--resolved-only", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--reasoning-effort", choices=sorted(_EFFORTS), default=None)
    parser.add_argument("--tools", default=None, help="JSON file with a tools list")
    parser.add_argument("--loss-on-last-turn-only", action="store_true")
    parser.add_argument("--rows-per-file", type=int, default=50_000)
    parser.add_argument("--num-workers", type=int, default=1, help="one file each")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows, counts = [], collections.Counter()
    with multiprocessing.Pool(args.num_workers) as pool:
        for path_rows, path_counts in pool.imap(
            functools.partial(_tokenize_file, args), args.inputs
        ):
            rows += path_rows
            counts += path_counts
    sizes = write_splits(
        rows,
        args.out,
        eval_fraction=args.eval_fraction,
        rows_per_file=args.rows_per_file,
        seed=args.seed,
        loss_on_last_turn_only=args.loss_on_last_turn_only,
    )
    if args.loss_on_last_turn_only:
        rows = [(ids, _last_turn_only(mask)) for ids, mask in rows]
    lengths = [len(r[0]) for r in rows]
    print(dict(counts))
    print(
        f"train {sizes['train']} rows, eval {sizes['eval']} rows; "
        f"tokens {sum(lengths)}, supervised {sum(sum(r[1]) for r in rows)}, "
        f"max length {max(lengths, default=0)}"
    )


if __name__ == "__main__":
    main()
