# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenize Qwen4 traces for SFT of gpt_trainstation in Qwen4's chat format.

    python scripts/data/prepare_qwen4_sft.py --tokenizer <kimi-k3-d1 folder> \\
        --out <dir> [--eval-fraction 0.02] <jsonl> [<jsonl> ...]

Writes ``<dir>/train/*.parquet`` and ``<dir>/eval/*.parquet`` with ``input_ids``
and ``loss_mask`` (int32 and int8 lists of equal length) from
``apply_qwen4_chat_template``: ``loss_mask`` is 1 exactly on what the model
generates in an assistant turn (reasoning, ``</think>``, content, tool calls
and ``<|im_end|>``) and 0 on the prompt.

Each JSONL line is one of:

- an OpenAI chat request/response pair, as saved from vLLM:
  ``{"request": {"messages": [...], "tools": [...], "reasoning_effort": ...},
  "response": {"choices": [{"message": {...}}]}}``. The response message is
  the last assistant turn; vLLM's ``reasoning`` goes to ``reasoning_content``.
- ``{"messages": [...], "tools": [...], "reasoning_effort": ...}``.
- ``{"instruction": ..., "output": ...}``, a single turn without reasoning.

``reasoning_effort`` "none" (vLLM) is the template's "off". Without one, a row
is "off" when no assistant turn has reasoning and "high" otherwise. A row whose
effort is "off" but that has reasoning is skipped: the inference prompt would
prefill ``<think></think>``, so the model could never produce that reasoning.
Rows whose text contains a control-token string are skipped as well.
"""

import argparse
import collections
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from torchtitan.components.chat_template import apply_qwen4_chat_template

_EFFORTS = {"none": "off", "off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}


def _to_conversation(row: dict[str, Any]) -> tuple[list[dict], list | None, str | None]:
    if "request" in row:
        request = row["request"]
        reply = dict(row["response"]["choices"][0]["message"])
        message = {"role": "assistant", "content": reply.get("content") or ""}
        reasoning = reply.get("reasoning_content") or reply.get("reasoning")
        if reasoning:
            message["reasoning_content"] = reasoning
        if reply.get("tool_calls"):
            message["tool_calls"] = reply["tool_calls"]
        return (
            list(request["messages"]) + [message],
            request.get("tools"),
            request.get("reasoning_effort"),
        )
    if "messages" in row:
        return row["messages"], row.get("tools"), row.get("reasoning_effort")
    return (
        [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["output"]},
        ],
        None,
        "off",
    )


def _has_reasoning(messages: list[dict]) -> bool:
    return any(
        m.get("role") == "assistant"
        and (m.get("reasoning_content") or m.get("reasoning"))
        for m in messages
    )


def tokenize_rows(
    lines: Iterable[str], tokenizer: Any
) -> tuple[list[tuple[list[int], list[int]]], collections.Counter]:
    """Tokenize JSONL lines into ``(input_ids, loss_mask)`` rows, counting kept
    and skipped rows by reason."""
    rows, counts = [], collections.Counter()
    for line in lines:
        if not line.strip():
            continue
        messages, tools, effort = _to_conversation(json.loads(line))
        if effort is None:
            effort = "high" if _has_reasoning(messages) else "off"
        effort = _EFFORTS[effort]
        if effort == "off" and _has_reasoning(messages):
            counts["skipped: reasoning with effort off"] += 1
            continue
        try:
            chat = apply_qwen4_chat_template(
                tokenizer, messages, tools=tools, reasoning_effort=effort
            )
        except ValueError:
            counts["skipped: control-token string in text"] += 1
            continue
        if not any(chat.loss_mask):
            counts["skipped: no assistant tokens"] += 1
            continue
        rows.append((chat.input_ids, chat.loss_mask))
        counts[f"kept (effort {effort})"] += 1
    return rows, counts


def write_splits(
    rows: list[tuple[list[int], list[int]]],
    out_dir: str | Path,
    *,
    eval_fraction: float = 0.02,
    rows_per_file: int = 50_000,
    seed: int = 0,
) -> dict[str, int]:
    """Shuffle ``rows`` and write ``<out_dir>/{train,eval}/NNNNN.parquet``;
    returns the number of rows per split."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    num_eval = round(len(rows) * eval_fraction)
    if eval_fraction > 0:
        num_eval = max(num_eval, 1)
    splits = {"eval": rows[:num_eval], "train": rows[num_eval:]}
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSONL files")
    parser.add_argument("--tokenizer", required=True, help="kimi-k3-d1 folder")
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-fraction", type=float, default=0.02)
    parser.add_argument("--rows-per-file", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    rows, counts = [], collections.Counter()
    for path in args.inputs:
        with open(path) as f:
            path_rows, path_counts = tokenize_rows(f, tokenizer)
        rows += path_rows
        counts += path_counts
    sizes = write_splits(
        rows,
        args.out,
        eval_fraction=args.eval_fraction,
        rows_per_file=args.rows_per_file,
        seed=args.seed,
    )
    lengths = [len(r[0]) for r in rows]
    print(dict(counts))
    print(
        f"train {sizes['train']} rows, eval {sizes['eval']} rows; "
        f"tokens {sum(lengths)}, supervised {sum(sum(r[1]) for r in rows)}, "
        f"max length {max(lengths, default=0)}"
    )


if __name__ == "__main__":
    main()
