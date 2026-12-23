# Copyright (c) 2026, trainstation team

"""Recover chat rows of trainstation-project/if-sft-v2 from its Granite-pretokenized copy (pretokenized/data.parquet).

The rows are ChatML text tokenized with the Granite tokenizer: decoding gives the text back. Each row is one
conversation (an empty system turn, then user/assistant turns); an assistant turn is "<think>\\nREASONING\\n</think>"
plus the answer, or "<think></think>" plus the answer for rows without reasoning. Output: parquet files of
``messages`` for scripts/data/prepare_qwen4_sft.py.

    python if_sft_v2_from_granite.py <if-sft-v2>/pretokenized/data.parquet <Granite tokenizer.json> <out folder>

The tokenizer is ibm-granite/granite-4.1-3b-base (dacb9cb9) with ids 100256 / 100257 renamed to <|im_start|> /
<|im_end|>, the tokenizer if-sft-v2 was pretokenized with.
"""

import collections
import multiprocessing
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

SRC, TOK = sys.argv[1], sys.argv[2]
TURN = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>\n?", re.S)
THINK = re.compile(r"^<think>(.*?)</think>(.*)$", re.S)
_tok = None


def convert(group: int):
    global _tok
    if _tok is None:
        _tok = Tokenizer.from_file(TOK)
    rows, counts = [], collections.Counter()
    for r in (
        pq.ParquetFile(SRC).read_row_group(group, columns=["input_ids"]).to_pylist()
    ):
        text = _tok.decode(r["input_ids"], skip_special_tokens=False)
        turns = TURN.findall(text)
        if "".join(
            f"<|im_start|>{role}\n{body}<|im_end|>\n" for role, body in turns
        ).rstrip("\n") != text.rstrip("\n"):
            counts["skipped: text is not a sequence of chat turns"] += 1
            continue
        messages = []
        for role, body in turns:
            if role == "system" and not body.strip():
                continue
            if role != "assistant":
                messages.append(
                    {"role": role, "content": body, "reasoning_content": None}
                )
                continue
            match = THINK.match(body)
            if not match:
                counts["skipped: assistant turn without a think block"] += 1
                messages = None
                break
            reasoning = match.group(1).strip()
            messages.append(
                {
                    "role": role,
                    "content": match.group(2).strip(),
                    "reasoning_content": reasoning or None,
                }
            )
        if not messages or messages[-1]["role"] != "assistant":
            continue
        rows.append({"messages": messages})
        counts[
            "kept, reasoning"
            if any(m["reasoning_content"] for m in messages)
            else "kept, no reasoning"
        ] += 1
        counts[f"turns: {min(sum(m['role'] == 'assistant' for m in messages), 4)}"] += 1
    return rows, counts


def main() -> None:
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    groups = pq.ParquetFile(SRC).num_row_groups
    total = collections.Counter()
    with multiprocessing.Pool(min(64, groups)) as pool:
        for i, (rows, counts) in enumerate(pool.imap(convert, range(groups))):
            pq.write_table(pa.Table.from_pylist(rows), out / f"{i:05d}.parquet")
            total += counts
    print(dict(total))


if __name__ == "__main__":
    main()
