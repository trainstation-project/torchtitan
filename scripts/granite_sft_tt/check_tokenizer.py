# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""What changes if a checkpoint trained with one tokenizer is used with another one.

    check_tokenizer.py <trained> <other> [<label>=<pretokenized parquet> ...]

``trained`` and ``other`` are model folders or Hugging Face repo ids (only tokenizer files are fetched). Prints:
the tokenizer.json sections that differ, the special tokens whose names differ at the same id, whether the chat
templates are the same, whether a chat without tools and one with tools get the same token ids from both, and
how many training rows (the first 300 of each parquet) the other tokenizer re-encodes to their stored ids. See
TOKENIZER.md for the results with Granite 4.2's tokenizer.
"""
import json
import os
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer

FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]
CHAT = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 12,345 * 6,789?\nShow the steps."},
]


def folder(ref: str) -> str:
    if os.path.isdir(ref):
        return ref
    from huggingface_hub import snapshot_download

    return snapshot_download(ref, allow_patterns=FILES)


def first_difference(tok_a, ids_a, tok_b, ids_b) -> str:
    k = next(
        (i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y),
        min(len(ids_a), len(ids_b)),
    )
    pieces = lambda tok, ids: [tok.decode([t]) for t in ids[k : k + 4]]
    return f"at token {k}: {pieces(tok_a, ids_a)} vs {pieces(tok_b, ids_b)} (lengths {len(ids_a)} vs {len(ids_b)})"


def main() -> None:
    dir_a, dir_b = folder(sys.argv[1]), folder(sys.argv[2])
    json_a, json_b = (json.load(open(f"{d}/tokenizer.json")) for d in (dir_a, dir_b))
    for section in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
        print(
            f"{section}: {'same' if json_a.get(section) == json_b.get(section) else 'DIFFERENT'}"
        )
    vocab_a, vocab_b = json_a["model"]["vocab"], json_b["model"]["vocab"]
    print(
        "vocab entries that differ:",
        sum(1 for k in set(vocab_a) | set(vocab_b) if vocab_a.get(k) != vocab_b.get(k)),
    )
    print(
        "merges:",
        "same"
        if json_a["model"].get("merges") == json_b["model"].get("merges")
        else "DIFFERENT",
    )
    names_a = {t["id"]: t["content"] for t in json_a["added_tokens"]}
    names_b = {t["id"]: t["content"] for t in json_b["added_tokens"]}
    renamed = {
        i: (names_a.get(i), names_b.get(i))
        for i in sorted(set(names_a) | set(names_b))
        if names_a.get(i) != names_b.get(i)
    }
    print(f"special tokens with another name at the same id: {len(renamed)}")
    for i, (a, b) in renamed.items():
        print(f"  {i}: {a!r} vs {b!r}")

    tok_a, tok_b = AutoTokenizer.from_pretrained(dir_a), AutoTokenizer.from_pretrained(
        dir_b
    )
    print(
        "eos:",
        tok_a.eos_token,
        tok_a.eos_token_id,
        "vs",
        tok_b.eos_token,
        tok_b.eos_token_id,
    )
    print(
        "chat template:",
        "same" if tok_a.chat_template == tok_b.chat_template else "DIFFERENT",
    )
    for label, kwargs in (
        ("chat without tools", {}),
        ("chat with tools", {"tools": TOOLS}),
    ):
        text = tok_a.apply_chat_template(
            CHAT, tokenize=False, add_generation_prompt=True, **kwargs
        )
        ids_a = tok_a(text, add_special_tokens=False)["input_ids"]
        ids_b = tok_b(text, add_special_tokens=False)["input_ids"]
        same = ids_a == ids_b
        print(
            f"{label} (rendered with the first template): {'same ids' if same else first_difference(tok_a, ids_a, tok_b, ids_b)}"
        )

    for label, path in (arg.split("=", 1) for arg in sys.argv[3:]):
        rows = (
            pq.ParquetFile(path)
            .read_row_group(0, columns=["input_ids"])
            .column(0)
            .to_pylist()[:300]
        )
        same, shown = 0, 0
        for ids in rows:
            out = tok_b(tok_a.decode(ids), add_special_tokens=False)["input_ids"]
            same += out == ids
            if out != ids and shown < 2:
                shown += 1
                print(f"  {label}: {first_difference(tok_a, ids, tok_b, out)}")
        print(
            f"{label}: {same}/{len(rows)} training rows re-encode to their stored ids"
        )


if __name__ == "__main__":
    main()
