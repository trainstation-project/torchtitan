# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write the kimi-k3-d1 + Qwen4 chat tokenizer as a standard fast tokenizer folder.

    python scripts/chat_template/build_kimi_qwen4_fast_tokenizer.py <kimi-k3-d1 folder> <out folder>

The folder holds ``tokenizer.json``, ``tokenizer_config.json`` and
``chat_template.jinja`` (the layout of ``Qwen/Qwen4-35B-A3B/tokenizer-compat``),
so transformers, vLLM and SkyRL load it without remote code. ``<kimi-k3-d1
folder>`` is a snapshot of ``trainstation-project/kimi-k3-d1`` (it needs
``tiktoken.model`` and ``tokenizer_config.json``).

How the tiktoken encoding maps onto ``tokenizers``:

* BPE model with ``ignore_merges``: a piece that is a token is that token
  (tiktoken's lookup before its merge loop). Otherwise the merges run; they are
  ordered by token rank and each token's pair is the one tiktoken's merge loop
  ends on for the token's own bytes.
* Pre-tokenizer: Kimi's ``pat_str`` (isolated matches), then byte level.
* Matched in text (added tokens): only the six Qwen4 control tokens of
  ``QWEN4_CONTROL_TOKENS`` and ``[PAD]``. Training encodes message text with
  ``allow_special_tokens=False``, so a literal ``[EOS]`` or ``<|media_pad|>``
  in a message is ordinary text there; the other special tokens of kimi-k3-d1
  are therefore plain vocabulary entries here (they decode to their names, and
  ``convert_tokens_to_ids`` finds them, but text never encodes to them).
* ``eos_token`` is ``<|im_end|>``, the token that ends an assistant turn.

Known difference from the slow class: ``TikTokenTokenizer`` cuts its input every
400,000 characters and inside runs of more than 25,000 characters with (or
without) whitespace; ids can differ at those cut points.
"""

import argparse
import json
from pathlib import Path

from tiktoken.load import load_tiktoken_bpe
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

from torchtitan.components.chat_template import (
    QWEN4_CHAT_TEMPLATE,
    QWEN4_CONTROL_TOKENS,
    QWEN4_STOP_TOKEN,
)

PAD_TOKEN = "[PAD]"
MAX_CONTEXT = 131072

# Kimi's TikTokenTokenizer.pat_str (tokenization_kimi.py of kimi-k3-d1).
KIMI_PAT_STR = "|".join(
    [
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)

# Qwen4's response format (tokenizer_config.json of Qwen4-35B-A3B/tokenizer-compat
# @ c93e56b8); the chat template is Qwen4's, so its output parses the same way.
QWEN4_RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<|im_start|>assistant\n",
    "fields": {
        "reasoning_content": {"open": "<think>", "close": "</think>", "content": "text"},
        "tool_calls": {
            "open_pattern": "<tool_call>\\r?\\n<function=(?P<name>.*?)>",
            "close": "</tool_call>",
            "repeats": True,
            "content": "xml-inline",
            "content_args": {
                "tag_pattern": "<parameter=(?P<key>.*?)>\\r?\\n(?P<value>.*?)\\r?\\n</parameter>",
                "value_parser": {"name": "text", "args": {"strip": False}},
            },
            "transform": {
                "type": "function",
                "function": {"name": "{name}", "arguments": "{content}"},
            },
        },
        "content": {"close_pattern": "<\\|im_end\\|>\\s*", "content": "text"},
    },
}


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable character table (the ByteLevel alphabet)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _final_pair(ranks: dict[bytes, int], token: bytes) -> tuple[bytes, bytes]:
    """The two parts tiktoken's merge loop holds just before it forms ``token``:
    merge the lowest-ranked adjacent pair (leftmost on ties) until two remain."""
    parts = [bytes([b]) for b in token]
    while len(parts) > 2:
        best_rank, best_i = None, None
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank, best_i = rank, i
        if best_i is None:
            raise ValueError(f"token {token!r} cannot be built from merges")
        parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
    if ranks.get(parts[0] + parts[1]) is None or len(parts) != 2:
        raise ValueError(f"token {token!r} cannot be built from merges")
    return parts[0], parts[1]


def write_kimi_qwen4_fast_tokenizer(src_dir: str | Path, out_dir: str | Path) -> None:
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    ranks = load_tiktoken_bpe(str(src_dir / "tiktoken.model"))
    n_base = len(ranks)
    if sorted(ranks.values()) != list(range(n_base)):
        raise ValueError("tiktoken.model ranks are not 0..n-1")

    table = _bytes_to_unicode()

    def to_str(token: bytes) -> str:
        return "".join(table[b] for b in token)

    vocab = {to_str(token): rank for token, rank in ranks.items()}
    if len(vocab) != n_base:
        raise ValueError("two tokens share a byte-level string")
    merges = []
    for token, _ in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(token) == 1:
            continue
        left, right = _final_pair(ranks, token)
        merges.append((to_str(left), to_str(right)))

    # kimi-k3-d1's special ids, with the Qwen4 control tokens on their reserved ids.
    src_config = json.loads((src_dir / "tokenizer_config.json").read_text())
    specials = {
        int(i): entry["content"]
        for i, entry in src_config["added_tokens_decoder"].items()
    }
    if sorted(specials) != list(range(n_base, n_base + len(specials))):
        raise ValueError("special ids do not follow the BPE ranks")
    for name, token_id in QWEN4_CONTROL_TOKENS.items():
        current = specials[token_id]
        if current != name and not current.startswith("<|reserved_token_"):
            raise ValueError(f"id {token_id} is {current}, not a reserved token")
        specials[token_id] = name
    matched = {*QWEN4_CONTROL_TOKENS, PAD_TOKEN}
    for token_id, name in specials.items():
        if name in vocab:
            raise ValueError(f"special token {name} is also a BPE token")
        if name not in matched:
            vocab[name] = token_id

    tokenizer = Tokenizer(
        models.BPE(vocab=vocab, merges=merges, ignore_merges=True, fuse_unk=False)
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(KIMI_PAT_STR), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    # add_special_tokens assigns ids in order after the vocabulary unless the
    # string is in it, so put the matched tokens in the vocabulary first.
    matched_ids = sorted((i, n) for i, n in specials.items() if n in matched)
    model_json = json.loads(tokenizer.to_str())
    for token_id, name in matched_ids:
        model_json["model"]["vocab"][name] = token_id
    tokenizer = Tokenizer.from_str(json.dumps(model_json, ensure_ascii=False))
    tokenizer.add_special_tokens(
        [AddedToken(name, normalized=False, special=True) for _, name in matched_ids]
    )
    for token_id, name in specials.items():
        if tokenizer.token_to_id(name) != token_id:
            raise ValueError(f"{name} is not id {token_id}")
    if tokenizer.get_vocab_size(with_added_tokens=True) != n_base + len(specials):
        raise ValueError("vocabulary size changed")

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_dir / "tokenizer.json"))
    config = {
        "add_bos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": {
            str(token_id): {
                "content": name,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True,
            }
            for token_id, name in matched_ids
        },
        "additional_special_tokens": list(QWEN4_CONTROL_TOKENS),
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": QWEN4_STOP_TOKEN,
        "model_input_names": ["input_ids", "attention_mask"],
        "model_max_length": MAX_CONTEXT,
        "pad_token": PAD_TOKEN,
        "response_template": QWEN4_RESPONSE_TEMPLATE,
        "split_special_tokens": False,
        "tokenizer_class": "TokenizersBackend",
        "unk_token": None,
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    )
    (out_dir / "chat_template.jinja").write_text(QWEN4_CHAT_TEMPLATE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src_dir", help="trainstation-project/kimi-k3-d1 snapshot")
    parser.add_argument("out_dir")
    args = parser.parse_args()
    write_kimi_qwen4_fast_tokenizer(args.src_dir, args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
