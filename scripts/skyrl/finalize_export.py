# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Make a SkyRL HF export servable exactly like the training data was rendered, and check it.

1. Finds the export dir (the one holding config.json + *.safetensors) under EXPORTS.
2. Tokenizer / template / parser / generation-config files come from MODEL_DIR (the dir the run started from), byte for
   byte. SkyRL re-saves the tokenizer with its own transformers (5.x), which rewrites tokenizer.json, tokenizer_config.json
   and generation_config.json. A re-saved file is replaced with MODEL_DIR's copy only after a functional check: the same
   token ids on probe texts (numbers, newlines, special tokens, chat renders in both thinking modes), the same special-token
   ids and the same eos ids. Any functional difference stops the script.
3. Checks config.json architecture fields equal MODEL_DIR's (Granite factors, tied embeddings, sizes, RoPE base). RoPE base
   is compared by value: transformers 5 stores it as rope_parameters.rope_theta instead of a top-level rope_theta.
Exit 1 on any problem. Prints "OK: <dir>".

    python -I scripts/skyrl/finalize_export.py EXPORTS MODEL_DIR
"""
import filecmp
import json
import shutil
import sys
from pathlib import Path

COPY = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "granite_thinking_parser.py",
    "generation_config.json",
]
TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
}
ARCH = [
    "architectures",
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "rms_norm_eps",
    "hidden_act",
    "attention_multiplier",
    "embedding_multiplier",
    "residual_multiplier",
    "logits_scaling",
    "tie_word_embeddings",
    "attention_bias",
    "mlp_bias",
    "eos_token_id",
]
PROBES = [
    "300-word essay, 1000000 dollars\n\n\nend",
    "Use exactly 3 bullet points:\n* one\n* two\n* three",
    "It's DON'T can't 12345678 3.14159 x²",
    "日本語 and émojis 🎉",
    "<think>\nok\n</think>\nanswer<|im_end|>",
    "Wrap your entire response in double quotes. Include the keywords 'x' and 'y'. End with 'Is there anything else?'",
]
CONV = [
    {"role": "user", "content": "List 3 fruits."},
    {"role": "assistant", "content": "apple, pear, fig", "reasoning_content": "easy"},
]


def rope_theta(cfg):
    return cfg.get("rope_theta", (cfg.get("rope_parameters") or {}).get("rope_theta"))


def tokenizers_equivalent(a_dir, b_dir):
    from transformers import AutoTokenizer

    a, b = AutoTokenizer.from_pretrained(a_dir), AutoTokenizer.from_pretrained(b_dir)
    probs = []
    for t in PROBES:
        if a.encode(t, add_special_tokens=False) != b.encode(
            t, add_special_tokens=False
        ):
            probs.append(f"encode differs: {t[:40]!r}")
    for think in (True, False):
        for gen in (True, False):
            msgs = CONV[:1] if gen else CONV
            ra = a.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=think
            )
            rb = b.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=think
            )
            if ra != rb:
                probs.append(
                    f"chat render differs (thinking={think}, generation_prompt={gen})"
                )
    for t in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        if a.convert_tokens_to_ids(t) != b.convert_tokens_to_ids(t):
            probs.append(f"id of {t} differs")
    if a.eos_token_id != b.eos_token_id:
        probs.append(f"eos differs: {a.eos_token_id} vs {b.eos_token_id}")
    return probs


def main(exports: Path, model_dir: Path) -> int:
    cands = sorted(
        {
            p.parent
            for p in exports.rglob("config.json")
            if any(p.parent.glob("*.safetensors"))
        }
    )
    if len(cands) != 1:
        print(
            f"expected one HF export under {exports}, found {[str(c) for c in cands]}"
        )
        return 1
    out = cands[0]
    bad = 0
    differing = [
        f
        for f in COPY
        if (out / f).exists() and not filecmp.cmp(model_dir / f, out / f, shallow=False)
    ]
    if set(differing) - TOKENIZER_FILES - {"generation_config.json"}:
        for f in set(differing) - TOKENIZER_FILES - {"generation_config.json"}:
            print(f"DIFFERENT {f}: the run changed it; not overwriting")
        bad += 1
    if set(differing) & TOKENIZER_FILES:
        probs = tokenizers_equivalent(str(model_dir), str(out))
        for p in probs:
            print(f"TOKENIZER {p}")
        bad += bool(probs)
    if "generation_config.json" in differing:
        ga = json.loads((model_dir / "generation_config.json").read_text())
        gb = json.loads((out / "generation_config.json").read_text())
        if ga.get("eos_token_id") != gb.get("eos_token_id"):
            print(
                f"GENERATION eos differs: {ga.get('eos_token_id')} vs {gb.get('eos_token_id')}"
            )
            bad += 1
    a, b = json.loads((model_dir / "config.json").read_text()), json.loads(
        (out / "config.json").read_text()
    )
    for k in ARCH:
        if a.get(k) != b.get(k):
            print(f"CONFIG {k}: model_dir={a.get(k)!r} export={b.get(k)!r}")
            bad += 1
    if rope_theta(a) != rope_theta(b):
        print(
            f"CONFIG rope_theta: model_dir={rope_theta(a)!r} export={rope_theta(b)!r}"
        )
        bad += 1
    if bad:
        print(f"PROBLEMS: {out}")
        return 1
    for (
        f
    ) in (
        COPY
    ):  # functionally identical (checked above): use the validated originals byte for byte
        shutil.copy(model_dir / f, out / f)
    print(
        f"OK: {out}"
        + (
            f" (replaced re-saved {', '.join(differing)} after functional check)"
            if differing
            else ""
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
