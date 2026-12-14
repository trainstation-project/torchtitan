# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU check of the three-domain data pipeline: token share per domain, padding, documents per batch."""
import collections, os, sys, time

import numpy as np, torch
from tokenizers import Tokenizer

W = os.environ["SFT_ROOT"] + "/work"
os.environ.setdefault("SFT_ASSETS", f"{W}/models/granite-4.1-3b-base-chatml")
os.environ.setdefault("SFT_IF_TRAIN", f"{W}/data/if-sft-v2/pretokenized/data.parquet")
os.environ.setdefault(
    "SFT_IF_HOLDOUT", f"{W}/data/if-sft-v2/pretokenized/holdout_control.parquet"
)
os.environ.setdefault("SFT_MIX_DIR", f"{W}/data42")
from granite_tt import config_registry as C

cfg = C.granite_3b_mix_sft()
parts = C._mix_parts()
tot = sum(p["tokens"] for p in parts.values())
print(
    "steps",
    cfg.training.steps,
    "target shares",
    {k: round(p["tokens"] / tot, 4) for k, p in parts.items()},
    "doc weights",
    {k: round(p["tokens"] / p["row_tokens"]) for k, p in parts.items()},
)
tk = Tokenizer.from_file(os.environ["SFT_ASSETS"] + "/tokenizer.json")
m_math = tk.encode(
    " put your final answer within \\boxed{}.", add_special_tokens=False
).ids[:6]
m_code = tk.encode("You are an expert Python programmer", add_special_tokens=False).ids[
    :5
]


def has(a, sub):
    n = len(sub)
    w = np.lib.stride_tricks.sliding_window_view(a, n)
    return bool((w == np.array(sub)).all(axis=1).any())


tok_cfg = (
    cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
    if hasattr(cfg.tokenizer, "build")
    else None
)
nb = int(sys.argv[1]) if len(sys.argv) > 1 else 24
t = time.time()
dl = cfg.dataloader.build(
    dp_world_size=8,
    dp_rank=0,
    tokenizer=tok_cfg,
    max_context_length=cfg.training.max_context_length,
    num_tokens_per_batch=cfg.training.num_tokens_per_microbatch_per_dp_rank,
)
share = collections.Counter()
docs = collections.Counter()
real = 0
sup = 0
size = 0
for i, b in enumerate(dl):
    if i >= nb:
        break
    ids = b["input"].numpy()
    pos = b["positions"].numpy()
    pad = b["padding_mask"].numpy()
    starts = np.flatnonzero((pos == 0) & ~pad)
    ends = list(starts[1:]) + [
        int((~pad).sum()) if not pad[: int((~pad).sum())].any() else len(ids)
    ]
    n_real = int((~pad).sum())
    real += n_real
    size += len(ids)
    sup += b["num_valid_tokens"]
    for s, e in zip(starts, ends):
        d = ids[s:e]
        head = d[:400]
        dom = (
            "code"
            if has(head[:40], m_code)
            else ("math" if has(d[:3000], m_math) else "if")
        )
        share[dom] += len(d)
        docs[dom] += 1
    if i == 0:
        print(
            "first batch: size",
            len(ids),
            "real",
            n_real,
            "docs",
            len(starts),
            "%.1fs to first batch" % (time.time() - t),
        )
tt = sum(share.values())
print(
    f"{nb} batches of rank 0: fill {real / size:.4f}, supervised {sup / real:.3f}, docs/batch {sum(docs.values()) / nb:.1f}"
)
print(
    "token share",
    {k: round(v / tt, 4) for k, v in share.items()},
    "docs",
    dict(docs),
    "mean doc",
    {k: round(share[k] / docs[k]) for k in docs},
)
# held-out loaders
for name, d in cfg.validator.domains.items():
    from dataclasses import replace

    v = replace(d, repeat=True).build(
        dp_world_size=8,
        dp_rank=0,
        tokenizer=tok_cfg,
        max_context_length=32768,
        num_tokens_per_batch=131072,
    )
    b = next(iter(v))
    print(
        "heldout",
        name,
        "first batch real tokens",
        int((~b["padding_mask"]).sum()),
        "supervised",
        b["num_valid_tokens"],
    )
