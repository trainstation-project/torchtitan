# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU check of DocBatchSFTDataLoader and of the two configs (no GPU)."""
import os, sys, time

import numpy as np

os.environ.setdefault(
    "SFT_ASSETS", os.environ["SFT_ROOT"] + "/work/models/granite-4.1-3b-base-chatml"
)
W = os.environ["SFT_ROOT"] + "/work"
os.environ.setdefault("SFT_IF_TRAIN", f"{W}/data/if-sft-v2/pretokenized/data.parquet")
os.environ.setdefault(
    "SFT_IF_HOLDOUT", f"{W}/data/if-sft-v2/pretokenized/holdout_control.parquet"
)
os.environ.setdefault("SFT_DATA_DIR", f"{W}/data_math_speciale_k4_v1")
from granite_tt.data import DocBatchSFTDataLoader as L
from torchtitan.components.loss import IGNORE_INDEX

t = time.time()
mk = lambda r, **kw: L(
    L.Config(dataset_path=os.environ["SFT_IF_TRAIN"], seed=401, **kw),
    dp_world_size=8,
    dp_rank=r,
    max_context_length=16384,
)
ls = [mk(r) for r in range(8)]
print(
    "build 8 loaders %.1fs" % (time.time() - t),
    "docs",
    ls[0].num_docs,
    "steps/epoch",
    ls[0].steps_per_epoch,
)
for step in (0, 1, 9691, 9692, 19383):
    ids = [l.plan(step)[0] for l in ls]
    sizes = {l.plan(step)[1] for l in ls}
    allids = np.concatenate(ids)
    assert len(allids) == 64 and len(set(allids.tolist())) == 64 and len(sizes) == 1, (
        step,
        len(allids),
        sizes,
    )
    bs = [l._batch(step) for l in ls]
    valid = sum(b["num_valid_tokens"] for b in bs)
    real = sum(int((~b["padding_mask"]).sum()) for b in bs)
    print(
        f"step {step}: batch size {sizes.pop()}, real tokens {real}, supervised {valid}, per-rank real {[int((~b['padding_mask']).sum()) for b in bs]}"
    )
# an epoch covers every document once
seen = np.zeros(ls[0].num_docs, dtype=np.int32)
perm0, perm1 = ls[0]._perm(0).copy(), ls[0]._perm(1).copy()
seen[perm0] += 1
assert (seen == 1).all() and not (perm0 == perm1).all()
# batch content against the raw row
b = ls[0]._batch(0)
ids0 = ls[0].plan(0)[0]
row = ls[0].ds[int(ids0[0])]
tok = np.asarray(row["input_ids"])
m = np.asarray(row["loss_mask"])
n = len(tok)
assert (b["input"][: n - 1].numpy() == tok[:-1]).all()
lab = b["labels"][: n - 1].numpy()
assert (lab[m[1:] == 1] == tok[1:][m[1:] == 1]).all() and (
    lab[m[1:] == 0] == IGNORE_INDEX
).all()
assert (b["positions"][: n - 1].numpy() == np.arange(n - 1)).all() and int(
    b["positions"][n - 1]
) == 0
print("row check ok; first ids", tok[:6].tolist())
# sizes over 2000 steps
sz = np.array([ls[0].plan(s)[1] for s in range(2000)])
print(
    "batch size per rank over 2000 steps: mean %.0f p50 %d p99 %d max %d; distinct %d"
    % (sz.mean(), np.median(sz), np.percentile(sz, 99), sz.max(), len(set(sz.tolist())))
)
# resume
it = iter(ls[3])
a = [next(it) for _ in range(3)]
st = ls[3].state_dict()
l2 = mk(3)
l2.load_state_dict(st)
nxt = next(iter(l2))
ref = next(it)
assert (nxt["input"] == ref["input"]).all()
print("resume ok", st)
# holdout
h = [
    L(
        L.Config(
            dataset_path=os.environ["SFT_IF_HOLDOUT"], shuffle=False, repeat=False
        ),
        dp_world_size=8,
        dp_rank=r,
        max_context_length=16384,
    )
    for r in range(8)
]
tot = sum(b["num_valid_tokens"] for l in h for b in l)
print(
    "holdout docs",
    h[0].num_docs,
    "steps",
    h[0].steps_per_epoch,
    "supervised tokens",
    tot,
)
from granite_tt import config_registry as C

for name in ("granite_3b_if_sft", "granite_3b_reasoning_sft"):
    c = getattr(C, name)()
    print(
        name,
        "ok: steps",
        c.training.steps,
        "tokens/rank",
        c.training.num_tokens_per_microbatch_per_dp_rank,
        "compile",
        c.compile.enable,
    )
