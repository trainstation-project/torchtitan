# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Token-weighted loss of a Hugging Face model folder on a pretokenized parquet, one row per forward pass
(no packing, plain transformers): an independent check of the trainer's validation loss.
usage: score_holdout.py <model dir> <parquet> <out .npz> [max rows]"""
import sys

import numpy as np, pyarrow.parquet as pq, torch
from transformers import AutoModelForCausalLM

model_dir, path, out = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
t = pq.read_table(path, columns=["input_ids", "loss_mask"]).to_pydict()
rows = list(zip(t["input_ids"], t["loss_mask"]))[:limit]
model = (
    AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
)
MAX = 16384
nll, cnt, length = [], [], []
with torch.no_grad():
    for i, (tok, mask) in enumerate(rows):
        tok = torch.tensor(tok[: MAX + 1], device="cuda")
        mask = torch.tensor(mask[: MAX + 1], device="cuda")
        logits = model(input_ids=tok[None, :-1]).logits[0].float()
        l = torch.nn.functional.cross_entropy(logits, tok[1:], reduction="none")
        m = mask[1:] > 0
        nll.append(float(l[m].sum()))
        cnt.append(int(m.sum()))
        length.append(len(tok))
nll, cnt, length = map(np.array, (nll, cnt, length))
np.savez(out, nll=nll, cnt=cnt, length=length)
print(
    f"{model_dir}: rows {len(rows)}  loss tokens {cnt.sum()}  token-weighted loss {nll.sum()/cnt.sum():.4f}  mean of row means {np.mean(nll/np.maximum(cnt,1)):.4f}"
)
