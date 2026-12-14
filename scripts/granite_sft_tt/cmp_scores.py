# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare two score_holdout.py outputs by row length. usage: cmp_scores.py <a.npz> <b.npz>"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
L, c, x, y = a["length"], a["cnt"], a["nll"], b["nll"]
edges = [0, 256, 512, 1024, 2048, 4096, 8192, 12000, 16000, 20000]
print("length bucket     rows  loss tok   a        b")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (L > lo) & (L <= hi)
    if m.sum():
        print(
            f"{lo:6d}-{hi:6d} {m.sum():5d} {c[m].sum():9d}  {x[m].sum()/c[m].sum():.4f}  {y[m].sum()/c[m].sum():.4f}"
        )
d = y - x
print("rows that got worse most (row, length, loss tokens, a, b):")
for i in np.argsort(-d)[:10]:
    print(i, L[i], c[i], round(x[i] / c[i], 3), round(y[i] / c[i], 3))
print(
    "rows worse in b:",
    int((d > 0).sum()),
    "share of loss tokens:",
    round(float(c[d > 0].sum() / c.sum()), 3),
)
print(
    "loss-token quantiles per row:", np.quantile(c, [0.5, 0.9, 0.99, 1.0]).astype(int)
)
