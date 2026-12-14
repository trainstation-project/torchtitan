# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Count special-token ids (>= 100256) in pretokenized training files, per id, and the rows that contain one of
the 15 ids whose names differ between the 4.1-based and the Granite 4.2 tokenizer (TOKENIZER.md).

    count_special.py <model dir> <label>=<glob of pretokenized parquet files> ..."""
import glob
import json
import sys
import time

import numpy as np
import pyarrow.parquet as pq

RENAMED = np.array([*range(100264, 100270), *range(100276, 100285)])
names = {
    x["id"]: x["content"]
    for x in json.load(open(sys.argv[1] + "/tokenizer.json"))["added_tokens"]
}
t0 = time.time()
for label, pattern in (a.split("=", 1) for a in sys.argv[2:]):
    counts = np.zeros(200, dtype=np.int64)
    rows = 0
    rows_diff = 0
    tokens = 0
    for f in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            col = pf.read_row_group(g, columns=["input_ids"]).column(0)
            for chunk in col.chunks:
                v = chunk.values.to_numpy(zero_copy_only=False)
                off = chunk.offsets.to_numpy()
                tokens += len(v)
                rows += len(chunk)
                sp = np.nonzero(v >= 100256)[0]
                counts += np.bincount(v[sp] - 100256, minlength=200)[:200]
                d = sp[np.isin(v[sp], RENAMED)]
                if len(d):
                    rows_diff += len(np.unique(np.searchsorted(off, d, side="right")))
    used = {int(i) + 100256: int(c) for i, c in enumerate(counts) if c}
    print(
        f"{label}: rows {rows:,} tokens {tokens:,} rows with a renamed id: {rows_diff:,} ({time.time() - t0:.0f}s)"
    )
    for i, c in used.items():
        print(f"    {i} {names.get(i)!r}: {c:,}")
