# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Drop code rows whose reasoning or answer quotes instructions of the source prompt.

    python clean_echo_code.py <in dir> <out dir>

Applies the ECHO pattern of prepare_more_code.py (the CODE-STD filter) to a
prepared dataset that was built before that filter existed. Rows are only
dropped, never edited. Train shards keep their order; heldout is filtered too.
"""
import glob
import json
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_more_code import ECHO

ROW_GROUP_SIZE = 500


def keep(r):
    last = r["messages"][-1]
    return not ECHO.search(
        (last.get("reasoning_content") or "") + "\n" + last["content"]
    )


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    stats = {"source": os.path.basename(src.rstrip("/"))}
    for split, pattern in (
        ("train", "train-*.parquet"),
        ("heldout", "heldout.parquet"),
    ):
        rows_in = rows_out = tokens = 0
        for f in sorted(glob.glob(f"{src}/{pattern}")):
            rows = pq.read_table(f).to_pylist()
            kept = [r for r in rows if keep(r)]
            rows_in += len(rows)
            rows_out += len(kept)
            tokens += sum(r["n_tokens"] for r in kept)
            pq.write_table(
                pa.Table.from_pylist(kept),
                f"{out}/{os.path.basename(f)}",
                row_group_size=ROW_GROUP_SIZE,
            )
        stats[split] = {"rows_in": rows_in, "rows": rows_out, "tokens": tokens}
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
