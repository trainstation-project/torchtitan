# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stdin-program rows of data_code_lcb, at most 32768 tokens, answer = one code block.

    python align_code_stdin.py  ->  data_code_lcb_stdin32k/

data_code_lcb (select_code_lcb.py) holds stdin programs that passed the
original problems' tests plus a few function-style rows. This keeps the stdin
rows that fit a 32768-token window and makes the final answer exactly one
python block (the last block of the original answer; in 99% of the rows that
already is the whole answer). Token counts are recomputed.
"""
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
import code_features  # noqa: E402
import paths  # noqa: E402

SRC = paths.WORK + "/data_code_lcb"
OUT = paths.WORK + "/data_code_lcb_stdin32k"
MAX_TOKENS = 32768
ROW_GROUP_SIZE = 500
_block = re.compile(r"```python\n(.*?)```", re.S)


def process(path):
    code_features._init()
    tok = code_features._tok
    kept, n_in = [], 0
    for r in pq.read_table(path).to_pylist():
        n_in += 1
        if "starter code" in r["messages"][1]["content"]:
            continue
        blocks = _block.findall(r["messages"][2]["content"])
        if not blocks:
            continue
        code = blocks[-1].strip("\n")
        r["messages"][2]["content"] = f"```python\n{code}\n```"
        text = tok.apply_chat_template(r["messages"]).rstrip("\n")
        r["n_tokens"] = len(tok.encode(text, add_bos=True, add_eos=False))
        if r["n_tokens"] <= MAX_TOKENS:
            kept.append(r)
    return os.path.basename(path), n_in, kept


def main():
    os.makedirs(OUT, exist_ok=True)
    for old in glob.glob(f"{OUT}/*.parquet"):
        os.remove(old)
    files = sorted(glob.glob(f"{SRC}/train-*.parquet")) + [f"{SRC}/heldout.parquet"]
    stats = {}
    with ProcessPoolExecutor(len(files)) as ex:
        for name, n_in, kept in ex.map(process, files):
            a = stats.setdefault(
                "heldout" if name.startswith("heldout") else "train",
                {"rows_in": 0, "rows": 0, "tokens": 0},
            )
            a["rows_in"] += n_in
            a["rows"] += len(kept)
            a["tokens"] += sum(r["n_tokens"] for r in kept)
            pq.write_table(
                pa.Table.from_pylist(kept),
                f"{OUT}/{name}",
                row_group_size=ROW_GROUP_SIZE,
            )
    with open(f"{OUT}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
