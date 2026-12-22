# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Link tokenized sets into one training folder, each a chosen number of times per pass over the mix.

    python make_mix.py --out <folder> <name>=<tokenized folder>[:<copies>] ...

BalancedPackedSFTDataLoader shuffles all rows under ``<folder>/train`` together and repeats them, so a set linked
twice is seen twice per pass: two passes over a mix with the agentic sets at 2 copies and the single-turn sets at 1
train 4 epochs of the former and 2 of the latter. Prints rows and tokens per set and the steps one pass takes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sets", nargs="+", help="<name>=<tokenized folder>[:<copies>]")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokens-per-step", type=int, default=56 * 131072)
    args = parser.parse_args()

    out = Path(args.out)
    for split in ("train", "eval"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for old in (out / split).iterdir():
            old.unlink()
    total = 0
    print(
        f"{'set':<22}{'copies':>7}{'rows':>10}{'tokens':>16}{'supervised':>16}{'tokens per pass':>18}"
    )
    for spec in args.sets:
        name, _, rest = spec.partition("=")
        path, _, copies = rest.partition(":")
        copies = int(copies or 1)
        rows = tokens = supervised = 0
        for f in sorted(Path(path, "train").glob("*.parquet")):
            table = pq.read_table(f, columns=["input_ids", "loss_mask"])
            rows += table.num_rows
            tokens += pc.sum(pc.list_value_length(table["input_ids"])).as_py()
            supervised += pc.sum(pc.list_flatten(table["loss_mask"])).as_py()
            for c in range(copies):
                (out / "train" / f"{name}-c{c}-{f.name}").symlink_to(f.resolve())
        for f in sorted(Path(path, "eval").glob("*.parquet")):
            (out / "eval" / f"{name}-{f.name}").symlink_to(f.resolve())
        total += copies * tokens
        print(
            f"{name:<22}{copies:>7}{rows:>10}{tokens:>16,}{supervised:>16,}{copies * tokens:>18,}"
        )
    print(
        f"one pass: {total:,} tokens = {total / args.tokens_per_step:.0f} steps of {args.tokens_per_step:,} tokens"
    )


if __name__ == "__main__":
    main()
