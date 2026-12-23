# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Copy a tokenized set with the loss on the last assistant turn of each row only.

    python last_turn_loss.py <tokenized set> <output folder> --tokenizer <kimi-k3-d1-qwen4 folder>

``prepare_qwen4_sft.py`` puts the loss on every assistant turn (from after ``<think>`` through ``<|im_end|>``).
Some instruction-following sets store a multi-turn conversation as several rows that share a prefix, one row per
trained turn, and mean only the last assistant turn of a row to be trained: Shubham's if-sft-v2 SFT trained that
way, and the Nemotron-SFT-Instruction-Following-Chat-v3 card says only the last assistant turn should be used,
because earlier turns hold a randomly sampled response. This script keeps ``input_ids`` and the train/eval split
as they are and zeroes ``loss_mask`` everywhere except the last run of ones. It checks that every row has as many
runs of ones as assistant turns, so the last run is the last assistant turn.
"""

import argparse
import collections
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("out")
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    counts = collections.Counter()
    for split in ("train", "eval"):
        (Path(args.out) / split).mkdir(parents=True, exist_ok=False)
        for path in sorted((Path(args.src) / split).glob("*.parquet")):
            table = pq.read_table(path)
            masks = []
            for ids, mask in zip(
                table.column("input_ids").to_numpy(zero_copy_only=False),
                table.column("loss_mask").to_numpy(zero_copy_only=False),
            ):
                ids, mask = np.asarray(ids), np.asarray(mask, dtype=np.int8)
                edges = np.diff(np.concatenate([[0], mask, [0]]))
                starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
                windows = np.lib.stride_tricks.sliding_window_view(ids, len(header))
                turns = int((windows == header).all(axis=1).sum())
                if turns != len(starts):
                    raise ValueError(
                        f"{path}: {turns} assistant turns but {len(starts)} loss runs"
                    )
                new = np.zeros_like(mask)
                new[starts[-1] : ends[-1]] = 1
                counts["rows"] += 1
                counts[f"{split} rows"] += 1
                counts["rows with more than one assistant turn"] += len(starts) > 1
                counts["loss tokens before"] += int(mask.sum())
                counts["loss tokens after"] += int(new.sum())
                counts["tokens"] += len(ids)
                masks.append(new)
            loss_mask = pa.array(masks, type=table.schema.field("loss_mask").type)
            table = table.set_column(
                table.schema.get_field_index("loss_mask"), "loss_mask", loss_mask
            )
            pq.write_table(table, Path(args.out) / split / path.name)
    for key, value in counts.items():
        print(f"{key}: {value:,}")


if __name__ == "__main__":
    main()
