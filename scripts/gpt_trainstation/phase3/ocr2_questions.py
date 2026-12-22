# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Look up the questions of nvidia/OpenCodeReasoning-2, which leaves its ``question`` column blank.

    python ocr2_questions.py --ocr2 <OpenCodeReasoning-2 folder>/train/python --sources <folder> --out questions.parquet

Each row of the dataset names its question by ``dataset`` ("taco", "apps", "code_contests" or
"open-r1/codeforces"), ``split`` and ``index`` (the row number in that split). ``--sources`` holds the four source
datasets as downloaded from Hugging Face: ``BAAI__TACO/ALL/<split>-*.parquet``, ``codeparrot__apps/<split>.jsonl``,
``deepmind__code_contests/data/<split>-*.parquet`` and ``open-r1__codeforces/data/<split>-*.parquet``. The question
text is built as in the dataset card of OpenCodeReasoning-2. Only the questions of rows with pass rate 1.0 are
written (``--all`` writes every question).
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def needed(ocr2: str, every: bool) -> dict[tuple[str, str], set[int]]:
    wanted = collections.defaultdict(set)
    for path in sorted(Path(ocr2).rglob("*.parquet")):
        table = pq.read_table(
            path, columns=["dataset", "split", "index", "pass_rate"]
        ).to_pylist()
        for r in table:
            try:
                passed = float(r["pass_rate"]) >= 1.0
            except ValueError:
                passed = False
            if every or passed:
                wanted[(r["dataset"], r["split"])].add(int(r["index"]))
    return wanted


def codeforces_question(r: dict) -> str | None:
    if not r["description"]:
        return None
    question = r["description"]
    if r["input_format"]:
        question += "\n\nInput\n\n" + r["input_format"]
    if r["output_format"]:
        question += "\n\nOutput\n\n" + r["output_format"]
    if r["examples"]:
        question += "\n\nExamples"
        for example in r["examples"]:
            if example.get("input") is not None:
                question += "\n\nInput\n\n" + example["input"]
            if example.get("output") is not None:
                question += "\n\nOutput\n\n" + example["output"]
    if r["note"]:
        question += "\n\nNote\n\n" + r["note"]
    return question


def split_rows(sources: Path, dataset: str, split: str):
    """The rows of a split, in the order of the dataset."""
    if dataset == "apps":
        with open(sources / "codeparrot__apps" / f"{split}.jsonl") as f:
            for line in f:
                yield json.loads(line)["question"]
        return
    folder, column = {
        "taco": ("BAAI__TACO/ALL", "question"),
        "code_contests": ("deepmind__code_contests/data", "description"),
        "open-r1/codeforces": ("open-r1__codeforces/data", None),
    }[dataset]
    paths = sorted((sources / folder).glob(f"{split}-*.parquet"))
    assert paths, f"no files of {dataset} {split} under {sources / folder}"
    columns = (
        [column]
        if column
        else ["description", "input_format", "output_format", "examples", "note"]
    )
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=500, columns=columns):
            for r in batch.to_pylist():
                yield r[column] if column else codeforces_question(r)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ocr2", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    wanted = needed(args.ocr2, args.all)
    rows, missing = [], collections.Counter()
    for (dataset, split), indices in sorted(wanted.items()):
        found = 0
        for index, question in enumerate(
            split_rows(Path(args.sources), dataset, split)
        ):
            if index in indices and question:
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "index": str(index),
                        "question": question,
                    }
                )
                found += 1
        missing[(dataset, split)] = len(indices) - found
        print(
            f"{dataset} {split}: {found} of {len(indices)} questions found", flush=True
        )
    pq.write_table(pa.Table.from_pylist(rows), args.out)
    print(f"{len(rows)} questions written; missing {dict(missing)}")


if __name__ == "__main__":
    main()
