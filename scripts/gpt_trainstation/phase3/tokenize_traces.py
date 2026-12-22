# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenize agentic traces (one rollout per JSONL or parquet row) for Phase 3.2.

    python tokenize_traces.py --tokenizer <kimi-k3-d1-qwen4 folder> --tools <tools.json> --out <folder> \\
        <traces/*.jsonl.gz ...>

This is scripts/data/prepare_qwen4_sft.py (same rendering, same split by task prompt, same output) with a row
filter for the trainstation-project mini-swe-agent trace sets. ``--outcomes all`` (default) keeps every rollout,
solved or not. ``--outcomes solved`` keeps ``reward == 1.0`` and, where the row has one, ``oracle_reward == 1.0``
(the task's gold patch passes its verifier). Rows longer than ``--max-tokens`` are dropped either way.
``--drop-verifier-access`` also drops rollouts whose commands read or search for the verifier's files
(``verifier_access.py``).
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import multiprocessing
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data"))
import prepare_qwen4_sft as prep  # noqa: E402
from verifier_access import verifier_access  # noqa: E402


def select(records, counts, outcomes, drop_verifier_access=False):
    for r in records:
        if drop_verifier_access:
            hit = verifier_access(prep._to_conversation(r)[0])
            if hit:
                counts[f"skipped: verifier access ({hit})"] += 1
                continue
        r.pop(
            "tools", None
        )  # --tools is used for every row (some sets store the row's tools in another layout)
        if outcomes == "all":
            counts["solved" if r.get("reward") == 1.0 else "not solved"] += 1
            yield r
        elif r.get("reward") != 1.0:
            counts["skipped: not resolved"] += 1
        elif r.get("oracle_reward", 1.0) != 1.0:
            counts["skipped: the task failed its oracle check"] += 1
        else:
            yield r


def tokenize_file(args, path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    counts = collections.Counter()
    rows, row_counts = prep.tokenize_rows(
        select(
            prep._read_records(path),
            counts,
            args.outcomes,
            drop_verifier_access=args.drop_verifier_access,
        ),
        tokenizer,
        max_tokens=args.max_tokens,
        tools=json.loads(Path(args.tools).read_text()),
        reasoning_effort=args.reasoning_effort,
    )
    return rows, counts + row_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--outcomes", choices=("all", "solved"), default="all")
    parser.add_argument("--max-tokens", type=int, default=131072)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--eval-fraction", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=64)
    parser.add_argument(
        "--drop-verifier-access",
        action="store_true",
        help="drop rollouts whose commands read or search for the verifier's files (verifier_access.py)",
    )
    args = parser.parse_args()

    rows, counts = [], collections.Counter()
    with multiprocessing.Pool(args.num_workers) as pool:
        for path_rows, path_counts in pool.imap(
            functools.partial(tokenize_file, args), args.inputs
        ):
            rows += path_rows
            counts += path_counts
    sizes = prep.write_splits(rows, args.out, eval_fraction=args.eval_fraction)
    lengths = [len(r[0]) for r in rows]
    print(dict(counts))
    print(
        f"train {sizes['train']} rows, eval {sizes['eval']} rows; tokens {sum(lengths)}, "
        f"supervised {sum(sum(r[1]) for r in rows)}, max length {max(lengths, default=0)}"
    )


if __name__ == "__main__":
    main()
