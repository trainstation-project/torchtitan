# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LiveCodeBench-focused subset of Nemotron-SFT-Competitive-Programming-v2 (python).

    python select_code_lcb.py [max_per_question]
    ->  data_code_lcb/train-000NN.parquet, heldout.parquet, stats.json

Inputs: analysis/code_features.parquet (code_features.py) and
analysis/code_verify.parquet (verify_code.py). A row is kept if

  * the answer is a single python block that reads stdin and passed the TACO
    (or, failing that, CodeContests) tests of its problem in the eval sandbox
    (LiveCodeBench stdin format), or
  * the answer is function-style (verify_code_fn.py) and either passed the
    call-based TACO tests (codewars, plain "def" starter) or defines
    class Solution with the method its problem asks for (geeksforgeeks and
    leetcode; TACO has no runnable tests for these, so they are NOT
    execution-verified). These rows get the LiveCodeBench starter-code prompt,
    which 49 of the 131 lcb_v6 problems use;
  * the problem is not a LiveCodeBench problem (8-gram overlap below 0.3);
  * difficulty is at most Codeforces 2000 / TACO HARD, and the row has at most
    65536 tokens (harder and longer rows are beyond LiveCodeBench and cost 3-5x
    more per token);
  * the trace does not loop.

Per problem the shortest MAX_PER_QUESTION passing solutions are kept. Rows are
re-rendered with the LiveCodeBench chat prompt (system + user) that the eval
uses. One percent of the problems (by hash) go to heldout.parquet.
"""
import glob
import json
import os
import re
import sys
import zlib

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
import paths  # noqa: E402
from code_features import lcb_messages, NEMO_HEADER  # noqa: E402


def band_ok(difficulty: str) -> bool:
    """At most Codeforces 2000 / TACO HARD (same rule as verify_code.py)."""
    if re.fullmatch(r"\d+", difficulty):
        return int(difficulty) <= 2000
    return difficulty != "VERY_HARD"


FEATS = paths.ANALYSIS + "/code_features.parquet"
VERIFY = paths.ANALYSIS + "/code_verify.parquet"
VERIFY_FN = paths.ANALYSIS + "/code_verify_fn.parquet"
SRC = (
    paths.HUB
    + "/datasets--nvidia--Nemotron-SFT-Competitive-Programming-v2/snapshots/*/data/"
)
OUT = paths.WORK + "/data_code_lcb"
MAX_TOKENS = 65536
HELDOUT_MOD = 100
HELDOUT_MAX_TOKENS = 32768
NUM_SHARDS = 8
ROW_GROUP_SIZE = 500


def main():
    max_per_question = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    d = pq.read_table(FEATS).to_pandas()
    v = pq.read_table(VERIFY).to_pandas()
    cc = VERIFY.replace(".parquet", "_cc.parquet")  # second pass on CodeContests tests
    if os.path.exists(cc):
        extra = pq.read_table(cc).to_pandas()
        extra = extra[extra.status != "no_tests"]
        v = pd.concat([v[~v.uuid.isin(set(extra.uuid))], extra])
    v = v.set_index("uuid")
    d = d.join(v[["status"]], on="uuid")
    fn = pq.read_table(VERIFY_FN).to_pandas().set_index("uuid")
    d = d.join(
        fn[["kind", "starter", "status"]].rename(columns={"status": "fn_status"}),
        on="uuid",
    )
    d["starter"] = d.starter.fillna("")
    bad_q = set(d[d.lcb_overlap >= 0.3].question_id)
    stats = {"rows": len(d), "lcb_problems_removed": len(bad_q)}
    common = (
        d.compiles
        & (d.num_blocks == 1)
        & (d.max_line_repeat < 20)
        & (d.zratio_tail >= 0.2)
        & ~d.question_id.isin(bad_q)
        & (d.n_tokens <= MAX_TOKENS)
        & d.difficulty.map(band_ok)
    )
    ok = common & d.reads_stdin
    stats["candidates"] = int(ok.sum())
    stats["verification"] = d[ok].status.fillna("not_run").value_counts().to_dict()
    fn_ok = (
        common
        & ~d.reads_stdin
        & (
            (d.kind.isin(["def", "class"]) & (d.fn_status == "passed"))
            | ((d.kind == "class") & (d.fn_status == "untested"))
        )
    )
    stats["function_style"] = {
        "/".join(k): int(v)
        for k, v in d[common & ~d.reads_stdin & d.kind.notna()]
        .groupby(["kind", "fn_status"])
        .size()
        .items()
    }
    d = d[(ok & (d.status == "passed")) | fn_ok].sort_values(
        ["question_id", "n_tokens", "uuid"]
    )
    d = d[d.groupby("question_id").cumcount() < max_per_question]
    held = d.question_id.map(lambda q: zlib.crc32(q.encode()) % HELDOUT_MOD == 0)
    train, heldout = d[~held], d[held & (d.n_tokens <= HELDOUT_MAX_TOKENS)]
    for name, x in (("train", train), ("heldout", heldout)):
        stats[name] = {
            "rows": len(x),
            "problems": int(x.question_id.nunique()),
            "tokens": int(x.n_tokens.sum()),
        }
    edges = [0, 8192, 32768, 65536]
    stats["train_by_length"] = {
        f"{lo}-{hi}": {
            "rows": int(((train.n_tokens > lo) & (train.n_tokens <= hi)).sum()),
            "tokens": int(
                train.n_tokens[(train.n_tokens > lo) & (train.n_tokens <= hi)].sum()
            ),
        }
        for lo, hi in zip(edges, edges[1:])
    }
    stats["train_function_style"] = {
        k: {
            "rows": len(x),
            "problems": int(x.question_id.nunique()),
            "tokens": int(x.n_tokens.sum()),
        }
        for k, x in train[train.starter != ""].groupby("kind")
    }
    stats["train_by_source"] = {
        s: {"rows": len(x), "tokens": int(x.n_tokens.sum())}
        for s, x in train.groupby("source")
    }

    files = {f: open(glob.glob(SRC + f)[0], "rb") for f in d.file.unique()}

    def rows(x):
        out = []
        for r in x.itertuples():
            fh = files[r.file]
            fh.seek(r.offset)
            row = json.loads(fh.read(r.length))
            user, asst = row["messages"]
            question = user["content"][len(NEMO_HEADER) :]
            out.append(
                {
                    "uuid": r.uuid,
                    "problem": question,
                    "expected_answer": "",
                    "source": r.source,
                    "messages": lcb_messages(
                        question,
                        asst.get("reasoning_content") or "",
                        asst["content"],
                        r.starter,
                    ),
                    "n_tokens": int(r.n_tokens),
                }
            )
        return out

    os.makedirs(OUT, exist_ok=True)
    for old in glob.glob(f"{OUT}/*.parquet"):
        os.remove(old)
    train = train.sample(frac=1, random_state=0)  # mix sources across shards
    per = -(-len(train) // NUM_SHARDS)
    for i in range(NUM_SHARDS):
        part = train.iloc[i * per : (i + 1) * per]
        if len(part):
            pq.write_table(
                pa.Table.from_pylist(rows(part)),
                f"{OUT}/train-{i:05d}.parquet",
                row_group_size=ROW_GROUP_SIZE,
            )
    pq.write_table(
        pa.Table.from_pylist(rows(heldout)),
        f"{OUT}/heldout.parquet",
        row_group_size=ROW_GROUP_SIZE,
    )
    with open(f"{OUT}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
