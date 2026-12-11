# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Merge several prepared SFT datasets into one shuffled dataset.

    python mix_data.py <out dir> <data dir> [<data dir> ...]

Reads every train-*.parquet of the input directories, orders the rows by a
hash of the uuid (the trainer reads the shards in file order) and writes eight
shards. heldout.parquet takes the same number of rows from each input's
heldout file. Rows already carry their rendered messages and token counts.

MIX_MAX_PER_PROBLEM=N (default 0 = off) treats the inputs as one pool: rows
are grouped by normalized problem text, identical answers are dropped and the
N shortest traces of each problem are kept. Problems that are held out in any
input are removed from the train rows.

MIX_ANSWER_MAJORITY=1 (with MIX_MAX_PER_PROBLEM, math sets) compares the
expected_answer of all traces of a problem before the cap: traces that differ
from the most common answer are dropped, and a problem without a strict
majority is dropped whole. Sets without reference answers carry the trace's
own answer in that column, so this is a self-consistency vote for them and a
check against the reference where another input has one.
"""
import glob
import json
import os
import re
import sys
import zlib

import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["uuid", "problem", "expected_answer", "source", "messages", "n_tokens"]
NUM_SHARDS = 8
ROW_GROUP_SIZE = 500
HELDOUT_PER_INPUT = 400


MAX_PER_PROBLEM = int(os.environ.get("MIX_MAX_PER_PROBLEM", "0"))
ANSWER_MAJORITY = bool(os.environ.get("MIX_ANSWER_MAJORITY"))


def key(r):
    return zlib.crc32(r["uuid"].encode())


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def problem_key(r):
    """Normalized problem statement. Code rows: the question section of the eval prompt, because the
    'problem' column of some sources carries a source-specific prefix."""
    user = next(m["content"] for m in r["messages"] if m["role"] == "user")
    i, j = user.find("### Question:\n"), user.find("\n\n### Format:")
    if 0 <= i < j:
        return norm(user[i + len("### Question:\n") : j])
    return norm(r["problem"])


def answer_key(r):
    text = str(r["expected_answer"]).strip().replace(",", "")
    try:
        return str(int(text))
    except ValueError:
        return text


def dedup(train, heldout, stats):
    """Keep the MAX_PER_PROBLEM shortest distinct traces of every problem."""
    held = {problem_key(r) for r in heldout}
    groups = {}
    for r in train:
        groups.setdefault(problem_key(r), []).append(r)
    kept, in_heldout, same_answer = [], 0, 0
    vote = {
        "problems_without_majority": 0,
        "rows_of_those_problems": 0,
        "rows_minority_answer": 0,
    }
    for prob, rows in groups.items():
        if prob in held:
            in_heldout += len(rows)
            continue
        if ANSWER_MAJORITY:
            answers = {}
            for r in rows:
                answers[answer_key(r)] = answers.get(answer_key(r), 0) + 1
            top = max(answers, key=answers.get)
            if 2 * answers[top] <= len(rows):
                vote["problems_without_majority"] += 1
                vote["rows_of_those_problems"] += len(rows)
                continue
            vote["rows_minority_answer"] += len(rows) - answers[top]
            rows = [r for r in rows if answer_key(r) == top]
        seen, uniq = set(), []
        for r in sorted(rows, key=lambda x: (x["n_tokens"], x["uuid"])):
            last = r["messages"][-1]
            h = zlib.crc32(
                (
                    (last.get("reasoning_content") or "") + "\x00" + last["content"]
                ).encode()
            )
            if h in seen:
                same_answer += 1
                continue
            seen.add(h)
            uniq.append(r)
        kept += uniq[:MAX_PER_PROBLEM]
    stats["dedup"] = {
        "max_per_problem": MAX_PER_PROBLEM,
        "rows_in": len(train),
        "problems": len(groups),
        "dropped_heldout_problem": in_heldout,
        "dropped_same_answer": same_answer,
        "rows_out": len(kept),
    }
    if ANSWER_MAJORITY:
        stats["dedup"]["answer_majority"] = vote
    return kept


def main():
    out, inputs = sys.argv[1], sys.argv[2:]
    train, heldout, all_held, stats = [], [], [], {"inputs": {}}
    for d in inputs:
        name = os.path.basename(d.rstrip("/"))
        rows = []
        for f in sorted(glob.glob(f"{d}/train-*.parquet")):
            rows += pq.read_table(f, columns=COLS).to_pylist()
        for r in rows:
            r["uuid"] = f"{name}:{r['uuid']}"
            r["expected_answer"] = str(r["expected_answer"])
        held = pq.read_table(f"{d}/heldout.parquet", columns=COLS).to_pylist()
        for r in held:
            r["uuid"] = f"{name}:{r['uuid']}"
            r["expected_answer"] = str(r["expected_answer"])
        all_held += held
        held = sorted(held, key=key)[:HELDOUT_PER_INPUT]
        stats["inputs"][name] = {
            "rows": len(rows),
            "tokens": sum(r["n_tokens"] for r in rows),
            "heldout_rows": len(held),
        }
        train += rows
        heldout += held
    if MAX_PER_PROBLEM:
        train = dedup(train, all_held, stats)
        for name, st in stats["inputs"].items():
            mine = [r for r in train if r["uuid"].startswith(name + ":")]
            st["rows_kept"] = len(mine)
            st["tokens_kept"] = sum(r["n_tokens"] for r in mine)
    train.sort(key=key)
    heldout.sort(key=key)
    stats["train"] = {"rows": len(train), "tokens": sum(r["n_tokens"] for r in train)}
    stats["heldout"] = {
        "rows": len(heldout),
        "tokens": sum(r["n_tokens"] for r in heldout),
    }
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(f"{out}/*.parquet"):
        os.remove(old)
    per = -(-len(train) // NUM_SHARDS)
    for i in range(NUM_SHARDS):
        pq.write_table(
            pa.Table.from_pylist(train[i * per : (i + 1) * per]),
            f"{out}/train-{i:05d}.parquet",
            row_group_size=ROW_GROUP_SIZE,
        )
    pq.write_table(
        pa.Table.from_pylist(heldout),
        f"{out}/heldout.parquet",
        row_group_size=ROW_GROUP_SIZE,
    )
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
