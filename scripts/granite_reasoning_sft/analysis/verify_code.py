# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run the solutions of the competitive-programming rows against TACO tests.

    <eval python> analysis/verify_code.py [limit]
    -> analysis/code_verify.parquet  (uuid, status, num_passed, num_tests)

Rows name their source problem as (dataset, split, index). For rows that map
to BAAI/TACO, the solution is run in the eval sandbox (same checker as the
LiveCodeBench grader) on up to MAX_TESTS of the stored tests. status is one of
passed, failed:<kind>, no_tests (no TACO entry, call-based, or empty tests).
"""
import ast
import fcntl
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

paths.use_eval()
from benchmarks import livecodebench as code_grader  # noqa: E402
from eval import sandbox  # noqa: E402

FEATS = paths.ANALYSIS + "/code_features.parquet"
OUT = paths.ANALYSIS + "/code_verify.parquet"
SRC = (
    paths.HUB
    + "/datasets--nvidia--Nemotron-SFT-Competitive-Programming-v2/snapshots/*/data/"
)
TACO = paths.HUB + "/datasets--BAAI--TACO/snapshots/*/ALL/"
CODE_CONTESTS = paths.HUB + "/datasets--deepmind--code_contests/snapshots/*/data/"
# "taco" (default) or "code_contests" (argv[1] == "cc": rows TACO could not test,
# written to code_verify_cc.parquet).
DATASET = "code_contests" if sys.argv[1:2] == ["cc"] else "taco"
MAX_TESTS = 12
MAX_TEST_CHARS = 2_000_000
TOO_HARD = {"VERY_HARD"}


def band_ok(difficulty: str) -> bool:
    if re.fullmatch(r"\d+", difficulty):
        return int(difficulty) <= 2000
    return difficulty not in TOO_HARD


def candidates(limit):
    d = pq.read_table(FEATS).to_pandas()
    bad_q = set(d[d.lcb_overlap >= 0.3].question_id)
    ok = (
        d.reads_stdin
        & d.compiles
        & (d.num_blocks == 1)
        & (d.max_line_repeat < 20)
        & (d.zratio_tail >= 0.2)
        & ~d.question_id.isin(bad_q)
        & (d.n_tokens <= 65536)
        & d.difficulty.map(band_ok)
        & d.dataset.str.contains(DATASET)
    )
    d = d[ok]
    if DATASET != "taco":
        # Second pass: only rows the TACO pass could not test.
        done = pq.read_table(OUT).to_pandas()
        tested = set(done[done.status != "no_tests"].uuid)
        d = d[~d.uuid.isin(tested)]
    if limit:
        d = d.sample(limit, random_state=0)
    return d


def source_index(row, wanted="taco"):
    """(split, index) of the entry of dataset ``wanted`` named by a row, or None."""
    ds, split, index = row["dataset"], row["split"], row["index"]
    if isinstance(ds, str):
        ds, split, index = [ds], [split], [index]
    elif isinstance(index, str):
        index = ast.literal_eval(index)
    for name, sp, ix in zip(ds, split, index):
        if name == wanted:
            return sp, int(ix)
    return None


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "cc" else 0
    cand = candidates(limit)
    print(len(cand), "candidate rows", flush=True)

    files = {f: open(glob.glob(SRC + f)[0], "rb") for f in cand.file.unique()}
    jobs = []
    need = {}
    for r in cand.itertuples():
        fh = files[r.file]
        fh.seek(r.offset)
        row = json.loads(fh.read(r.length))
        key = source_index(row, DATASET)
        jobs.append((r.uuid, key, row["messages"][1]["content"]))
        if key:
            need.setdefault(key[0], set()).add(key[1])

    tests = {}
    cc_cols = ["public_tests", "private_tests", "generated_tests"]
    for split in need:
        base = 0
        root = TACO if DATASET == "taco" else CODE_CONTESTS
        for path in sorted(glob.glob(f"{root}{split}-*.parquet")):
            pf = pq.ParquetFile(path)
            n = pf.metadata.num_rows
            wanted = sorted(i - base for i in need[split] if base <= i < base + n)
            if wanted and DATASET == "taco":
                col = (
                    pf.read(columns=["input_output"])["input_output"]
                    .take(wanted)
                    .to_pylist()
                )
                for i, io in zip(wanted, col):
                    tests[(split, base + i)] = io
            elif wanted:
                for i, r in zip(
                    wanted, pf.read(columns=cc_cols).take(wanted).to_pylist()
                ):
                    ins = sum((r[c]["input"] for c in cc_cols), [])
                    outs = sum((r[c]["output"] for c in cc_cols), [])
                    tests[(split, base + i)] = json.dumps(
                        {"inputs": ins, "outputs": outs}
                    )
            base += n
    print(len(tests), DATASET, "problems loaded", flush=True)

    def reference(key):
        raw = tests.get(key)
        if not raw:
            return None
        try:
            io = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if io.get("fn_name") or not io.get("inputs"):
            return None
        pairs = [
            (i, o)
            for i, o in zip(io["inputs"], io["outputs"])
            if isinstance(i, str)
            and isinstance(o, str)
            and len(i) + len(o) <= MAX_TEST_CHARS
        ]
        if not pairs:
            return None
        random.Random(0).shuffle(pairs)
        pairs = pairs[:MAX_TESTS]
        return {
            "testtype": "stdin",
            "fn_name": None,
            "inputs": [p[0] for p in pairs],
            "outputs": [p[1] for p in pairs],
        }

    def run(job):
        uuid, key, answer = job
        ref = reference(key) if key else None
        if ref is None:
            return {"uuid": uuid, "status": "no_tests", "num_passed": 0, "num_tests": 0}
        res = code_grader.grade_code(answer, ref)
        status = (
            "passed" if res["passed"] else f"failed:{res.get('error', 'wrong_answer')}"
        )
        return {
            "uuid": uuid,
            "status": status,
            "num_passed": res.get("num_passed", 0),
            "num_tests": len(ref["inputs"]),
        }

    lock = open(paths.SANDBOX_LOCK, "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    sandbox.build()
    out = []
    with ThreadPoolExecutor(160) as pool:
        for k, res in enumerate(pool.map(run, jobs)):
            out.append(res)
            if k % 2000 == 1999:
                print(k + 1, "done", flush=True)
    lock.close()
    dest = OUT if DATASET == "taco" else OUT.replace(".parquet", "_cc.parquet")
    pq.write_table(
        pa.Table.from_pylist(out),
        dest if not limit else dest.replace(".parquet", f".sample{limit}.parquet"),
    )
    counts = {}
    for r in out:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1])), indent=1))


if __name__ == "__main__":
    main()
