# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Execution check for the candidates of prepare_more_code.py (run in the eval venv).

    <eval python> verify_more_code.py <name>
    -> data_raw/code_<name>/verify.parquet  (uuid, status, starter, num_passed, num_tests)

Every stdin program is run in the eval sandbox (the LiveCodeBench grader, same checker and time
limit) on the tests stored with the candidate or, for rows that name a BAAI/TACO problem, on up to
12 of that problem's tests. status: passed, failed:<kind>, no_tests. Candidates of style "class"
(TACO starter-code problems, which TACO cannot test) get status class_untested and the starter
code taken from the answer itself when it defines the method the problem asks for, else
failed:not_the_asked_method.

The sandbox lock is shared with the LiveCodeBench eval: this script waits for a running eval to
finish scoring and an eval waits for this script.
"""
import fcntl
import glob
import json
import os
import re
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
import paths  # noqa: E402

paths.use_eval()
from benchmarks import livecodebench as code_grader  # noqa: E402
from eval import sandbox  # noqa: E402
from verify_code_fn import analyse  # noqa: E402

RAW = paths.RAW
TACO = paths.HUB + "/datasets--BAAI--TACO/snapshots/*/ALL/"
MAX_TESTS = 12
MAX_TEST_CHARS = 2_000_000


def load_taco(keys):
    """{test_key: (input_output json, starter_code)} for the TACO problems named by keys."""
    need = {}
    for k in keys:
        _, split, index = k.split("/")
        need.setdefault(split, set()).add(int(index))
    out = {}
    for split, wanted_all in need.items():
        base = 0
        for path in sorted(glob.glob(f"{TACO}{split}-*.parquet")):
            pf = pq.ParquetFile(path)
            n = pf.metadata.num_rows
            wanted = sorted(i - base for i in wanted_all if base <= i < base + n)
            if wanted:
                part = (
                    pf.read(columns=["input_output", "starter_code"])
                    .take(wanted)
                    .to_pylist()
                )
                for i, r in zip(wanted, part):
                    out[f"taco/{split}/{base + i}"] = (
                        r["input_output"],
                        r["starter_code"] or "",
                    )
            base += n
    return out


def stdin_reference(raw):
    try:
        io = json.loads(raw) if raw else None
    except ValueError:
        return None
    if not io or io.get("fn_name") or not io.get("inputs"):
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
    pairs = sorted(pairs, key=lambda p: zlib.crc32((p[0] + "\0" + p[1]).encode()))[
        :MAX_TESTS
    ]
    return {
        "testtype": "stdin",
        "fn_name": None,
        "inputs": [p[0] for p in pairs],
        "outputs": [p[1] for p in pairs],
    }


def main():
    name = sys.argv[1]
    cols = ["uuid", "messages", "tests", "test_key", "style"]
    have = pq.ParquetFile(f"{RAW}/code_{name}/candidates.parquet").schema_arrow.names
    cols += [c for c in ("upstream", "starter") if c in have]
    cand = pq.read_table(
        f"{RAW}/code_{name}/candidates.parquet", columns=cols
    ).to_pylist()
    taco = load_taco({r["test_key"] for r in cand if r["test_key"]})
    print(len(cand), "candidates,", len(taco), "TACO problems loaded", flush=True)

    def run(r):
        answer = r["messages"][-1]["content"]
        res = {
            "uuid": r["uuid"],
            "status": "no_tests",
            "starter": "",
            "num_passed": 0,
            "num_tests": 0,
        }
        if r["style"] == "class" and r.get("starter"):
            # The dataset gives the starter code and reports that the answer passed its tests.
            res["status"], res["starter"] = "class_untested", r["starter"]
            return res
        if r["style"] == "class":
            raw, taco_starter = taco.get(r["test_key"], ("", ""))
            fn_name = ""
            try:
                fn_name = (json.loads(raw) or {}).get("fn_name") or ""
            except (ValueError, AttributeError):
                pass
            if not fn_name:
                m = re.search(r"def\s+(\w+)\s*\(", taco_starter)
                fn_name = m.group(1) if m else ""
            kind, starter = (
                analyse(code_grader.extract_code(answer), fn_name, taco_starter)
                if fn_name
                else ("other", "")
            )
            res["status"] = (
                "class_untested" if kind == "class" else "failed:not_the_asked_method"
            )
            res["starter"] = starter if kind == "class" else ""
            return res
        ref = stdin_reference(r["tests"] or taco.get(r["test_key"], ("", ""))[0])
        if ref is None:
            if r.get("upstream"):
                res["status"] = "upstream_passed"
            return res
        g = code_grader.grade_code(answer, ref)
        res["status"] = (
            "passed" if g["passed"] else f"failed:{g.get('error', 'wrong_answer')}"
        )
        res["num_passed"], res["num_tests"] = g.get("num_passed", 0), len(ref["inputs"])
        return res

    lock = open(paths.SANDBOX_LOCK, "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    sandbox.build()
    out = []
    with ThreadPoolExecutor(160) as pool:
        for k, res in enumerate(pool.map(run, cand)):
            out.append(res)
            if k % 5000 == 4999:
                print(k + 1, "done", flush=True)
    lock.close()
    pq.write_table(pa.Table.from_pylist(out), f"{RAW}/code_{name}/verify.parquet")
    counts = {}
    for r in out:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1]))))


if __name__ == "__main__":
    main()
