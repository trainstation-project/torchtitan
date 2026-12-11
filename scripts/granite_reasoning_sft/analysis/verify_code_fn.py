# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Function-style (starter code) rows of the competitive-programming data.

    <eval python> analysis/verify_code_fn.py
    -> analysis/code_verify_fn.parquet  (uuid, kind, fn_name, starter, status)

LiveCodeBench LeetCode problems give a starter code (class Solution with one
method) instead of asking for a stdin program. This script finds the rows whose
answer does not read stdin and maps to a BAAI/TACO problem, and for each:

  * fn_name: from the TACO tests, else the first method / function of the TACO
    starter code;
  * kind: "class" if the answer defines Solution.<fn_name>, "def" if it defines
    a module-level <fn_name> and the TACO starter is not a class, else "other";
  * starter: the signature lines of that function taken from the answer itself
    (with the "class Solution:" line for kind "class"), so the starter code in
    the prompt always agrees with the answer;
  * status: passed / failed:<kind> when TACO has call-based tests (codewars),
    untested otherwise (geeksforgeeks tests are free-form example text).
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

from verify_code import band_ok, FEATS, MAX_TESTS, source_index, SRC, TACO

OUT = paths.ANALYSIS + "/code_verify_fn.parquet"
INDENT = "    "


def signature(node, lines):
    """Source lines of a def from its first line up to its body."""
    sig = lines[node.lineno - 1 : node.body[0].lineno - 1]
    # Comments between the signature and the first statement belong to the body.
    while sig and (not sig[-1].strip() or sig[-1].lstrip().startswith("#")):
        sig.pop()
    return "\n".join(sig)


def analyse(code, fn_name, taco_starter):
    """(kind, starter) for an answer's code."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "other", ""
    lines = code.split("\n")
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == fn_name:
                    sig = signature(item, lines)
                    if not sig or item.body[0].lineno == item.lineno:
                        return "other", ""
                    return "class", f"class Solution:\n{sig}\n{INDENT * 2}"
    if "class Solution" in taco_starter:
        return "other", ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            sig = signature(node, lines)
            if not sig or node.body[0].lineno == node.lineno:
                return "other", ""
            return "def", f"{sig}\n{INDENT}"
    return "other", ""


def reference(io, fn_name, unwrap):
    """LiveCodeBench-style functional tests from TACO call-based tests, or None."""
    ins, outs = io.get("inputs"), io.get("outputs")
    if (
        not io.get("fn_name")
        or not isinstance(ins, list)
        or not isinstance(outs, list)
        or not ins
    ):
        return None
    pairs = [(i, o) for i, o in zip(ins, outs) if isinstance(i, list)]
    if not pairs:
        return None
    random.Random(0).shuffle(pairs)
    pairs = pairs[:MAX_TESTS]
    try:
        inputs = ["\n".join(json.dumps(a) for a in i) for i, _ in pairs]
        outputs = [
            json.dumps(o[0] if unwrap and isinstance(o, list) and len(o) == 1 else o)
            for _, o in pairs
        ]
    except (TypeError, ValueError):
        return None
    return {
        "testtype": "functional",
        "fn_name": fn_name,
        "inputs": inputs,
        "outputs": outputs,
    }


def main():
    d = pq.read_table(FEATS).to_pandas()
    bad_q = set(d[d.lcb_overlap >= 0.3].question_id)
    ok = (
        ~d.reads_stdin
        & d.compiles
        & (d.num_blocks == 1)
        & (d.max_line_repeat < 20)
        & (d.zratio_tail >= 0.2)
        & ~d.question_id.isin(bad_q)
        & (d.n_tokens <= 65536)
        & d.difficulty.map(band_ok)
        & d.dataset.str.contains("taco")
    )
    cand = d[ok]
    print(len(cand), "candidate rows", flush=True)

    files = {f: open(glob.glob(SRC + f)[0], "rb") for f in cand.file.unique()}
    rows, need = [], {}
    for r in cand.itertuples():
        fh = files[r.file]
        fh.seek(r.offset)
        row = json.loads(fh.read(r.length))
        key = source_index(row, "taco")
        rows.append((r.uuid, key, row["messages"][1]["content"]))
        need.setdefault(key[0], set()).add(key[1])

    taco = {}
    for split in need:
        base = 0
        for path in sorted(glob.glob(f"{TACO}{split}-*.parquet")):
            pf = pq.ParquetFile(path)
            n = pf.metadata.num_rows
            wanted = sorted(i - base for i in need[split] if base <= i < base + n)
            if wanted:
                part = (
                    pf.read(columns=["input_output", "starter_code"])
                    .take(wanted)
                    .to_pylist()
                )
                for i, entry in zip(wanted, part):
                    taco[(split, base + i)] = entry
            base += n
    print(len(taco), "TACO problems loaded", flush=True)

    def run(job):
        uuid, key, answer = job
        entry = taco[key]
        try:
            io = json.loads(entry["input_output"] or "{}")
        except ValueError:  # bad JSON, or an integer beyond the str-digit limit
            io = {}
        starter = entry["starter_code"] or ""
        fn_name = io.get("fn_name")
        if not fn_name:
            m = re.search(r"def\s+(\w+)\s*\(", starter)
            fn_name = m.group(1) if m else ""
        code = code_grader.extract_code(answer) or ""
        kind, own_starter = (
            analyse(code, fn_name, starter) if fn_name else ("other", "")
        )
        res = {
            "uuid": uuid,
            "kind": kind,
            "fn_name": fn_name or "",
            "starter": own_starter,
            "status": "untested",
        }
        if kind == "other":
            return res
        for unwrap in (True, False):
            ref = reference(io, fn_name, unwrap)
            if ref is None:
                break
            out = code_grader.grade_code(answer, ref)
            res["status"] = (
                "passed"
                if out["passed"]
                else f"failed:{out.get('error', 'wrong_answer')}"
            )
            if out["passed"] or out.get("error") != "wrong_answer":
                break
        return res

    lock = open(paths.SANDBOX_LOCK, "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    sandbox.build()
    out = []
    with ThreadPoolExecutor(160) as pool:
        for k, res in enumerate(pool.map(run, rows)):
            out.append(res)
            if k % 2000 == 1999:
                print(k + 1, "done", flush=True)
    lock.close()
    pq.write_table(pa.Table.from_pylist(out), OUT)
    counts = {}
    for r in out:
        counts[(r["kind"], r["status"])] = counts.get((r["kind"], r["status"]), 0) + 1
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(k, v)


if __name__ == "__main__":
    main()
