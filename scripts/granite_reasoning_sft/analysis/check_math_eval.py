# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""All-row check of a math dataset against the eval's prompt builder and grader (eval venv)."""
import collections
import glob
import re
import sys

import pyarrow.parquet as pq
from benchmarks.aime import is_correct, MATH_INSTRUCTION, normalize_integer

c = collections.Counter()
first = collections.Counter()
uu = set()
for f in sorted(glob.glob(sys.argv[1] + "/*.parquet")):
    for r in pq.read_table(f).to_pylist():
        c["rows"] += 1
        u, a = r["messages"]
        c["two_messages_user_assistant"] += [u["role"], a["role"]] == [
            "user",
            "assistant",
        ]
        c["prompt_equals_eval_builder"] += (
            u["content"] == f"{r['problem']}\n{MATH_INSTRUCTION}"
        )
        c["statement_stripped"] += r["problem"] == r["problem"].strip()
        c["grader_correct"] += is_correct(a["content"], r["expected_answer"])[0]
        c["reference_is_integer"] += normalize_integer(r["expected_answer"]) is not None
        c["one_boxed_in_answer"] += a["content"].count("\\boxed") == 1
        c["no_think_tag"] += (
            "<think>" not in a["content"] + a["reasoning_content"]
            and "</think>" not in a["content"] + a["reasoning_content"]
        )
        c["reasoning_nonempty"] += bool(a["reasoning_content"].strip())
        c["answer_in_prompt"] += bool(
            re.search(r"\\boxed|^\s*answer\s*[.:]", r["problem"], re.I | re.M)
        )
        c["le_32768_tokens"] += r["n_tokens"] <= 32768
        uu.add(r["uuid"])
print(sys.argv[1].split("/")[-1], dict(c), "unique uuids", len(uu))
