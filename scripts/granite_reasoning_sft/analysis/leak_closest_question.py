# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Paraphrase-robust check of a math set against AIME 2025 / 2026 (read-only).

    python analysis/leak_closest_question.py <dataset dir>

For every AIME problem: the training question with the highest idf-weighted word overlap (word
order is ignored, so a reworded copy still scores high), and whether one of that question's final
answers equals the AIME answer. Prints the overlap of all 60 problems and the closest pairs to read.
"""
import collections
import glob
import math
import os
import re
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

word = re.compile(r"[a-z]{3,}|\d+")


def main():
    data = sys.argv[1]
    problems = paths.eval_problems("math")
    from eval.benchmark import BENCHMARKS  # made importable by paths.eval_problems

    answers = {
        f"{b}/{p.problem_id}": str(int(p.reference))
        for b in ("aime25", "aime26")
        for p in BENCHMARKS[b].load()
    }
    questions = {}
    for f in sorted(glob.glob(data + "/*.parquet")):
        for r in pq.read_table(f, columns=["messages"]).to_pylist():
            m = r["messages"]
            box = re.findall(r"\\boxed\{([^{}]*)\}", m[-1]["content"])
            questions.setdefault(
                m[0]["content"].replace(paths.MATH_SUFFIX, ""), set()
            ).add(box[-1].strip() if box else None)
    toks = {q: set(word.findall(q.lower())) for q in questions}
    df = collections.Counter(w for s in toks.values() for w in s)
    out = []
    for k, text in problems.items():
        es = set(word.findall(text.lower()))
        w = {x: math.log(len(toks) / (1 + df.get(x, 0))) for x in es}
        total = sum(w.values())
        score, q = max(
            ((sum(w[x] for x in es & s) / total, q) for q, s in toks.items()),
            key=lambda z: z[0],
        )
        same = answers[k] in {(b or "").lstrip("0") or "0" for b in questions[q]}
        out.append(
            (score, k, answers[k], same, text, q, sorted(str(b) for b in questions[q]))
        )
    out.sort(reverse=True)
    print("training questions:", len(questions))
    print("overlap with the closest training question:", [round(o[0], 2) for o in out])
    print(
        "closest question has the same answer:",
        [(o[1], round(o[0], 2)) for o in out if o[3]],
    )
    for o in out[:6]:
        print(
            f"\n### {o[1]} overlap {o[0]:.2f}, AIME answer {o[2]}, train answers {o[6]}\nEVAL : {o[4][:330]!r}\nTRAIN: {o[5][:330]!r}"  # noqa: B950
        )


if __name__ == "__main__":
    main()
