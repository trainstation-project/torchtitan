# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Search the full text of a math set (question, reasoning, answer) for AIME 2025 / 2026 problems.

    python analysis/leak_fulltext_scan.py <dataset dir>

Every 7-word window of every AIME problem is looked up in every row. Prints, per problem, the
largest share of its windows found in one row, and the phrases behind the five highest.
"""
import collections
import glob
import multiprocessing
import os
import re
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

N = 7
phrases = {}


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def scan(path):
    hits, examples = collections.Counter(), {}
    for r in pq.read_table(path, columns=["messages", "uuid"]).to_pylist():
        w = norm(
            " ".join(
                m["content"] + " " + (m.get("reasoning_content") or "")
                for m in r["messages"]
            )
        ).split()
        seen = {
            p
            for p in (" ".join(w[i : i + N]) for i in range(len(w) - N + 1))
            if p in phrases
        }
        per = collections.Counter(k for p in seen for k in phrases[p])
        for k, n in per.items():
            if n > hits[k]:
                hits[k] = n
                examples[k] = (
                    r["uuid"],
                    sorted(p for p in seen if k in phrases[p])[:3],
                )
    return hits, examples


def main():
    problems = {k: norm(t) for k, t in paths.eval_problems("math").items()}
    for k, t in problems.items():
        w = t.split()
        for i in range(max(1, len(w) - N)):
            phrases.setdefault(" ".join(w[i : i + N]), set()).add(k)
    files = sorted(glob.glob(sys.argv[1] + "/*.parquet"))
    best, examples = collections.Counter(), {}
    with multiprocessing.Pool(
        len(files)
    ) as pool:  # fork: the workers inherit ``phrases``
        for hits, ex in pool.imap_unordered(scan, files):
            for k, n in hits.items():
                if n > best[k]:
                    best[k], examples[k] = n, ex[k]
    total = {k: max(1, len(t.split()) - N) for k, t in problems.items()}
    rows = sorted(
        ((best[k] / total[k], best[k], total[k], k) for k in problems), reverse=True
    )
    print(
        "largest share of a problem's 7-word windows found in one row:",
        [round(r[0], 2) for r in rows],
    )
    for _share, n, t, k in rows[:5]:
        print(k, f"{n}/{t}", examples.get(k))


if __name__ == "__main__":
    main()
