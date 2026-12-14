# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Length and finish statistics of an IF eval run, and the score with and without corrupted samples.

    python gen_stats.py RUN_DIR
"""
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = [
    json.loads(x)
    for x in (run / "generations.jsonl").read_text().splitlines()
    if x.strip()
]
rl, cl, fin, bad = [], [], {}, 0
for r in rows:
    for s in r["samples"]:
        rl.append(len(s.get("reasoning") or ""))
        cl.append(len(s.get("content") or ""))
        fin[s.get("finish_reason")] = fin.get(s.get("finish_reason"), 0) + 1
        bad += "</think>" in (s.get("content") or "")[:20]
rl.sort()
q = lambda p: rl[int(p * (len(rl) - 1))]
print(
    run.parent.parent.name,
    run.parent.name,
    "samples",
    len(rl),
    "reasoning chars mean",
    round(statistics.mean(rl)),
    "median",
    q(0.5),
    "p90",
    q(0.9),
    "p99",
    q(0.99),
    "| answer chars mean",
    round(statistics.mean(cl)),
    "| finish",
    fin,
    "| reasoning > 40k chars:",
    sum(x > 40000 for x in rl),
    "| stray close tag",
    bad,
)
