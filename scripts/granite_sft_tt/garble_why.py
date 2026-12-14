# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Why samples fail the garble gate: which check fires, on which field, with examples.

    python garble_why.py RUN_DIR [N_EXAMPLES]
"""
import collections
import json
import re
import sys
from pathlib import Path

SIG = re.compile(
    r"(?:'s){2,}|,'s|\bhave have\b|\balso also\b|had\.,|\.,'s|'s\.,|\bcan have have\b|\bdon't\."
)


def why(text):
    out = []
    if len(SIG.findall(text[:1500])) >= 3:
        out.append("salad")
    if "</think>" in text[:20]:
        out.append("think_close_at_start")
    if "<|" in text[:20]:
        out.append("special_token_at_start")
    return out


run = Path(sys.argv[1])
n_ex = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rows = [
    json.loads(x)
    for x in (run / "generations.jsonl").read_text().splitlines()
    if x.strip()
]
counts = collections.Counter()
fin = collections.Counter()
empty_reasoning = 0
total = 0
examples = collections.defaultdict(list)
for r in rows:
    for s in r["samples"]:
        total += 1
        if not (s.get("reasoning") or "").strip():
            empty_reasoning += 1
        for field in ("reasoning", "content"):
            for w in why(s.get(field) or ""):
                key = f"{field}:{w}"
                counts[key] += 1
                fin[(key, s.get("finish_reason"))] += 1
                if len(examples[key]) < n_ex:
                    examples[key].append(
                        (
                            r["id"],
                            (s.get(field) or "")[:260].replace("\n", "\\n"),
                            len(s.get("reasoning") or ""),
                            len(s.get("content") or ""),
                        )
                    )
print(run.name, "samples", total, "empty reasoning", empty_reasoning)
for k, v in counts.most_common():
    print(f"  {k}: {v}   finish {[(f, c) for (kk, f), c in fin.items() if kk == k]}")
    for ex in examples[k]:
        print(f"     {ex[0]} reasoning_len={ex[2]} content_len={ex[3]} :: {ex[1]}")
