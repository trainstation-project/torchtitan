# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Leak audit of prepared SFT sets against the eval problems (read-only).

    python analysis/leak_audit.py math|code <out json> <dataset dir> [<dataset dir> ...]

Eval problems: AIME 2025/2026 (60) or LiveCodeBench v6 (131), loaded through the eval
harness. For every training and held-out row the user message is compared with every eval problem:

  * raw containment: share of the eval problem's word 4-grams (and 8-grams) found in the question;
  * distinctive containment: the same over the eval problem's 4-grams that are rare in the dataset
    (found in at most RARE_DF of its questions). Contest boilerplate ("where m and n are relatively
    prime positive integers") is frequent and drops out; a copied problem keeps a high value;
  * numbers: for an eval problem with at least 3 distinct numbers of 2+ digits, a question that
    contains all of them.

All message text (question, reasoning, answer) is also scanned for the eval's name
(AIME 2025 / 2026, LiveCodeBench).
"""
import collections
import glob
import json
import multiprocessing
import os
import re
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

RARE_DF = 20
CAND_MIN = 0.15  # raw 4-gram containment from which a pair is kept for the second pass

_word = re.compile(r"[a-z0-9]+")
_num = re.compile(r"\d{2,}")
MARK = {
    "math": re.compile(
        r"aime\W{0,3}(?:i{1,2}\W{0,3})?20(?:25|26)|20(?:25|26)\W{0,3}aime", re.I
    ),
    "code": re.compile(r"live\W?code\W?bench", re.I),
}


def words(t):
    return _word.findall(t.lower())


def grams(w, n):
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


eval_problems = paths.eval_problems


def init(kind):
    global KIND, EV, G4, G8, IDX, NUMS
    KIND = kind
    EV = eval_problems(kind)
    G4, G8, NUMS = {}, {}, {}
    IDX = collections.defaultdict(list)
    for k, t in EV.items():
        w = words(t)
        G4[k], G8[k] = grams(w, 4), grams(w, 8)
        for g in G4[k]:
            IDX[g].append(k)
        n = set(_num.findall(t))
        if len(n) >= 3:
            NUMS[k] = n


def scan(path):
    df = collections.Counter()
    cands, numhits, marks = [], [], []
    rows = 0
    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        for msgs in (
            pf.read_row_group(rg, columns=["messages"]).column("messages").to_pylist()
        ):
            rows += 1
            q = next((m["content"] for m in msgs if m["role"] == "user"), "") or ""
            w = words(q)
            hit = collections.defaultdict(set)
            for g in grams(w, 4):
                ks = IDX.get(g)
                if ks:
                    df[g] += 1
                    for k in ks:
                        hit[k].add(g)
            g8 = None
            for k, m in hit.items():
                c4 = len(m) / len(G4[k])
                if c4 >= CAND_MIN:
                    if g8 is None:
                        g8 = grams(w, 8)
                    c8 = len(G8[k] & g8) / max(1, len(G8[k]))
                    cands.append((k, c4, c8, sorted(m), q[:600]))
            if NUMS:
                qn = set(_num.findall(q))
                for k, n in NUMS.items():
                    if n <= qn:
                        numhits.append((k, sorted(n), q[:600]))
            text = " ".join(
                (m.get("content") or "") + " " + (m.get("reasoning_content") or "")
                for m in msgs
            )
            mm = MARK[KIND].search(text)
            if mm:
                marks.append(
                    (mm.group(0), text[max(0, mm.start() - 200) : mm.end() + 200])
                )
    return rows, df, cands, numhits, marks


def main():
    kind, out_path, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    init(kind)
    report = {}
    with multiprocessing.Pool(
        int(os.environ.get("AUDIT_PROCS", 40)), initializer=init, initargs=(kind,)
    ) as pool:
        for d in dirs:
            files = sorted(glob.glob(f"{d}/train-*.parquet")) + sorted(
                glob.glob(f"{d}/heldout*.parquet")
            )
            rows, df, cands, numhits, marks = 0, collections.Counter(), [], [], []
            for r, f, c, n, m in pool.imap_unordered(scan, files):
                rows += r
                df.update(f)
                cands += c
                numhits += n
                marks += m
            rare = {k: {g for g in G4[k] if df[g] <= RARE_DF} for k in G4}
            best = {}
            for k, c4, c8, m, q in cands:
                d4 = len(rare[k].intersection(m)) / max(1, len(rare[k]))
                cur = best.get(k)
                if cur is None or (d4, c4) > (cur["distinctive"], cur["raw4"]):
                    best[k] = {
                        "distinctive": round(d4, 3),
                        "raw4": round(c4, 3),
                        "raw8": round(c8, 3),
                        "question": q,
                    }
            top = sorted(best.items(), key=lambda kv: -kv[1]["distinctive"])[:5]
            name = os.path.basename(d.rstrip("/"))
            report[name] = {
                "rows": rows,
                "pairs_checked_in_detail": len(cands),
                "max_raw4": max((c[1] for c in cands), default=0.0),
                "max_raw8": max((c[2] for c in cands), default=0.0),
                "max_distinctive": top[0][1]["distinctive"] if top else 0.0,
                "problems_distinctive_ge_0.3": sorted(
                    k for k, v in best.items() if v["distinctive"] >= 0.3
                ),
                "top": [{"eval": k, "eval_text": EV[k][:600], **v} for k, v in top],
                "number_matches": [
                    {"eval": k, "numbers": n, "eval_text": EV[k][:400], "question": q}
                    for k, n, q in numhits
                ],
                "number_match_count": len(numhits),
                "name_mentions": len(marks),
                "name_mention_examples": marks[:8],
            }
            r = report[name]
            print(
                f"{name}: rows {rows}, max raw 4-gram {r['max_raw4']:.2f}, max raw 8-gram {r['max_raw8']:.2f}, "
                f"max distinctive {r['max_distinctive']:.2f}, number matches {len(numhits)}, "
                f"eval-name mentions {len(marks)}",
                flush=True,
            )
    json.dump(report, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
