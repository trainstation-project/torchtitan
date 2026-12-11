# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read-only scan of prepared SFT sets with the leakage / identity / repetition rules of
ifm-ai/process_entry (K2 Horizon data gate), adapted to the Granite template.

    python -I leak_scan.py [--drop] <process_entry repo dir> <dataset dir>...

With --drop the flagged rows are removed from train-*.parquet and heldout.parquet (all families except
"echo", which the cleaning scripts handle per domain) and stats.json gets the new row and token counts.
"""
import collections
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq

DROP = "--drop" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--drop"]
REPO = ARGS[0]
sys.path.append(REPO)
import identity_check  # noqa: E402  (regex only)
import repetition_check  # noqa: E402

OWN = [
    t["content"]
    for t in json.load(
        open(
            os.path.join(
                os.environ.get("SFT_WORK")
                or os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"
                ),
                "assets",
                "granite-4.1-3b-base",
                "tokenizer.json",
            )
        )
    )["added_tokens"]
]
OTHER = [
    "<|begin_of_text|>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<thinking>",
    "</thinking>",
    "<tool_calls>",
    "</tool_calls>",
    "<|begin_of_thought|>",
    "<|end_of_thought|>",
    "<|begin_of_solution|>",
    "<|end_of_solution|>",
    "<｜DSML｜",
    "</｜DSML｜",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁outputs▁begin｜>",
    "<|end_of_msg|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<answer>",
    "</answer>",
    "assistantanalysis",
    "assistantfinal",
    "assistantcommentary",
    "to=functions",
]
WS = r"[ \t]*"
SHAPES = [
    (
        "think_tag_spaced",
        re.compile(r"<" + WS + r"/?" + WS + r"think(?:ing)?" + WS + r">"),
    ),
    (
        "antml",
        re.compile(r"antml" + WS + r":" + WS + r"(?:invoke|parameter|function_calls)"),
    ),
    ("function_calls_tag", re.compile(r"<" + WS + r"/?" + WS + r"function_calls\b")),
]
ECHO = re.compile(
    r"\(and only answer\)|only answer inside|Solve the following math problem|put the answer inside|"
    r"output the final answer within|<answer>|</answer>|the user (?:says|said|asks|asked|wants|instruct)|"
    r"the instruction (?:says|said|is)|as an AI|the system prompt|Your task is to solve a given problem|"
    r"You will be given a problem|Return your final response|Please use python programming language only|"
    r"You must use ```python|final solution code block",
    re.I,
)


def scan(task):
    path, rg = task
    c = collections.Counter()
    ex = {}

    def hit(key, snippet):
        c[key] += 1
        ex.setdefault(key, snippet[:160].replace("\n", " "))

    rows = pq.ParquetFile(path).read_row_group(rg, columns=["messages"]).to_pylist()
    bad = []
    for idx, r in enumerate(rows):
        c["rows"] += 1
        flags = set()
        conv = []
        for m in r["messages"]:
            role = m["role"]
            fields = {
                "content": m.get("content") or "",
                "think": m.get("reasoning_content") or "",
            }
            conv.append({"role": role, **{k: v for k, v in fields.items() if v}})
            for fname, v in fields.items():
                for t in OWN:
                    if t in v:
                        i = v.index(t)
                        flags.add(f"own_token[{role}.{fname}] {t}")
                        ex.setdefault(
                            f"own_token[{role}.{fname}] {t}",
                            v[max(0, i - 60) : i + 80].replace("\n", " "),
                        )
                if role != "assistant":
                    continue
                for t in OTHER:
                    if t in v:
                        i = v.index(t)
                        flags.add(f"other_template[{fname}] {t}")
                        ex.setdefault(
                            f"other_template[{fname}] {t}",
                            v[max(0, i - 60) : i + 80].replace("\n", " "),
                        )
                for name, rx in SHAPES:
                    mm = rx.search(v)
                    if mm and mm.group(0) not in OWN:
                        flags.add(f"shape[{fname}] {name}")
                        ex.setdefault(
                            f"shape[{fname}] {name}",
                            v[max(0, mm.start() - 60) : mm.end() + 60].replace(
                                "\n", " "
                            ),
                        )
                mm = ECHO.search(v)
                if mm:
                    flags.add(f"echo[{fname}]")
                    ex.setdefault(
                        f"echo[{fname}]",
                        v[max(0, mm.start() - 60) : mm.end() + 80].replace("\n", " "),
                    )
                for rule, snip in identity_check.find_self_id(v):
                    flags.add(f"identity[{fname}] {rule}")
                    ex.setdefault(f"identity[{fname}] {rule}", str(snip))
        for name, value, thr in repetition_check.scan_repetition(conv, "think"):
            flags.add(f"repetition {name}")
            ex.setdefault(f"repetition {name}", f"value {value} threshold {thr}")
        for f in flags:
            c[f] += 1
        if flags:
            c["rows_flagged"] += 1
        if any(not f.startswith("echo") for f in flags):
            bad.append(idx)
        for fam in {f.split("[")[0].split(" ")[0] for f in flags}:
            c["ROWS " + fam] += 1
    return c, ex, path, rg, bad


def rewrite(path, bad_by_rg):
    """Drop rows (row group, index) from one parquet file; returns (rows, tokens) left."""
    import pyarrow as pa

    pf = pq.ParquetFile(path)
    parts = []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g)
        drop = set(bad_by_rg.get(g, ()))
        if drop:
            t = t.take([i for i in range(t.num_rows) if i not in drop])
        parts.append(t)
    table = pa.concat_tables(parts)
    if bad_by_rg:
        pq.write_table(table, path + ".tmp", row_group_size=500)
        import os

        os.replace(path + ".tmp", path)
    return table.num_rows, sum(table.column("n_tokens").to_pylist())


if __name__ == "__main__":
    for d in ARGS[1:]:
        tasks = []
        for f in sorted(glob.glob(d.rstrip("/") + "/train-*.parquet")) + glob.glob(
            d.rstrip("/") + "/heldout.parquet"
        ):
            tasks += [(f, i) for i in range(pq.ParquetFile(f).metadata.num_row_groups)]
        total, examples, bad_rows = collections.Counter(), {}, {}
        with ProcessPoolExecutor(96) as ex:
            for c, e, path, rg, bad in ex.map(scan, tasks, chunksize=2):
                if bad:
                    bad_rows.setdefault(path, {})[rg] = bad
                total.update(c)
                for k, v in e.items():
                    examples.setdefault(k, v)
        if DROP:
            agg = {"train": [0, 0], "heldout": [0, 0]}
            for f in sorted({t[0] for t in tasks}):
                rows_left, tokens_left = rewrite(f, bad_rows.get(f, {}))
                a = agg["heldout" if f.endswith("heldout.parquet") else "train"]
                a[0] += rows_left
                a[1] += tokens_left
            sp = d.rstrip("/") + "/stats.json"
            st = json.load(open(sp))
            for k, (rows_left, tokens_left) in agg.items():
                st.setdefault(k, {}).update(rows=rows_left, tokens=tokens_left)
            st["leak_gate_dropped"] = st.get("leak_gate_dropped", 0) + sum(
                len(v) for b in bad_rows.values() for v in b.values()
            )
            json.dump(st, open(sp, "w"), indent=2)
            print(
                f"dropped {sum(len(v) for b in bad_rows.values() for v in b.values())} rows; train {agg['train']}, heldout {agg['heldout']}"  # noqa: B950
            )
        n = total.pop("rows")
        print(
            f"\n===== {d.rstrip('/').split('/')[-1]}: rows {n}, flagged {total.pop('rows_flagged', 0)}"
        )
        for k, v in sorted(
            total.items(), key=lambda kv: (not kv[0].startswith("ROWS"), -kv[1])
        ):
            print(
                f"  {v:7d} {100 * v / n:6.2f}%  {k}"
                + (
                    ""
                    if k.startswith("ROWS")
                    else f"   e.g. {examples.get(k, '')!r}"[:260]
                )
            )
