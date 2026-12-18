# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep only the rows of a prepared math dataset whose answer has the AIME form.

    python align_math.py <in dir> <out dir>

A row is kept if the final answer (the text after the reasoning) contains
exactly one \\boxed{...}, its content is a plain non-negative integer, and
nothing but closing math delimiters or punctuation follows it. Nothing is
rewritten; rows of any other form are dropped. heldout.parquet is filtered the
same way.
"""
import glob
import json
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

ROW_GROUP_SIZE = 500
_boxed = re.compile(r"\\boxed\{\s*(\d+)\s*\}")
_tail = re.compile(r"[\s$.\\\]\)]*")


_strip = re.compile(
    r"\\left|\\right|\\displaystyle|\\,|\\!|\\;|\\ |\\\(|\\\)|\\\[|\\\]|[\s$]"
)


def norm_answer(text):
    """Form of an answer for an exact comparison: spacing, math delimiters and \\dfrac spelling removed."""
    text = (
        _strip.sub("", str(text))
        .replace("\\dfrac", "\\frac")
        .replace("\\tfrac", "\\frac")
    )
    return text.rstrip(".")


def boxed_span(answer):
    """(content, end offset) of the only \\boxed{...} of answer, or None."""
    if answer.count("\\boxed") != 1:
        return None
    i = answer.find("\\boxed{")
    if i < 0:
        return None
    depth, j = 0, i + len("\\boxed")
    for k in range(j, len(answer)):
        if answer[k] == "{":
            depth += 1
        elif answer[k] == "}":
            depth -= 1
            if depth == 0:
                return answer[j + 1 : k], k + 1
    return None


def aligned_nonint(row):
    """Non-integer references (ALIGN_MODE=nonint): the answer ends in one \\boxed{} whose content equals the reference."""
    answer = row["messages"][-1]["content"]
    span = boxed_span(answer)
    if span is None or _tail.fullmatch(answer[span[1] :]) is None:
        return False
    return bool(norm_answer(span[0])) and norm_answer(span[0]) == norm_answer(
        row["expected_answer"]
    )


def aligned(row):
    if os.environ.get("ALIGN_MODE") == "nonint":
        return aligned_nonint(row)
    answer = row["messages"][-1]["content"]
    if answer.count("\\boxed") != 1:
        return False
    m = _boxed.search(answer)
    return bool(m) and _tail.fullmatch(answer[m.end() :]) is not None


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(f"{out}/*.parquet"):
        os.remove(old)
    stats = {"source": src}
    for name in ["heldout"] + [
        os.path.basename(f)[:-8] for f in sorted(glob.glob(f"{src}/train-*.parquet"))
    ]:
        if not os.path.exists(f"{src}/{name}.parquet"):
            continue  # some selections keep their held-out file elsewhere
        rows = pq.read_table(f"{src}/{name}.parquet").to_pylist()
        kept = [r for r in rows if aligned(r)]
        key = "heldout" if name == "heldout" else "train"
        a = stats.setdefault(key, {"rows_in": 0, "rows": 0, "tokens": 0})
        a["rows_in"] += len(rows)
        a["rows"] += len(kept)
        a["tokens"] += sum(r["n_tokens"] for r in kept)
        pq.write_table(
            pa.Table.from_pylist(kept),
            f"{out}/{name}.parquet",
            row_group_size=ROW_GROUP_SIZE,
        )
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
