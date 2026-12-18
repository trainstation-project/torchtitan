# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prompt-side clean-up of a prepared code dataset (LiveCodeBench chat format).

    PYTHONPATH=<repo root> python clean_code.py <in dir> <out dir>

Fixes what the format audit of 2026-12-06 found in the aligned code sets:

  * the question is stripped before it goes into the prompt, as the eval does
    (rows built by select_code_lcb.py kept a trailing newline, which gave
    "...\n\n\n### Format:" where the eval prompt has "...\n\n### Format:");
  * a ``class Solution`` starter must be the class line plus one method
    signature and nothing else (a few starters carried a decorator line of the
    method body);
  * the answer must be runnable in the eval sandbox, which has only the
    standard library and prepends its own imports: rows that import a
    third-party module or use ``from __future__`` are dropped.

The prompt is rebuilt with analysis/code_features.lcb_messages and the token
count is recomputed. Reasoning and answer text are not changed.
"""
import ast
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
import code_features  # noqa: E402
from code_features import (  # noqa: E402
    LCB_FORMAT_STARTER,
    LCB_FORMAT_STDIN,
    lcb_messages,
)

ROW_GROUP_SIZE = 500
MAX_TOKENS = 32768
TAIL = "\n```\n\n### Answer: (use the provided format with backticks)\n\n"
STARTER_HEAD = f"{LCB_FORMAT_STARTER}\n```python\n"
STDIN_HEAD = f"{LCB_FORMAT_STDIN}\n```python\n# YOUR CODE HERE"
_block = re.compile(r"```python\n(.*?)\n```", re.S)


def split_user(user):
    """(question, starter) as they were passed to lcb_messages, or None."""
    if not user.startswith("### Question:\n") or not user.endswith(TAIL):
        return None
    body = user[len("### Question:\n") : -len(TAIL)]
    i = body.rfind("\n\n" + STARTER_HEAD)
    if i >= 0:
        return body[:i], body[i + 2 + len(STARTER_HEAD) :]
    i = body.rfind("\n\n" + STDIN_HEAD)
    if i >= 0 and i + 2 + len(STDIN_HEAD) == len(body):
        return body[:i], ""
    return None


def starter_ok(starter):
    try:
        tree = ast.parse(starter + "pass\n")
    except (SyntaxError, ValueError):
        return False
    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.ClassDef)
        or tree.body[0].name != "Solution"
    ):
        return False
    body = tree.body[0].body
    return (
        len(body) == 1
        and isinstance(body[0], ast.FunctionDef)
        and not body[0].decorator_list
        and len(body[0].body) == 1
        and isinstance(body[0].body[0], ast.Pass)
    )


def sandbox_ok(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                return False
            mods = [node.module]
        else:
            continue
        for m in mods:
            root = m.split(".")[0]
            if root == "__future__" or root not in sys.stdlib_module_names:
                return False
    return True


def process(path):
    code_features._init()
    tok = code_features._tok
    counts, kept = {}, []

    def count(key):
        counts[key] = counts.get(key, 0) + 1

    for r in pq.read_table(path).to_pylist():
        count("rows_in")
        system, user, asst = r["messages"]
        parts = split_user(user["content"])
        if parts is None:
            count("drop_prompt_not_parsed")
            continue
        question, starter = parts
        if lcb_messages(question, "", "", starter)[1]["content"] != user["content"]:
            count("drop_prompt_not_reproduced")
            continue
        blocks = _block.findall(asst["content"])
        if len(blocks) != 1 or asst["content"] != f"```python\n{blocks[0]}\n```":
            count("drop_answer_not_one_block")
            continue
        if starter and not starter_ok(starter):
            count("drop_bad_starter")
            continue
        if not sandbox_ok(blocks[0]):
            count("drop_not_runnable_in_sandbox")
            continue
        clean = question.strip()
        if clean != question:
            count("question_stripped")
        r["problem"] = clean
        r["messages"] = lcb_messages(
            clean, asst["reasoning_content"], asst["content"], starter
        )
        text = tok.apply_chat_template(r["messages"]).rstrip("\n")
        r["n_tokens"] = len(tok.encode(text, add_bos=True, add_eos=False))
        if r["n_tokens"] > MAX_TOKENS:
            count("drop_too_long")
            continue
        count("class Solution" if starter else "stdin")
        kept.append(r)
    return os.path.basename(path), counts, kept


def main():
    src, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
    assert os.path.abspath(src) != os.path.abspath(out)
    files = sorted(glob.glob(f"{src}/train-*.parquet")) + [f"{src}/heldout.parquet"]
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(f"{out}/*.parquet"):
        os.remove(old)
    stats = {"source": src}
    with ProcessPoolExecutor(len(files)) as ex:
        for name, counts, kept in ex.map(process, files):
            a = stats.setdefault(
                "heldout" if name.startswith("heldout") else "train",
                {"rows": 0, "tokens": 0, "counts": {}},
            )
            a["rows"] += len(kept)
            a["tokens"] += sum(r["n_tokens"] for r in kept)
            for k, v in counts.items():
                a["counts"][k] = a["counts"].get(k, 0) + v
            pq.write_table(
                pa.Table.from_pylist(kept),
                f"{out}/{name}",
                row_group_size=ROW_GROUP_SIZE,
            )
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
