# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-row features for nvidia/Nemotron-SFT-Competitive-Programming-v2 (python).

    python code_features.py   ->  analysis/code_features.parquet

Each row is re-rendered with the LiveCodeBench chat prompt that the eval uses
(system + "### Question: ... ### Format: ... ### Answer:"), so n_tokens is the
length the trainer will see. Rows are addressed by (file, offset, length) so a
later pass can fetch the selected ones without re-reading 24 GB.
"""
import glob
import json
import os
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

SRC = (
    paths.HUB
    + "/datasets--nvidia--Nemotron-SFT-Competitive-Programming-v2/snapshots/*/data/competitive_programming_python_*.jsonl"
)
LCB = (
    paths.HUB + "/datasets--livecodebench--code_generation_lite/snapshots/*/test*.jsonl"
)
ASSETS = paths.ASSETS
OUT = paths.ANALYSIS + "/code_features.parquet"
CHUNK = 64 << 20

# Same text as post_train_eval/reasoning/benchmarks/livecodebench.py (official LiveCodeBench chat prompt).
LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)
LCB_FORMAT_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem "
    "and enclose your code within delimiters."
)
LCB_FORMAT_STDIN = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes "
    "output to STDOUT."
)
NEMO_HEADER = (
    "You are a helpful and harmless assistant. You should think step-by-step before responding "
    "to the instruction below.\n\nPlease use python programming language only.\n\nYou must use "
    "```python for just the final solution code block with the following format:\n```python\n"
    "# Your code here\n```\n\n"
)

_word = re.compile(r"[a-z0-9]+")
_block = re.compile(r"```python\n(.*?)```", re.S)


def shingles(text, n=8):
    w = _word.findall(text.lower())
    return {hash(" ".join(w[i : i + n])) for i in range(max(0, len(w) - n + 1))}


def lcb_messages(question, think, answer, starter_code=""):
    user = f"### Question:\n{question}\n\n"
    if starter_code:
        user += f"{LCB_FORMAT_STARTER}\n```python\n{starter_code}\n```\n\n"
    else:
        user += f"{LCB_FORMAT_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    user += "### Answer: (use the provided format with backticks)\n\n"
    return [
        {"role": "system", "content": LCB_SYSTEM, "reasoning_content": ""},
        {"role": "user", "content": user, "reasoning_content": ""},
        {"role": "assistant", "content": answer, "reasoning_content": think},
    ]


_tok = None
_lcb = None


def _init():
    global _tok, _lcb
    if _tok is None:
        from torchtitan.experiments.transformers_modeling_backend.tokenizer import (
            HFBackendTokenizer,
        )

        _tok = HFBackendTokenizer(tokenizer_path=ASSETS)
        _lcb = []
        for path in sorted(glob.glob(LCB)):
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    _lcb.append((row["question_id"], shingles(row["question_content"])))


def process(task):
    path, start, end = task
    _init()
    feats = []
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()  # finish the line the previous chunk owns
        while True:
            offset = f.tell()
            if offset >= end:
                break
            line = f.readline()
            if not line:
                break
            row = json.loads(line)
            user, asst = row["messages"]
            ucontent = user["content"]
            header_ok = ucontent.startswith(NEMO_HEADER)
            question = ucontent[len(NEMO_HEADER) :] if header_ok else ucontent
            think = asst.get("reasoning_content") or ""
            answer = asst["content"] or ""
            blocks = _block.findall(answer)
            code = blocks[-1] if blocks else ""
            messages = lcb_messages(question, think, answer)
            text = _tok.apply_chat_template(messages).rstrip("\n")
            n_tokens = len(_tok.encode(text, add_bos=True, add_eos=False))
            tb = think.encode()
            tail = tb[-30000:]
            cnt = {}
            for l in think.split("\n"):
                if len(l) > 20:
                    cnt[l] = cnt.get(l, 0) + 1
            qs = shingles(question)
            best = (0.0, "")
            if qs:
                for qid, s in _lcb:
                    if s:
                        j = len(qs & s) / min(len(qs), len(s))
                        if j > best[0]:
                            best = (j, qid)
            try:
                compile(code, "<solution>", "exec")
                compiles = bool(code.strip())
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                compiles = False
            feats.append(
                {
                    "file": os.path.basename(path),
                    "offset": offset,
                    "length": len(line),
                    "uuid": str(row["uuid"]),
                    "question_id": str(row["question_id"]),
                    "dataset": str(row["dataset"]),
                    "source": str(row["source"]),
                    "difficulty": str(row["difficulty"]),
                    "split": str(row["split"]),
                    "header_ok": header_ok,
                    "n_tokens": n_tokens,
                    "question_chars": len(question),
                    "think_chars": len(think),
                    "answer_chars": len(answer),
                    "code_chars": len(code),
                    "num_blocks": len(blocks),
                    "answer_is_code_only": answer.strip().startswith("```python")
                    and answer.strip().endswith("```"),
                    "compiles": compiles,
                    "reads_stdin": any(
                        k in code for k in ("input(", "sys.stdin", "open(0")
                    ),
                    "defines_class_solution": "class Solution" in code,
                    "zratio_tail": len(zlib.compress(tail)) / max(1, len(tail)),
                    "max_line_repeat": max(cnt.values()) if cnt else 0,
                    "lcb_overlap": best[0],
                    "lcb_id": best[1],
                    "question_head": question[:160],
                }
            )
    return feats


def main():
    tasks = []
    for path in sorted(glob.glob(SRC)):
        size = os.path.getsize(path)
        tasks += [(path, s, min(size, s + CHUNK)) for s in range(0, size, CHUNK)]
    out = []
    with ProcessPoolExecutor(120) as ex:
        for feats in ex.map(process, tasks):
            out += feats
    pq.write_table(pa.Table.from_pylist(out), OUT)
    print(len(out), "rows ->", OUT)


if __name__ == "__main__":
    main()
