# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Convert the Phase 3.1 single-turn reasoning datasets to chat rows for scripts/data/prepare_qwen4_sft.py.

    python convert_single_turn.py <dataset> --raw <folder of parquet files> --out <folder> [options]

Writes ``<out>/NNNNN.parquet`` with ``messages`` (system/user/assistant; the assistant turn has
``reasoning_content`` and ``content``), ``problem_key`` (a hash of the normalized problem text, for dedup and leak
checks) and ``origin``. The filters follow the Phase 3.1 table of the mid-train data plan:

- ``nemotron_math_v4``: nvidia/Nemotron-SFT-Math-v4, rows of subset "cot" without tools.
- ``omr``: nvidia/OpenMathReasoning, split "cot": an extracted answer, Qwen2.5-72B solve rate <= 0.3, a boxed answer
  after the reasoning, the generated solution within ``--min-tokens``..``--max-tokens`` and at most
  ``--per-problem`` traces per problem. ``--exclude`` drops problems that another dataset already has.
- ``ocr2``: nvidia/OpenCodeReasoning-2, split "python": pass rate 1.0. The dataset leaves the question blank;
  ``--questions`` is a parquet of ``dataset, split, index, question`` built by ``ocr2_questions.py``.
- ``rstar_seed``: microsoft/rStar-Coder, config "seed_sft": verified and passed. ``--exclude-traces`` drops the
  traces that another dataset already has (shuo-yuan/granite-sft-code-pool4 has rStar seed rows); other traces of
  the same problems stay.
- ``keys``: only writes the ``problem_key`` and ``trace_key`` of each row of a ``messages`` dataset (the
  ``--exclude`` and ``--exclude-traces`` input of the others).

The math prompt and the code prompt are the ones of shuo-yuan/granite-sft-math-speciale-k4 and
shuo-yuan/granite-sft-code-pool4, so that all math rows and all code rows share one format. Token counts use the
kimi-k3-d1 tokenizer when ``--tokenizer`` is given and characters / 3.4 otherwise.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import multiprocessing
import random
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MATH_SUFFIX = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)
CODE_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will generate "
    "a correct Python program that matches the specification and passes all tests."
)
CODE_STDIN = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test "
    "on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program "
    "runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
)
CODE_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem and enclose your "
    "code within delimiters.\n```python\n{starter}\n```\n\n"
)
CODE_ANSWER = "### Answer: (use the provided format with backticks)\n\n"
CHARS_PER_TOKEN = 3.4
_THINK = re.compile(r"^\s*<think>(.*?)</think>(.*)$", re.S)
_FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)
_tokenizer = None


def problem_key(text: str) -> str:
    """Hash of the problem text without case, whitespace and punctuation, so that copies of a problem with a
    different layout or prompt wrapper compare equal."""
    return hashlib.sha1(re.sub(r"[\W_]+", "", text.lower()).encode()).hexdigest()[:20]


def trace_key(problem: str, code: str) -> str:
    """Hash of a problem and a program (without code fences and whitespace): the same trace in two datasets."""
    code = re.sub(r"\s+", "", re.sub(r"```(?:python|py|Python)?", "", code))
    return hashlib.sha1((problem_key(problem) + code).encode()).hexdigest()[:20]


def count_tokens(text: str, tokenizer_path: str | None) -> int:
    global _tokenizer
    if tokenizer_path is None:
        return int(len(text) / CHARS_PER_TOKEN)
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True
        )
    return len(_tokenizer.encode(text, add_special_tokens=False))


def math_row(problem: str, reasoning: str, answer: str, origin: str) -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": problem + MATH_SUFFIX,
                "reasoning_content": None,
            },
            {
                "role": "assistant",
                "content": answer.strip(),
                "reasoning_content": reasoning.strip(),
            },
        ],
        "problem_key": problem_key(problem),
        "origin": origin,
    }


def code_row(
    question: str, starter: str | None, reasoning: str, code: str, origin: str
) -> dict:
    fmt = (
        CODE_STARTER.format(starter=starter.strip("\n"))
        if starter and starter.strip()
        else CODE_STDIN
    )
    return {
        "messages": [
            {"role": "system", "content": CODE_SYSTEM, "reasoning_content": None},
            {
                "role": "user",
                "content": f"### Question:\n{question.strip()}\n\n{fmt}{CODE_ANSWER}",
                "reasoning_content": None,
            },
            {
                "role": "assistant",
                "content": f"```python\n{code.strip()}\n```",
                "reasoning_content": reasoning.strip(),
            },
        ],
        "problem_key": problem_key(question),
        "origin": origin,
    }


def _batches(path: str, columns: list[str]):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=columns):
        yield from batch.to_pylist()


def nemotron_math_v4(path: str, args) -> tuple[list[dict], collections.Counter]:
    rows, counts = [], collections.Counter()
    for r in _batches(path, ["problem", "messages", "tools", "subset"]):
        messages = r["messages"]
        if (
            r["subset"] != "cot"
            or r["tools"]
            or any(m.get("tool_calls") for m in messages)
        ):
            counts["skipped: not cot or uses tools"] += 1
            continue
        if [m["role"] for m in messages] != ["user", "assistant"] or not messages[
            1
        ].get("reasoning_content"):
            counts["skipped: not one user turn and one reasoned answer"] += 1
            continue
        rows.append(
            {
                "messages": [
                    {
                        "role": m["role"],
                        "content": m["content"],
                        "reasoning_content": m.get("reasoning_content"),
                    }
                    for m in messages
                ],
                "problem_key": problem_key(r["problem"]),
                "origin": "nemotron_math_v4",
            }
        )
        counts["kept"] += 1
    return rows, counts


def omr(path: str, args) -> tuple[list[dict], collections.Counter]:
    rows, counts = [], collections.Counter()
    columns = [
        "problem",
        "generated_solution",
        "problem_type",
        "pass_rate_72b_tir",
        "generation_model",
    ]
    for r in _batches(path, columns):
        if r["problem_type"] != "has_answer_extracted":
            counts["skipped: no extracted answer"] += 1
            continue
        try:
            solve_rate = float(r["pass_rate_72b_tir"])
        except ValueError:
            counts["skipped: no solve rate"] += 1
            continue
        if solve_rate > args.max_solve_rate:
            counts["skipped: solve rate above the limit"] += 1
            continue
        match = _THINK.match(r["generated_solution"])
        if not match or not match.group(1).strip() or "\\boxed" not in match.group(2):
            counts["skipped: no reasoning or no boxed answer"] += 1
            continue
        if problem_key(r["problem"]) in args.exclude_keys:
            counts["skipped: problem in --exclude"] += 1
            continue
        num_tokens = count_tokens(r["generated_solution"], args.tokenizer)
        if not args.min_tokens <= num_tokens <= args.max_tokens:
            counts["skipped: length outside the range"] += 1
            continue
        row = math_row(
            r["problem"],
            match.group(1),
            match.group(2),
            "omr_cot/" + r["generation_model"],
        )
        row["num_tokens"] = num_tokens
        rows.append(row)
        counts["kept before the per-problem limit"] += 1
    return rows, counts


def ocr2(path: str, args) -> tuple[list[dict], collections.Counter]:
    rows, counts = [], collections.Counter()
    columns = [
        "r1_generation",
        "solution",
        "pass_rate",
        "dataset",
        "split",
        "index",
        "question_id",
        "source",
    ]
    for r in _batches(path, columns):
        try:
            pass_rate = float(r["pass_rate"])
        except ValueError:
            pass_rate = -1.0
        if pass_rate < 1.0:
            counts["skipped: pass rate below 1"] += 1
            continue
        question = args.questions.get((r["dataset"], r["split"], str(r["index"])))
        if not question:
            counts["skipped: question not found"] += 1
            continue
        match = _THINK.match(r["r1_generation"])
        if not match or not match.group(1).strip() or not r["solution"].strip():
            counts["skipped: no reasoning or no solution"] += 1
            continue
        row = code_row(
            question, None, match.group(1), r["solution"], "ocr2/" + r["source"]
        )
        row["question_id"] = r["question_id"]
        rows.append(row)
        counts["kept before the per-problem limit"] += 1
    return rows, counts


def rstar_seed(path: str, args) -> tuple[list[dict], collections.Counter]:
    rows, counts = [], collections.Counter()
    columns = [
        "question_id",
        "question",
        "starter_code",
        "response",
        "code",
        "verified",
        "is_passed",
    ]
    for r in _batches(path, columns):
        if not (r["verified"] and r["is_passed"]):
            counts["skipped: not verified or not passed"] += 1
            continue
        if trace_key(r["question"], r["code"]) in args.exclude_trace_keys:
            counts["skipped: trace in --exclude-traces"] += 1
            continue
        # The response is the reasoning, "</think>" and the final answer with the program. Without the marker
        # the reasoning is everything before the last code block.
        response = r["response"].removeprefix("<think>")
        if "</think>" in response:
            reasoning = response.split("</think>")[0]
        else:
            blocks = list(_FENCE.finditer(response))
            reasoning = response[: blocks[-1].start()] if blocks else ""
            counts["no </think> in the response"] += 1
        if not reasoning.strip() or not r["code"].strip():
            counts["skipped: no reasoning before the final code"] += 1
            continue
        row = code_row(
            r["question"], r["starter_code"], reasoning, r["code"], "rstar_seed"
        )
        row["question_id"] = r["question_id"]
        rows.append(row)
        counts["kept before the per-problem limit"] += 1
    return rows, counts


def keys(path: str, args) -> tuple[list[dict], collections.Counter]:
    """``problem_key`` of each row (of its ``problem`` column, or of its first user message without the prompt
    wrapper of the math and code formats) and ``trace_key`` (the problem with the last assistant answer)."""
    names = pq.ParquetFile(path).schema_arrow.names
    rows = []
    for r in _batches(
        path, ["problem", "messages"] if "problem" in names else ["messages"]
    ):
        text = r.get("problem")
        if text is None:
            text = next(m["content"] for m in r["messages"] if m["role"] == "user")
            text = (
                text.removesuffix(MATH_SUFFIX)
                .removeprefix("### Question:\n")
                .split("\n\n### Format:")[0]
            )
        answer = next(
            (m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant"),
            "",
        )
        rows.append(
            {
                "problem_key": problem_key(text),
                "trace_key": trace_key(text, answer or ""),
            }
        )
    return rows, collections.Counter({"kept": len(rows)})


CONVERTERS = {
    "nemotron_math_v4": nemotron_math_v4,
    "omr": omr,
    "ocr2": ocr2,
    "rstar_seed": rstar_seed,
    "keys": keys,
}
_args = None


def _init(args) -> None:
    global _args
    _args = args


def _run(path: str) -> tuple[list[dict], collections.Counter]:
    return CONVERTERS[_args.dataset](path, _args)


def limit_per_problem(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """At most ``limit`` rows of each problem, picked at random."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["problem_key"]].append(row)
    rng = random.Random(seed)
    kept = []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        kept += group[:limit]
    rng.shuffle(kept)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=sorted(CONVERTERS))
    parser.add_argument(
        "--raw",
        required=True,
        help="folder with the dataset's parquet files (searched recursively)",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--tokenizer", default=None, help="kimi-k3-d1 folder, for exact token counts"
    )
    parser.add_argument("--min-tokens", type=int, default=5000)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--max-solve-rate", type=float, default=0.3)
    parser.add_argument(
        "--per-problem",
        type=int,
        default=None,
        help="at most this many traces per problem",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="folders written by `keys`: problems to drop",
    )
    parser.add_argument(
        "--exclude-traces",
        nargs="*",
        default=[],
        help="folders written by `keys`: traces to drop",
    )
    parser.add_argument(
        "--questions",
        default=None,
        help="ocr2: parquet of dataset, split, index, question",
    )
    parser.add_argument("--rows-per-file", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.exclude_keys = set()
    for folder in args.exclude:
        for path in sorted(Path(folder).rglob("*.parquet")):
            args.exclude_keys.update(
                pq.read_table(path, columns=["problem_key"])["problem_key"].to_pylist()
            )
    args.exclude_trace_keys = set()
    for folder in args.exclude_traces:
        for path in sorted(Path(folder).rglob("*.parquet")):
            args.exclude_trace_keys.update(
                pq.read_table(path, columns=["trace_key"])["trace_key"].to_pylist()
            )
    if args.dataset == "ocr2":
        table = pq.read_table(args.questions).to_pylist()
        args.questions = {
            (q["dataset"], q["split"], str(q["index"])): q["question"] for q in table
        }
    paths = sorted(str(p) for p in Path(args.raw).rglob("*.parquet"))
    assert paths, f"no parquet files under {args.raw}"

    rows, counts = [], collections.Counter()
    with multiprocessing.Pool(
        min(args.workers, len(paths)), initializer=_init, initargs=(args,)
    ) as pool:
        for path_rows, path_counts in pool.imap(_run, paths):
            rows += path_rows
            counts += path_counts
    if args.per_problem is not None:
        rows = limit_per_problem(rows, args.per_problem, args.seed)
        counts["kept"] = len(rows)
    elif args.dataset != "keys":
        random.Random(args.seed).shuffle(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, max(len(rows), 1), args.rows_per_file):
        pq.write_table(
            pa.Table.from_pylist(rows[i : i + args.rows_per_file]),
            out / f"{i // args.rows_per_file:05d}.parquet",
        )
    problems = len({r["problem_key"] for r in rows})
    chars = sum(
        len(m["content"] or "") + len(m["reasoning_content"] or "")
        for r in rows
        for m in r.get("messages", [])
    )
    print(dict(counts))
    print(
        f"{args.dataset}: {len(rows)} rows, {problems} problems, about {chars / CHARS_PER_TOKEN / 1e9:.2f}B tokens"
    )


if __name__ == "__main__":
    main()
