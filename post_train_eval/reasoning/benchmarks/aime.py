# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AIME 2025 and 2026 (MathArena): integer answers, exact match on the last \boxed{}.

Chat models get the problem followed by MATH_INSTRUCTION as one user message, no
system prompt. Base models continue "Problem: ... Solution:" and stop at the
next "Problem:". summary.json also gets maj@k, the majority vote over the k
samples of a problem.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

from eval.benchmark import Benchmark, Problem, register

from huggingface_hub import hf_hub_download

# ---------------------------------------------------------------- grading


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}), with balanced braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        # "\boxed 42" form
        m = re.match(r"\\boxed\s+([^\s$]+)", text[idx:])
        return m.group(1) if m else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


_STRIP_PATTERNS = [
    r"\\text\{[^}]*\}",
    r"\\mathrm\{[^}]*\}",
    r"\^\{?\\circ\}?",
    r"\\[,;!: ]",
    r"\\left|\\right",
    r"[\$\s]",
]


def normalize_integer(answer: str) -> int | None:
    """Parse an AIME-style integer answer; None if it is not a plain integer."""
    s = answer
    m = re.fullmatch(r"\\(?:d|t)?frac\{(-?\d+)\}\{1\}", s.strip())
    if m:
        s = m.group(1)
    for p in _STRIP_PATTERNS:
        s = re.sub(p, "", s)
    s = s.replace("{", "").replace("}", "").replace(",", "")
    s = s.rstrip(".")
    if re.fullmatch(r"-?\d+(\.0+)?", s):
        return int(float(s)) if "." in s else int(s)
    return None


def extract_answer(response: str) -> str | None:
    return last_boxed(response)


def is_correct(response: str, reference: str) -> tuple[bool, str | None]:
    pred = extract_answer(response)
    if pred is None:
        return False, None
    p, r = normalize_integer(pred), normalize_integer(reference)
    if p is not None and r is not None:
        return p == r, pred
    return pred.strip() == reference.strip(), pred


# ---------------------------------------------------------------- benchmark

MATH_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


class Aime(Benchmark):
    def __init__(
        self,
        name: str,
        repo: str,
        description: str,
        *,
        official_scores: dict[str, float],
    ) -> None:
        super().__init__(
            name, description, num_samples=32, official_scores=official_scores
        )
        self.repo = repo

    def load(self) -> list[Problem]:
        import pyarrow.parquet as pq

        path = hf_hub_download(
            self.repo, "data/train-00000-of-00001.parquet", repo_type="dataset"
        )
        problems = []
        for row in pq.read_table(path).to_pylist():
            problems.append(
                Problem(
                    problem_id=str(row["problem_idx"]),
                    messages=[
                        {
                            "role": "user",
                            "content": f"{row['problem']}\n{MATH_INSTRUCTION}",
                        }
                    ],
                    reference=str(row["answer"]),
                    completion_prompt=f"Problem:\n{row['problem']}\n{MATH_INSTRUCTION}\n\nSolution:\n",
                    completion_stop=["\n\nProblem:"],
                )
            )
        return problems

    def grade(self, response: str, problem: Problem) -> dict:
        ok, pred = is_correct(response, problem.reference)
        return {"passed": ok, "pred": pred}

    def summarize(
        self, problems: list[Problem], scores: list[dict], num_samples: int
    ) -> dict:
        # Majority vote over the samples of a problem; non-integer answers do not vote.
        maj = []
        for p in problems:
            preds = [
                normalize_integer(r["pred"]) if r.get("pred") else None
                for r in scores
                if r["problem_id"] == p.problem_id
            ]
            preds = [x for x in preds if x is not None]
            top = Counter(preds).most_common(1)
            maj.append(float(bool(top) and top[0][0] == normalize_integer(p.reference)))
        return {f"maj@{num_samples}": round(100 * statistics.mean(maj), 2)}

    def audit(
        self, finished_answers: list[str], samples: list[dict], scores: list[dict]
    ) -> dict:
        preds = [extract_answer(a) for a in finished_answers]
        return {
            "finished without \\boxed": sum(p is None for p in preds),
            "boxed answer not an integer": sum(
                p is not None and normalize_integer(p) is None for p in preds
            ),
        }


register(
    Aime(
        "aime25",
        "MathArena/aime_2025",
        "AIME 2025 I+II, 30 problems (MathArena/aime_2025)",
        official_scores={"k2-horizon-3.7b-post": 89.2, "granite-4.2-3b": 78.33},
    )
)
register(
    Aime(
        "aime26",
        "MathArena/aime_2026",
        "AIME 2026 I+II, 30 problems (MathArena/aime_2026)",
        official_scores={"k2-horizon-3.7b-post": 90.8},
    )
)
