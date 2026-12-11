# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LiveCodeBench code generation (release_v6): pass@1 on public + private tests.

Prompts: the official lcb_runner chat prompt, the NeMo-Skills chat prompt (the
_nemo variant) and a plain-text form for base models. Grading follows
lcb_runner: the last python code block runs in the sandbox on every test, 6 s
per test, stopping at the first failure. summary.json also gets
pass@1_by_difficulty and the count of each grader outcome.
"""

from __future__ import annotations

import base64
import io
import json
import pickle
import re
import statistics
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable

from eval import sandbox
from eval.benchmark import Benchmark, Problem, register

from huggingface_hub import hf_hub_download

# ---------------------------------------------------------------- prompts

# Prompt format of the official LiveCodeBench runner (lcb_runner/prompts/code_generation.py,
# generic chat-model variant).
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

# Prompt of NVIDIA NeMo-Skills (nemo_skills/dataset/livecodebench/prepare.py and
# prompt/config/eval/livecodebench/default_reasoning.yaml), the harness behind the
# Granite model-card numbers.
NEMO_SYSTEM = "You are a helpful and harmless assistant. You should think step-by-step."
NEMO_FORMAT = "Please place the solution code in the following format:\n```python\n# Your solution code here\n```"


def lcb_nemo_messages(question: str, starter_code: str) -> list[dict[str, str]]:
    if starter_code:
        user = (
            f"{question}\n\nSolve the problem starting with the provided function header.\n\n"
            f"Function header:\n```\n{starter_code}\n```\n\n{NEMO_FORMAT}"
        )
    else:
        user = f"{question}\n\nWrite Python code to solve the problem. {NEMO_FORMAT}"
    return [
        {"role": "system", "content": NEMO_SYSTEM},
        {"role": "user", "content": user},
    ]


def lcb_messages(question: str, starter_code: str) -> list[dict[str, str]]:
    user = f"### Question:\n{question}\n\n"
    if starter_code:
        user += f"{LCB_FORMAT_STARTER}\n```python\n{starter_code}\n```\n\n"
    else:
        user += f"{LCB_FORMAT_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    user += "### Answer: (use the provided format with backticks)\n\n"
    return [
        {"role": "system", "content": LCB_SYSTEM},
        {"role": "user", "content": user},
    ]


def lcb_completion_prompt(question: str, starter_code: str) -> tuple[str, str]:
    """(prompt, prefix) for base models: the prompt ends inside an open code fence.

    The chat prompt's format section shows a fenced block containing only
    "# YOUR CODE HERE"; base models copy that placeholder verbatim and close the
    fence (60% of Granite 4.1 base samples did). So the example block is left
    out, and for LeetCode-style problems the fence is opened with the starter
    code so the model continues the method body.

    Args:
        question: the problem statement.
        starter_code: the function header of LeetCode-style problems, else "".

    Returns:
        The completion prompt and its tail that already belongs to the answer.
    """
    prompt = f"{LCB_SYSTEM}\n\n### Question:\n{question}\n\n"
    if starter_code:
        # No trailing indentation: a prompt that ends in bare spaces makes base
        # models close the fence at once or start the body one column off.
        prefix = f"```python\n{starter_code.rstrip(' ')}"
        if not prefix.endswith("\n"):
            prefix += "\n"
    else:
        prompt += (
            "### Format: Read the inputs from stdin solve the problem and write the answer "
            "to stdout (do not directly test on the sample inputs). Ensure that when the "
            "python program runs, it reads the inputs, runs the algorithm and writes "
            "output to STDOUT.\n\n"
        )
        prefix = "```python\n"
    return f"{prompt}### Answer:\n\n{prefix}", prefix


# ---------------------------------------------------------------- grading

# Per-test timeout used by lcb_runner.
PER_TEST_TIMEOUT_S = 6
# Cap on total wall time per (problem, sample).
MAX_WALL_TIMEOUT_S = 300


def extract_code(response: str) -> str | None:
    """Last fenced code block, as lcb_runner does (prefers python-tagged blocks)."""
    blocks = re.findall(r"```(\w*)\n(.*?)```", response, re.DOTALL)
    if not blocks:
        return None
    python_blocks = [
        b for lang, b in blocks if lang.lower() in ("python", "py", "python3")
    ]
    return (python_blocks or [b for _, b in blocks])[-1]


def grade_code(response: str, reference: dict) -> dict:
    """Run the last code block of ``response`` on the tests in ``reference``."""
    code = extract_code(response)
    if code is None:
        return {
            "passed": False,
            "error": "no_code",
            "num_passed": 0,
            "num_tests": len(reference["inputs"]),
        }
    return sandbox.run_tests(
        code,
        testtype=reference["testtype"],
        fn_name=reference["fn_name"],
        inputs=reference["inputs"],
        outputs=reference["outputs"],
        per_test_timeout=PER_TEST_TIMEOUT_S,
        max_wall_timeout=MAX_WALL_TIMEOUT_S,
    )


# ---------------------------------------------------------------- benchmark

LCB_REPO = "livecodebench/code_generation_lite"
# release_v6 = the union of these files (the HF loading script does the same).
LCB_RELEASE_V6_FILES = [f"test{s}.jsonl" for s in ["", "2", "3", "4", "5", "6"]]


class _StrOnlyUnpickler(pickle.Unpickler):
    """LCB private tests are a pickled JSON string; refuse anything else."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def _decode_private_tests(blob: str) -> list[dict]:
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        raw = zlib.decompress(base64.b64decode(blob.encode("utf-8")))
        obj = _StrOnlyUnpickler(io.BytesIO(raw)).load()
        if not isinstance(obj, str):
            raise ValueError(
                f"unexpected private test payload type {type(obj)}"
            ) from None
        return json.loads(obj)


class LiveCodeBench(Benchmark):
    """release_v6 problems with start_date <= contest_date < end_date."""

    uses_sandbox = True

    def __init__(
        self,
        name: str,
        description: str,
        *,
        start_date: str,
        end_date: str,
        messages_fn: Callable[[str, str], list[dict[str, str]]] = lcb_messages,
        official_scores: dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            name, description, num_samples=4, official_scores=official_scores
        )
        self.start_date = start_date
        self.end_date = end_date
        self.messages_fn = messages_fn

    def load(self) -> list[Problem]:
        problems = []
        seen = set()
        for fname in LCB_RELEASE_V6_FILES:
            path = hf_hub_download(LCB_REPO, fname, repo_type="dataset")
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    date = row["contest_date"][:10]
                    if (
                        not (self.start_date <= date < self.end_date)
                        or row["question_id"] in seen
                    ):
                        continue
                    seen.add(row["question_id"])
                    tests = json.loads(
                        row["public_test_cases"]
                    ) + _decode_private_tests(row["private_test_cases"])
                    metadata = json.loads(row["metadata"] or "{}")
                    completion_prompt, completion_prefix = lcb_completion_prompt(
                        row["question_content"], row["starter_code"]
                    )
                    problems.append(
                        Problem(
                            problem_id=row["question_id"],
                            messages=self.messages_fn(
                                row["question_content"], row["starter_code"]
                            ),
                            completion_prompt=completion_prompt,
                            completion_prefix=completion_prefix,
                            completion_suffix="\n```",
                            completion_stop=["```"],
                            reference={
                                "testtype": tests[0]["testtype"],
                                "fn_name": metadata.get("func_name"),
                                "inputs": [t["input"] for t in tests],
                                "outputs": [t["output"] for t in tests],
                            },
                            meta={
                                "platform": row["platform"],
                                "difficulty": row["difficulty"],
                                "contest_date": date,
                            },
                        )
                    )
        problems.sort(key=lambda p: (p.meta["contest_date"], p.problem_id))
        return problems

    def grade(self, response: str, problem: Problem) -> dict:
        return grade_code(response, problem.reference)

    def summarize(
        self, problems: list[Problem], scores: list[dict], num_samples: int
    ) -> dict:
        difficulty = {p.problem_id: p.meta["difficulty"] for p in problems}
        per_problem = defaultdict(list)
        for r in scores:
            per_problem[r["problem_id"]].append(float(r["passed"]))
        by_difficulty = defaultdict(list)
        for pid, passed in per_problem.items():
            by_difficulty[difficulty[pid]].append(statistics.mean(passed))
        return {
            "pass@1_by_difficulty": {
                d: round(100 * statistics.mean(v), 2)
                for d, v in sorted(by_difficulty.items())
            },
            "errors": dict(Counter(r.get("error", "ok") for r in scores)),
        }

    def audit(
        self, finished_answers: list[str], samples: list[dict], scores: list[dict]
    ) -> dict:
        checks: dict = {
            "finished without code block": sum(
                extract_code(a) is None for a in finished_answers
            ),
            "placeholder-only code": sum(
                "YOUR CODE HERE" in s["content"] and len(s["content"]) < 80
                for s in samples
            ),
        }
        if scores:
            checks["grader outcomes"] = dict(
                Counter(r.get("error", "ok") for r in scores)
            )
            checks["harness crashes / global timeouts"] = sum(
                r.get("error") in ("harness_crash", "global_timeout") for r in scores
            )
        return checks


register(
    LiveCodeBench(
        "lcb_v6",
        "LiveCodeBench release_v6, contests 2025-02-01..2025-05-01 (131 problems)",
        start_date="2025-02-01",
        end_date="2025-05-01",
        official_scores={
            "k2-horizon-3.7b-post": 64.5,
            "granite-4.2-3b": 69.71,
            "qwen3.5-9b": 65.6,
            "qwen3.5-4b": 55.8,
        },
    )
)
register(
    LiveCodeBench(
        "lcb_v6_2408_2505",
        "LiveCodeBench release_v6, contests 2024-08-01..2025-05-01 (454 problems)",
        start_date="2024-08-01",
        end_date="2025-05-01",
    )
)
register(
    LiveCodeBench(
        "lcb_v6_2408_2505_nemo",
        "Same 454 problems with the NeMo-Skills chat prompt (chat models only)",
        start_date="2024-08-01",
        end_date="2025-05-01",
        messages_fn=lcb_nemo_messages,
    )
)
register(
    LiveCodeBench(
        "lcb_v6_full",
        "LiveCodeBench release_v6, every problem (1055 problems)",
        start_date="2000-01-01",
        end_date="2025-05-01",
    )
)
