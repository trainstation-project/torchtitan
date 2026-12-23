# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark interface and registry.

A benchmark is a list of problems plus a grader. Each one is a single file,
``benchmarks/<name>.py`` next to this package, which subclasses ``Benchmark``
and calls ``register`` on every variant it offers. Every module of that
directory is imported below, so adding a file is all it takes for
``--benchmarks <name>`` to work (a benchmark that needs several files can be
a package instead). The runner (generate, score, summarize, sweep, report,
audit) only uses the interface defined here.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Problem:
    problem_id: str
    # Chat form of the prompt (chat completions API).
    messages: list[dict[str, str]]
    # Whatever the benchmark's grader needs: an answer string, test cases, ...
    reference: Any
    meta: dict[str, Any] = field(default_factory=dict)
    # For base models without a chat template (completions API): the model
    # continues completion_prompt. completion_prefix is the already-written start
    # of the answer (the tail of the prompt) and is glued back onto the output
    # before grading, as is completion_suffix when a stop string ended generation.
    completion_prompt: str = ""
    completion_prefix: str = ""
    completion_suffix: str = ""
    completion_stop: list[str] = field(default_factory=list)


class Benchmark:
    """Problems and their grader. Subclass, then ``register`` each instance."""

    # True if grading executes model-written code. The runner then builds the
    # sandbox first and lets only one process grade at a time on the machine.
    uses_sandbox = False

    def __init__(
        self,
        name: str,
        description: str,
        *,
        num_samples: int,
        official_scores: dict[str, float] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        # Default number of samples per problem; pass@1 is averaged over them.
        self.num_samples = num_samples
        # Scores published by model authors, in %, keyed by the model names of
        # models.py. Shown next to ours by ``report``.
        self.official_scores = official_scores or {}

    def load(self) -> list[Problem]:
        """Download (or read from the HF cache) and build the problems."""
        raise NotImplementedError

    def grade(self, response: str, problem: Problem) -> dict:
        """Grade one response.

        Args:
            response: the final answer text, without any reasoning trace.
            problem: the problem the response answers.

        Returns:
            A JSON-serializable dict with at least ``passed`` (bool). For
            partial credit add ``score`` in [0, 1]; pass@1 is then the mean
            score. Other keys (extracted answer, failure kind) are stored in
            scores.jsonl.
        """
        raise NotImplementedError

    def summarize(
        self, problems: list[Problem], scores: list[dict], num_samples: int
    ) -> dict:
        """Benchmark-specific fields for summary.json; pass@1 is already there.

        Args:
            problems: the problems that were run.
            scores: the rows of scores.jsonl for these problems.
            num_samples: samples per problem.

        Returns:
            Extra summary fields, e.g. majority-vote accuracy.
        """
        return {}

    def audit(
        self, finished_answers: list[str], samples: list[dict], scores: list[dict]
    ) -> dict:
        """Benchmark-specific sanity checks over stored traces.

        Args:
            finished_answers: final answer text of the samples that stopped on
                their own.
            samples: all rows of samples.jsonl.
            scores: all rows of scores.jsonl.

        Returns:
            Check name -> count (a non-zero count is flagged) or a dict (shown
            as is).
        """
        return {}


BENCHMARKS: dict[str, Benchmark] = {}


def register(benchmark: Benchmark) -> Benchmark:
    if benchmark.name in BENCHMARKS:
        raise ValueError(f"benchmark {benchmark.name!r} is registered twice")
    BENCHMARKS[benchmark.name] = benchmark
    return benchmark


def _import_benchmarks() -> None:
    import benchmarks

    for module in pkgutil.iter_modules(benchmarks.__path__):
        importlib.import_module(f"benchmarks.{module.name}")


_import_benchmarks()
