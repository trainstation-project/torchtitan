# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grade the samples of a run directory and aggregate them, for any benchmark."""

from __future__ import annotations

import fcntl
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from . import sandbox
from .benchmark import Benchmark, Problem
from .generate import append_jsonl, read_jsonl

# Held while a process grades with the sandbox.
SANDBOX_LOCK = "/tmp/eval-sandbox.lock"


def final_answer_text(sample: dict) -> str:
    """Text the grader looks at: the visible answer, without any reasoning trace."""
    text = sample["content"]
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def grade_sample(benchmark: Benchmark, sample: dict, problem: Problem) -> dict:
    """Grade one stored sample with the benchmark's grader."""
    return benchmark.grade(final_answer_text(sample), problem)


def sample_score(row: dict) -> float:
    """Credit of one graded sample: its ``score`` if the grader gave one, else 1 for passed."""
    return float(row["score"]) if "score" in row else float(row["passed"])


def score(
    benchmark: Benchmark,
    problems: list[Problem],
    run_dir: Path,
    num_samples: int,
    workers: int,
) -> None:
    by_id = {p.problem_id: p for p in problems}
    samples = [
        s
        for s in read_jsonl(run_dir / "samples.jsonl")
        if s["problem_id"] in by_id and s["sample_idx"] < num_samples
    ]
    scores_path = run_dir / "scores.jsonl"
    done = {(r["problem_id"], r["sample_idx"]) for r in read_jsonl(scores_path)}
    todo = [s for s in samples if (s["problem_id"], s["sample_idx"]) not in done]
    print(f"[score] {len(done)} scored, {len(todo)} to go")
    if not todo:
        return

    api = json.loads((run_dir / "config.json").read_text())["api"]

    def grade(s: dict) -> dict:
        if api == "chat" and s["finish_reason"] == "length":
            # A chat response that ran out of context is a failed response. Some
            # reasoning parsers (k2_horizon) return an unfinished reasoning trace
            # as content, and a \boxed{} or code block in there is not an answer.
            # Base-model completions are exempt: they rarely stop on their own.
            res = {"passed": False, "error": "truncated"}
        else:
            res = grade_sample(benchmark, s, by_id[s["problem_id"]])
        return {"problem_id": s["problem_id"], "sample_idx": s["sample_idx"], **res}

    lock = None
    if benchmark.uses_sandbox:
        # One code-grading process at a time on this machine: the sandbox uid
        # pool is not shared across processes, and CPU contention between
        # graders would turn into spurious per-test timeouts.
        lock = open(SANDBOX_LOCK, "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        sandbox.build()
    try:
        with ThreadPoolExecutor(workers) as pool:
            for res in tqdm(pool.map(grade, todo), total=len(todo), desc="score"):
                append_jsonl(scores_path, res)
    finally:
        if lock is not None:
            lock.close()


def summarize(
    benchmark: Benchmark, problems: list[Problem], run_dir: Path, num_samples: int
) -> dict:
    by_id = {p.problem_id: p for p in problems}
    scores = {
        (r["problem_id"], r["sample_idx"]): r
        for r in read_jsonl(run_dir / "scores.jsonl")
        if r["problem_id"] in by_id and r["sample_idx"] < num_samples
    }
    samples = {
        (s["problem_id"], s["sample_idx"]): s
        for s in read_jsonl(run_dir / "samples.jsonl")
        if (s["problem_id"], s["sample_idx"]) in scores
    }
    per_problem = defaultdict(list)
    per_run = defaultdict(list)
    for (pid, idx), r in scores.items():
        per_problem[pid].append(sample_score(r))
        per_run[idx].append(sample_score(r))
    complete = len(scores) == len(problems) * num_samples

    acc = {pid: statistics.mean(v) for pid, v in per_problem.items()}
    run_means = [
        statistics.mean(v) for v in per_run.values() if len(v) == len(problems)
    ]
    token_counts = [
        s["completion_tokens"]
        for s in samples.values()
        if s["completion_tokens"] is not None
    ]
    summary = {
        "benchmark": json.loads((run_dir / "config.json").read_text())["benchmark"],
        "complete": complete,
        "num_problems": len(problems),
        "num_samples": num_samples,
        "num_scored": len(scores),
        "pass@1": round(100 * statistics.mean(acc.values()), 2) if acc else None,
        "pass@1_std_over_runs": (
            round(100 * statistics.pstdev(run_means), 2) if len(run_means) > 1 else None
        ),
        "request_error_frac": round(
            sum(s["finish_reason"] == "request_error" for s in samples.values())
            / max(1, len(samples)),
            4,
        ),
        "truncated_frac": round(
            sum(s["finish_reason"] == "length" for s in samples.values())
            / max(1, len(samples)),
            4,
        ),
        "mean_completion_tokens": (
            round(statistics.mean(token_counts)) if token_counts else None
        ),
    }
    if problems:
        summary.update(
            benchmark.summarize(problems, list(scores.values()), num_samples)
        )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
