# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Log validation summaries (AIME, LiveCodeBench) of one checkpoint to wandb.

    python log_eval_wandb.py <eval_dir_of_step> <step> <run_name> [metric_suffix]

Validation runs on a spare GPU while training continues, so its results arrive
after the training run has moved past that step and cannot be written into the
training run (wandb drops out-of-order steps). They go to a companion run
"<run_name>-eval" in the same group, with ``train_step`` as the x axis, so the
curves line up with the training curves.

Each benchmark is logged under its own prefix (aime25/*, aime26/*, lcb_v6/*). The API key is
read from WANDB_API_KEY or the file WANDB_KEY_FILE (default ~/.wandb_key); nothing is logged without it.
"""
import json
import os
import sys

KEY_FILE = os.environ.get("WANDB_KEY_FILE") or os.path.expanduser("~/.wandb_key")
CAP = 32768
FIELDS = {
    "pass@1": "pass@1",
    "pass@1_std_over_runs": "pass@1_std",
    "truncated_frac": "truncated_frac",
    "mean_completion_tokens": "mean_completion_tokens",
}


def per_run_accuracy(scores_path: str) -> dict[int, float]:
    runs: dict[int, list[bool]] = {}
    with open(scores_path) as f:
        for line in f:
            row = json.loads(line)
            runs.setdefault(row["sample_idx"], []).append(bool(row["passed"]))
    return {i: 100.0 * sum(v) / len(v) for i, v in sorted(runs.items())}


def pass_at_cap(bench_dir: str, cap: int) -> float | None:
    """pass@1 if every sample had been cut off after ``cap`` output tokens.

    Lets a full-context eval be compared with evals run with a 32K output cap.
    """
    tokens = {}
    with open(os.path.join(bench_dir, "samples.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            tokens[(row["problem_id"], row["sample_idx"])] = row.get(
                "completion_tokens"
            )
    hits = []
    with open(os.path.join(bench_dir, "scores.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            n = tokens.get((row["problem_id"], row["sample_idx"]))
            if n is None:
                return None
            hits.append(bool(row["passed"]) and n < cap)
    return round(100.0 * sum(hits) / len(hits), 2) if hits else None


def main(eval_dir: str, step: int, run_name: str, suffix: str = "") -> None:
    metrics: dict[str, float] = {"train_step": step}
    # Every benchmark with a finished summary in this directory is logged, so a
    # later eval of another benchmark at the same step re-logs the earlier ones.
    benchmarks = sorted(
        b
        for b in os.listdir(eval_dir)
        if os.path.exists(os.path.join(eval_dir, b, "summary.json"))
    )
    for bench in benchmarks:
        with open(os.path.join(eval_dir, bench, "summary.json")) as f:
            summary = json.load(f)
        if not summary["complete"]:
            print(f"{bench} at step {step} is not complete; skipped")
            continue
        for level, value in (summary.get("pass@1_by_difficulty") or {}).items():
            metrics[f"{bench}{suffix}/pass@1_{level}"] = value
        for src, dst in FIELDS.items():
            metrics[f"{bench}{suffix}/{dst}"] = summary[src]
        for key, value in summary.items():
            if key.startswith("maj@"):
                metrics[f"{bench}{suffix}/{key}"] = value
        capped = pass_at_cap(os.path.join(eval_dir, bench), CAP)
        if capped is not None:
            metrics[f"{bench}{suffix}/pass@1_cap32k"] = capped
        for i, acc in per_run_accuracy(
            os.path.join(eval_dir, bench, "scores.jsonl")
        ).items():
            metrics[f"{bench}{suffix}/run{i}"] = acc
    print(json.dumps(metrics))
    with open(os.path.join(eval_dir, "wandb_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    if os.environ.get("NO_WANDB"):
        print("NO_WANDB set; metrics written to disk only")
        return
    if not os.path.exists(KEY_FILE):
        print(f"no {KEY_FILE}; metrics written to disk only")
        return
    with open(KEY_FILE) as f:
        os.environ["WANDB_API_KEY"] = f.read().strip()
    import wandb

    run = wandb.init(
        entity=os.environ.get("WANDB_TEAM"),
        project=os.environ.get("WANDB_PROJECT", "granite-math-sft"),
        group=run_name,
        name=f"{run_name}-eval",
        id=f"{run_name}-eval",
        job_type="eval",
        resume="allow",
    )
    run.define_metric("train_step")
    for bench in benchmarks:
        run.define_metric(f"{bench}{suffix}/*", step_metric="train_step")
    run.log(metrics)
    run.finish()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *sys.argv[4:5])
