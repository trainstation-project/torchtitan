# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Command line entry point.

    python -m eval run --benchmarks aime25,aime26,lcb_v6 --model <served-name>
    python -m eval summary
    python -m eval prepare        # download data + build the code sandbox
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import urllib.request
from pathlib import Path

from . import sandbox, sweep
from .benchmark import Benchmark, BENCHMARKS, Problem
from .generate import generate
from .scoring import score, summarize

# One directory per (run, benchmark) is created below this one.
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("EVAL_OUTPUT", "eval_runs"))
DEFAULT_LOG_DIR = Path(os.environ.get("EVAL_LOGS", "logs")) / "sweep"
# Config keys that must not change between resumed runs of the same output dir.
FROZEN_KEYS = ("benchmark", "model", "api", "context_len", "sampling")


def get_benchmark(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise ValueError(
            f"unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}"
        )
    return BENCHMARKS[name]


def load_problems(name: str, limit: int | None) -> list[Problem]:
    problems = get_benchmark(name).load()
    return problems[:limit] if limit else problems


def served_context_len(base_url: str, model: str) -> int:
    """max_model_len of ``model`` on the server; part of the run's identity."""
    with urllib.request.urlopen(f"{base_url}/models", timeout=30) as r:
        served = {m["id"]: m for m in json.load(r)["data"]}
    if model not in served:
        raise ValueError(f"{base_url} serves {sorted(served)}, not {model!r}")
    return served[model]["max_model_len"]


def check_config(run_dir: Path, config: dict) -> None:
    path = run_dir / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = [k for k in FROZEN_KEYS if old.get(k) != config.get(k)]
        if diff:
            was = {k: old.get(k) for k in diff}
            now = {k: config.get(k) for k in diff}
            raise ValueError(
                f"{run_dir} was started with different {diff}:\n  old={was}"
                f"\n  new={now}\nUse another --run-name."
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2))


def cmd_run(args) -> None:
    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "presence_penalty": args.presence_penalty,
        "seed": args.seed,
        "extra_body": json.loads(args.extra_body) if args.extra_body else None,
    }
    run_name = args.run_name or args.model.rstrip("/").split("/")[-1]
    context_len = (
        None if args.score_only else served_context_len(args.base_url, args.model)
    )
    for name in args.benchmarks.split(","):
        benchmark = get_benchmark(name)
        problems = load_problems(name, args.limit)
        num_samples = args.num_samples or benchmark.num_samples
        run_dir = args.output_root / run_name / name
        if context_len is None:
            context_len = json.loads((run_dir / "config.json").read_text())[
                "context_len"
            ]
        check_config(
            run_dir,
            {
                "context_len": context_len,
                "benchmark": name,
                "model": args.model,
                "api": args.api,
                "base_url": args.base_url,
                "sampling": sampling,
                "num_samples": num_samples,
                "num_problems": len(problems),
                "limit": args.limit,
            },
        )
        print(
            f"=== {name}: {len(problems)} problems x {num_samples} samples -> {run_dir}"
        )
        if not args.score_only:
            asyncio.run(
                generate(
                    problems,
                    out_path=run_dir / "samples.jsonl",
                    base_url=args.base_url,
                    model=args.model,
                    api=args.api,
                    num_samples=num_samples,
                    sampling=sampling,
                    concurrency=args.concurrency,
                    request_timeout=args.request_timeout,
                )
            )
        score(benchmark, problems, run_dir, num_samples, args.grade_workers)
        print(
            json.dumps(summarize(benchmark, problems, run_dir, num_samples), indent=2)
        )


def cmd_summary(args) -> None:
    rows = []
    for path in sorted(args.output_root.glob("*/*/summary.json")):
        s = json.loads(path.read_text())
        rows.append(
            (
                path.parent.parent.name,
                s["benchmark"],
                s["pass@1"],
                s.get("pass@1_std_over_runs"),
                s["num_samples"],
                s["complete"],
            )
        )
    print(
        f"{'run':40s} {'benchmark':18s} {'pass@1':>7s} {'std':>6s} {'n':>4s} complete"
    )
    for r in rows:
        print(f"{r[0]:40s} {r[1]:18s} {r[2]!s:>7s} {r[3]!s:>6s} {r[4]:>4d} {r[5]}")


def cmd_prepare(args) -> None:
    names = args.benchmarks.split(",")
    for name in names:
        print(f"{name}: {len(load_problems(name, None))} problems")
    if any(get_benchmark(name).uses_sandbox for name in names):
        print(f"sandbox: {sandbox.build()}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="generate (resumable), grade and summarize")
    run.add_argument(
        "--benchmarks",
        required=True,
        help=f"comma-separated, from {sorted(BENCHMARKS)}",
    )
    run.add_argument(
        "--model", required=True, help="served model name on the vLLM server"
    )
    run.add_argument("--base-url", default="http://localhost:8000/v1")
    run.add_argument("--run-name", help="output subdir; defaults to the model name")
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run.add_argument(
        "--num-samples", type=int, help="per problem; default is per benchmark"
    )
    run.add_argument(
        "--api",
        choices=["chat", "completions"],
        default="chat",
        help="completions = raw text continuation, for base models",
    )
    run.add_argument("--temperature", type=float, default=0.6)
    run.add_argument("--top-p", type=float, help="omit to use the server default")
    run.add_argument(
        "--presence-penalty", type=float, help="omit to use the server default"
    )
    run.add_argument(
        "--max-tokens",
        type=int,
        help="omit to let vLLM use all context left after the prompt",
    )
    run.add_argument("--seed", type=int, default=0, help="sample i uses seed+i")
    run.add_argument("--extra-body", help="JSON passed to vLLM, e.g. '{\"top_k\": 20}'")
    run.add_argument("--concurrency", type=int, default=256)
    # Non-streaming requests send nothing until they finish, so this bounds the
    # whole generation: 131K tokens at 10 tok/s (long-context decode) is 3.6 hours.
    run.add_argument("--request-timeout", type=float, default=8 * 3600)
    run.add_argument("--grade-workers", type=int, default=48)
    run.add_argument(
        "--limit", type=int, help="only the first N problems (smoke tests)"
    )
    run.add_argument("--score-only", action="store_true")
    run.set_defaults(fn=cmd_run)

    summ = sub.add_parser("summary", help="table of all summaries under --output-root")
    summ.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    summ.set_defaults(fn=cmd_summary)

    prep = sub.add_parser(
        "prepare", help="download datasets and build the code sandbox"
    )
    prep.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    prep.set_defaults(fn=cmd_prepare)

    sw = sub.add_parser("sweep", help="serve and evaluate every model, one GPU each")
    sw.add_argument("--models", help=f"comma-separated subset of {list(sweep.MODELS)}")
    sw.add_argument("--benchmarks", default="aime25,aime26,lcb_v6")
    sw.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="independent runs per (model, benchmark); scores are averaged",
    )
    sw.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    sw.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    sw.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    sw.add_argument(
        "--concurrency", type=int, default=128, help="in-flight requests per model"
    )
    sw.add_argument(
        "--startup-timeout",
        type=float,
        default=3600,
        help="seconds to wait for a server, including the weight download",
    )
    sw.set_defaults(fn=sweep.cmd_sweep)

    st = sub.add_parser(
        "status", help="progress table for all runs under --output-root"
    )
    st.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    st.set_defaults(fn=sweep.cmd_status)

    rp = sub.add_parser(
        "report", help="reproduced vs. official scores, model x benchmark"
    )
    rp.add_argument("--benchmarks", default="aime25,aime26,lcb_v6")
    rp.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    rp.set_defaults(fn=sweep.cmd_report)

    au = sub.add_parser("audit", help="sanity checks over stored traces")
    au.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    au.set_defaults(fn=sweep.cmd_audit)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
