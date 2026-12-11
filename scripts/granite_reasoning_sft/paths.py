# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Locations used by the scripts in this directory.

    SFT_WORK      working directory for everything that is produced: datasets (data_*),
                  run directories (runs/), logs, the model assets. Default: ./work here.
    HF_HOME       Hugging Face cache; downloads go to $HF_HOME/hub, byte-range downloads of
                  large jsonl files to $HF_HOME/partial. Default: ~/.cache/huggingface.
    SFT_EVAL_DIR  the eval harness. Default: post_train_eval/reasoning of this checkout.
"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(CODE))
WORK = os.environ.get("SFT_WORK") or os.path.join(CODE, "work")
HF_HOME = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
HUB = os.path.join(HF_HOME, "hub")
PARTIAL = os.path.join(HF_HOME, "partial")
EVAL = os.environ.get("SFT_EVAL_DIR") or os.path.join(
    REPO, "post_train_eval", "reasoning"
)
ASSETS = os.path.join(WORK, "assets", "granite-4.1-3b-base")
ANALYSIS = os.path.join(WORK, "analysis")
RAW = os.path.join(WORK, "data_raw")
# Same lock as the eval harness, so data verification and a LiveCodeBench eval never share the sandbox.
SANDBOX_LOCK = "/tmp/eval-sandbox.lock"

MATH_SUFFIX = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)


def use_eval():
    """Make the eval harness importable (packages ``eval`` and ``benchmarks``)."""
    if EVAL not in sys.path:
        sys.path.insert(0, EVAL)


def eval_problems(kind):
    """Statements of the benchmark problems, for the overlap checks.

    kind "math": {"aime25/<id>": statement} for AIME 2025 and 2026;
    kind "code": {<id>: question} for LiveCodeBench v6.
    """
    use_eval()
    from eval.benchmark import BENCHMARKS

    out = {}
    if kind == "math":
        for bench in ("aime25", "aime26"):
            for p in BENCHMARKS[bench].load():
                out[f"{bench}/{p.problem_id}"] = p.messages[0]["content"].replace(
                    MATH_SUFFIX, ""
                )
    else:
        for p in BENCHMARKS["lcb_v6"].load():
            user = p.messages[-1]["content"]
            out[p.problem_id] = user.split("### Question:\n", 1)[-1].split(
                "\n\n### Format:", 1
            )[0]
    return out
